import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import os as _os
import sys
import csv
import json
import argparse
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.append(_os.path.dirname(_os.path.dirname(__file__)))

from src.data.dataset import WindowedGIDataset
from src.data.collate import collate_pad_with_feats
from src.utils.data_split import stratified_group_split_indices
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(project_root: str, path_value):
    if path_value is None:
        return None
    if os.path.isabs(path_value):
        return path_value
    return os.path.abspath(os.path.join(project_root, path_value))


def load_dataset_from_cfg(cfg: Dict, project_root: str) -> WindowedGIDataset:
    data_cfg = cfg["data"]
    pos_fasta = resolve_project_path(project_root, data_cfg["pos_fasta"])
    neg_fasta = resolve_project_path(project_root, data_cfg["neg_fasta"])
    mge_window_tsv = resolve_project_path(project_root, data_cfg.get("mge_window_tsv"))

    return WindowedGIDataset(
        pos_fasta=pos_fasta,
        neg_fasta=neg_fasta,
        k=data_cfg.get("k", data_cfg.get("kmer_size", 4)),
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        strict_atcg=data_cfg.get("strict_atcg", False),
        mge_window_tsv=mge_window_tsv,
        mge_default_zero=data_cfg.get("mge_default_zero", True),
        use_comp_feats=data_cfg.get("use_comp_feats", True),
        rckmer_k=data_cfg.get("rckmer_k", 5),
        use_zcurve_feats=data_cfg.get("use_zcurve_feats", True),
        composition_features=data_cfg.get("composition_features", None),
    )


def load_weights_flexibly(model, weights_path: str, device: torch.device):
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model


def get_candidate_indices(dataset, cfg: Dict, use_val_split: bool) -> List[int]:
    all_indices = list(range(len(dataset)))
    if not use_val_split:
        return all_indices

    training_cfg = cfg["training"]
    _, val_idx, _, _ = stratified_group_split_indices(
        dataset.samples,
        group_keys=getattr(dataset, "sample_group_ids", None),
        train_ratio=training_cfg.get("train_ratio", 0.8),
        seed=training_cfg.get("seed", 42),
    )
    return val_idx


def filter_candidate_indices_by_selection(dataset, candidate_indices, selection: str) -> List[int]:
    if selection == "highest_positive":
        return [idx for idx in candidate_indices if int(dataset.samples[idx][-1]) == 1]
    if selection in ("highest_negative", "lowest_negative"):
        return [idx for idx in candidate_indices if int(dataset.samples[idx][-1]) == 0]
    return candidate_indices


def maybe_limit_candidate_indices(candidate_indices: List[int], max_candidates):
    if max_candidates is None:
        return candidate_indices
    return candidate_indices[:max(0, int(max_candidates))]


def score_samples(model, dataset, candidate_indices, batch_size, num_workers, device):
    subset = Subset(dataset, candidate_indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_pad_with_feats(batch, pad_id=dataset.pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    records = []
    offset = 0
    model.eval()

    with torch.no_grad():
        for input_ids, attn, bio, mge, comp, y in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            comp = comp.to(device, non_blocking=True)

            logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)

            for i, prob in enumerate(probs):
                base_idx = candidate_indices[offset + i]
                seq_id, start, end, _, sample_label = dataset.samples[base_idx]
                records.append({
                    "base_idx": int(base_idx),
                    "seq_id": seq_id,
                    "start": int(start),
                    "end": int(end),
                    "label": int(sample_label),
                    "pred_prob": float(prob),
                    "pred_label": int(prob >= 0.5),
                })
            offset += len(probs)

    return records


def select_top_records(records, top_k, selection, threshold):
    if selection == "highest_positive":
        filtered = [r for r in records if r["label"] == 1]
    elif selection == "highest_predicted_positive":
        filtered = [r for r in records if r["pred_prob"] >= threshold]
    elif selection == "highest_all":
        filtered = list(records)
    else:
        raise ValueError(f"Unsupported selection mode: {selection}")

    filtered.sort(key=lambda x: x["pred_prob"], reverse=True)
    return filtered[:top_k]


def unpack_item(item, comp_dim):
    if len(item) == 6:
        return item
    if len(item) == 5:
        input_ids, attn, bio, mge, label = item
        comp = torch.zeros(comp_dim, dtype=torch.float32)
        return input_ids, attn, bio, mge, comp, label
    raise ValueError(f"Unexpected dataset item length: {len(item)}")


def invert_vocab(vocab: Dict[str, int]) -> Dict[int, str]:
    return {idx: token for token, idx in vocab.items()}


def get_token_bp_range(token_idx: int, window_start: int, k: int, num_tokens: int) -> Tuple[int, int]:
    if token_idx <= 0 or token_idx >= (num_tokens - 1):
        return -1, -1
    start = window_start + token_idx - 1
    end = start + k
    return start, end


def summarize_attention(attn_weights: torch.Tensor, valid_len: int):
    # attn_weights: (1, num_layers, num_heads, L, L)
    trimmed = attn_weights[0, :, :, :valid_len, :valid_len]
    incoming = trimmed.mean(dim=(0, 1, 2)).detach().cpu().numpy().astype(np.float64)
    query_focus = trimmed.max(dim=3).values.mean(dim=(0, 1)).detach().cpu().numpy().astype(np.float64)
    layer_head_peak = trimmed.max(dim=3).values.mean(dim=2).detach().cpu().numpy().astype(np.float64)
    return incoming, query_focus, layer_head_peak


def plot_attention_curve(path: str, bp_positions, scores, title: str):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(bp_positions, scores, linewidth=1.2, color="#0f766e")
    ax.set_xlabel("Genomic position in window")
    ax.set_ylabel("Mean incoming attention")
    ax.set_title(title)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_fasta_record(handle, header: str, sequence: str):
    handle.write(f">{header}\n")
    for i in range(0, len(sequence), 80):
        handle.write(sequence[i:i + 80] + "\n")


def analyze_record(
    model,
    dataset,
    inv_vocab,
    record,
    device,
    out_dir,
    rank,
    top_tokens_per_sample,
    context_bp,
):
    item = dataset[record["base_idx"]]
    input_ids, attn, bio, mge, comp, _ = unpack_item(item, getattr(dataset, "comp_dim", 0))
    _, _, _, window_seq, _ = dataset.samples[record["base_idx"]]

    input_ids = input_ids.unsqueeze(0).to(device)
    attn = attn.unsqueeze(0).to(device)
    bio = bio.unsqueeze(0).to(device)
    mge = mge.unsqueeze(0).to(device)
    comp = comp.unsqueeze(0).to(device)

    with torch.no_grad():
        logits, extras = model_forward_by_flags(
            model,
            input_ids,
            attn,
            bio,
            mge,
            comp,
            return_attn_weights=True,
        )
        prob = float(torch.sigmoid(logits).item())

    attn_weights = extras.get("attn_weights")
    if attn_weights is None:
        raise ValueError("Model did not return attention weights. Make sure use_seq=True.")

    valid_len = int(attn.sum().item())
    incoming, query_focus, layer_head_peak = summarize_attention(attn_weights, valid_len)

    token_ids = input_ids[0, :valid_len].detach().cpu().tolist()
    tokens = [inv_vocab.get(idx, "<UNK>") for idx in token_ids]

    token_rows = []
    non_special = []
    for token_idx, (token, in_score, focus_score) in enumerate(zip(tokens, incoming, query_focus)):
        bp_start, bp_end = get_token_bp_range(token_idx, record["start"], dataset.k, valid_len)
        is_special = int(token_idx == 0 or token_idx == valid_len - 1)

        token_rows.append({
            "rank": rank,
            "base_idx": record["base_idx"],
            "seq_id": record["seq_id"],
            "window_start": record["start"],
            "window_end": record["end"],
            "label": record["label"],
            "pred_prob": prob,
            "token_idx": token_idx,
            "token": token,
            "incoming_score": float(in_score),
            "query_focus_score": float(focus_score),
            "bp_start": bp_start,
            "bp_end": bp_end,
            "is_special": is_special,
        })

        if not is_special:
            non_special.append((token_idx, token, float(in_score), bp_start, bp_end))

    non_special.sort(key=lambda x: x[2], reverse=True)
    top_tokens = non_special[:top_tokens_per_sample]

    token_csv = os.path.join(out_dir, f"rank_{rank:03d}_attention_curve.csv")
    write_csv(
        token_csv,
        [
            "rank",
            "base_idx",
            "seq_id",
            "window_start",
            "window_end",
            "label",
            "pred_prob",
            "token_idx",
            "token",
            "incoming_score",
            "query_focus_score",
            "bp_start",
            "bp_end",
            "is_special",
        ],
        token_rows,
    )

    plot_tokens = [row for row in token_rows if not row["is_special"]]
    plot_path = os.path.join(out_dir, f"rank_{rank:03d}_attention_curve.png")
    plot_attention_curve(
        plot_path,
        [row["bp_start"] for row in plot_tokens],
        [row["incoming_score"] for row in plot_tokens],
        title=f"Rank {rank}: {record['seq_id']}:{record['start']}-{record['end']} prob={prob:.4f}",
    )

    layer_rows = []
    for layer_idx in range(layer_head_peak.shape[0]):
        for head_idx in range(layer_head_peak.shape[1]):
            layer_rows.append({
                "rank": rank,
                "base_idx": record["base_idx"],
                "seq_id": record["seq_id"],
                "layer_idx": int(layer_idx),
                "head_idx": int(head_idx),
                "mean_peak_attention": float(layer_head_peak[layer_idx, head_idx]),
            })

    return {
        "pred_prob": prob,
        "valid_len": valid_len,
        "token_rows": token_rows,
        "top_tokens": top_tokens,
        "layer_rows": layer_rows,
        "plot_path": plot_path,
        "token_csv": token_csv,
        "window_seq": window_seq,
    }


def main():
    parser = argparse.ArgumentParser(description="Attention-based interpretation for high-confidence GI windows.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--weights", required=True, help="Path to model weights")
    parser.add_argument("--out_dir", required=True, help="Directory for CSV/JSON/PNG outputs")
    parser.add_argument("--top_k", type=int, default=20, help="Number of high-confidence windows to analyze")
    parser.add_argument(
        "--selection",
        choices=[
            "highest_positive",
            "highest_negative",
            "highest_predicted_positive",
            "highest_all",
            "lowest_negative",
            "lowest_all",
        ],
        default="highest_positive",
        help="How to select top windows before extracting attention",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold for predicted positive selection")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for candidate scoring")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers for candidate scoring")
    parser.add_argument("--use_val_split", action="store_true", help="Use training-style grouped validation split")
    parser.add_argument("--max_candidates", type=int, default=None, help="Optional cap on candidate windows before scoring")
    parser.add_argument("--top_tokens_per_sample", type=int, default=10, help="Top attention tokens saved per sample")
    parser.add_argument("--context_bp", type=int, default=20, help="Flanking bp to export around each top token")
    args = parser.parse_args()

    project_root = _os.path.dirname(_os.path.dirname(__file__))
    cfg = load_config(args.config)
    training_cfg = cfg["training"]
    threshold = training_cfg.get("threshold", 0.5) if args.threshold is None else args.threshold

    device_type = training_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)

    dataset = load_dataset_from_cfg(cfg, project_root)
    if not cfg["model"].get("use_seq", True):
        raise ValueError("Attention interpretation requires model.use_seq=True.")

    candidate_indices = get_candidate_indices(dataset, cfg, use_val_split=args.use_val_split)
    candidate_indices = filter_candidate_indices_by_selection(dataset, candidate_indices, args.selection)
    candidate_indices = maybe_limit_candidate_indices(candidate_indices, args.max_candidates)

    model = build_model_from_cfg(cfg, dataset=dataset).to(device)
    model = load_weights_flexibly(model, args.weights, device)
    model.eval()

    records = score_samples(
        model=model,
        dataset=dataset,
        candidate_indices=candidate_indices,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    selected = select_top_records(
        records,
        top_k=args.top_k,
        selection=args.selection,
        threshold=threshold,
    )

    if not selected:
        raise ValueError("No samples matched the current selection criteria.")

    os.makedirs(args.out_dir, exist_ok=True)
    inv_vocab = invert_vocab(dataset.vocab)

    sample_rows = []
    all_token_rows = []
    all_layer_rows = []
    fasta_path = os.path.join(args.out_dir, "attention_top_subsequences.fasta")

    with open(fasta_path, "w", encoding="utf-8") as fasta_handle:
        for rank, record in enumerate(selected, start=1):
            analysis = analyze_record(
                model=model,
                dataset=dataset,
                inv_vocab=inv_vocab,
                record=record,
                device=device,
                out_dir=args.out_dir,
                rank=rank,
                top_tokens_per_sample=args.top_tokens_per_sample,
                context_bp=args.context_bp,
            )

            all_token_rows.extend(analysis["token_rows"])
            all_layer_rows.extend(analysis["layer_rows"])

            top_token = analysis["top_tokens"][0] if analysis["top_tokens"] else None
            sample_rows.append({
                "rank": rank,
                "base_idx": record["base_idx"],
                "seq_id": record["seq_id"],
                "start": record["start"],
                "end": record["end"],
                "label": record["label"],
                "pred_prob": analysis["pred_prob"],
                "pred_label": int(analysis["pred_prob"] >= threshold),
                "valid_len": analysis["valid_len"],
                "top_token_idx": top_token[0] if top_token else -1,
                "top_token": top_token[1] if top_token else "",
                "top_token_score": top_token[2] if top_token else 0.0,
                "top_bp_start": top_token[3] if top_token else -1,
                "top_bp_end": top_token[4] if top_token else -1,
                "curve_csv": os.path.basename(analysis["token_csv"]),
                "curve_png": os.path.basename(analysis["plot_path"]),
            })

            for tok_rank, (token_idx, token, score, bp_start, bp_end) in enumerate(analysis["top_tokens"], start=1):
                local_start = max(0, token_idx - 1 - args.context_bp)
                local_end = min(len(analysis["window_seq"]), token_idx - 1 + dataset.k + args.context_bp)
                context_seq = analysis["window_seq"][local_start:local_end]
                header = (
                    f"rank{rank:03d}|tok{tok_rank:02d}|{record['seq_id']}|"
                    f"{bp_start}-{bp_end}|score={score:.6f}|kmer={token}"
                )
                append_fasta_record(fasta_handle, header, context_seq)

    write_csv(
        os.path.join(args.out_dir, "attention_sample_summary.csv"),
        [
            "rank",
            "base_idx",
            "seq_id",
            "start",
            "end",
            "label",
            "pred_prob",
            "pred_label",
            "valid_len",
            "top_token_idx",
            "top_token",
            "top_token_score",
            "top_bp_start",
            "top_bp_end",
            "curve_csv",
            "curve_png",
        ],
        sample_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "attention_all_tokens.csv"),
        [
            "rank",
            "base_idx",
            "seq_id",
            "window_start",
            "window_end",
            "label",
            "pred_prob",
            "token_idx",
            "token",
            "incoming_score",
            "query_focus_score",
            "bp_start",
            "bp_end",
            "is_special",
        ],
        all_token_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "attention_layer_head_summary.csv"),
        [
            "rank",
            "base_idx",
            "seq_id",
            "layer_idx",
            "head_idx",
            "mean_peak_attention",
        ],
        all_layer_rows,
    )

    metadata = {
        "config": os.path.abspath(args.config),
        "weights": os.path.abspath(args.weights),
        "out_dir": os.path.abspath(args.out_dir),
        "device": str(device),
        "num_candidates": len(candidate_indices),
        "num_scored": len(records),
        "num_selected": len(selected),
        "selection": args.selection,
        "top_k": args.top_k,
        "threshold": threshold,
        "use_val_split": args.use_val_split,
        "max_candidates": args.max_candidates,
        "top_tokens_per_sample": args.top_tokens_per_sample,
        "context_bp": args.context_bp,
    }
    with open(os.path.join(args.out_dir, "attention_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Selected {len(selected)} samples from {len(records)} scored windows.")
    print(f"Outputs written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
