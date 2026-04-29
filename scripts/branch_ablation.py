import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import os as _os
import sys
import csv
import json
import argparse
from typing import Dict, List, Sequence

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
    if selection != "highest_positive":
        return candidate_indices
    return [idx for idx in candidate_indices if int(dataset.samples[idx][-1]) == 1]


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


def write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def branch_column_prefix(branch_name: str) -> str:
    return branch_name.replace(":", "_")


def get_active_branches(model, comp_ablation: str = "auto") -> List[str]:
    branches = []
    if getattr(model, "use_bio_feats", True):
        branches.append("bio")
    if getattr(model, "use_mge_feats", True):
        branches.append("mge")
    if getattr(model, "use_comp_feats", False):
        use_feature_branches = bool(getattr(model, "use_comp_feature_branches", False))
        feature_names = [
            name
            for name, fusion in getattr(model, "comp_feature_fusions", {}).items()
            if fusion != "off"
        ]
        if comp_ablation == "auto":
            comp_ablation = "features" if use_feature_branches and feature_names else "whole"
        if comp_ablation in ("whole", "both"):
            branches.append("comp")
        if comp_ablation in ("features", "both"):
            if use_feature_branches and feature_names:
                branches.extend([f"comp:{name}" for name in feature_names])
            elif comp_ablation == "features":
                branches.append("comp")
        if comp_ablation not in ("auto", "whole", "features", "both"):
            raise ValueError(f"Unsupported comp_ablation mode: {comp_ablation}")
    return branches


def compute_ablation_for_record(model, dataset, record, device, active_branches=None):
    item = dataset[record["base_idx"]]
    input_ids, attn, bio, mge, comp, label = unpack_item(item, getattr(dataset, "comp_dim", 0))

    input_ids = input_ids.unsqueeze(0).to(device)
    attn = attn.unsqueeze(0).to(device)
    bio = bio.unsqueeze(0).to(device)
    mge = mge.unsqueeze(0).to(device)
    comp = comp.unsqueeze(0).to(device)

    with torch.no_grad():
        base_logit = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
        base_logit_value = float(base_logit.item())
        base_prob_value = float(torch.sigmoid(base_logit).item())

        branch_results = {}
        active_branches = active_branches or get_active_branches(model)
        for branch_name in active_branches:
            bio_in = bio
            mge_in = mge
            comp_in = comp

            if branch_name == "bio":
                bio_in = torch.zeros_like(bio)
            elif branch_name == "mge":
                mge_in = torch.zeros_like(mge)
            elif branch_name == "comp":
                comp_in = torch.zeros_like(comp)
            elif branch_name.startswith("comp:"):
                family_name = branch_name.split(":", 1)[1]
                if family_name not in getattr(model, "comp_feature_slices", {}):
                    raise ValueError(f"Unknown composition feature family for ablation: {family_name}")
                comp_in = comp.clone()
                start, end = model.comp_feature_slices[family_name]
                comp_in[:, start:end] = 0.0
            else:
                raise ValueError(f"Unsupported branch: {branch_name}")

            ablated_logit = model_forward_by_flags(model, input_ids, attn, bio_in, mge_in, comp_in)
            ablated_logit_value = float(ablated_logit.item())
            ablated_prob_value = float(torch.sigmoid(ablated_logit).item())

            branch_results[branch_name] = {
                "ablated_logit": ablated_logit_value,
                "ablated_prob": ablated_prob_value,
                "delta_logit": base_logit_value - ablated_logit_value,
                "delta_prob": base_prob_value - ablated_prob_value,
            }

        return {
            "base_logit": base_logit_value,
            "base_prob": base_prob_value,
            "branch_results": branch_results,
        }


def summarize_branch(rows: Sequence[Dict], branch_name: str, threshold: float) -> Dict:
    prefix = branch_column_prefix(branch_name)
    delta_logits = np.asarray([row[f"{prefix}_delta_logit"] for row in rows], dtype=np.float64)
    delta_probs = np.asarray([row[f"{prefix}_delta_prob"] for row in rows], dtype=np.float64)
    base_probs = np.asarray([row["base_prob"] for row in rows], dtype=np.float64)
    ablated_probs = np.asarray([row[f"{prefix}_ablated_prob"] for row in rows], dtype=np.float64)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)

    flip_count = int(np.sum((base_probs >= threshold) != (ablated_probs >= threshold)))
    positive_mask = labels == 1
    negative_mask = labels == 0

    return {
        "branch": branch_name,
        "num_samples": int(len(rows)),
        "mean_delta_logit": float(delta_logits.mean()),
        "median_delta_logit": float(np.median(delta_logits)),
        "mean_delta_prob": float(delta_probs.mean()),
        "median_delta_prob": float(np.median(delta_probs)),
        "mean_abs_delta_prob": float(np.abs(delta_probs).mean()),
        "pred_label_flip_count": flip_count,
        "pred_label_flip_rate": float(flip_count / max(1, len(rows))),
        "positive_mean_delta_prob": float(delta_probs[positive_mask].mean()) if positive_mask.any() else 0.0,
        "negative_mean_delta_prob": float(delta_probs[negative_mask].mean()) if negative_mask.any() else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Branch ablation analysis for bio/mge/comp branches.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--weights", required=True, help="Path to model weights")
    parser.add_argument("--out_dir", required=True, help="Directory for CSV/JSON outputs")
    parser.add_argument("--top_k", type=int, default=50, help="Number of top samples to analyze")
    parser.add_argument(
        "--selection",
        choices=["highest_positive", "highest_predicted_positive", "highest_all"],
        default="highest_positive",
        help="How to select top samples before ablation",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold for predicted positive selection")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for sample scoring")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers for sample scoring")
    parser.add_argument("--use_val_split", action="store_true", help="Use training-style grouped validation split")
    parser.add_argument("--max_candidates", type=int, default=None, help="Optional cap on candidate windows before scoring")
    parser.add_argument(
        "--comp_ablation",
        choices=["auto", "whole", "features", "both"],
        default=None,
        help="Composition ablation granularity. Default reads analysis.comp_ablation, then auto.",
    )
    args = parser.parse_args()

    project_root = _os.path.dirname(_os.path.dirname(__file__))
    cfg = load_config(args.config)
    training_cfg = cfg["training"]
    threshold = training_cfg.get("threshold", 0.5) if args.threshold is None else args.threshold
    analysis_cfg = cfg.get("analysis", {})
    comp_ablation = args.comp_ablation or analysis_cfg.get("comp_ablation", "auto")

    device_type = training_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)

    dataset = load_dataset_from_cfg(cfg, project_root)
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

    active_branches = get_active_branches(model, comp_ablation=comp_ablation)
    sample_rows = []
    for rank, record in enumerate(selected, start=1):
        result = compute_ablation_for_record(model, dataset, record, device, active_branches=active_branches)
        row = {
            "rank": rank,
            "base_idx": record["base_idx"],
            "seq_id": record["seq_id"],
            "start": record["start"],
            "end": record["end"],
            "label": record["label"],
            "base_logit": result["base_logit"],
            "base_prob": result["base_prob"],
            "base_pred_label": int(result["base_prob"] >= threshold),
        }

        for branch_name in active_branches:
            info = result["branch_results"][branch_name]
            prefix = branch_column_prefix(branch_name)
            row[f"{prefix}_ablated_logit"] = info["ablated_logit"]
            row[f"{prefix}_ablated_prob"] = info["ablated_prob"]
            row[f"{prefix}_ablated_pred_label"] = int(info["ablated_prob"] >= threshold)
            row[f"{prefix}_delta_logit"] = info["delta_logit"]
            row[f"{prefix}_delta_prob"] = info["delta_prob"]

        sample_rows.append(row)

    sample_fieldnames = [
        "rank",
        "base_idx",
        "seq_id",
        "start",
        "end",
        "label",
        "base_logit",
        "base_prob",
        "base_pred_label",
    ]
    for branch_name in active_branches:
        prefix = branch_column_prefix(branch_name)
        sample_fieldnames.extend([
            f"{prefix}_ablated_logit",
            f"{prefix}_ablated_prob",
            f"{prefix}_ablated_pred_label",
            f"{prefix}_delta_logit",
            f"{prefix}_delta_prob",
        ])
    write_csv(os.path.join(args.out_dir, "branch_ablation_samples.csv"), sample_fieldnames, sample_rows)

    summary_rows = [summarize_branch(sample_rows, branch_name, threshold) for branch_name in active_branches]
    summary_fieldnames = [
        "branch",
        "num_samples",
        "mean_delta_logit",
        "median_delta_logit",
        "mean_delta_prob",
        "median_delta_prob",
        "mean_abs_delta_prob",
        "pred_label_flip_count",
        "pred_label_flip_rate",
        "positive_mean_delta_prob",
        "negative_mean_delta_prob",
    ]
    write_csv(os.path.join(args.out_dir, "branch_ablation_summary.csv"), summary_fieldnames, summary_rows)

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
        "comp_ablation": comp_ablation,
        "active_branches": active_branches,
    }
    with open(os.path.join(args.out_dir, "branch_ablation_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Selected {len(selected)} samples from {len(records)} scored windows.")
    print(f"Outputs written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
