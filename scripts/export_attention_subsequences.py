import argparse
import csv
import json
import os
import random
from collections import defaultdict
from contextlib import nullcontext
from functools import partial
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch.utils.data import DataLoader, Subset

from interpret_attention import (
    append_fasta_record,
    collate_pad_with_feats,
    filter_candidate_indices_by_selection,
    get_candidate_indices,
    get_token_bp_range,
    invert_vocab,
    load_config,
    load_dataset_from_cfg,
    load_weights_flexibly,
    maybe_limit_candidate_indices,
    summarize_attention,
    unpack_item,
    write_csv,
)

import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


def autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def collate_with_pad(batch, pad_id):
    return collate_pad_with_feats(batch, pad_id=pad_id)


def parse_int(value, default: int = 0) -> int:
    try:
        return int(float(str(value).strip()))
    except Exception:
        return default


def parse_float(value, default: float = 0.0) -> float:
    try:
        return float(str(value).strip())
    except Exception:
        return default


def choose_interval_columns(fieldnames: Iterable[str]) -> Tuple[str, str]:
    names = set(fieldnames)
    if "refined_gi_start" in names and "refined_gi_end" in names:
        return "refined_gi_start", "refined_gi_end"
    if "gi_start" in names and "gi_end" in names:
        return "gi_start", "gi_end"
    raise KeyError("Could not find GI coordinate columns in GI TSV.")


def load_gi_intervals_simple(path: str) -> Dict[str, List[Dict[str, int]]]:
    by_seq: Dict[str, List[Dict[str, int]]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        start_key, end_key = choose_interval_columns(reader.fieldnames or [])
        for idx, row in enumerate(reader, start=1):
            seq_id = row["seq_id"]
            start = parse_int(row[start_key])
            end = parse_int(row[end_key])
            if end <= start:
                continue
            by_seq[seq_id].append(
                {
                    "island_index": parse_int(row.get("island_index"), idx),
                    "start": start,
                    "end": end,
                }
            )
    for seq_id in by_seq:
        by_seq[seq_id].sort(key=lambda item: (item["start"], item["end"]))
    return by_seq


def classify_exported_region(
    seq_id: str,
    bp_start: int,
    bp_end: int,
    intervals_by_seq: Dict[str, List[Dict[str, int]]],
    boundary_bp: int,
    outer_flank_bp: int,
) -> str:
    center_pos = (bp_start + bp_end) / 2.0
    intervals = intervals_by_seq.get(seq_id, [])

    nearest: Optional[Dict[str, int]] = None
    nearest_dist: Optional[float] = None
    nearest_side: Optional[str] = None

    for interval in intervals:
        start = interval["start"]
        end = interval["end"]

        if center_pos < start:
            dist = start - center_pos
            side = "left_outside"
        elif center_pos >= end:
            dist = center_pos - end
            side = "right_outside"
        else:
            dist = min(center_pos - start, end - center_pos)
            side = "inside"

        if nearest_dist is None or dist < nearest_dist:
            nearest = interval
            nearest_dist = dist
            nearest_side = side

    if nearest is None:
        return "non_gi"

    start = nearest["start"]
    end = nearest["end"]

    left_end = min(end, start + boundary_bp)
    right_start = max(start, end - boundary_bp)

    if start <= center_pos < left_end:
        return "boundary"
    if right_start <= center_pos < end:
        return "boundary"
    if left_end < right_start and left_end <= center_pos < right_start:
        return "interior"
    if nearest_side != "inside" and nearest_dist is not None and nearest_dist <= outer_flank_bp:
        return "outside_near_boundary"
    if start <= center_pos < end:
        return "boundary"

    return "non_gi"


def load_branch_gate(
    path: Optional[str],
    min_base_prob: float,
    max_branch_delta: float,
) -> Optional[Set[int]]:
    if not path:
        return None

    keep: Set[int] = set()
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            base_idx = parse_int(row.get("base_idx"), -1)
            if base_idx < 0:
                continue

            base_prob = parse_float(row.get("base_prob", 0.0))
            if base_prob < min_base_prob:
                continue

            ok = True
            for key, value in row.items():
                if key.endswith("_delta_prob"):
                    if parse_float(value, 0.0) > max_branch_delta:
                        ok = False
                        break

            if ok:
                keep.add(base_idx)

    return keep


def write_region_fasta(path: str, rows: Sequence[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            seq = row.get("context_seq", "")
            if not seq:
                continue
            append_fasta_record(handle, row["fasta_header"], seq)


def score_samples_fast(model, dataset, candidate_indices, batch_size, num_workers, device, use_amp):
    subset = Subset(dataset, candidate_indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_with_pad, pad_id=dataset.pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    records = []
    offset = 0
    model.eval()

    total_batches = len(loader)
    with torch.inference_mode():
        for batch_idx, (input_ids, attn, bio, mge, comp, y) in enumerate(loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            comp = comp.to(device, non_blocking=True)

            with autocast_context(device, use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
                probs = torch.sigmoid(logits).detach().float().cpu().numpy().reshape(-1)

            for i, prob in enumerate(probs):
                base_idx = candidate_indices[offset + i]
                seq_id, start, end, _, sample_label = dataset.samples[base_idx]
                records.append(
                    {
                        "base_idx": int(base_idx),
                        "seq_id": seq_id,
                        "start": int(start),
                        "end": int(end),
                        "label": int(sample_label),
                        "pred_prob": float(prob),
                        "pred_label": int(prob >= 0.5),
                    }
                )
            offset += len(probs)
            if batch_idx % 100 == 0 or batch_idx == total_batches:
                print(
                    f"Scoring progress: batch {batch_idx}/{total_batches} "
                    f"({offset}/{len(candidate_indices)} windows)"
                )

    return records


def select_records(
    records: Sequence[Dict],
    group_by: str,
    windows_per_group: int,
    top_k: int,
    ascending: bool = False,
) -> List[Dict]:
    if group_by == "none":
        ordered = sorted(records, key=lambda row: row["pred_prob"], reverse=not ascending)
        if top_k > 0:
            ordered = ordered[:top_k]
        return ordered

    if group_by != "seq_id":
        raise ValueError(f"Unsupported group_by mode: {group_by}")

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in records:
        grouped[row["seq_id"]].append(row)

    selected: List[Dict] = []
    for seq_id in sorted(grouped):
        ordered = sorted(grouped[seq_id], key=lambda row: row["pred_prob"], reverse=not ascending)
        for seq_rank, row in enumerate(ordered[:windows_per_group], start=1):
            saved = dict(row)
            saved["group_rank"] = seq_rank
            selected.append(saved)

    selected.sort(
        key=lambda row: (
            row["group_rank"],
            row["pred_prob"] if ascending else -row["pred_prob"],
            row["seq_id"],
            row["start"],
        )
    )
    if top_k > 0:
        selected = selected[:top_k]
    return selected


def read_selected_window_records(
    path: str,
    selected_group: str,
    sort_by: str,
    ascending: bool,
    top_k: int,
) -> List[Dict]:
    delimiter = "\t" if path.endswith(".tsv") else ","
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            group_value = row.get("whitebox_group", "")
            groups = [item for item in group_value.split(";") if item]
            if selected_group and selected_group not in groups:
                continue
            try:
                record = {
                    "base_idx": int(float(row["base_idx"])),
                    "seq_id": row["seq_id"],
                    "start": int(float(row.get("window_start", row.get("start", 0)))),
                    "end": int(float(row.get("window_end", row.get("end", 0)))),
                    "label": int(float(row["label"])),
                    "pred_prob": float(row.get("pred_prob", 0.0)),
                    "logit": float(row.get("logit", 0.0)),
                    "group_rank": 1,
                    "whitebox_group": group_value,
                }
            except Exception:
                continue
            rows.append(record)

    if sort_by != "input":
        rows.sort(key=lambda row: float(row.get(sort_by, 0.0)), reverse=not ascending)
    if top_k > 0:
        rows = rows[:top_k]
    return rows


def pick_top_tokens(
    incoming: Sequence[float],
    tokens: Sequence[str],
    window_start: int,
    kmer_size: int,
    valid_len: int,
    top_tokens_per_sample: int,
    min_token_gap_bp: int,
) -> List[Tuple[int, str, float, int, int]]:
    candidates: List[Tuple[int, str, float, int, int]] = []
    for token_idx, (token, score) in enumerate(zip(tokens, incoming)):
        bp_start, bp_end = get_token_bp_range(token_idx, window_start, kmer_size, valid_len)
        is_special = int(token_idx == 0 or token_idx == valid_len - 1)
        if is_special:
            continue
        candidates.append((token_idx, token, float(score), bp_start, bp_end))

    candidates.sort(key=lambda row: row[2], reverse=True)
    selected: List[Tuple[int, str, float, int, int]] = []
    for item in candidates:
        if min_token_gap_bp > 0:
            if any(abs(item[3] - prev[3]) < min_token_gap_bp for prev in selected):
                continue
        selected.append(item)
        if len(selected) >= top_tokens_per_sample:
            break
    return selected


def analyze_window(
    model,
    dataset,
    inv_vocab,
    record: Dict,
    device: torch.device,
    top_tokens_per_sample: int,
    context_bp: int,
    min_token_gap_bp: int,
    use_amp: bool,
) -> Dict:
    item = dataset[record["base_idx"]]
    input_ids, attn, bio, mge, comp, _ = unpack_item(item, getattr(dataset, "comp_dim", 0))
    _, _, _, window_seq, _ = dataset.samples[record["base_idx"]]

    input_ids = input_ids.unsqueeze(0).to(device)
    attn = attn.unsqueeze(0).to(device)
    bio = bio.unsqueeze(0).to(device)
    mge = mge.unsqueeze(0).to(device)
    comp = comp.unsqueeze(0).to(device)

    with torch.inference_mode():
        with autocast_context(device, use_amp):
            logits, extras = model_forward_by_flags(
                model,
                input_ids,
                attn,
                bio,
                mge,
                comp,
                return_attn_weights=True,
            )
            prob = float(torch.sigmoid(logits).detach().float().item())

    attn_weights = extras.get("attn_weights")
    if attn_weights is None:
        raise ValueError("Model did not return attention weights.")

    valid_len = int(attn.sum().item())
    incoming, _query_focus, _layer_head_peak = summarize_attention(attn_weights, valid_len)
    token_ids = input_ids[0, :valid_len].detach().cpu().tolist()
    tokens = [inv_vocab.get(idx, "<UNK>") for idx in token_ids]

    top_tokens = pick_top_tokens(
        incoming=incoming,
        tokens=tokens,
        window_start=record["start"],
        kmer_size=dataset.k,
        valid_len=valid_len,
        top_tokens_per_sample=top_tokens_per_sample,
        min_token_gap_bp=min_token_gap_bp,
    )

    exported_rows: List[Dict] = []
    for tok_rank, (token_idx, token, score, bp_start, bp_end) in enumerate(top_tokens, start=1):
        local_start = max(0, token_idx - 1 - context_bp)
        local_end = min(len(window_seq), token_idx - 1 + dataset.k + context_bp)
        context_seq = window_seq[local_start:local_end]
        header = (
            f"globalrank{record['global_rank']:05d}|seqrank{record.get('group_rank', 1):02d}|"
            f"tok{tok_rank:02d}|{record['seq_id']}|window={record['start']}-{record['end']}|"
            f"site={bp_start}-{bp_end}|score={score:.6f}|prob={prob:.6f}|kmer={token}"
        )
        exported_rows.append(
            {
                "global_rank": record["global_rank"],
                "group_rank": record.get("group_rank", 1),
                "base_idx": record["base_idx"],
                "seq_id": record["seq_id"],
                "window_start": record["start"],
                "window_end": record["end"],
                "label": record["label"],
                "pred_prob": prob,
                "token_rank_in_window": tok_rank,
                "token_idx": token_idx,
                "token": token,
                "token_score": score,
                "bp_start": bp_start,
                "bp_end": bp_end,
                "context_start_in_window": local_start,
                "context_end_in_window": local_end,
                "context_seq_len": len(context_seq),
                "fasta_header": header,
                "context_seq": context_seq,
            }
        )

    return {
        "pred_prob": prob,
        "valid_len": valid_len,
        "top_tokens": top_tokens,
        "exported_rows": exported_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export attention-guided subsequences at scale for motif discovery."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out_dir", required=True)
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
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--use_amp", action="store_true", help="Use mixed precision for inference on CUDA.")
    parser.add_argument("--use_val_split", action="store_true")
    parser.add_argument("--max_candidates", type=int, default=None)
    parser.add_argument(
        "--candidate_sampling",
        choices=["first", "random"],
        default="first",
        help="How to choose windows when --max_candidates is smaller than the candidate set.",
    )
    parser.add_argument("--candidate_seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=0, help="0 means keep all selected groups/windows.")
    parser.add_argument(
        "--selected_windows_tsv",
        default="",
        help="Optional all_window_scores_with_groups.tsv; when set, export exactly this selected group instead of scoring/selecting candidates.",
    )
    parser.add_argument("--selected_group", default="", help="Group name to select from --selected_windows_tsv, e.g. G1_high_conf_positive.")
    parser.add_argument(
        "--selected_sort_by",
        choices=["input", "logit", "pred_prob"],
        default="logit",
        help="Sort selected rows before applying --top_k.",
    )
    parser.add_argument("--selected_ascending", action="store_true", help="Sort selected rows ascending.")
    parser.add_argument(
        "--group_by",
        choices=["none", "seq_id"],
        default="seq_id",
        help="Select top windows globally or top windows per original sequence.",
    )
    parser.add_argument("--windows_per_group", type=int, default=1)
    parser.add_argument("--top_tokens_per_sample", type=int, default=3)
    parser.add_argument("--context_bp", type=int, default=20)
    parser.add_argument(
        "--min_token_gap_bp",
        type=int,
        default=20,
        help="Minimum genomic distance between exported top tokens from the same window.",
    )

    parser.add_argument(
        "--branch_ablation_csv",
        default=None,
        help="Optional branch_ablation_samples.csv for sequence-trust filtering.",
    )
    parser.add_argument(
        "--min_base_prob",
        type=float,
        default=0.90,
        help="Require base_prob >= this value when using --branch_ablation_csv.",
    )
    parser.add_argument(
        "--max_branch_delta",
        type=float,
        default=0.10,
        help="Require every *_delta_prob <= this value when using --branch_ablation_csv.",
    )

    parser.add_argument(
        "--gi_tsv",
        default=None,
        help="Optional GI interval TSV for boundary/interior/non-GI labeling.",
    )
    parser.add_argument(
        "--boundary_bp",
        type=int,
        default=1000,
        help="Inside-GI boundary flank size, used when --gi_tsv is provided.",
    )
    parser.add_argument(
        "--outer_flank_bp",
        type=int,
        default=1000,
        help="Outside-GI near-boundary flank size, used when --gi_tsv is provided.",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(__file__))
    cfg = load_config(args.config)
    training_cfg = cfg["training"]
    threshold = training_cfg.get("threshold", 0.5) if args.threshold is None else args.threshold
    device_type = training_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)

    dataset = load_dataset_from_cfg(cfg, project_root)
    if not cfg["model"].get("use_seq", True):
        raise ValueError("Attention export requires model.use_seq=True.")

    model = build_model_from_cfg(cfg, dataset=dataset).to(device)
    model = load_weights_flexibly(model, args.weights, device)
    model.eval()

    if args.selected_windows_tsv:
        selected = read_selected_window_records(
            path=args.selected_windows_tsv,
            selected_group=args.selected_group,
            sort_by=args.selected_sort_by,
            ascending=args.selected_ascending,
            top_k=args.top_k,
        )
        num_scored_before_pred_threshold = len(selected)
        num_after_pred_threshold = len(selected)
        num_after_branch_gate = len(selected)
    else:
        candidate_indices = get_candidate_indices(dataset, cfg, use_val_split=args.use_val_split)
        candidate_indices = filter_candidate_indices_by_selection(dataset, candidate_indices, args.selection)
        if (
            args.candidate_sampling == "random"
            and args.max_candidates is not None
            and len(candidate_indices) > args.max_candidates
        ):
            rng = random.Random(args.candidate_seed)
            candidate_indices = sorted(rng.sample(candidate_indices, args.max_candidates))
        candidate_indices = maybe_limit_candidate_indices(candidate_indices, args.max_candidates)

        records = score_samples_fast(
            model=model,
            dataset=dataset,
            candidate_indices=candidate_indices,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=args.use_amp,
        )

        num_scored_before_pred_threshold = len(records)

        if args.selection == "highest_predicted_positive":
            records = [row for row in records if row["pred_prob"] >= threshold]
        elif args.selection == "highest_negative":
            records = [row for row in records if row["label"] == 0]
        elif args.selection == "lowest_negative":
            records = [row for row in records if row["label"] == 0]

        num_after_pred_threshold = len(records)

        keep_base_idx = load_branch_gate(
            args.branch_ablation_csv,
            min_base_prob=args.min_base_prob,
            max_branch_delta=args.max_branch_delta,
        )
        if keep_base_idx is not None:
            records = [row for row in records if int(row["base_idx"]) in keep_base_idx]

        num_after_branch_gate = len(records)

        selected = select_records(
            records=records,
            group_by=args.group_by,
            windows_per_group=args.windows_per_group,
            top_k=args.top_k,
            ascending=args.selection.startswith("lowest_"),
        )

    if not selected:
        raise ValueError("No samples matched the current selection criteria.")

    intervals_by_seq = load_gi_intervals_simple(args.gi_tsv) if args.gi_tsv else {}

    os.makedirs(args.out_dir, exist_ok=True)
    inv_vocab = invert_vocab(dataset.vocab)
    fasta_path = os.path.join(args.out_dir, "attention_top_subsequences.fasta")

    sample_rows: List[Dict] = []
    exported_rows: List[Dict] = []
    boundary_rows: List[Dict] = []
    interior_rows: List[Dict] = []
    outside_rows: List[Dict] = []
    non_gi_rows: List[Dict] = []

    with open(fasta_path, "w", encoding="utf-8") as fasta_handle:
        for global_rank, record in enumerate(selected, start=1):
            record = dict(record)
            record["global_rank"] = global_rank
            analysis = analyze_window(
                model=model,
                dataset=dataset,
                inv_vocab=inv_vocab,
                record=record,
                device=device,
                top_tokens_per_sample=args.top_tokens_per_sample,
                context_bp=args.context_bp,
                min_token_gap_bp=args.min_token_gap_bp,
                use_amp=args.use_amp,
            )

            top_token = analysis["top_tokens"][0] if analysis["top_tokens"] else None
            sample_rows.append(
                {
                    "global_rank": global_rank,
                    "group_rank": record.get("group_rank", 1),
                    "base_idx": record["base_idx"],
                    "seq_id": record["seq_id"],
                    "window_start": record["start"],
                    "window_end": record["end"],
                    "label": record["label"],
                    "pred_prob": analysis["pred_prob"],
                    "valid_len": analysis["valid_len"],
                    "top_token_idx": top_token[0] if top_token else -1,
                    "top_token": top_token[1] if top_token else "",
                    "top_token_score": top_token[2] if top_token else 0.0,
                    "top_bp_start": top_token[3] if top_token else -1,
                    "top_bp_end": top_token[4] if top_token else -1,
                    "num_exported_tokens": len(analysis["exported_rows"]),
                }
            )

            for exported in analysis["exported_rows"]:
                exported = dict(exported)

                if args.gi_tsv:
                    region = classify_exported_region(
                        seq_id=exported["seq_id"],
                        bp_start=parse_int(exported["bp_start"]),
                        bp_end=parse_int(exported["bp_end"]),
                        intervals_by_seq=intervals_by_seq,
                        boundary_bp=args.boundary_bp,
                        outer_flank_bp=args.outer_flank_bp,
                    )
                else:
                    region = ""

                exported["region"] = region
                exported_rows.append(exported)

                append_fasta_record(fasta_handle, exported["fasta_header"], exported["context_seq"])

                if region == "boundary":
                    boundary_rows.append(exported)
                elif region == "interior":
                    interior_rows.append(exported)
                elif region == "outside_near_boundary":
                    outside_rows.append(exported)
                elif region == "non_gi":
                    non_gi_rows.append(exported)

            if global_rank % 100 == 0:
                print(
                    f"Processed {global_rank}/{len(selected)} selected windows; "
                    f"exported {len(exported_rows)} subsequences so far."
                )

    write_csv(
        os.path.join(args.out_dir, "attention_selected_windows.csv"),
        [
            "global_rank",
            "group_rank",
            "base_idx",
            "seq_id",
            "window_start",
            "window_end",
            "label",
            "pred_prob",
            "valid_len",
            "top_token_idx",
            "top_token",
            "top_token_score",
            "top_bp_start",
            "top_bp_end",
            "num_exported_tokens",
        ],
        sample_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "attention_exported_subsequences.csv"),
        [
            "global_rank",
            "group_rank",
            "base_idx",
            "seq_id",
            "window_start",
            "window_end",
            "label",
            "pred_prob",
            "token_rank_in_window",
            "token_idx",
            "token",
            "token_score",
            "bp_start",
            "bp_end",
            "context_start_in_window",
            "context_end_in_window",
            "context_seq_len",
            "region",
            "fasta_header",
            "context_seq",
        ],
        exported_rows,
    )

    if args.gi_tsv:
        write_region_fasta(os.path.join(args.out_dir, "boundary.fa"), boundary_rows)
        write_region_fasta(os.path.join(args.out_dir, "interior.fa"), interior_rows)
        write_region_fasta(os.path.join(args.out_dir, "outside_near_boundary.fa"), outside_rows)
        write_region_fasta(os.path.join(args.out_dir, "non_gi.fa"), non_gi_rows)
        write_region_fasta(os.path.join(args.out_dir, "negative_strict.fa"), non_gi_rows)
        write_region_fasta(
            os.path.join(args.out_dir, "negative_relaxed.fa"),
            list(outside_rows) + list(non_gi_rows),
        )

    metadata = {
        "config": os.path.abspath(args.config),
        "weights": os.path.abspath(args.weights),
        "out_dir": os.path.abspath(args.out_dir),
        "device": str(device),
        "selection": args.selection,
        "threshold": threshold,
        "use_val_split": args.use_val_split,
        "max_candidates": args.max_candidates,
        "candidate_sampling": args.candidate_sampling,
        "candidate_seed": args.candidate_seed,
        "num_scored_before_pred_threshold": num_scored_before_pred_threshold,
        "num_after_pred_threshold": num_after_pred_threshold,
        "num_after_branch_gate": num_after_branch_gate,
        "num_selected_windows": len(selected),
        "group_by": args.group_by,
        "windows_per_group": args.windows_per_group,
        "top_k": args.top_k,
        "top_tokens_per_sample": args.top_tokens_per_sample,
        "context_bp": args.context_bp,
        "min_token_gap_bp": args.min_token_gap_bp,
        "use_amp": args.use_amp,
        "selected_windows_tsv": os.path.abspath(args.selected_windows_tsv) if args.selected_windows_tsv else None,
        "selected_group": args.selected_group,
        "selected_sort_by": args.selected_sort_by,
        "selected_ascending": args.selected_ascending,
        "branch_ablation_csv": os.path.abspath(args.branch_ablation_csv) if args.branch_ablation_csv else None,
        "min_base_prob": args.min_base_prob,
        "max_branch_delta": args.max_branch_delta,
        "gi_tsv": os.path.abspath(args.gi_tsv) if args.gi_tsv else None,
        "boundary_bp": args.boundary_bp,
        "outer_flank_bp": args.outer_flank_bp,
        "num_exported_subsequences": len(exported_rows),
        "num_boundary_exported": len(boundary_rows),
        "num_interior_exported": len(interior_rows),
        "num_outside_near_boundary_exported": len(outside_rows),
        "num_non_gi_exported": len(non_gi_rows),
    }
    with open(os.path.join(args.out_dir, "attention_export_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Scored {num_scored_before_pred_threshold} candidate windows.")
    if args.selection == "highest_predicted_positive":
        print(f"After predicted-positive threshold: {num_after_pred_threshold} windows.")
    if args.branch_ablation_csv:
        print(f"After branch gate: {num_after_branch_gate} windows.")
    print(f"Selected {len(selected)} windows and exported {len(exported_rows)} subsequences.")
    if args.gi_tsv:
        print(
            "Region counts: "
            f"boundary={len(boundary_rows)} "
            f"interior={len(interior_rows)} "
            f"outside_near_boundary={len(outside_rows)} "
            f"non_gi={len(non_gi_rows)}"
        )
    print(f"Outputs written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
