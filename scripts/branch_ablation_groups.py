#!/usr/bin/env python

import argparse
import csv
import json
import os
import statistics
import sys
from typing import Dict, List

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from export_attention_subsequences import autocast_context
from interpret_attention import load_config, load_dataset_from_cfg, load_weights_flexibly
from src.data.collate import collate_pad_with_feats
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


def read_group_scores(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def median(values: List[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def summarize_group(group: str, rows: List[Dict], branch_names: List[str], threshold: float) -> Dict:
    out = {
        "group": group,
        "n_windows": len(rows),
        "n_positive": sum(1 for row in rows if int(row["label"]) == 1),
        "n_negative": sum(1 for row in rows if int(row["label"]) == 0),
        "mean_base_logit": mean([float(row["base_logit"]) for row in rows]),
        "median_base_logit": median([float(row["base_logit"]) for row in rows]),
        "mean_base_prob": mean([float(row["base_prob"]) for row in rows]),
        "median_base_prob": median([float(row["base_prob"]) for row in rows]),
    }
    for branch in branch_names:
        deltas_logit = [float(row[f"{branch}_delta_logit"]) for row in rows]
        deltas_prob = [float(row[f"{branch}_delta_prob"]) for row in rows]
        flips = sum(
            int(float(row["base_prob"]) >= threshold) != int(float(row[f"{branch}_ablated_prob"]) >= threshold)
            for row in rows
        )
        out[f"{branch}_mean_delta_logit"] = mean(deltas_logit)
        out[f"{branch}_median_delta_logit"] = median(deltas_logit)
        out[f"{branch}_mean_delta_prob"] = mean(deltas_prob)
        out[f"{branch}_median_delta_prob"] = median(deltas_prob)
        out[f"{branch}_mean_abs_delta_prob"] = mean([abs(v) for v in deltas_prob])
        out[f"{branch}_flip_count"] = flips
        out[f"{branch}_flip_rate"] = flips / max(1, len(rows))
    return out


def run_group(model, dataset, source_rows: List[Dict[str, str]], group: str, batch_size: int, device, use_amp: bool, threshold: float):
    selected = [row for row in source_rows if group in str(row.get("whitebox_group", "")).split(";")]
    selected.sort(key=lambda row: float(row.get("logit", 0.0)), reverse=True)
    branch_names = []
    if getattr(model, "use_bio_feats", False):
        branch_names.append("bio")
    if getattr(model, "use_mge_feats", False):
        branch_names.append("mge")
    if getattr(model, "use_comp_feats", False):
        branch_names.append("comp")

    detail_rows = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(selected), max(1, batch_size)):
            batch_rows = selected[offset:offset + max(1, batch_size)]
            batch = [dataset[int(row["base_idx"])] for row in batch_rows]
            input_ids, attn, bio, mge, comp, _y = collate_pad_with_feats(batch, pad_id=dataset.pad_id)
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            bio = bio.to(device)
            mge = mge.to(device)
            comp = comp.to(device)

            with autocast_context(device, use_amp):
                base_logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp).view(-1)
                branch_outputs = {}
                if "bio" in branch_names:
                    branch_outputs["bio"] = model_forward_by_flags(model, input_ids, attn, torch.zeros_like(bio), mge, comp).view(-1)
                if "mge" in branch_names:
                    branch_outputs["mge"] = model_forward_by_flags(model, input_ids, attn, bio, torch.zeros_like(mge), comp).view(-1)
                if "comp" in branch_names:
                    branch_outputs["comp"] = model_forward_by_flags(model, input_ids, attn, bio, mge, torch.zeros_like(comp)).view(-1)

            base_logits = base_logits.detach().float().cpu()
            base_probs = torch.sigmoid(base_logits)
            branch_logits = {name: value.detach().float().cpu() for name, value in branch_outputs.items()}
            branch_probs = {name: torch.sigmoid(value) for name, value in branch_logits.items()}

            for i, row in enumerate(batch_rows):
                detail = {
                    "group": group,
                    "base_idx": row["base_idx"],
                    "seq_id": row["seq_id"],
                    "window_start": row["window_start"],
                    "window_end": row["window_end"],
                    "label": row["label"],
                    "stored_logit": row["logit"],
                    "stored_pred_prob": row["pred_prob"],
                    "base_logit": float(base_logits[i]),
                    "base_prob": float(base_probs[i]),
                }
                for branch in branch_names:
                    detail[f"{branch}_ablated_logit"] = float(branch_logits[branch][i])
                    detail[f"{branch}_ablated_prob"] = float(branch_probs[branch][i])
                    detail[f"{branch}_delta_logit"] = float(base_logits[i] - branch_logits[branch][i])
                    detail[f"{branch}_delta_prob"] = float(base_probs[i] - branch_probs[branch][i])
                detail_rows.append(detail)
            if (offset // max(1, batch_size)) % 100 == 0:
                print(f"[INFO] {group}: {min(offset + batch_size, len(selected))}/{len(selected)}")

    return branch_names, detail_rows, summarize_group(group, detail_rows, branch_names, threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched branch ablation over all G1/G2/G3/G4 windows.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--scores_tsv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--groups", nargs="+", default=[
        "G1_high_conf_positive",
        "G2_low_conf_positive",
        "G3_true_negative",
        "G4_false_positive",
        "G4_high_score_negative",
    ])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--write_details", action="store_true")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(__file__))
    cfg = load_config(args.config)
    device_name = cfg.get("training", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset = load_dataset_from_cfg(cfg, project_root)
    model = build_model_from_cfg(cfg, dataset=dataset).to(device)
    model = load_weights_flexibly(model, args.weights, device)
    source_rows = read_group_scores(args.scores_tsv)

    summary_rows = []
    all_detail_rows = []
    detail_fields = None
    for group in args.groups:
        if not any(group in str(row.get("whitebox_group", "")).split(";") for row in source_rows):
            continue
        branch_names, detail_rows, summary = run_group(
            model=model,
            dataset=dataset,
            source_rows=source_rows,
            group=group,
            batch_size=args.batch_size,
            device=device,
            use_amp=args.use_amp,
            threshold=args.threshold,
        )
        summary_rows.append(summary)
        if detail_rows and detail_fields is None:
            detail_fields = list(detail_rows[0].keys())
        if args.write_details:
            all_detail_rows.extend(detail_rows)

    summary_fields = list(summary_rows[0].keys()) if summary_rows else ["group", "n_windows"]
    write_tsv(os.path.join(args.out_dir, "branch_ablation_group_summary.tsv"), summary_fields, summary_rows)
    if args.write_details:
        write_tsv(os.path.join(args.out_dir, "branch_ablation_group_details.tsv"), detail_fields or [], all_detail_rows)
    with open(os.path.join(args.out_dir, "branch_ablation_group_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "config": os.path.abspath(args.config),
            "weights": os.path.abspath(args.weights),
            "scores_tsv": os.path.abspath(args.scores_tsv),
            "out_dir": os.path.abspath(args.out_dir),
            "groups": args.groups,
            "threshold": args.threshold,
            "batch_size": args.batch_size,
            "use_amp": args.use_amp,
        }, handle, indent=2)
    print(f"[OK] {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
