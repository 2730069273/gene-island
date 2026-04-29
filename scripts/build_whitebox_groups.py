#!/usr/bin/env python

import argparse
import csv
import json
import os
import sys
from functools import partial
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Subset

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from export_attention_subsequences import autocast_context
from interpret_attention import load_config, load_dataset_from_cfg, load_weights_flexibly
from src.data.collate import collate_pad_with_feats
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


def collate_with_pad(batch, pad_id):
    return collate_pad_with_feats(batch, pad_id=pad_id)


def score_all_windows(model, dataset, batch_size: int, num_workers: int, device: torch.device, use_amp: bool):
    indices = list(range(len(dataset)))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_with_pad, pad_id=dataset.pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    rows = []
    offset = 0
    total_batches = len(loader)
    model.eval()
    with torch.inference_mode():
        for batch_idx, (input_ids, attn, bio, mge, comp, y) in enumerate(loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            comp = comp.to(device, non_blocking=True)
            with autocast_context(device, use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
            logits = logits.detach().float().cpu().view(-1)
            probs = torch.sigmoid(logits)
            for i, (logit, prob) in enumerate(zip(logits, probs)):
                base_idx = offset + i
                seq_id, start, end, _seq, label = dataset.samples[base_idx]
                rows.append({
                    "base_idx": int(base_idx),
                    "seq_id": seq_id,
                    "window_start": int(start),
                    "window_end": int(end),
                    "label": int(label),
                    "logit": float(logit),
                    "pred_prob": float(prob),
                    "pred_label": int(float(prob) >= 0.5),
                })
            offset += len(logits)
            if batch_idx % 100 == 0 or batch_idx == total_batches:
                print(f"[INFO] scored batch {batch_idx}/{total_batches}; windows={offset}")
    return rows


def assign_groups(rows: List[Dict], top_fraction: float, low_fraction: float, threshold: float) -> Dict[str, int]:
    for row in rows:
        row["whitebox_group"] = ""
        row["group_reason"] = ""

    positives = [row for row in rows if int(row["label"]) == 1]
    negatives = [row for row in rows if int(row["label"]) == 0]
    positives_desc = sorted(positives, key=lambda r: (float(r["logit"]), float(r["pred_prob"])), reverse=True)
    positives_asc = sorted(positives, key=lambda r: (float(r["logit"]), float(r["pred_prob"])))

    n_g1 = max(1, int(round(len(positives) * top_fraction))) if positives else 0
    n_g2 = max(1, int(round(len(positives) * low_fraction))) if positives else 0

    for rank, row in enumerate(positives_desc, start=1):
        row["positive_rank_desc"] = rank
        row["positive_rank_frac_desc"] = rank / max(1, len(positives_desc))
    for rank, row in enumerate(positives_asc, start=1):
        row["positive_rank_asc"] = rank
        row["positive_rank_frac_asc"] = rank / max(1, len(positives_asc))

    for row in positives_desc[:n_g1]:
        row["whitebox_group"] = "G1_high_conf_positive"
        row["group_reason"] = f"label=1 top_logit_fraction<={top_fraction}"
    for row in positives_asc[:n_g2]:
        if row["whitebox_group"]:
            row["whitebox_group"] += ";G2_low_conf_positive"
        else:
            row["whitebox_group"] = "G2_low_conf_positive"
        row["group_reason"] = f"label=1 bottom_logit_fraction<={low_fraction}"

    false_positives = []
    true_negatives = []
    for row in negatives:
        if float(row["pred_prob"]) >= threshold:
            row["whitebox_group"] = "G4_false_positive"
            row["group_reason"] = f"label=0 pred_prob>={threshold}"
            false_positives.append(row)
        else:
            row["whitebox_group"] = "G3_true_negative"
            row["group_reason"] = f"label=0 pred_prob<{threshold}"
            true_negatives.append(row)

    if not false_positives and negatives:
        n_g4 = max(1, int(round(len(negatives) * top_fraction)))
        for row in sorted(negatives, key=lambda r: (float(r["logit"]), float(r["pred_prob"])), reverse=True)[:n_g4]:
            row["whitebox_group"] = "G4_high_score_negative"
            row["group_reason"] = f"label=0 no_FP_available top_logit_fraction<={top_fraction}"

    return {
        "total_windows": len(rows),
        "positive_windows": len(positives),
        "negative_windows": len(negatives),
        "G1_high_conf_positive": sum(1 for r in rows if "G1_high_conf_positive" in r["whitebox_group"]),
        "G2_low_conf_positive": sum(1 for r in rows if "G2_low_conf_positive" in r["whitebox_group"]),
        "G3_true_negative": sum(1 for r in rows if r["whitebox_group"] == "G3_true_negative"),
        "G4_false_positive": sum(1 for r in rows if r["whitebox_group"] == "G4_false_positive"),
        "G4_high_score_negative": sum(1 for r in rows if r["whitebox_group"] == "G4_high_score_negative"),
    }


def write_group_fastas(out_dir: str, rows: List[Dict], dataset) -> Dict[str, str]:
    group_paths: Dict[str, str] = {}
    handles = {}
    try:
        for row in rows:
            groups = [g for g in str(row["whitebox_group"]).split(";") if g]
            if not groups:
                continue
            _seq_id, _start, _end, seq, _label = dataset.samples[int(row["base_idx"])]
            for group in groups:
                if group not in handles:
                    path = os.path.join(out_dir, f"{group}.windows.fa")
                    group_paths[group] = os.path.abspath(path)
                    handles[group] = open(path, "w", encoding="utf-8")
                header = (
                    f"base_idx={row['base_idx']}|label={row['label']}|prob={float(row['pred_prob']):.8f}|"
                    f"logit={float(row['logit']):.8f}|{row['seq_id']}|window={row['window_start']}-{row['window_end']}"
                )
                handle = handles[group]
                handle.write(f">{header}\n")
                for i in range(0, len(seq), 80):
                    handle.write(seq[i:i + 80] + "\n")
    finally:
        for handle in handles.values():
            handle.close()

    control_path = os.path.join(out_dir, "G2_G3_G4_controls.windows.fa")
    with open(control_path, "w", encoding="utf-8") as handle:
        for group in ["G2_low_conf_positive", "G3_true_negative", "G4_false_positive", "G4_high_score_negative"]:
            path = group_paths.get(group)
            if not path or not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as source:
                handle.write(source.read())
    group_paths["G2_G3_G4_controls"] = os.path.abspath(control_path)
    return group_paths


def write_tsv(path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score all windows and build G1/G2/G3/G4 white-box analysis groups.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--top_fraction", type=float, default=0.30)
    parser.add_argument("--low_fraction", type=float, default=0.30)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--use_amp", action="store_true")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(__file__))
    cfg = load_config(args.config)
    device_name = cfg.get("training", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset = load_dataset_from_cfg(cfg, project_root)
    model = build_model_from_cfg(cfg, dataset=dataset).to(device)
    model = load_weights_flexibly(model, args.weights, device)

    rows = score_all_windows(
        model=model,
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        use_amp=args.use_amp,
    )
    summary = assign_groups(rows, args.top_fraction, args.low_fraction, args.threshold)
    group_fastas = write_group_fastas(args.out_dir, rows, dataset)

    score_fields = [
        "base_idx", "seq_id", "window_start", "window_end", "label",
        "logit", "pred_prob", "pred_label", "whitebox_group", "group_reason",
        "positive_rank_desc", "positive_rank_frac_desc", "positive_rank_asc", "positive_rank_frac_asc",
    ]
    for row in rows:
        for field in score_fields:
            row.setdefault(field, "")
    write_tsv(os.path.join(args.out_dir, "all_window_scores_with_groups.tsv"), score_fields, rows)
    with open(os.path.join(args.out_dir, "group_summary.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "config": os.path.abspath(args.config),
            "weights": os.path.abspath(args.weights),
            "out_dir": os.path.abspath(args.out_dir),
            "top_fraction": args.top_fraction,
            "low_fraction": args.low_fraction,
            "threshold": args.threshold,
            "summary": summary,
            "group_fastas": group_fastas,
        }, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"[OK] out_dir={os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
