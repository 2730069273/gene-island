import os
import sys
import json
import argparse
import yaml
import csv
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data.benchmark_dataset import (
    BenchmarkWindowDataset,
    build_vocab,
    load_benchmark_mge_feature_dict,
)
from src.data.collate import collate_pad_with_feats
from src.utils.metrics import calculate_metrics
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


# -----------------------------
# load config
# -----------------------------
def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# -----------------------------
# load checkpoint
# -----------------------------
def load_ckpt(path, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt
# -----------------------------
# parent aggregation
# -----------------------------
def aggregate_parent(all_meta, y_true, y_prob, threshold):
    from collections import defaultdict

    bucket = defaultdict(list)
    label_bucket = {}

    for meta, y, p in zip(all_meta, y_true, y_prob):
        bucket[meta["parent_id"]].append(p)
        label_bucket[meta["parent_id"]] = int(y)

    rows = []
    y_true_p = []
    y_prob_p = []

    for pid, probs in bucket.items():
        mean_p = np.mean(probs)
        true_label = label_bucket[pid]
        pred_label = 1 if mean_p >= threshold else 0

        y_true_p.append(true_label)
        y_prob_p.append(mean_p)

        rows.append({
            "parent_id": pid,
            "prob_mean": float(mean_p),
            "true_label": true_label,
            "pred_label": pred_label,
        })

    metrics = calculate_metrics(np.array(y_true_p), np.array(y_prob_p), threshold)

    return metrics, rows


# -----------------------------
# main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--fasta", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mge_tsv", default=None)

    parser.add_argument("--window_bp", type=int, required=True)
    parser.add_argument("--stride_bp", type=int, required=True)
    parser.add_argument("--kmer_size", type=int, required=True)

    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--out_prefix", required=True)

    args = parser.parse_args()

    device = torch.device(args.device)

    cfg = load_yaml(args.config)
    state_dict = load_ckpt(args.weights, device)

    mge_dim = cfg["data"].get("mge_feature_dim", 8)

    vocab = build_vocab(args.kmer_size)

    mge_dict = load_benchmark_mge_feature_dict(args.mge_tsv, mge_dim)

    dataset = BenchmarkWindowDataset(
        fasta_path=args.fasta,
        kmer_size=args.kmer_size,
        window_bp=args.window_bp,
        stride_bp=args.stride_bp,
        drop_last=cfg["data"].get("drop_last", True),
        vocab=vocab,
        mge_feature_dim=mge_dim,
        mge_feature_dict=mge_dict,
        mge_default_zero=True,
        use_comp_feats=cfg["data"].get("use_comp_feats", True),
        rckmer_k=cfg["data"].get("rckmer_k", 5),
        use_zcurve_feats=cfg["data"].get("use_zcurve_feats", True),
        composition_features=cfg["data"].get("composition_features", None),
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_pad_with_feats(b, pad_id=0),
    )

    model = build_model_from_cfg(cfg, dataset=dataset, vocab_size=len(vocab), pad_id=0)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        raise ValueError(
            "Checkpoint/config mismatch detected. "
            f"missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
        )
    model.to(device)
    model.eval()

    y_true, y_prob = [], []
    all_meta = []
    all_window_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            x, mask, bio, mge, comp, y = batch

            x = x.to(device)
            mask = mask.to(device)
            bio = bio.to(device)
            mge = mge.to(device)
            comp = comp.to(device)
            y = y.to(device)

            logits = model_forward_by_flags(model, x, mask, bio, mge, comp)
            prob = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            label = y.cpu().numpy().reshape(-1)

            y_prob.extend(prob.tolist())
            y_true.extend(label.tolist())

            start = batch_idx * args.batch_size
            end = start + len(label)

            metas = dataset.meta[start:end]

            for meta, p, yv in zip(metas, prob, label):
                all_meta.append(meta)
                all_window_rows.append({
                    "parent_id": meta["parent_id"],
                    "win_start": meta["win_start"],
                    "win_end": meta["win_end"],
                    "prob": float(p),
                    "label": int(yv),
                })

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    window_metrics = calculate_metrics(y_true, y_prob, args.threshold)
    parent_metrics, parent_rows = aggregate_parent(all_meta, y_true, y_prob, args.threshold)

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)

    pd.DataFrame(all_window_rows).to_csv(args.out_prefix + "_window_predictions.tsv", sep="\t", index=False)
    pd.DataFrame(parent_rows).to_csv(args.out_prefix + "_parent_predictions.tsv", sep="\t", index=False)

    with open(args.out_prefix + "_metrics.json", "w") as f:
        json.dump({"window_metrics": window_metrics, "parent_metrics": parent_metrics}, f, indent=2)

    print("\n[WINDOW METRICS]")
    print(json.dumps(window_metrics, indent=2))

    print("\n[PARENT METRICS]")
    print(json.dumps(parent_metrics, indent=2))


if __name__ == "__main__":
    main()
