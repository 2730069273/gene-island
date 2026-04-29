import argparse
import json
import math
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.utils.metrics import calculate_metrics


def load_scores(path):
    df = pd.read_csv(path, sep="\t")
    required = {"true_label", "pred_prob"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)} in {path}")
    y_true = df["true_label"].astype(float).tolist()
    y_scores = df["pred_prob"].astype(float).tolist()
    return y_true, y_scores


def scan_thresholds(y_true, y_scores, min_thr, max_thr, steps):
    rows = []
    for i in range(steps):
        thr = min_thr if steps == 1 else min_thr + (max_thr - min_thr) * i / (steps - 1)
        metrics = calculate_metrics(y_true, y_scores, threshold=float(thr))
        rows.append({
            "threshold": float(thr),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "mcc": float(metrics["mcc"]),
            "accuracy": float(metrics["accuracy"]),
            "specificity": float(metrics["specificity"]),
            "tp": int(metrics["tp"]),
            "fp": int(metrics["fp"]),
            "tn": int(metrics["tn"]),
            "fn": int(metrics["fn"]),
        })
    return rows


def pick_best(rows, metric):
    best = None
    best_score = -float("inf")
    for row in rows:
        score = row[metric]
        if math.isnan(score):
            continue
        if score > best_score:
            best = row
            best_score = score
    return best


def main():
    parser = argparse.ArgumentParser(description="Select a window-level binary threshold from validation scores.")
    parser.add_argument("--scores_tsv", required=True, help="Path to val_window_scores.tsv")
    parser.add_argument("--metric", choices=["f1", "precision", "recall", "mcc", "accuracy"], default="f1")
    parser.add_argument("--min_thr", type=float, default=0.01)
    parser.add_argument("--max_thr", type=float, default=0.99)
    parser.add_argument("--steps", type=int, default=99)
    parser.add_argument("--min_precision", type=float, default=None)
    parser.add_argument("--min_recall", type=float, default=None)
    parser.add_argument("--out_json", default=None, help="Optional JSON output path")
    parser.add_argument("--out_tsv", default=None, help="Optional threshold sweep TSV output path")
    args = parser.parse_args()

    y_true, y_scores = load_scores(args.scores_tsv)
    rows = scan_thresholds(y_true, y_scores, args.min_thr, args.max_thr, args.steps)

    filtered = rows
    if args.min_precision is not None:
        filtered = [row for row in filtered if row["precision"] >= args.min_precision]
    if args.min_recall is not None:
        filtered = [row for row in filtered if row["recall"] >= args.min_recall]
    if not filtered:
        raise ValueError("No thresholds satisfy the requested precision/recall constraints.")

    best = pick_best(filtered, args.metric)
    if best is None:
        raise ValueError(f"Could not determine best threshold by metric={args.metric}")

    summary = {
        "scores_tsv": args.scores_tsv,
        "selection_metric": args.metric,
        "min_thr": float(args.min_thr),
        "max_thr": float(args.max_thr),
        "steps": int(args.steps),
        "min_precision": args.min_precision,
        "min_recall": args.min_recall,
        "best_threshold": best["threshold"],
        "best_metrics": best,
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.out_tsv:
        pd.DataFrame(rows).to_csv(args.out_tsv, sep="\t", index=False)


if __name__ == "__main__":
    main()
