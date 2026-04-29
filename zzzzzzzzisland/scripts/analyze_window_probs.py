# scripts/analyze_window_probs.py
import csv
import argparse
import numpy as np
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", required=True, help="gi_prediction_window_probs.tsv")
    args = parser.parse_args()

    probs = []
    by_seq = defaultdict(list)

    with open(args.tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            sid = row["seq_id"]
            p = float(row["prob"])
            probs.append(p)
            by_seq[sid].append(p)

    probs = np.array(probs, dtype=np.float32)

    print("=== Global summary ===")
    print(f"n_windows = {len(probs)}")
    print(f"mean      = {probs.mean():.6f}")
    print(f"std       = {probs.std():.6f}")
    print(f"min       = {probs.min():.6f}")
    print(f"max       = {probs.max():.6f}")

    print("\n=== Quantiles ===")
    for q in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
        print(f"q{int(q*100):02d} = {np.quantile(probs, q):.6f}")

    print("\n=== Threshold counts ===")
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    for t in thresholds:
        n = int((probs >= t).sum())
        print(f"prob >= {t:>4}: {n:>8} / {len(probs)}   ({n/len(probs):.4%})")

    print("\n=== Per-seq threshold ratios ===")
    for sid, arr in by_seq.items():
        arr = np.array(arr, dtype=np.float32)
        print(f"\n[{sid}]  n={len(arr)}")
        for t in [0.5, 0.8, 0.9]:
            n = int((arr >= t).sum())
            print(f"  prob >= {t}: {n:>6} / {len(arr)}   ({n/len(arr):.4%})")


if __name__ == "__main__":
    main()