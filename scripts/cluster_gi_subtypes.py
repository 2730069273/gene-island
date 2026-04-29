#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cluster genomic islands into motif-defined subtypes.

Input
-----
gi_motif_feature_matrix.tsv from build_gi_motif_matrix.py

Output
------
- gi_subtype_assignment.tsv
- subtype_marker_motifs.tsv
- subtype_nmf_components.tsv
- subtype_k_scan.tsv
- gi_motif_heatmap.pdf
"""

import argparse
import csv
import math
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.stats import mannwhitneyu, kruskal
except Exception:
    mannwhitneyu = None
    kruskal = None

from sklearn.decomposition import NMF
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MaxAbsScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_tsv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        x = float(text)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except ValueError:
        return default


def parse_int(value, default: int = 0) -> int:
    return int(parse_float(value, default))


def bh_fdr(pvalues: Sequence[float]) -> List[float]:
    n = len(pvalues)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [1.0] * n
    running = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        i = n - rank + 1
        val = min(running, pvalues[idx] * n / i)
        running = val
        adjusted[idx] = min(1.0, val)
    return adjusted


def feature_to_family(col: str) -> str:
    suffixes = [
        "_density_per_kb",
        "_interior_density_per_kb",
        "_boundary_density_per_kb",
        "_boundary_fraction",
        "_count",
        "_present",
    ]
    for suffix in suffixes:
        if col.endswith(suffix):
            return col[: -len(suffix)]
    return col


def select_feature_columns(
    rows: Sequence[Dict[str, str]],
    feature_suffix: str,
    min_prevalence: float,
    min_mean: float,
    include_regex: Optional[str],
    exclude_regex: Optional[str],
) -> List[str]:
    if not rows:
        return []

    include_pat = re.compile(include_regex) if include_regex else None
    exclude_pat = re.compile(exclude_regex) if exclude_regex else None

    candidates = [c for c in rows[0].keys() if c.endswith(feature_suffix)]
    out = []
    n = len(rows)
    for col in candidates:
        if include_pat and not include_pat.search(col):
            continue
        if exclude_pat and exclude_pat.search(col):
            continue
        vals = np.array([parse_float(row.get(col)) for row in rows], dtype=float)
        prevalence = float(np.mean(vals > 0))
        mean_val = float(np.mean(vals))
        if prevalence >= min_prevalence and mean_val >= min_mean:
            out.append(col)
    return sorted(out)


def build_matrix(rows: Sequence[Dict[str, str]], feature_cols: Sequence[str], transform: str) -> np.ndarray:
    x = np.array([[parse_float(row.get(col)) for col in feature_cols] for row in rows], dtype=float)
    x[np.isnan(x)] = 0.0
    x[x < 0] = 0.0

    if transform == "log1p":
        x = np.log1p(x)
    elif transform == "sqrt":
        x = np.sqrt(x)
    elif transform == "none":
        pass
    else:
        raise ValueError(f"Unknown transform: {transform}")

    return x


def scale_matrix(x: np.ndarray, scale: str) -> np.ndarray:
    if scale == "none":
        return x
    if scale == "maxabs":
        return MaxAbsScaler().fit_transform(x)
    raise ValueError(f"Unknown scale mode: {scale}")


def fit_nmf(x: np.ndarray, k: int, seed: int, max_iter: int) -> Tuple[NMF, np.ndarray, np.ndarray]:
    model = NMF(
        n_components=k,
        init="nndsvda",
        random_state=seed,
        max_iter=max_iter,
        solver="cd",
        beta_loss="frobenius",
    )
    w = model.fit_transform(x)
    h = model.components_
    return model, w, h


def scan_k(
    x: np.ndarray,
    k_values: Sequence[int],
    seed: int,
    max_iter: int,
) -> List[Dict[str, object]]:
    rows = []
    for k in k_values:
        if k < 2 or k >= len(x):
            continue
        try:
            model, w, h = fit_nmf(x, k, seed=seed, max_iter=max_iter)
            labels = np.argmax(w, axis=1)
            n_labels = len(set(labels))
            sil = ""
            if n_labels > 1 and n_labels < len(x):
                sil = float(silhouette_score(w, labels))
            rows.append(
                {
                    "k": k,
                    "reconstruction_error": f"{model.reconstruction_err_:.6f}",
                    "silhouette_on_W": f"{sil:.6f}" if sil != "" else "",
                    "min_cluster_size": int(min(np.bincount(labels))),
                    "max_cluster_size": int(max(np.bincount(labels))),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "k": k,
                    "reconstruction_error": "",
                    "silhouette_on_W": "",
                    "min_cluster_size": "",
                    "max_cluster_size": "",
                    "error": str(exc),
                }
            )
    return rows


def top_features_for_component(h_row: np.ndarray, feature_cols: Sequence[str], top_n: int) -> List[str]:
    order = np.argsort(h_row)[::-1][:top_n]
    return [feature_to_family(feature_cols[i]) for i in order if h_row[i] > 0]


def subtype_assignments(
    rows: Sequence[Dict[str, str]],
    w: np.ndarray,
    h: np.ndarray,
    feature_cols: Sequence[str],
    top_n_features: int,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    component_top = {}
    comp_rows = []
    for j in range(h.shape[0]):
        tops = top_features_for_component(h[j], feature_cols, top_n_features)
        component_top[j] = tops
        for rank, fam in enumerate(tops, start=1):
            comp_rows.append(
                {
                    "subtype": f"Subtype_{j + 1}",
                    "rank": rank,
                    "family_id": fam,
                    "component_weight": f"{h[j, feature_cols.index(fam + '_density_per_kb')] if fam + '_density_per_kb' in feature_cols else 0:.6f}",
                }
            )

    out = []
    for i, row in enumerate(rows):
        weights = w[i]
        total = float(np.sum(weights))
        best = int(np.argmax(weights))
        score = float(weights[best] / total) if total > 0 else 0.0
        second = float(np.partition(weights, -2)[-2] / total) if len(weights) > 1 and total > 0 else 0.0
        confidence = "high" if score >= 0.60 and (score - second) >= 0.20 else "medium" if score >= 0.45 else "low"
        saved = {
            "gi_id": row.get("gi_id", ""),
            "dataset": row.get("dataset", ""),
            "seq_id": row.get("seq_id", ""),
            "start": row.get("start", ""),
            "end": row.get("end", ""),
            "length_bp": row.get("length_bp", ""),
            "gc_fraction": row.get("gc_fraction", ""),
            "mean_pred_prob": row.get("mean_pred_prob", ""),
            "peak_pred_prob": row.get("peak_pred_prob", ""),
            "subtype": f"Subtype_{best + 1}",
            "subtype_index": best + 1,
            "subtype_score": f"{score:.6f}",
            "subtype_confidence": confidence,
            "dominant_motif_family": ";".join(component_top.get(best, [])[:3]),
        }
        for j, val in enumerate(weights, start=1):
            saved[f"W_Subtype_{j}"] = f"{float(val):.6f}"
        out.append(saved)
    return out, comp_rows


def marker_tests(
    matrix_rows: Sequence[Dict[str, str]],
    assignment_rows: Sequence[Dict[str, object]],
    feature_cols: Sequence[str],
) -> List[Dict[str, object]]:
    labels = [str(row["subtype"]) for row in assignment_rows]
    subtypes = sorted(set(labels), key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s)
    out = []
    pvals = []

    values_by_col = {
        col: np.array([parse_float(row.get(col)) for row in matrix_rows], dtype=float)
        for col in feature_cols
    }

    for subtype in subtypes:
        in_mask = np.array([lab == subtype for lab in labels], dtype=bool)
        out_mask = ~in_mask
        for col in feature_cols:
            vals = values_by_col[col]
            in_vals = vals[in_mask]
            out_vals = vals[out_mask]
            mean_in = float(np.mean(in_vals)) if len(in_vals) else 0.0
            mean_out = float(np.mean(out_vals)) if len(out_vals) else 0.0
            median_in = float(np.median(in_vals)) if len(in_vals) else 0.0
            median_out = float(np.median(out_vals)) if len(out_vals) else 0.0
            fold = (mean_in + 1e-9) / (mean_out + 1e-9)
            pvalue = 1.0
            if mannwhitneyu is not None and len(in_vals) > 0 and len(out_vals) > 0:
                try:
                    pvalue = float(mannwhitneyu(in_vals, out_vals, alternative="two-sided").pvalue)
                except Exception:
                    pvalue = 1.0
            pvals.append(pvalue)
            out.append(
                {
                    "subtype": subtype,
                    "family_id": feature_to_family(col),
                    "feature_column": col,
                    "n_in": int(np.sum(in_mask)),
                    "n_out": int(np.sum(out_mask)),
                    "mean_in": f"{mean_in:.6f}",
                    "mean_out": f"{mean_out:.6f}",
                    "median_in": f"{median_in:.6f}",
                    "median_out": f"{median_out:.6f}",
                    "fold_change_mean": f"{fold:.6f}",
                    "pvalue": f"{pvalue:.6g}",
                    "fdr": "",
                }
            )

    fdrs = bh_fdr(pvals)
    for row, fdr in zip(out, fdrs):
        row["fdr"] = f"{fdr:.6g}"

    out.sort(
        key=lambda r: (
            r["subtype"],
            parse_float(r["fdr"], 1.0),
            -parse_float(r["fold_change_mean"], 0.0),
        )
    )
    return out


def plot_heatmap(
    x: np.ndarray,
    feature_cols: Sequence[str],
    assignment_rows: Sequence[Dict[str, object]],
    out_pdf: str,
    max_rows: int = 1000,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    labels = np.array([int(row["subtype_index"]) for row in assignment_rows])
    order = np.lexsort((np.arange(len(labels)), labels))
    if len(order) > max_rows:
        # deterministic downsample across sorted rows
        idx = np.linspace(0, len(order) - 1, max_rows).astype(int)
        order = order[idx]
    x_plot = x[order]

    fig_w = max(8, min(28, len(feature_cols) * 0.35))
    fig_h = max(6, min(30, len(order) * 0.012 + 4))
    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(x_plot, aspect="auto")
    plt.colorbar(label="scaled motif density")
    plt.xticks(
        np.arange(len(feature_cols)),
        [feature_to_family(c) for c in feature_cols],
        rotation=90,
        fontsize=7,
    )
    plt.yticks([])
    plt.xlabel("Motif family")
    plt.ylabel("GI sorted by subtype")
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Cluster GI into motif-defined subtypes using NMF.")
    p.add_argument("--matrix", required=True, help="gi_motif_feature_matrix.tsv")
    p.add_argument("--out_dir", required=True, help="Output directory.")
    p.add_argument("--k", type=int, default=4, help="Number of NMF subtypes.")
    p.add_argument("--k_scan", default="2,3,4,5,6,7,8", help="Comma-separated K values to scan.")
    p.add_argument("--feature_suffix", default="_density_per_kb", help="Feature suffix used for clustering.")
    p.add_argument("--min_prevalence", type=float, default=0.03, help="Minimum fraction of GI with feature > 0.")
    p.add_argument("--min_mean", type=float, default=0.0, help="Minimum mean feature value.")
    p.add_argument("--include_regex", default=None, help="Optional regex for feature columns to include.")
    p.add_argument("--exclude_regex", default="boundary|interior", help="Default excludes boundary/interior density from clustering.")
    p.add_argument("--transform", choices=["log1p", "sqrt", "none"], default="log1p")
    p.add_argument("--scale", choices=["maxabs", "none"], default="maxabs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_iter", type=int, default=2000)
    p.add_argument("--top_n_features", type=int, default=5)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = read_tsv(args.matrix)
    if not rows:
        raise ValueError("Input matrix has no rows.")

    feature_cols = select_feature_columns(
        rows,
        feature_suffix=args.feature_suffix,
        min_prevalence=args.min_prevalence,
        min_mean=args.min_mean,
        include_regex=args.include_regex,
        exclude_regex=args.exclude_regex,
    )
    if len(feature_cols) < 2:
        raise RuntimeError(
            f"Too few feature columns selected ({len(feature_cols)}). "
            "Lower --min_prevalence or check matrix columns."
        )

    x_raw = build_matrix(rows, feature_cols, transform=args.transform)
    x = scale_matrix(x_raw, args.scale)

    k_values = [int(x.strip()) for x in args.k_scan.split(",") if x.strip()]
    scan_rows = scan_k(x, k_values, seed=args.seed, max_iter=args.max_iter)
    write_tsv(
        os.path.join(args.out_dir, "subtype_k_scan.tsv"),
        ["k", "reconstruction_error", "silhouette_on_W", "min_cluster_size", "max_cluster_size", "error"],
        scan_rows,
    )

    model, w, h = fit_nmf(x, args.k, seed=args.seed, max_iter=args.max_iter)
    assignment_rows, component_rows = subtype_assignments(
        rows, w, h, feature_cols, top_n_features=args.top_n_features
    )
    marker_rows = marker_tests(rows, assignment_rows, feature_cols)

    assign_cols = list(assignment_rows[0].keys())
    write_tsv(os.path.join(args.out_dir, "gi_subtype_assignment.tsv"), assign_cols, assignment_rows)
    write_tsv(
        os.path.join(args.out_dir, "subtype_nmf_components.tsv"),
        ["subtype", "rank", "family_id", "component_weight"],
        component_rows,
    )
    write_tsv(
        os.path.join(args.out_dir, "subtype_marker_motifs.tsv"),
        [
            "subtype",
            "family_id",
            "feature_column",
            "n_in",
            "n_out",
            "mean_in",
            "mean_out",
            "median_in",
            "median_out",
            "fold_change_mean",
            "pvalue",
            "fdr",
        ],
        marker_rows,
    )

    with open(os.path.join(args.out_dir, "selected_features.txt"), "w", encoding="utf-8") as handle:
        for col in feature_cols:
            handle.write(col + "\n")

    plot_heatmap(x, feature_cols, assignment_rows, os.path.join(args.out_dir, "gi_motif_heatmap.pdf"))

    print(f"Selected motif-family features: {len(feature_cols)}")
    print(f"Wrote outputs to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
