#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate a Markdown report for motif-defined GI subtypes.

Inputs
------
- subtype_summary.tsv
- subtype_marker_motifs.tsv
- subtype_annotation_enrichment.tsv
- subtype_boundary_enrichment.tsv
- subtype_k_scan.tsv
- optional motif_family_stats.tsv

Output
------
- subtype_report.md
"""

import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, List, Sequence


def read_tsv(path: str) -> List[Dict[str, str]]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_float(value, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except ValueError:
        return default


def markdown_table(rows: Sequence[Dict[str, object]], columns: Sequence[str], max_rows: int = 20) -> str:
    if not rows:
        return "_No rows._\n"
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join(["---"] * len(columns)) + "|")
    for row in rows[:max_rows]:
        vals = [str(row.get(c, "")).replace("\n", " ") for c in columns]
        lines.append("| " + " | ".join(vals) + " |")
    if len(rows) > max_rows:
        lines.append(f"\n_Showing first {max_rows} of {len(rows)} rows._")
    return "\n".join(lines) + "\n"


def top_rows(rows: Sequence[Dict[str, str]], key_col: str, subtype: str, max_rows: int = 8, require_enriched: bool = True) -> List[Dict[str, str]]:
    sub = [r for r in rows if r.get("subtype") == subtype]
    if require_enriched:
        sub = [r for r in sub if parse_float(r.get("fold_change_mean", r.get("odds_ratio", "0")), 0.0) > 1]
    sub.sort(
        key=lambda r: (
            parse_float(r.get("fdr", "1"), 1.0),
            -parse_float(r.get("fold_change_mean", r.get("odds_ratio", "0")), 0.0),
        )
    )
    return sub[:max_rows]


def build_report(
    subtype_summary: List[Dict[str, str]],
    marker_rows: List[Dict[str, str]],
    annotation_rows: List[Dict[str, str]],
    boundary_rows: List[Dict[str, str]],
    k_scan_rows: List[Dict[str, str]],
    family_stats: List[Dict[str, str]],
    title: str,
) -> str:
    lines = []
    lines.append(f"# {title}\n")
    lines.append("## Overview\n")
    lines.append(
        "This report summarizes motif-defined genomic island subtypes. "
        "Each GI was represented by motif-family densities, clustered into subtypes, "
        "and then interpreted by motif markers, functional annotations, boundary evidence, "
        "and model behavior.\n"
    )

    if subtype_summary:
        lines.append("## Subtype summary\n")
        lines.append(
            markdown_table(
                subtype_summary,
                [
                    "subtype",
                    "n_islands",
                    "datasets",
                    "median_length_bp",
                    "median_gc_fraction",
                    "mean_model_prob",
                    "median_g1_window_fraction",
                    "top_annotation_enrichment",
                    "top_boundary_enrichment",
                ],
                max_rows=50,
            )
        )

    if k_scan_rows:
        lines.append("## NMF K scan\n")
        lines.append(
            markdown_table(
                k_scan_rows,
                ["k", "reconstruction_error", "silhouette_on_W", "min_cluster_size", "max_cluster_size"],
                max_rows=50,
            )
        )

    if family_stats:
        lines.append("## Motif family prevalence\n")
        family_stats_sorted = sorted(
            family_stats,
            key=lambda r: (parse_float(r.get("prevalence", "0")), parse_float(r.get("total_hits", "0"))),
            reverse=True,
        )
        lines.append(
            markdown_table(
                family_stats_sorted,
                [
                    "family_id",
                    "n_gi_present",
                    "prevalence",
                    "total_hits",
                    "boundary_fraction",
                    "mean_density_per_kb",
                ],
                max_rows=50,
            )
        )

    lines.append("## Per-subtype details\n")
    subtypes = [r["subtype"] for r in subtype_summary] if subtype_summary else sorted(set(r.get("subtype", "") for r in marker_rows))
    for subtype in subtypes:
        summary = next((r for r in subtype_summary if r.get("subtype") == subtype), {})
        lines.append(f"### {subtype}\n")
        if summary:
            lines.append(
                f"- Islands: `{summary.get('n_islands', '')}`\n"
                f"- Datasets: `{summary.get('datasets', '')}`\n"
                f"- Median length bp: `{summary.get('median_length_bp', '')}`\n"
                f"- Median GC fraction: `{summary.get('median_gc_fraction', '')}`\n"
                f"- Median/mean model probability: `{summary.get('mean_model_prob', '')}`\n"
                f"- Median G1-window fraction: `{summary.get('median_g1_window_fraction', '')}`\n"
            )

        m_rows = top_rows(marker_rows, "family_id", subtype, max_rows=10, require_enriched=True)
        lines.append("\n**Top motif-family markers**\n")
        lines.append(
            markdown_table(
                m_rows,
                ["family_id", "mean_in", "mean_out", "fold_change_mean", "pvalue", "fdr"],
                max_rows=10,
            )
        )

        a_rows = top_rows(annotation_rows, "feature", subtype, max_rows=10, require_enriched=True)
        lines.append("\n**Functional annotation enrichment**\n")
        lines.append(
            markdown_table(
                a_rows,
                ["feature", "in_fraction", "out_fraction", "odds_ratio", "pvalue", "fdr"],
                max_rows=10,
            )
        )

        b_rows = top_rows(boundary_rows, "feature", subtype, max_rows=10, require_enriched=True)
        lines.append("\n**Boundary evidence enrichment**\n")
        lines.append(
            markdown_table(
                b_rows,
                ["feature", "in_fraction", "out_fraction", "odds_ratio", "pvalue", "fdr"],
                max_rows=10,
            )
        )

        lines.append(
            "\n**Interpretation template**\n\n"
            "- Dominant motif program: fill from marker motif families.\n"
            "- Likely biological meaning: internal sequence-composition subtype, phage/cargo subtype, "
            "boundary-associated subtype, or dataset-specific subtype.\n"
            "- Caveat: check whether this subtype is dominated by one dataset/species or by GC/length bias.\n"
        )

    lines.append("## Recommended validation\n")
    lines.append(
        "1. Recompute the motif-family matrix on independent GI datasets.\n"
        "2. Assign validation GIs to these subtype centroids or refit NMF with fixed motif families.\n"
        "3. Check whether marker motifs and annotation/boundary enrichments replicate.\n"
        "4. For short attention motifs, avoid over-interpreting FIMO absence at strict thresholds; "
        "treat them as motif-family members rather than standalone markers.\n"
    )

    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Markdown report for GI motif subtypes.")
    p.add_argument("--subtype_summary", required=True)
    p.add_argument("--marker_motifs", required=True)
    p.add_argument("--annotation_enrichment", required=True)
    p.add_argument("--boundary_enrichment", required=True)
    p.add_argument("--k_scan", default=None)
    p.add_argument("--family_stats", default=None)
    p.add_argument("--out_md", required=True)
    p.add_argument("--title", default="Motif-defined genomic island subtype report")
    args = p.parse_args()

    subtype_summary = read_tsv(args.subtype_summary)
    marker_rows = read_tsv(args.marker_motifs)
    annotation_rows = read_tsv(args.annotation_enrichment)
    boundary_rows = read_tsv(args.boundary_enrichment)
    k_scan_rows = read_tsv(args.k_scan) if args.k_scan else []
    family_stats = read_tsv(args.family_stats) if args.family_stats else []

    text = build_report(
        subtype_summary=subtype_summary,
        marker_rows=marker_rows,
        annotation_rows=annotation_rows,
        boundary_rows=boundary_rows,
        k_scan_rows=k_scan_rows,
        family_stats=family_stats,
        title=args.title,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as handle:
        handle.write(text)

    print(f"Wrote report: {os.path.abspath(args.out_md)}")


if __name__ == "__main__":
    main()
