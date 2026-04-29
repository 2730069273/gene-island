#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Annotate motif-defined GI subtypes with functional features, boundary evidence,
and model behavior.

Inputs
------
- gi_motif_feature_matrix.tsv
- gi_subtype_assignment.tsv
- Optional GenBank files for CDS/tRNA feature parsing
- Optional window_scores.tsv for model behavior summarization

Outputs
-------
- gi_subtype_annotated.tsv
- subtype_annotation_enrichment.tsv
- subtype_boundary_enrichment.tsv
- subtype_model_behavior.tsv
- subtype_summary.tsv
"""

import argparse
import csv
import math
import os
import re
from collections import defaultdict, Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from Bio import SeqIO
except Exception:
    SeqIO = None

try:
    from scipy.stats import fisher_exact, mannwhitneyu
except Exception:
    fisher_exact = None
    mannwhitneyu = None


CATEGORY_PATTERNS = {
    "tRNA": re.compile(r"\btRNA\b", re.I),
    "integrase_recombinase": re.compile(
        r"integrase|recombinase|site-specific recombin|tyrosine recombinase|serine recombinase|xerc|xerd|resolvase",
        re.I,
    ),
    "transposase_is": re.compile(
        r"transposase|insertion sequence|\bIS\d+\b|\bIS[A-Za-z0-9_-]+\b",
        re.I,
    ),
    "phage_module": re.compile(
        r"phage|prophage|capsid|tail fiber|tail tube|tail protein|baseplate|portal|terminase|holin|endolysin|lysin|lysis|head morphogenesis|antirepressor",
        re.I,
    ),
    "virulence_t3ss": re.compile(
        r"type iii secretion|type 3 secretion|T3SS|effector|translocator|needle protein|virulence|invasion|adhesin",
        re.I,
    ),
    "conjugation_t4ss": re.compile(
        r"conjugative transfer|type iv secretion|type 4 secretion|\bvirb\d+\b|\btra[a-z0-9_-]+\b|\btrb[a-z0-9_-]+\b",
        re.I,
    ),
    "relaxase_mobilization": re.compile(
        r"relaxase|\bmob[a-z0-9_-]+\b|mobilization protein",
        re.I,
    ),
    "toxin_antitoxin": re.compile(
        r"toxin-antitoxin|antitoxin|toxin|hicA|hicB|relE|relB|vapC|vapB|mazF|mazE",
        re.I,
    ),
    "defense_system": re.compile(
        r"restriction|modification|methyltransferase|cas\d*|CRISPR|abortive infection|anti-phage|defense",
        re.I,
    ),
    "amr_resistance": re.compile(
        r"resistance|beta-lactamase|efflux|multidrug|aminoglycoside|tetracycline|chloramphenicol|macrolide|vancomycin",
        re.I,
    ),
    "accessory_cargo": re.compile(
        r"rhs repeat|partition protein|\bparA\b|\bparB\b|replication initiation|cargo|metabolic island",
        re.I,
    ),
}


BOUNDARY_KEYWORDS = {
    "tRNA_boundary": re.compile(r"tRNA", re.I),
    "integrase_boundary": re.compile(r"integrase|integrase_guided|recombinase", re.I),
    "direct_repeat_boundary": re.compile(r"direct_repeat|att", re.I),
    "mobile_gene_boundary": re.compile(r"mobile|transposase|phage|relaxase|conjugation", re.I),
    "feature_transition_boundary": re.compile(r"feature_transition|transition", re.I),
    "coarse_only_boundary": re.compile(r"\bcoarse\b", re.I),
}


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


def overlap_bp(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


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


def index_by_key(rows: Sequence[Dict[str, str]], key: str) -> Dict[str, Dict[str, str]]:
    return {str(row[key]): row for row in rows if row.get(key)}


def join_matrix_and_assignment(
    matrix_rows: Sequence[Dict[str, str]], assignment_rows: Sequence[Dict[str, str]]
) -> List[Dict[str, object]]:
    assign_by_id = index_by_key(assignment_rows, "gi_id")
    out = []
    for row in matrix_rows:
        gi_id = str(row.get("gi_id", ""))
        if gi_id not in assign_by_id:
            continue
        saved = dict(row)
        saved.update(assign_by_id[gi_id])
        out.append(saved)
    return out


# -------------------------
# GenBank parsing
# -------------------------
def feature_text(feature) -> str:
    q = getattr(feature, "qualifiers", {})
    parts = [getattr(feature, "type", "")]
    for key in ["gene", "locus_tag", "product", "note", "function", "mobile_element_type"]:
        vals = q.get(key, [])
        if isinstance(vals, str):
            vals = [vals]
        parts.extend([str(v) for v in vals])
    return " | ".join(x for x in parts if x)


def classify_feature_text(text: str, feature_type: str) -> List[str]:
    cats = []
    if feature_type == "tRNA":
        cats.append("tRNA")
    for cat, pat in CATEGORY_PATTERNS.items():
        if cat == "tRNA" and feature_type != "tRNA":
            continue
        if pat.search(text):
            cats.append(cat)
    return sorted(set(cats))


def parse_genbanks(paths: Sequence[str]) -> Dict[str, List[Dict[str, object]]]:
    if not paths:
        return {}
    if SeqIO is None:
        raise ImportError("Biopython is required for --genbank parsing. Install with: pip install biopython")

    by_seq: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for path in paths:
        for rec in SeqIO.parse(path, "genbank"):
            seq_id = rec.id
            for feat in rec.features:
                if feat.type not in ("CDS", "tRNA", "tmRNA", "misc_feature", "mobile_element"):
                    continue
                start = int(feat.location.start)
                end = int(feat.location.end)
                if end <= start:
                    continue
                text = feature_text(feat)
                cats = classify_feature_text(text, feat.type)
                if not cats and feat.type not in ("CDS", "tRNA"):
                    continue
                by_seq[seq_id].append(
                    {
                        "seq_id": seq_id,
                        "start": start,
                        "end": end,
                        "feature_type": feat.type,
                        "text": text,
                        "categories": cats,
                    }
                )
    for seq_id in by_seq:
        by_seq[seq_id].sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return by_seq


def add_feature_counts(rows: List[Dict[str, object]], features_by_seq: Dict[str, List[Dict[str, object]]]) -> None:
    categories = list(CATEGORY_PATTERNS.keys())
    for row in rows:
        seq_id = str(row.get("seq_id", ""))
        start = parse_int(row.get("start"))
        end = parse_int(row.get("end"))
        counts = Counter()
        overlapping_features = 0

        for feat in features_by_seq.get(seq_id, []):
            if int(feat["start"]) >= end:
                break
            if overlap_bp(int(feat["start"]), int(feat["end"]), start, end) <= 0:
                continue
            overlapping_features += 1
            for cat in feat.get("categories", []):
                counts[cat] += 1

        row["annotated_feature_count"] = overlapping_features
        for cat in categories:
            row[f"{cat}_gene_count"] = counts[cat]
            row[f"has_{cat}"] = int(counts[cat] > 0)


# -------------------------
# window score summarization
# -------------------------
def load_window_scores(path: Optional[str]) -> Dict[str, List[Dict[str, object]]]:
    if not path:
        return {}
    rows = read_tsv(path)
    by_seq: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        seq_id = row.get("seq_id", "")
        start = parse_int(row.get("start", row.get("win_start", 0)))
        end = parse_int(row.get("end", row.get("win_end", 0)))
        prob = parse_float(row.get("pred_prob", row.get("probability", row.get("raw_probability", 0))))
        if seq_id and end > start:
            by_seq[seq_id].append({"start": start, "end": end, "prob": prob})
    for seq_id in by_seq:
        by_seq[seq_id].sort(key=lambda x: (int(x["start"]), int(x["end"])))
    return by_seq


def add_model_behavior(rows: List[Dict[str, object]], windows_by_seq: Dict[str, List[Dict[str, object]]], high_threshold: float, low_threshold: float) -> None:
    for row in rows:
        seq_id = str(row.get("seq_id", ""))
        start = parse_int(row.get("start"))
        end = parse_int(row.get("end"))
        probs = []
        for w in windows_by_seq.get(seq_id, []):
            if int(w["start"]) >= end:
                break
            if overlap_bp(int(w["start"]), int(w["end"]), start, end) > 0:
                probs.append(float(w["prob"]))
        if probs:
            row["n_overlapping_scored_windows"] = len(probs)
            row["mean_pred_prob_from_windows"] = f"{sum(probs) / len(probs):.6f}"
            row["peak_pred_prob_from_windows"] = f"{max(probs):.6f}"
            row["g1_window_fraction"] = f"{sum(p >= high_threshold for p in probs) / len(probs):.6f}"
            row["low_conf_window_fraction"] = f"{sum(p <= low_threshold for p in probs) / len(probs):.6f}"
        else:
            row["n_overlapping_scored_windows"] = 0
            row["mean_pred_prob_from_windows"] = row.get("mean_pred_prob", "")
            row["peak_pred_prob_from_windows"] = row.get("peak_pred_prob", "")
            row["g1_window_fraction"] = ""
            row["low_conf_window_fraction"] = ""


# -------------------------
# boundary evidence
# -------------------------
def add_boundary_flags(rows: List[Dict[str, object]]) -> None:
    for row in rows:
        text = " | ".join(
            str(row.get(c, ""))
            for c in [
                "refine_method",
                "selection_source",
                "left_anchor_method",
                "right_anchor_method",
                "left_method",
                "right_method",
            ]
        )
        for key, pat in BOUNDARY_KEYWORDS.items():
            row[key] = int(bool(pat.search(text)))


# -------------------------
# enrichment and summaries
# -------------------------
def fisher_binary(in_yes: int, in_no: int, out_yes: int, out_no: int) -> Tuple[float, float]:
    table = [[in_yes, in_no], [out_yes, out_no]]
    if fisher_exact is None:
        # crude odds ratio, no p-value if scipy missing
        odds = ((in_yes + 0.5) * (out_no + 0.5)) / ((in_no + 0.5) * (out_yes + 0.5))
        return odds, 1.0
    odds, pval = fisher_exact(table, alternative="two-sided")
    return float(odds), float(pval)


def binary_enrichment(rows: Sequence[Dict[str, object]], columns: Sequence[str], out_path: str) -> List[Dict[str, object]]:
    subtypes = sorted(set(str(r.get("subtype", "")) for r in rows if r.get("subtype")))
    out = []
    pvals = []

    for subtype in subtypes:
        in_rows = [r for r in rows if str(r.get("subtype")) == subtype]
        out_rows = [r for r in rows if str(r.get("subtype")) != subtype]
        for col in columns:
            in_yes = sum(parse_int(r.get(col)) > 0 for r in in_rows)
            in_no = len(in_rows) - in_yes
            out_yes = sum(parse_int(r.get(col)) > 0 for r in out_rows)
            out_no = len(out_rows) - out_yes
            odds, pval = fisher_binary(in_yes, in_no, out_yes, out_no)
            pvals.append(pval)
            out.append(
                {
                    "subtype": subtype,
                    "feature": col,
                    "n_in": len(in_rows),
                    "n_out": len(out_rows),
                    "in_yes": in_yes,
                    "in_fraction": f"{in_yes / len(in_rows):.6f}" if in_rows else "0",
                    "out_yes": out_yes,
                    "out_fraction": f"{out_yes / len(out_rows):.6f}" if out_rows else "0",
                    "odds_ratio": f"{odds:.6g}",
                    "pvalue": f"{pval:.6g}",
                    "fdr": "",
                }
            )

    fdrs = bh_fdr(pvals)
    for row, fdr in zip(out, fdrs):
        row["fdr"] = f"{fdr:.6g}"

    out.sort(key=lambda r: (r["subtype"], parse_float(r["fdr"], 1.0), -parse_float(r["odds_ratio"])))
    write_tsv(
        out_path,
        [
            "subtype",
            "feature",
            "n_in",
            "n_out",
            "in_yes",
            "in_fraction",
            "out_yes",
            "out_fraction",
            "odds_ratio",
            "pvalue",
            "fdr",
        ],
        out,
    )
    return out


def median(values: Sequence[float]) -> float:
    vals = sorted(v for v in values if not math.isnan(v))
    if not vals:
        return 0.0
    n = len(vals)
    if n % 2:
        return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2


def subtype_behavior_summary(rows: Sequence[Dict[str, object]], out_path: str) -> List[Dict[str, object]]:
    subtypes = sorted(set(str(r.get("subtype", "")) for r in rows if r.get("subtype")))
    out = []
    for subtype in subtypes:
        group = [r for r in rows if str(r.get("subtype")) == subtype]
        datasets = Counter(str(r.get("dataset", "")) for r in group if r.get("dataset"))
        length_vals = [parse_float(r.get("length_bp")) for r in group]
        gc_vals = [parse_float(r.get("gc_fraction")) for r in group]
        mean_prob_vals = [
            parse_float(r.get("mean_pred_prob_from_windows", r.get("mean_pred_prob", "")), default=float("nan"))
            for r in group
        ]
        peak_prob_vals = [
            parse_float(r.get("peak_pred_prob_from_windows", r.get("peak_pred_prob", "")), default=float("nan"))
            for r in group
        ]
        g1_frac_vals = [parse_float(r.get("g1_window_fraction"), default=float("nan")) for r in group]

        out.append(
            {
                "subtype": subtype,
                "n_islands": len(group),
                "datasets": ";".join(f"{k}:{v}" for k, v in datasets.most_common()),
                "median_length_bp": f"{median(length_vals):.3f}",
                "median_gc_fraction": f"{median(gc_vals):.6f}",
                "mean_model_prob": f"{median(mean_prob_vals):.6f}",
                "peak_model_prob": f"{median(peak_prob_vals):.6f}",
                "median_g1_window_fraction": f"{median(g1_frac_vals):.6f}",
            }
        )
    write_tsv(
        out_path,
        [
            "subtype",
            "n_islands",
            "datasets",
            "median_length_bp",
            "median_gc_fraction",
            "mean_model_prob",
            "peak_model_prob",
            "median_g1_window_fraction",
        ],
        out,
    )
    return out


def make_subtype_summary(
    behavior_rows: Sequence[Dict[str, object]],
    annotation_rows: Sequence[Dict[str, object]],
    boundary_rows: Sequence[Dict[str, object]],
    out_path: str,
) -> List[Dict[str, object]]:
    ann_by_sub = defaultdict(list)
    for r in annotation_rows:
        if parse_float(r.get("fdr"), 1.0) <= 0.10 and parse_float(r.get("odds_ratio"), 0) > 1:
            ann_by_sub[r["subtype"]].append(r)
    bnd_by_sub = defaultdict(list)
    for r in boundary_rows:
        if parse_float(r.get("fdr"), 1.0) <= 0.10 and parse_float(r.get("odds_ratio"), 0) > 1:
            bnd_by_sub[r["subtype"]].append(r)

    out = []
    for b in behavior_rows:
        subtype = b["subtype"]
        ann = sorted(ann_by_sub.get(subtype, []), key=lambda r: parse_float(r.get("fdr"), 1.0))[:5]
        bnd = sorted(bnd_by_sub.get(subtype, []), key=lambda r: parse_float(r.get("fdr"), 1.0))[:5]
        out.append(
            {
                **b,
                "top_annotation_enrichment": "; ".join(
                    f"{r['feature']}(OR={r['odds_ratio']},FDR={r['fdr']})" for r in ann
                ),
                "top_boundary_enrichment": "; ".join(
                    f"{r['feature']}(OR={r['odds_ratio']},FDR={r['fdr']})" for r in bnd
                ),
                "interpretation": "",
            }
        )
    write_tsv(
        out_path,
        [
            "subtype",
            "n_islands",
            "datasets",
            "median_length_bp",
            "median_gc_fraction",
            "mean_model_prob",
            "peak_model_prob",
            "median_g1_window_fraction",
            "top_annotation_enrichment",
            "top_boundary_enrichment",
            "interpretation",
        ],
        out,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Annotate GI subtypes with genes, boundary evidence, and model behavior.")
    p.add_argument("--matrix", required=True, help="gi_motif_feature_matrix.tsv")
    p.add_argument("--assignments", required=True, help="gi_subtype_assignment.tsv")
    p.add_argument("--out_dir", required=True, help="Output directory.")
    p.add_argument("--genbank", nargs="*", default=[], help="Optional GenBank files.")
    p.add_argument("--window_scores", default=None, help="Optional all_window_scores.tsv")
    p.add_argument("--high_prob_threshold", type=float, default=0.90)
    p.add_argument("--low_prob_threshold", type=float, default=0.50)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    matrix_rows = read_tsv(args.matrix)
    assignment_rows = read_tsv(args.assignments)
    rows = join_matrix_and_assignment(matrix_rows, assignment_rows)

    if args.genbank:
        features_by_seq = parse_genbanks(args.genbank)
        add_feature_counts(rows, features_by_seq)
    else:
        for row in rows:
            for cat in CATEGORY_PATTERNS:
                row.setdefault(f"{cat}_gene_count", 0)
                row.setdefault(f"has_{cat}", 0)
            row.setdefault("annotated_feature_count", "")

    add_boundary_flags(rows)

    windows_by_seq = load_window_scores(args.window_scores)
    if windows_by_seq:
        add_model_behavior(rows, windows_by_seq, args.high_prob_threshold, args.low_prob_threshold)
    else:
        for row in rows:
            row.setdefault("n_overlapping_scored_windows", "")
            row.setdefault("mean_pred_prob_from_windows", row.get("mean_pred_prob", ""))
            row.setdefault("peak_pred_prob_from_windows", row.get("peak_pred_prob", ""))
            row.setdefault("g1_window_fraction", "")
            row.setdefault("low_conf_window_fraction", "")

    annotated_path = os.path.join(args.out_dir, "gi_subtype_annotated.tsv")
    # stable field order
    base_cols = [
        "gi_id",
        "dataset",
        "seq_id",
        "start",
        "end",
        "length_bp",
        "gc_fraction",
        "subtype",
        "subtype_score",
        "subtype_confidence",
        "dominant_motif_family",
        "mean_pred_prob_from_windows",
        "peak_pred_prob_from_windows",
        "g1_window_fraction",
        "low_conf_window_fraction",
        "annotated_feature_count",
    ]
    cat_cols = []
    for cat in CATEGORY_PATTERNS:
        cat_cols.extend([f"{cat}_gene_count", f"has_{cat}"])
    boundary_cols = list(BOUNDARY_KEYWORDS.keys())
    existing_extra = [c for c in rows[0].keys() if c not in set(base_cols + cat_cols + boundary_cols)]
    write_tsv(annotated_path, base_cols + cat_cols + boundary_cols + existing_extra, rows)

    annotation_cols = [f"has_{cat}" for cat in CATEGORY_PATTERNS]
    boundary_cols = list(BOUNDARY_KEYWORDS.keys())

    ann_rows = binary_enrichment(
        rows,
        annotation_cols,
        os.path.join(args.out_dir, "subtype_annotation_enrichment.tsv"),
    )
    bnd_rows = binary_enrichment(
        rows,
        boundary_cols,
        os.path.join(args.out_dir, "subtype_boundary_enrichment.tsv"),
    )
    behavior_rows = subtype_behavior_summary(rows, os.path.join(args.out_dir, "subtype_model_behavior.tsv"))
    make_subtype_summary(
        behavior_rows,
        ann_rows,
        bnd_rows,
        os.path.join(args.out_dir, "subtype_summary.tsv"),
    )

    print(f"Wrote annotated subtype outputs to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
