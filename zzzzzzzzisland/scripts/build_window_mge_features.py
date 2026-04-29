import os
import csv
import re
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

from Bio import SeqIO


DEFAULT_TYPE_ORDER = [
    "transposase",
    "transposon",
    "integrase",
    "relaxase",
    "conjugation",
    "ice",
    "phage_related",
    "defective_phage",
    "replication_partition",
    "mge_regulatory",
    "recombinase",
    "toxin_antitoxin",
]


def canonicalize_label(value: str) -> str:
    s = (value or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def normalize_mge_type(type_str: str, raw_product: str = "") -> str:
    s = canonicalize_label(type_str)
    product = canonicalize_label(raw_product)

    if s in ("", "none", "no_match", "unknown", "na", "n_a"):
        s = ""

    combined = f"{s} {product}".strip()
    if not combined:
        return ""

    keyword_map = [
        ("defective_phage", ("defective_phage", "defective_prophage")),
        ("phage_related", ("phage", "capsid", "tail", "prophage", "terminase")),
        ("transposase", ("transposase", "transposon_resolvase")),
        ("transposon", ("transposon", "insertion_sequence", "is_element")),
        ("integrase", ("integrase", "site_specific_recombinase", "attl", "attr")),
        ("recombinase", ("recombinase", "resolvase", "xer", "hin")),
        ("relaxase", ("relaxase", "mob", "mobilization")),
        ("conjugation", ("conjug", "type_iv", "t4ss", "virb", "tra", "trw")),
        ("ice", ("ice", "integrative_conjugative")),
        ("replication_partition", ("replication", "partition", "par_a", "par_b", "repa")),
        ("mge_regulatory", ("repressor", "antirepressor", "excisionase", "xis", "cro", "ci")),
        ("toxin_antitoxin", ("toxin", "antitoxin", "abortive_infection")),
    ]

    for label, keywords in keyword_map:
        if any(keyword in combined for keyword in keywords):
            return label

    if s:
        return s
    return ""


def interval_overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    x0 = max(a0, b0)
    x1 = min(a1, b1)
    return max(0, x1 - x0)


def interval_distance(a0: int, a1: int, b0: int, b1: int) -> int:
    if interval_overlap_len(a0, a1, b0, b1) > 0:
        return 0
    if b1 <= a0:
        return a0 - b1
    return b0 - a1


def shannon_entropy(counts: List[float]) -> float:
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    out = 0.0
    for p in probs:
        out -= p * math_log2(p)
    return out


def math_log2(x: float) -> float:
    import math

    return math.log(x, 2)


def detect_delimiter(path: str) -> str:
    if path.lower().endswith(".csv"):
        return ","
    return "\t"


def pick_col(fieldnames: List[str], candidates: List[str], required: bool = True) -> str:
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    if required:
        raise KeyError(f"Missing required columns {candidates}, got fieldnames={fieldnames}")
    return ""


def load_annotations(path: str) -> Tuple[Dict[str, List[Tuple[int, int, str]]], List[str]]:
    ann = defaultdict(list)
    subtype_set = set()
    delimiter = detect_delimiter(path)

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is None:
            raise ValueError(f"Annotation file has no header: {path}")

        fieldnames = [name.strip() for name in reader.fieldnames]
        reader.fieldnames = fieldnames

        seq_col = pick_col(fieldnames, ["seq_id"])
        start_col = pick_col(fieldnames, ["start"])
        end_col = pick_col(fieldnames, ["end"])
        type_col = pick_col(fieldnames, ["mge_type", "type"], required=False)
        product_col = pick_col(fieldnames, ["raw_product", "product", "raw_type"], required=False)

        for row in reader:
            sid = row[seq_col].strip()
            st = int(row[start_col])
            en = int(row[end_col])
            label = normalize_mge_type(
                row[type_col] if type_col else "",
                row[product_col] if product_col else "",
            )
            if not label or en <= st:
                continue
            ann[sid].append((st, en, label))
            subtype_set.add(label)

    ordered = [t for t in DEFAULT_TYPE_ORDER if t in subtype_set]
    ordered.extend(sorted(t for t in subtype_set if t not in DEFAULT_TYPE_ORDER))
    return ann, ordered


def make_windows(seq_len: int, window_bp: int, stride_bp: int, drop_last: bool) -> List[Tuple[int, int]]:
    wins = []
    if seq_len < window_bp:
        if not drop_last:
            wins.append((0, seq_len))
        return wins

    for st in range(0, seq_len - window_bp + 1, stride_bp):
        wins.append((st, st + window_bp))

    if not drop_last:
        tail_st = seq_len - window_bp
        if tail_st > 0 and (tail_st % stride_bp != 0):
            wins.append((tail_st, tail_st + window_bp))

    return wins


def compute_window_features(
    features: List[Tuple[int, int, str]],
    subtypes: List[str],
    ws: int,
    we: int,
    window_bp: int,
    context_bp: int,
) -> Dict[str, float]:
    context_left = max(0, ws - context_bp)
    context_right = we + context_bp
    context_span_kb = max(1.0, (context_right - context_left) / 1000.0)

    overlap_bp = {t: 0.0 for t in subtypes}
    overlap_count = {t: 0.0 for t in subtypes}
    context_count = {t: 0.0 for t in subtypes}
    nearest_dist = {t: float(context_bp * 4) for t in subtypes}

    for st, en, label in features:
        dist = float(interval_distance(ws, we, st, en))
        if label in nearest_dist:
            nearest_dist[label] = min(nearest_dist[label], dist)

        ov = interval_overlap_len(ws, we, st, en)
        if ov > 0:
            overlap_bp[label] += float(ov)
            overlap_count[label] += 1.0

        if interval_overlap_len(context_left, context_right, st, en) > 0:
            context_count[label] += 1.0

    row = {}
    overlap_counts_vec = []
    context_counts_vec = []

    total_overlap_bp = 0.0
    total_overlap_count = 0.0
    total_context_count = 0.0
    nearest_any = float(context_bp * 4)

    for subtype in subtypes:
        bp = overlap_bp[subtype]
        cnt = overlap_count[subtype]
        ctx = context_count[subtype]
        nearest = nearest_dist[subtype]

        row[f"bp_{subtype}"] = bp
        row[f"count_{subtype}"] = cnt
        row[f"ratio_{subtype}"] = bp / float(max(1, window_bp))
        row[f"has_{subtype}"] = 1.0 if cnt > 0 else 0.0
        row[f"context_count_{subtype}"] = ctx
        row[f"context_density_{subtype}"] = ctx / context_span_kb
        row[f"nearest_{subtype}"] = nearest

        overlap_counts_vec.append(cnt)
        context_counts_vec.append(ctx)
        total_overlap_bp += bp
        total_overlap_count += cnt
        total_context_count += ctx
        nearest_any = min(nearest_any, nearest)

    row["bp_any_mge"] = total_overlap_bp
    row["count_any_mge"] = total_overlap_count
    row["ratio_any_mge"] = total_overlap_bp / float(max(1, window_bp))
    row["has_any_mge"] = 1.0 if total_overlap_count > 0 else 0.0
    row["context_count_any_mge"] = total_context_count
    row["context_density_any_mge"] = total_context_count / context_span_kb
    row["nearest_any_mge"] = nearest_any
    row["diversity_overlap_entropy"] = shannon_entropy(overlap_counts_vec)
    row["diversity_overlap_richness"] = float(sum(1 for c in overlap_counts_vec if c > 0))
    row["diversity_context_entropy"] = shannon_entropy(context_counts_vec)
    row["diversity_context_richness"] = float(sum(1 for c in context_counts_vec if c > 0))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, help="FASTA used for training/evaluation windows")
    ap.add_argument("--ann_tsv", required=True, help="Annotation TSV/CSV with seq_id/start/end/type-like columns")
    ap.add_argument("--window_bp", type=int, default=1000)
    ap.add_argument("--stride_bp", type=int, default=500)
    ap.add_argument("--context_bp", type=int, default=2000, help="Neighborhood radius used for context features")
    ap.add_argument("--drop_last", action="store_true", help="Keep only full windows, matching training geometry")
    ap.add_argument("--out_tsv", required=True)
    args = ap.parse_args()

    annotations, subtypes = load_annotations(args.ann_tsv)
    if not subtypes:
        raise ValueError("No usable MGE subtype annotations found.")

    base_cols = ["seq_id", "start", "end"]
    subtype_cols = []
    for subtype in subtypes:
        subtype_cols.extend(
            [
                f"bp_{subtype}",
                f"count_{subtype}",
                f"ratio_{subtype}",
                f"has_{subtype}",
                f"context_count_{subtype}",
                f"context_density_{subtype}",
                f"nearest_{subtype}",
            ]
        )
    summary_cols = [
        "bp_any_mge",
        "count_any_mge",
        "ratio_any_mge",
        "has_any_mge",
        "context_count_any_mge",
        "context_density_any_mge",
        "nearest_any_mge",
        "diversity_overlap_entropy",
        "diversity_overlap_richness",
        "diversity_context_entropy",
        "diversity_context_richness",
    ]
    header = base_cols + subtype_cols + summary_cols

    os.makedirs(os.path.dirname(args.out_tsv) or ".", exist_ok=True)

    n_rows = 0
    with open(args.out_tsv, "w", encoding="utf-8", newline="") as fo:
        writer = csv.DictWriter(fo, fieldnames=header, delimiter="\t")
        writer.writeheader()

        for rec in SeqIO.parse(args.fasta, "fasta"):
            sid = rec.id
            seq_len = len(rec.seq)
            feats = annotations.get(sid, [])
            windows = make_windows(seq_len, args.window_bp, args.stride_bp, args.drop_last)

            for ws, we in windows:
                row = {"seq_id": sid, "start": ws, "end": we}
                row.update(
                    compute_window_features(
                        feats,
                        subtypes=subtypes,
                        ws=ws,
                        we=we,
                        window_bp=args.window_bp,
                        context_bp=args.context_bp,
                    )
                )
                writer.writerow(row)
                n_rows += 1

    print(f"[OK] wrote {n_rows} windows -> {args.out_tsv}")
    print(f"[INFO] subtypes: {', '.join(subtypes)}")


if __name__ == "__main__":
    main()
