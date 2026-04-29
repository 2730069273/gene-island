#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a GI x motif-family feature matrix.

Purpose
-------
Map FIMO motif hits back to genomic island intervals and summarize motif-family
density/count/spatial distribution per GI.

Typical input
-------------
1) gi_catalog.tsv or refined_gi_intervals.tsv
   Required coordinate columns:
     - seq_id
     - one of:
       refined_gi_start/refined_gi_end
       gi_start/gi_end
       start/end
   Optional:
     gi_id, dataset, accession, species, mean_pred_prob, peak_pred_prob, gc_fraction

2) fimo.tsv
   Standard MEME/FIMO columns:
     motif_id, sequence_name, start, stop, strand, p-value, q-value

3) motif_family_map.tsv
   Columns:
     motif_id, family_id
   Optional:
     seed, source, note

Coordinate policy
-----------------
- GI coordinates are treated as 0-based half-open.
- FIMO start/stop are treated as 1-based inclusive and converted to 0-based half-open:
      hit_start0 = start - 1
      hit_end0   = stop
"""

import argparse
import csv
import math
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# -------------------------
# basic table utilities
# -------------------------
def sniff_delimiter(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".tsv") or lower.endswith(".txt"):
        return "\t"
    if lower.endswith(".csv"):
        return ","
    with open(path, "r", encoding="utf-8") as handle:
        first = handle.readline()
    return "\t" if first.count("\t") >= first.count(",") else ","


def read_table(path: str, delimiter: Optional[str] = None) -> List[Dict[str, str]]:
    delimiter = delimiter or sniff_delimiter(path)
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(
            (line for line in handle if line.strip() and not line.startswith("#")),
            delimiter=delimiter,
        )
        return list(reader)


def write_tsv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_int(value, default: int = 0) -> int:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def parse_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    return default if den == 0 else num / den


def overlap_bp(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def normalize_seq_id(seq_id: str, mode: str = "exact") -> str:
    s = str(seq_id or "").strip()
    if mode == "exact":
        return s
    if mode == "first_token":
        return s.split()[0]
    if mode == "pipe_first":
        return s.split()[0].split("|")[0]
    raise ValueError(f"Unknown seq-id normalization mode: {mode}")


# -------------------------
# FASTA
# -------------------------
def read_fasta(path: str, seqid_mode: str = "first_token") -> Dict[str, str]:
    seqs: Dict[str, List[str]] = {}
    current_id = None
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                current_id = normalize_seq_id(line[1:], seqid_mode)
                seqs.setdefault(current_id, [])
            else:
                if current_id is not None:
                    seqs[current_id].append(line.upper())
    return {k: "".join(v) for k, v in seqs.items()}


def gc_fraction(seq: str) -> float:
    seq = (seq or "").upper()
    bases = [b for b in seq if b in "ACGT"]
    if not bases:
        return 0.0
    return (bases.count("G") + bases.count("C")) / len(bases)


def shannon_entropy(seq: str) -> float:
    seq = (seq or "").upper()
    bases = [b for b in seq if b in "ACGT"]
    if not bases:
        return 0.0
    n = len(bases)
    out = 0.0
    for b in "ACGT":
        p = bases.count(b) / n
        if p > 0:
            out -= p * math.log2(p)
    return out


# -------------------------
# load GI intervals
# -------------------------
def choose_coordinate_columns(fieldnames: Iterable[str]) -> Tuple[str, str]:
    names = set(fieldnames)
    candidates = [
        ("refined_gi_start", "refined_gi_end"),
        ("gi_start", "gi_end"),
        ("start", "end"),
        ("win_start", "win_end"),
    ]
    for a, b in candidates:
        if a in names and b in names:
            return a, b
    raise KeyError(
        "Could not find coordinate columns. Expected one of: "
        "refined_gi_start/refined_gi_end, gi_start/gi_end, start/end, win_start/win_end"
    )


def load_gi_catalog(path: str, seqid_mode: str = "exact") -> List[Dict[str, object]]:
    rows = read_table(path, delimiter="\t")
    if not rows:
        raise ValueError(f"No rows found in GI catalog: {path}")
    start_col, end_col = choose_coordinate_columns(rows[0].keys())

    out: List[Dict[str, object]] = []
    for idx, row in enumerate(rows, start=1):
        seq_id = normalize_seq_id(row.get("seq_id", row.get("sequence_name", "")), seqid_mode)
        start = parse_int(row.get(start_col))
        end = parse_int(row.get(end_col))
        if not seq_id or end <= start:
            continue

        dataset = row.get("dataset", row.get("source_dataset", row.get("source", "")))
        gi_id = row.get("gi_id") or row.get("island_id") or row.get("island_index")
        if gi_id:
            gi_id = str(gi_id)
            if dataset and not gi_id.startswith(str(dataset)):
                gi_id = f"{dataset}|{seq_id}|GI_{gi_id}"
        else:
            gi_id = f"{dataset or 'dataset'}|{seq_id}:{start}-{end}"

        saved = dict(row)
        saved.update(
            {
                "gi_id": gi_id,
                "seq_id": seq_id,
                "dataset": dataset,
                "start": start,
                "end": end,
                "length_bp": max(0, end - start),
            }
        )
        out.append(saved)

    out.sort(key=lambda r: (str(r["seq_id"]), int(r["start"]), int(r["end"])))
    return out


# -------------------------
# motif family map
# -------------------------
def load_motif_family_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    rows = read_table(path)
    out = {}
    for row in rows:
        motif_id = row.get("motif_id") or row.get("motif") or row.get("id") or row.get("Query_ID")
        family_id = row.get("family_id") or row.get("family") or row.get("motif_family")
        if motif_id:
            out[str(motif_id)] = str(family_id or motif_id)
    return out


def sanitize_family_id(family: str) -> str:
    family = str(family)
    family = re.sub(r"[^A-Za-z0-9_.-]+", "_", family)
    return family.strip("_") or "unknown_family"


# -------------------------
# FIMO hits
# -------------------------
def fimo_value(row: Dict[str, str], names: Sequence[str], default: str = "") -> str:
    for name in names:
        if name in row:
            return row.get(name, default)
    return default


def load_fimo_hits(
    paths: Sequence[str],
    motif_to_family: Dict[str, str],
    pvalue_threshold: float,
    qvalue_threshold: Optional[float],
    seqid_mode: str = "exact",
) -> Dict[str, List[Dict[str, object]]]:
    by_seq: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for path in paths:
        rows = read_table(path, delimiter="\t")
        for row in rows:
            motif_id = fimo_value(row, ["motif_id", "pattern_name", "motif", "motif_alt_id"])
            if not motif_id:
                continue
            seq_id = normalize_seq_id(fimo_value(row, ["sequence_name", "seq_id", "sequence"]), seqid_mode)
            if not seq_id:
                continue

            pval = parse_float(fimo_value(row, ["p-value", "pvalue", "p_value"], "1"), 1.0)
            qval = parse_float(fimo_value(row, ["q-value", "qvalue", "q_value"], "1"), 1.0)
            if pval > pvalue_threshold:
                continue
            if qvalue_threshold is not None and qval > qvalue_threshold:
                continue

            start_1 = parse_int(fimo_value(row, ["start", "start_1based", "hit_start"]), 0)
            stop_1 = parse_int(fimo_value(row, ["stop", "end", "end_1based", "hit_end"]), 0)
            if start_1 <= 0 or stop_1 <= 0:
                continue
            hit_start = min(start_1, stop_1) - 1
            hit_end = max(start_1, stop_1)
            if hit_end <= hit_start:
                continue

            family = motif_to_family.get(motif_id, motif_id)
            hit = {
                "motif_id": motif_id,
                "family_id": sanitize_family_id(family),
                "seq_id": seq_id,
                "start": hit_start,
                "end": hit_end,
                "strand": fimo_value(row, ["strand"], ""),
                "pvalue": pval,
                "qvalue": qval,
                "matched_sequence": fimo_value(row, ["matched_sequence", "sequence"], ""),
            }
            by_seq[seq_id].append(hit)

    for seq_id in by_seq:
        by_seq[seq_id].sort(key=lambda h: (int(h["start"]), int(h["end"])))
    return by_seq


def collect_families(motif_to_family: Dict[str, str], fimo_by_seq: Dict[str, List[Dict[str, object]]]) -> List[str]:
    families = {sanitize_family_id(v) for v in motif_to_family.values()}
    for hits in fimo_by_seq.values():
        for hit in hits:
            families.add(sanitize_family_id(str(hit["family_id"])))
    return sorted(families)


# -------------------------
# matrix construction
# -------------------------
def classify_hit_within_gi(hit_start: int, hit_end: int, gi_start: int, gi_end: int, boundary_bp: int) -> str:
    center = (hit_start + hit_end) / 2.0
    left_inner_end = min(gi_end, gi_start + boundary_bp)
    right_inner_start = max(gi_start, gi_end - boundary_bp)
    if gi_start <= center < left_inner_end:
        return "left_boundary"
    if right_inner_start <= center < gi_end:
        return "right_boundary"
    if gi_start <= center < gi_end:
        return "interior"
    return "outside"


def build_matrix(
    gi_rows: List[Dict[str, object]],
    fimo_by_seq: Dict[str, List[Dict[str, object]]],
    families: Sequence[str],
    fasta_seqs: Optional[Dict[str, str]],
    boundary_bp: int,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    matrix_rows: List[Dict[str, object]] = []
    mapped_hit_rows: List[Dict[str, object]] = []

    family_cols = []
    for fam in families:
        family_cols.extend(
            [
                f"{fam}_count",
                f"{fam}_density_per_kb",
                f"{fam}_interior_count",
                f"{fam}_interior_density_per_kb",
                f"{fam}_boundary_count",
                f"{fam}_boundary_density_per_kb",
                f"{fam}_boundary_fraction",
                f"{fam}_left_boundary_count",
                f"{fam}_right_boundary_count",
                f"{fam}_present",
            ]
        )

    for gi in gi_rows:
        seq_id = str(gi["seq_id"])
        gi_start = int(gi["start"])
        gi_end = int(gi["end"])
        length_bp = max(1, int(gi["length_bp"]))
        length_kb = length_bp / 1000.0

        counts = {fam: defaultdict(int) for fam in families}
        hits = fimo_by_seq.get(seq_id, [])

        for hit in hits:
            hs, he = int(hit["start"]), int(hit["end"])
            if overlap_bp(hs, he, gi_start, gi_end) <= 0:
                continue
            fam = sanitize_family_id(str(hit["family_id"]))
            if fam not in counts:
                continue
            region = classify_hit_within_gi(hs, he, gi_start, gi_end, boundary_bp)
            if region == "outside":
                continue

            counts[fam]["count"] += 1
            if region == "interior":
                counts[fam]["interior_count"] += 1
            elif region == "left_boundary":
                counts[fam]["boundary_count"] += 1
                counts[fam]["left_boundary_count"] += 1
            elif region == "right_boundary":
                counts[fam]["boundary_count"] += 1
                counts[fam]["right_boundary_count"] += 1

            mapped_hit_rows.append(
                {
                    "gi_id": gi["gi_id"],
                    "dataset": gi.get("dataset", ""),
                    "seq_id": seq_id,
                    "gi_start": gi_start,
                    "gi_end": gi_end,
                    "motif_id": hit["motif_id"],
                    "family_id": fam,
                    "hit_start": hs,
                    "hit_end": he,
                    "strand": hit.get("strand", ""),
                    "pvalue": hit.get("pvalue", ""),
                    "qvalue": hit.get("qvalue", ""),
                    "region_type": region,
                    "distance_to_left_boundary": min(abs(hs - gi_start), abs(he - gi_start)),
                    "distance_to_right_boundary": min(abs(hs - gi_end), abs(he - gi_end)),
                    "matched_sequence": hit.get("matched_sequence", ""),
                }
            )

        out = {
            "gi_id": gi["gi_id"],
            "dataset": gi.get("dataset", ""),
            "seq_id": seq_id,
            "accession": gi.get("accession", ""),
            "species": gi.get("species", ""),
            "start": gi_start,
            "end": gi_end,
            "length_bp": length_bp,
            "length_kb": f"{length_kb:.6f}",
            "mean_pred_prob": gi.get("mean_pred_prob", gi.get("mean_probability", "")),
            "peak_pred_prob": gi.get("peak_pred_prob", gi.get("peak_probability", "")),
        }

        # carry useful existing fields
        for col in [
            "refine_method",
            "selection_source",
            "left_anchor_method",
            "right_anchor_method",
            "source_dataset",
            "label_source",
            "island_index",
        ]:
            if col in gi:
                out[col] = gi.get(col, "")

        # GC/entropy from catalog or FASTA.
        gc_val = gi.get("gc_fraction", gi.get("gc", ""))
        ent_val = gi.get("entropy", "")
        if fasta_seqs and seq_id in fasta_seqs:
            subseq = fasta_seqs[seq_id][gi_start:gi_end]
            if gc_val in ("", None):
                gc_val = f"{gc_fraction(subseq):.6f}"
            if ent_val in ("", None):
                ent_val = f"{shannon_entropy(subseq):.6f}"
        out["gc_fraction"] = gc_val
        out["entropy"] = ent_val

        for fam in families:
            c = counts[fam]["count"]
            ic = counts[fam]["interior_count"]
            bc = counts[fam]["boundary_count"]
            lc = counts[fam]["left_boundary_count"]
            rc = counts[fam]["right_boundary_count"]
            out[f"{fam}_count"] = c
            out[f"{fam}_density_per_kb"] = f"{safe_div(c, length_kb):.6f}"
            out[f"{fam}_interior_count"] = ic
            out[f"{fam}_interior_density_per_kb"] = f"{safe_div(ic, length_kb):.6f}"
            out[f"{fam}_boundary_count"] = bc
            out[f"{fam}_boundary_density_per_kb"] = f"{safe_div(bc, length_kb):.6f}"
            out[f"{fam}_boundary_fraction"] = f"{safe_div(bc, c):.6f}"
            out[f"{fam}_left_boundary_count"] = lc
            out[f"{fam}_right_boundary_count"] = rc
            out[f"{fam}_present"] = int(c > 0)

        matrix_rows.append(out)

    return matrix_rows, mapped_hit_rows


def summarize_families(matrix_rows: Sequence[Dict[str, object]], families: Sequence[str]) -> List[Dict[str, object]]:
    out = []
    n = len(matrix_rows)
    for fam in families:
        present = sum(parse_int(row.get(f"{fam}_present")) for row in matrix_rows)
        total_count = sum(parse_int(row.get(f"{fam}_count")) for row in matrix_rows)
        total_boundary = sum(parse_int(row.get(f"{fam}_boundary_count")) for row in matrix_rows)
        densities = [parse_float(row.get(f"{fam}_density_per_kb")) for row in matrix_rows]
        out.append(
            {
                "family_id": fam,
                "n_gi_present": present,
                "prevalence": f"{safe_div(present, n):.6f}",
                "total_hits": total_count,
                "total_boundary_hits": total_boundary,
                "boundary_fraction": f"{safe_div(total_boundary, total_count):.6f}",
                "mean_density_per_kb": f"{safe_div(sum(densities), len(densities)):.6f}" if densities else "0",
                "max_density_per_kb": f"{max(densities):.6f}" if densities else "0",
            }
        )
    out.sort(key=lambda r: (parse_float(r["prevalence"]), parse_int(r["total_hits"])), reverse=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Build GI x motif-family matrix from GI catalog and FIMO hits.")
    p.add_argument("--gi_catalog", required=True, help="GI catalog/refined GI interval TSV.")
    p.add_argument("--fimo_tsv", nargs="+", required=True, help="One or more FIMO TSV files.")
    p.add_argument("--motif_family_map", default=None, help="TSV mapping motif_id to family_id.")
    p.add_argument("--fasta", default=None, help="Optional genome FASTA for GC/entropy calculation.")
    p.add_argument("--out_matrix", required=True, help="Output GI x motif-family matrix TSV.")
    p.add_argument("--out_mapped_hits", required=True, help="Output FIMO hits mapped to GI TSV.")
    p.add_argument("--out_family_stats", required=True, help="Output motif-family summary TSV.")
    p.add_argument("--boundary_bp", type=int, default=2000, help="Inside-GI boundary width in bp.")
    p.add_argument("--pvalue_threshold", type=float, default=1e-4, help="FIMO p-value threshold.")
    p.add_argument("--qvalue_threshold", type=float, default=None, help="Optional FIMO q-value threshold.")
    p.add_argument(
        "--seqid_mode",
        choices=["exact", "first_token", "pipe_first"],
        default="exact",
        help="Normalize seq_id fields. Use first_token if FASTA/FIMO IDs include descriptions.",
    )
    args = p.parse_args()

    gi_rows = load_gi_catalog(args.gi_catalog, seqid_mode=args.seqid_mode)
    motif_to_family = load_motif_family_map(args.motif_family_map)
    fimo_by_seq = load_fimo_hits(
        args.fimo_tsv,
        motif_to_family=motif_to_family,
        pvalue_threshold=args.pvalue_threshold,
        qvalue_threshold=args.qvalue_threshold,
        seqid_mode=args.seqid_mode,
    )
    fasta_seqs = read_fasta(args.fasta, seqid_mode=args.seqid_mode) if args.fasta else None

    families = collect_families(motif_to_family, fimo_by_seq)
    if not families:
        raise RuntimeError("No motif families found. Check motif_family_map and FIMO inputs.")

    matrix_rows, mapped_hits = build_matrix(
        gi_rows=gi_rows,
        fimo_by_seq=fimo_by_seq,
        families=families,
        fasta_seqs=fasta_seqs,
        boundary_bp=args.boundary_bp,
    )

    base_cols = [
        "gi_id",
        "dataset",
        "seq_id",
        "accession",
        "species",
        "start",
        "end",
        "length_bp",
        "length_kb",
        "gc_fraction",
        "entropy",
        "mean_pred_prob",
        "peak_pred_prob",
    ]
    extra_cols = [
        c
        for c in [
            "refine_method",
            "selection_source",
            "left_anchor_method",
            "right_anchor_method",
            "source_dataset",
            "label_source",
            "island_index",
        ]
        if any(c in r for r in matrix_rows)
    ]
    family_cols = []
    for fam in families:
        family_cols.extend(
            [
                f"{fam}_count",
                f"{fam}_density_per_kb",
                f"{fam}_interior_count",
                f"{fam}_interior_density_per_kb",
                f"{fam}_boundary_count",
                f"{fam}_boundary_density_per_kb",
                f"{fam}_boundary_fraction",
                f"{fam}_left_boundary_count",
                f"{fam}_right_boundary_count",
                f"{fam}_present",
            ]
        )

    write_tsv(args.out_matrix, base_cols + extra_cols + family_cols, matrix_rows)
    write_tsv(
        args.out_mapped_hits,
        [
            "gi_id",
            "dataset",
            "seq_id",
            "gi_start",
            "gi_end",
            "motif_id",
            "family_id",
            "hit_start",
            "hit_end",
            "strand",
            "pvalue",
            "qvalue",
            "region_type",
            "distance_to_left_boundary",
            "distance_to_right_boundary",
            "matched_sequence",
        ],
        mapped_hits,
    )
    write_tsv(
        args.out_family_stats,
        [
            "family_id",
            "n_gi_present",
            "prevalence",
            "total_hits",
            "total_boundary_hits",
            "boundary_fraction",
            "mean_density_per_kb",
            "max_density_per_kb",
        ],
        summarize_families(matrix_rows, families),
    )

    print(f"Wrote matrix: {os.path.abspath(args.out_matrix)}")
    print(f"Wrote mapped hits: {os.path.abspath(args.out_mapped_hits)}")
    print(f"Wrote family stats: {os.path.abspath(args.out_family_stats)}")
    print(f"GI rows: {len(matrix_rows)}; mapped hits: {len(mapped_hits)}; families: {len(families)}")


if __name__ == "__main__":
    main()
