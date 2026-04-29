import argparse
import csv
import os
import re
import sys
from typing import Dict, List

from Bio import SeqIO

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from scripts.postprocess_gi_boundaries_by_annotation_v10_template_locked_freeze import (  # noqa: E402
    classify_feature,
    load_fasta_sequences,
    parse_genbank,
)


MGE_TYPES = ("transposase", "integrase", "relaxase", "conjugation")
RELAXASE_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\brelaxase\b",
        r"\bmob[a-z0-9_-]{1,}\b",
    ]
]
CONJUGATION_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"conjugative transfer(?: protein)?",
        r"type\s*(?:iv|4)\s+secretion(?: system| protein)?",
        r"\bvirb\d+[a-z]?\b",
        r"\btra[a-z]?\d+\b",
        r"\btrb[a-z]?\d+\b",
    ]
]


def mge_type_for_feature(feature) -> str:
    text = " ".join(
        x.lower()
        for x in [
            feature.feature_type,
            feature.gene,
            feature.locus_tag,
            feature.product,
            feature.note,
            feature.label,
        ]
        if x
    )
    class_name = classify_feature(feature.feature_type, text)
    if class_name == "integrase":
        return "integrase"
    if any(pattern.search(text) for pattern in RELAXASE_PATTERNS):
        return "relaxase"
    if any(pattern.search(text) for pattern in CONJUGATION_PATTERNS):
        return "conjugation"
    if class_name == "mobile" or "transposase" in text or "insertion sequence" in text:
        return "transposase"
    return ""


def overlap_bp(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def sequence_lengths_from_fasta(path: str) -> Dict[str, int]:
    return {rec.id: len(rec.seq) for rec in SeqIO.parse(path, "fasta")}


def write_mge_annotations(genbank: str, fasta: str, out_tsv: str) -> None:
    fasta_seqs = load_fasta_sequences(fasta)
    _, _, features_by_seq, _, _ = parse_genbank(genbank, fasta_seqs=fasta_seqs)
    rows = []
    for seq_id, features in features_by_seq.items():
        for feat in features:
            mge_type = mge_type_for_feature(feat)
            if not mge_type:
                continue
            rows.append(
                {
                    "seq_id": seq_id,
                    "start": feat.start,
                    "end": feat.end,
                    "type": mge_type,
                    "feature_type": feat.feature_type,
                    "label": feat.label,
                }
            )
    with open(out_tsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["seq_id", "start", "end", "type", "feature_type", "label"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def load_mge_annotations(path: str) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            row["start"] = int(row["start"])
            row["end"] = int(row["end"])
            out.setdefault(row["seq_id"], []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: (r["start"], r["end"], r["type"]))
    return out


def write_window_mge(fasta: str, mge_annotations: str, window_bp: int, stride_bp: int, out_tsv: str) -> None:
    seq_lens = sequence_lengths_from_fasta(fasta)
    by_seq = load_mge_annotations(mge_annotations)
    fields = [
        "seq_id",
        "win_start",
        "win_end",
        "bp_transposase",
        "bp_integrase",
        "bp_relaxase",
        "bp_conjugation",
        "ratio_transposase",
        "ratio_integrase",
        "ratio_relaxase",
        "ratio_conjugation",
        "has_transposase",
        "has_integrase",
        "has_relaxase",
        "has_conjugation",
    ]
    with open(out_tsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for seq_id, seq_len in sorted(seq_lens.items()):
            if seq_len < window_bp:
                continue
            starts = range(0, seq_len - window_bp + 1, stride_bp)
            features = by_seq.get(seq_id, [])
            for start in starts:
                end = start + window_bp
                bp = {key: 0 for key in MGE_TYPES}
                for feat in features:
                    if feat["end"] <= start:
                        continue
                    if feat["start"] >= end:
                        break
                    feature_type = feat["type"]
                    if feature_type in bp:
                        bp[feature_type] += overlap_bp(start, end, feat["start"], feat["end"])
                row = {"seq_id": seq_id, "win_start": start, "win_end": end}
                for key in MGE_TYPES:
                    row[f"bp_{key}"] = bp[key]
                for key in MGE_TYPES:
                    row[f"ratio_{key}"] = bp[key] / float(window_bp)
                for key in MGE_TYPES:
                    row[f"has_{key}"] = 1.0 if bp[key] > 0 else 0.0
                writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genbank", required=True)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--out_annotations", required=True)
    parser.add_argument("--out_window_mge", required=True)
    parser.add_argument("--window_bp", type=int, default=4000)
    parser.add_argument("--stride_bp", type=int, default=1000)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_annotations) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_window_mge) or ".", exist_ok=True)
    write_mge_annotations(args.genbank, args.fasta, args.out_annotations)
    write_window_mge(args.fasta, args.out_annotations, args.window_bp, args.stride_bp, args.out_window_mge)
    print(f"[OK] MGE annotations saved to: {args.out_annotations}")
    print(f"[OK] Window MGE features saved to: {args.out_window_mge}")


if __name__ == "__main__":
    main()
