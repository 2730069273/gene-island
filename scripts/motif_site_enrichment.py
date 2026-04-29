#!/usr/bin/env python

import argparse
import csv
import math
import os
import re
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from Bio import Entrez, SeqIO


IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]",
    "K": "[GT]", "M": "[AC]", "B": "[CGT]", "D": "[AGT]",
    "H": "[ACT]", "V": "[ACG]", "N": "[ACGT]",
}

INTEGRASE_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\bintegrase\b",
        r"site[- ]specific integrase",
        r"site[- ]specific recombinase",
        r"tyrosine[- ]type recombinase",
        r"tyrosine recombinase",
        r"serine recombinase",
    ]
]
TRANSPOSASE_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\btransposase\b",
        r"\binsertion sequence\b",
        r"\bIS\d+\b",
        r"\bexcisionase\b",
        r"\bresolvase\b",
    ]
]
PHAGE_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\bphage\b",
        r"\bprophage\b",
        r"\bcapsid\b",
        r"\btail protein\b",
        r"\bterminase\b",
        r"\bportal protein\b",
        r"\bbaseplate\b",
    ]
]
CONJUGATION_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\brelaxase\b",
        r"\bmob[a-z0-9_-]*\b",
        r"conjugative transfer",
        r"type\s*iv secretion",
        r"\bvirb\d+[a-z]?\b",
        r"\btra[a-z0-9_-]*\b",
        r"\btrb[a-z0-9_-]*\b",
    ]
]


def iupac_to_regex(motif: str) -> str:
    return "".join(IUPAC[ch] for ch in motif.upper())


def read_tsv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_region_from_seq_id(seq_id: str) -> Tuple[str, int, int]:
    parts = seq_id.split("|")
    tail = parts[-1]
    accession, coords = tail.split(":", 1)
    start_s, end_s = coords.split("-", 1)
    return accession, int(start_s), int(end_s)


def find_motif_hits(seq: str, motif: str) -> List[Tuple[int, int]]:
    pat = re.compile(iupac_to_regex(motif.upper()))
    return [(m.start(), m.end()) for m in pat.finditer(seq.upper())]


def classify_feature(feature) -> List[str]:
    quals = feature.qualifiers
    text = " ".join(
        str(x)
        for key in ["product", "gene", "note", "locus_tag"]
        for x in quals.get(key, [])
    )
    cats = []
    if feature.type.lower() == "trna":
        cats.append("tRNA")
    if any(p.search(text) for p in INTEGRASE_PATTERNS):
        cats.append("integrase")
    if any(p.search(text) for p in TRANSPOSASE_PATTERNS):
        cats.append("transposase")
    if any(p.search(text) for p in PHAGE_PATTERNS):
        cats.append("phage_related")
    if any(p.search(text) for p in CONJUGATION_PATTERNS):
        cats.append("conjugation")
    return cats


def load_genbank_record(accession: str, cache_dir: str, email: str) -> object:
    os.makedirs(cache_dir, exist_ok=True)
    local_path = os.path.join(cache_dir, f"{accession}.gb")
    if not os.path.exists(local_path):
        for candidate in [
            "/home/wangxing/wwl/island-test2/43097.gb",
            "/home/wangxing/wwl/island-test2/Pseudomonas aeruginosa PAO1.gb",
            "/home/wangxing/wwl/island-test2/Shewanella oneidensis MR-1.gb",
            "/home/wangxing/wwl/island-test2/GCA_000750555.1.gbff",
            "/home/wangxing/wwl/gene-island/43097.gb",
            "/home/wangxing/wwl/gene-island/GCA_000750555.1.gbff",
        ]:
            if not os.path.exists(candidate):
                continue
            with open(candidate, "r", encoding="utf-8", errors="replace") as handle:
                try:
                    record = next(SeqIO.parse(handle, "genbank"))
                except Exception:
                    continue
            aliases = {record.id, record.name}
            aliases.update(record.annotations.get("accessions", []))
            if accession in aliases:
                with open(candidate, "r", encoding="utf-8", errors="replace") as src, open(local_path, "w", encoding="utf-8") as out:
                    out.write(src.read())
                break
    if not os.path.exists(local_path):
        Entrez.email = email
        with Entrez.efetch(db="nucleotide", id=accession, rettype="gbwithparts", retmode="text") as handle:
            text = handle.read()
        with open(local_path, "w", encoding="utf-8") as out:
            out.write(text)
        time.sleep(0.34)
    with open(local_path, "r", encoding="utf-8", errors="replace") as handle:
        return next(SeqIO.parse(handle, "genbank"))


def collect_features(record) -> List[Dict[str, object]]:
    feats = []
    for feature in record.features:
        if feature.type.lower() not in {"cds", "trna", "rrna", "ncrna", "gene"}:
            continue
        try:
            start = int(feature.location.start) + 1
            end = int(feature.location.end)
        except Exception:
            continue
        cats = classify_feature(feature)
        feats.append({
            "start": start,
            "end": end,
            "categories": cats,
            "type": feature.type.lower(),
        })
    return feats


def nearest_category_flags(site_start: int, site_end: int, features: List[Dict[str, object]], radius_bp: int) -> Dict[str, int]:
    flags = {k: 0 for k in ["integrase", "transposase", "tRNA", "phage_related", "conjugation"]}
    for feat in features:
        dist = 0
        if feat["end"] < site_start:
            dist = site_start - feat["end"]
        elif feat["start"] > site_end:
            dist = feat["start"] - site_end
        if dist <= radius_bp:
            for cat in feat["categories"]:
                flags[cat] = 1
    return flags


def log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_test_greater(k: int, n: int, p: float) -> float:
    if n <= 0:
        return 1.0
    logs = []
    log_p = math.log(max(p, 1e-300))
    log_q = math.log(max(1 - p, 1e-300))
    for x in range(k, n + 1):
        logs.append(log_choose(n, x) + x * log_p + (n - x) * log_q)
    max_log = max(logs)
    return min(1.0, sum(math.exp(v - max_log) for v in logs) * math.exp(max_log))


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    row1 = a + b
    col1 = a + c
    lo = max(0, row1 - (n - col1))
    hi = min(row1, col1)
    def log_hyper(x: int) -> float:
        return log_choose(col1, x) + log_choose(n - col1, row1 - x) - log_choose(n, row1)
    obs = a
    logs = [log_hyper(x) for x in range(obs, hi + 1)]
    max_log = max(logs)
    return min(1.0, sum(math.exp(v - max_log) for v in logs) * math.exp(max_log))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--details_tsv", required=True)
    ap.add_argument("--negative_fasta", required=True)
    ap.add_argument("--motifs", nargs="+", required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--boundary_bp", type=int, default=2000)
    ap.add_argument("--feature_radius_bp", type=int, default=2000)
    ap.add_argument("--genbank_cache_dir", default="results/genbank_cache")
    ap.add_argument("--email", default="codex@example.com")
    args = ap.parse_args()

    rows = [row for row in read_tsv(args.details_tsv) if row.get("mode", "real") == "real" and row["motif"] in set(args.motifs)]
    motif_patterns = {}
    for row in rows:
        motif_patterns[row["motif"]] = row["motif_pattern"]

    pos_sites = []
    positive_regions = defaultdict(set)
    for row in rows:
        accession, parent_start, parent_end = parse_region_from_seq_id(row["seq_id"])
        positive_regions[row["motif"]].add((accession, parent_start, parent_end))
        window_start = int(float(row["window_start"]))
        hit_start = int(float(row["window_hit_start_0based"]))
        hit_end = int(float(row["window_hit_end_0based"])) - 1
        g_start = parent_start + window_start + hit_start
        g_end = parent_start + window_start + hit_end
        dist = min(g_start - parent_start, parent_end - g_end)
        pos_sites.append({
            "motif": row["motif"],
            "accession": accession,
            "start": g_start,
            "end": g_end,
            "region_class": "boundary" if dist <= args.boundary_bp else "interior",
        })

    neg_sites = []
    negative_lengths = defaultdict(int)
    for rec in SeqIO.parse(args.negative_fasta, "fasta"):
        seq_id = rec.id
        accession, parent_start, parent_end = parse_region_from_seq_id(seq_id)
        seq = str(rec.seq).upper()
        for motif in args.motifs:
            negative_lengths[motif] += len(seq)
            for s, e in find_motif_hits(seq, motif_patterns.get(motif, motif)):
                neg_sites.append({
                    "motif": motif,
                    "accession": accession,
                    "start": parent_start + s,
                    "end": parent_start + e - 1,
                    "region_class": "outside",
                })

    accessions = sorted({row["accession"] for row in pos_sites + neg_sites})
    feature_cache = {}
    for acc in accessions:
        try:
            feature_cache[acc] = collect_features(load_genbank_record(acc, args.genbank_cache_dir, args.email))
        except Exception:
            feature_cache[acc] = []

    annotated_rows = []
    for row in pos_sites + neg_sites:
        flags = nearest_category_flags(row["start"], row["end"], feature_cache.get(row["accession"], []), args.feature_radius_bp)
        annotated_rows.append({**row, **flags})

    detail_path = args.out_prefix + "_details.tsv"
    summary_path = args.out_prefix + "_summary.tsv"
    ann_path = args.out_prefix + "_annotation_enrichment.tsv"
    os.makedirs(os.path.dirname(detail_path) or ".", exist_ok=True)

    with open(detail_path, "w", encoding="utf-8", newline="") as handle:
        fields = ["motif", "accession", "start", "end", "region_class", "integrase", "transposase", "tRNA", "phage_related", "conjugation"]
        w = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(annotated_rows)

    with open(summary_path, "w", encoding="utf-8", newline="") as handle:
        fields = [
            "motif", "n_boundary", "n_interior", "n_outside",
            "positive_boundary_bp", "positive_interior_bp", "negative_outside_bp",
            "boundary_expected_frac", "boundary_empirical_frac", "boundary_enrich_p",
        ]
        w = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for motif in args.motifs:
            sub = [r for r in annotated_rows if r["motif"] == motif]
            n_boundary = sum(1 for r in sub if r["region_class"] == "boundary")
            n_interior = sum(1 for r in sub if r["region_class"] == "interior")
            n_outside = sum(1 for r in sub if r["region_class"] == "outside")
            total_pos_bp = sum(end - start + 1 for _acc, start, end in positive_regions[motif])
            boundary_bp = 0
            for _acc, parent_start, parent_end in positive_regions[motif]:
                plen = parent_end - parent_start + 1
                boundary_bp += min(plen, 2 * args.boundary_bp)
            interior_bp = max(0, total_pos_bp - boundary_bp)
            p_exp = (boundary_bp / total_pos_bp) if total_pos_bp else 0.0
            pval = binom_test_greater(n_boundary, n_boundary + n_interior, p_exp) if (n_boundary + n_interior) else 1.0
            w.writerow({
                "motif": motif,
                "n_boundary": n_boundary,
                "n_interior": n_interior,
                "n_outside": n_outside,
                "positive_boundary_bp": boundary_bp,
                "positive_interior_bp": interior_bp,
                "negative_outside_bp": negative_lengths[motif],
                "boundary_expected_frac": f"{p_exp:.8f}" if total_pos_bp else "nan",
                "boundary_empirical_frac": f"{(n_boundary / (n_boundary + n_interior)):.8f}" if (n_boundary + n_interior) else "nan",
                "boundary_enrich_p": f"{pval:.8g}",
            })

    with open(ann_path, "w", encoding="utf-8", newline="") as handle:
        fields = ["motif", "category", "pos_hits_with_cat", "pos_hits_without_cat", "outside_hits_with_cat", "outside_hits_without_cat", "fisher_p_greater"]
        w = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for motif in args.motifs:
            pos = [r for r in annotated_rows if r["motif"] == motif and r["region_class"] in {"boundary", "interior"}]
            out = [r for r in annotated_rows if r["motif"] == motif and r["region_class"] == "outside"]
            for cat in ["integrase", "transposase", "tRNA", "phage_related", "conjugation"]:
                a = sum(int(r[cat]) for r in pos)
                b = len(pos) - a
                c = sum(int(r[cat]) for r in out)
                d = len(out) - c
                p = fisher_exact_greater(a, b, c, d) if pos and out else 1.0
                w.writerow({
                    "motif": motif,
                    "category": cat,
                    "pos_hits_with_cat": a,
                    "pos_hits_without_cat": b,
                    "outside_hits_with_cat": c,
                    "outside_hits_without_cat": d,
                    "fisher_p_greater": f"{p:.8g}",
                })

    print(f"[OK] detail: {detail_path}")
    print(f"[OK] summary: {summary_path}")
    print(f"[OK] annotation: {ann_path}")


if __name__ == "__main__":
    main()
