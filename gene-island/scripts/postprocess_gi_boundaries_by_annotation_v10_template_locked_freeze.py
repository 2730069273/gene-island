# 边界精修脚本
import argparse
import csv
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from Bio import SeqIO
from Bio.Seq import UndefinedSequenceError


# -------------------------------
# patterns
# -------------------------------
INTEGRASE_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\bintegrase\b",
        r"phage integrase",
        r"site[- ]specific recombinase",
        r"tyrosine[- ]type recombinase",
        r"tyrosine recombinase",
        r"serine recombinase",
    ]
]

MOBILE_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\btransposase\b",
        r"\bexcisionase\b",
        r"\bresolvase\b",
        r"insertion sequence",
        r"\bIS\d+\b",
        r"\brelaxase\b",
        r"\bmob[a-z0-9_-]{1,}\b",
        r"conjugative transfer(?: protein)?",
        r"type\s*iv secretion(?: system| protein)?",
        r"\bvirb\d+[a-z]?\b",
        r"\btra[a-z]?\d+\b",
        r"\btrb[a-z]?\d+\b",
        r"\bphage\b",
        r"\bprophage\b",
        r"\bcapsid\b",
        r"\btail protein\b",
        r"\bterminase\b",
    ]
]

MOBILE_BLACKLIST_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"transcriptional regulator",
        r"\bregulator\b",
        r"\boxyr\b",
        r"\btyrr\b",
        r"\bfis\b",
        r"\btransporter\b",
        r"\bpermease\b",
        r"binding protein",
        r"\boxidase\b",
        r"\bdehydrogenase\b",
        r"hypothetical protein",
        r"uncharacterized",
        r"unknown protein",
    ]
]

LOW_COMPLEXITY_PATTERNS = [
    re.compile(r"^(A+|T+|C+|G+)$"),
    re.compile(r"^(AT)+$", re.I),
    re.compile(r"^(TA)+$", re.I),
    re.compile(r"^(CG)+$", re.I),
    re.compile(r"^(GC)+$", re.I),
]

METHOD_PRIORITY = {
    "integrase_guided_att_left": 130,
    "integrase_guided_att_right": 130,
    "integrase_inside": 120,
    "integrase_outside": 95,
    "direct_repeat_inner": 100,
    "direct_repeat_outer": 100,
    "mobile_gene": 70,
    "tRNA": 60,
    "feature_transition": 40,
    "repeat_region": 35,
    "generic_feature_boundary": 20,
    "coarse": 0,
}

PAIR_PRIORITY_BONUS = {
    "integrase_guided_att_pair": 120.0,
    "integrase_pair": 90.0,
    "mobile_pair": 60.0,
    "mobile_trna_pair": 50.0,
    "default": 0.0,
}


@dataclass
class AnnFeature:
    seq_id: str
    start: int
    end: int
    strand: int
    feature_type: str
    gene: str
    locus_tag: str
    product: str
    note: str
    label: str
    class_name: str


@dataclass
class Candidate:
    pos: int
    method: str
    score: float
    distance_bp: int
    feature_label: str = ""
    evidence: str = ""


@dataclass
class RepeatHit:
    left_start: int
    left_end: int
    right_start: int
    right_end: int
    repeat_seq_left: str
    repeat_seq_right: str
    consensus_seq: str
    repeat_len: int
    matches: int
    mismatches: int
    identity: float
    score: float


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Postprocess GI intervals by combining annotation anchors, approximate direct repeats, "
            "and a high-priority integrase-guided att search template."
        )
    )
    p.add_argument("--gi_tsv", required=True, help="*_gi_intervals.tsv from predict_fasta_best.py")
    p.add_argument("--genbank", required=True, help="GenBank file for the same genome")
    p.add_argument("--fasta", default=None, help="Optional FASTA with the real genome sequence")
    p.add_argument("--out_tsv", required=True, help="Refined output TSV")
    p.add_argument("--report_tsv", default=None, help="Optional per-island candidate report TSV")

    p.add_argument("--search_radius_bp", type=int, default=8000, help="Search radius around each coarse boundary")
    p.add_argument("--max_shift_bp", type=int, default=5000, help="Maximum allowed movement from coarse boundary")
    p.add_argument("--min_refined_len_bp", type=int, default=3000, help="Minimum allowed refined island length")

    p.add_argument("--direct_repeat_flank_bp", type=int, default=2500, help="Search flank for direct repeats on each side")
    p.add_argument("--repeat_min_len", type=int, default=10, help="Minimum direct repeat length")
    p.add_argument("--repeat_max_len", type=int, default=30, help="Maximum direct repeat length")
    p.add_argument("--repeat_mode", choices=["both", "inner_only", "outer_only"], default="both")
    p.add_argument("--max_repeat_hits", type=int, default=8, help="Keep at most this many top approximate repeat hits per island")
    p.add_argument("--repeat_support_radius_bp", type=int, default=600)
    p.add_argument("--repeat_support_cap", type=float, default=6.0)

    p.add_argument("--repeat_identity_10_11", type=float, default=1.00)
    p.add_argument("--repeat_identity_12_15", type=float, default=0.90)
    p.add_argument("--repeat_identity_16_20", type=float, default=0.85)
    p.add_argument("--repeat_identity_21_30", type=float, default=0.80)

    p.add_argument("--trna_mode", choices=["outside", "inside", "both"], default="outside")
    p.add_argument("--integrase_mode", choices=["inside", "outside", "both"], default="inside")

    p.add_argument("--repeat_min_windows", type=int, default=2)
    p.add_argument("--repeat_min_mean_raw_prob", type=float, default=0.80)
    p.add_argument("--repeat_min_peak_raw_prob", type=float, default=0.95)
    p.add_argument("--repeat_max_shift_if_lowconf_bp", type=int, default=0)
    p.add_argument("--single_window_repeat_max_mean_raw", type=float, default=0.10)

    p.add_argument("--repeat_support_min_one_side", type=float, default=1.5)
    p.add_argument("--repeat_support_min_total", type=float, default=2.0)
    p.add_argument("--repeat_move_penalty", type=float, default=0.025)
    p.add_argument("--length_prior_weight", type=float, default=8.0)

    p.add_argument("--integrase_inside_bonus", type=float, default=1.8)
    p.add_argument("--integrase_override_radius_bp", type=int, default=1200)
    p.add_argument("--generic_penalty_when_integrase_present", type=float, default=2.0)
    p.add_argument("--generic_hypothetical_penalty", type=float, default=2.5)
    p.add_argument("--generic_weak_gene_penalty", type=float, default=1.5)

    p.add_argument("--enable_integrase_guided_att", action="store_true", default=True)
    p.add_argument("--integrase_template_radius_bp", type=int, default=4000, help="Look for integrase near a coarse boundary within this radius")
    p.add_argument("--integrase_att_flank_bp", type=int, default=1500, help="Repeat-search flank around the integrase-side anchor")
    p.add_argument("--att_search_flank_bp", type=int, default=8000, help="Repeat-search flank around the opposite coarse boundary")
    p.add_argument("--integrase_att_bonus", type=float, default=10.0)
    p.add_argument("--trna_att_bonus", type=float, default=4.0)
    p.add_argument("--template_length_prior_weight", type=float, default=8.0)
    p.add_argument("--template_support_min_total", type=float, default=0.0)
    p.add_argument("--template_min_identity", type=float, default=0.90)
    p.add_argument("--template_min_repeat_len", type=int, default=12)

    p.add_argument("--generic_boundary_weight", type=float, default=2.0)
    p.add_argument("--transition_weight", type=float, default=3.5)
    p.add_argument("--trna_weight", type=float, default=5.0)
    p.add_argument("--mobile_weight", type=float, default=6.0)
    p.add_argument("--repeat_weight", type=float, default=8.0)
    return p.parse_args()


def _safe_join_qualifiers(q: dict) -> str:
    vals = []
    for v in q.values():
        if isinstance(v, (list, tuple)):
            vals.extend([str(x) for x in v])
        else:
            vals.append(str(v))
    return " | ".join(vals)


def is_hypothetical_label(label: str) -> bool:
    s = (label or "").lower()
    return any(x in s for x in ["hypothetical protein", "uncharacterized", "unknown protein", "putative protein"])


def is_weak_generic_label(label: str) -> bool:
    s = (label or "").strip().lower()
    if is_hypothetical_label(label):
        return True
    if s.startswith("gene |"):
        return True
    if s in {"gene", "cds", "cds |", "gene | "}:
        return True
    return False


def is_mobile_blacklisted(text: str) -> bool:
    s = text or ""
    return any(p.search(s) for p in MOBILE_BLACKLIST_PATTERNS)


def classify_feature(feature_type: str, text: str) -> str:
    feature_type = feature_type or ""
    text = text or ""

    if feature_type == "tRNA":
        return "tRNA"
    if feature_type == "repeat_region":
        return "repeat_region"
    if feature_type == "mobile_element":
        return "mobile"
    if any(p.search(text) for p in INTEGRASE_PATTERNS):
        return "integrase"
    if not is_mobile_blacklisted(text) and any(p.search(text) for p in MOBILE_PATTERNS):
        return "mobile"
    if feature_type in {"CDS", "gene", "rRNA", "tmRNA", "ncRNA", "misc_feature"}:
        return "annotated_feature"
    return "other"


def load_fasta_sequences(fasta_path: Optional[str]) -> Dict[str, str]:
    if not fasta_path:
        return {}
    seqs: Dict[str, str] = {}
    for rec in SeqIO.parse(fasta_path, "fasta"):
        seq = str(rec.seq).upper()
        keys = {
            rec.id,
            rec.name,
            rec.description.split()[0] if rec.description else rec.id,
            rec.id.split(".")[0],
        }
        for k in keys:
            if k:
                seqs[k] = seq
    return seqs


def _lookup_external_sequence(rec, fasta_seqs: Dict[str, str]) -> Optional[str]:
    if not fasta_seqs:
        return None
    keys = [
        rec.id,
        getattr(rec, "name", ""),
        rec.description.split()[0] if getattr(rec, "description", "") else "",
        rec.id.split(".")[0],
    ]
    for acc in rec.annotations.get("accessions", []) or []:
        keys.extend([acc, str(acc).split(".")[0]])
    for k in keys:
        if k and k in fasta_seqs:
            return fasta_seqs[k]
    return None


def parse_genbank(
    genbank_path: str,
    fasta_seqs: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, int], Dict[str, List[AnnFeature]], Dict[str, List[int]], List[str]]:
    seqs: Dict[str, str] = {}
    seq_lens: Dict[str, int] = {}
    features_by_seq: Dict[str, List[AnnFeature]] = defaultdict(list)
    transitions_by_seq: Dict[str, List[int]] = defaultdict(list)
    missing_sequence_ids: List[str] = []

    fasta_seqs = fasta_seqs or {}

    for rec in SeqIO.parse(genbank_path, "genbank"):
        seq_id = rec.id
        seq_text: Optional[str] = None
        try:
            seq_text = str(rec.seq).upper()
        except (UndefinedSequenceError, ValueError, AttributeError):
            seq_text = None

        if not seq_text:
            seq_text = _lookup_external_sequence(rec, fasta_seqs)

        tmp_feats: List[AnnFeature] = []
        inferred_len = 0
        for feat in rec.features:
            if feat.location is None:
                continue
            try:
                start = int(feat.location.start)
                end = int(feat.location.end)
            except Exception:
                continue
            if end <= start:
                continue
            inferred_len = max(inferred_len, end)
            q = feat.qualifiers or {}
            gene = ";".join(q.get("gene", []))
            locus_tag = ";".join(q.get("locus_tag", []))
            product = ";".join(q.get("product", []))
            note = ";".join(q.get("note", []))
            text = " | ".join([feat.type, gene, locus_tag, product, note, _safe_join_qualifiers(q)])
            class_name = classify_feature(feat.type, text)
            label = " | ".join(x for x in [feat.type, gene, locus_tag, product] if x)
            tmp_feats.append(
                AnnFeature(
                    seq_id=seq_id,
                    start=start,
                    end=end,
                    strand=int(feat.location.strand or 0),
                    feature_type=feat.type,
                    gene=gene,
                    locus_tag=locus_tag,
                    product=product,
                    note=note,
                    label=label,
                    class_name=class_name,
                )
            )

        if seq_text:
            seqs[seq_id] = seq_text
            seq_lens[seq_id] = len(seq_text)
        else:
            seqs[seq_id] = ""
            seq_lens[seq_id] = inferred_len
            missing_sequence_ids.append(seq_id)

        tmp_feats.sort(key=lambda x: (x.start, x.end, x.feature_type))
        features_by_seq[seq_id] = tmp_feats

        prev: Optional[AnnFeature] = None
        for cur in tmp_feats:
            if prev is not None and prev.class_name != cur.class_name:
                transitions_by_seq[seq_id].append(prev.end)
                transitions_by_seq[seq_id].append(cur.start)
            prev = cur
        transitions_by_seq[seq_id] = sorted(set(transitions_by_seq[seq_id]))

    return seqs, seq_lens, features_by_seq, transitions_by_seq, missing_sequence_ids


def load_gi_intervals(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            clean["gi_start"] = int(clean["gi_start"])
            clean["gi_end"] = int(clean["gi_end"])
            rows.append(clean)
    return rows


def is_low_complexity(s: str) -> bool:
    if not s:
        return True
    if any(p.match(s) for p in LOW_COMPLEXITY_PATTERNS):
        return True
    counts = {b: s.count(b) for b in "ATCG"}
    total = len(s)
    probs = [c / total for c in counts.values() if c > 0]
    entropy = -sum(p * math.log2(p) for p in probs)
    max_frac = max(counts.values()) / total
    return entropy < 1.2 or max_frac >= 0.8


def repeat_identity_threshold(k: int, args) -> float:
    if k <= 11:
        return args.repeat_identity_10_11
    if k <= 15:
        return args.repeat_identity_12_15
    if k <= 20:
        return args.repeat_identity_16_20
    return args.repeat_identity_21_30


def _block_starts(k: int, seed_len: int, blocks: int) -> List[int]:
    if blocks <= 1 or seed_len >= k:
        return [0]
    upper = k - seed_len
    starts = []
    for b in range(blocks):
        s = int(round(b * upper / (blocks - 1)))
        if s not in starts:
            starts.append(s)
    return starts


def _hamming_matches(a: str, b: str) -> int:
    return sum(x == y for x, y in zip(a, b))


def _consensus_repeat(a: str, b: str) -> str:
    out = []
    for x, y in zip(a, b):
        out.append(x if x == y else x.lower())
    return "".join(out)


def find_direct_repeat_hits_asymmetric(
    seq: str,
    left_boundary: int,
    right_boundary: int,
    left_flank_bp: int,
    right_flank_bp: int,
    min_len: int,
    max_len: int,
    max_hits: int,
    args,
) -> List[RepeatHit]:
    n = len(seq)
    l0 = max(0, left_boundary - left_flank_bp)
    l1 = min(n, left_boundary + left_flank_bp)
    r0 = max(0, right_boundary - right_flank_bp)
    r1 = min(n, right_boundary + right_flank_bp)
    if l1 - l0 < min_len or r1 - r0 < min_len:
        return []

    hits_by_key: Dict[Tuple[int, int, int, int], RepeatHit] = {}

    for k in range(max_len, min_len - 1, -1):
        min_id = repeat_identity_threshold(k, args)
        max_mismatches = int(math.floor((1.0 - min_id) * k + 1e-9))
        blocks = max_mismatches + 1
        seed_len = max(4, k // blocks)
        seed_positions = _block_starts(k, seed_len, blocks)

        left_index: Dict[Tuple[int, str], List[Tuple[int, str]]] = defaultdict(list)
        for i in range(l0, l1 - k + 1):
            left_sub = seq[i:i + k]
            if set(left_sub) - set("ATCG"):
                continue
            if is_low_complexity(left_sub):
                continue
            for offset in seed_positions:
                seed = left_sub[offset:offset + seed_len]
                left_index[(offset, seed)].append((i, left_sub))

        if not left_index:
            continue

        for j in range(r0, r1 - k + 1):
            right_sub = seq[j:j + k]
            if set(right_sub) - set("ATCG"):
                continue
            if is_low_complexity(right_sub):
                continue

            seen_left_positions = set()
            for offset in seed_positions:
                seed = right_sub[offset:offset + seed_len]
                candidates = left_index.get((offset, seed), [])
                for i, left_sub in candidates:
                    if i in seen_left_positions:
                        continue
                    seen_left_positions.add(i)
                    matches = _hamming_matches(left_sub, right_sub)
                    mismatches = k - matches
                    if mismatches > max_mismatches:
                        continue
                    identity = matches / float(k)
                    inner_left = i + k
                    inner_right = j
                    if inner_right <= inner_left:
                        continue

                    dist_penalty = abs(inner_left - left_boundary) + abs(inner_right - right_boundary)
                    score = 4.0 * k + 20.0 * identity - 0.8 * mismatches - 0.02 * dist_penalty
                    key = (i, i + k, j, j + k)
                    hit = RepeatHit(
                        left_start=i,
                        left_end=i + k,
                        right_start=j,
                        right_end=j + k,
                        repeat_seq_left=left_sub,
                        repeat_seq_right=right_sub,
                        consensus_seq=_consensus_repeat(left_sub, right_sub),
                        repeat_len=k,
                        matches=matches,
                        mismatches=mismatches,
                        identity=identity,
                        score=score,
                    )
                    prev = hits_by_key.get(key)
                    if prev is None or hit.score > prev.score:
                        hits_by_key[key] = hit

    hits = sorted(
        hits_by_key.values(),
        key=lambda h: (-h.score, -h.repeat_len, -h.identity, abs((h.left_end - left_boundary)) + abs((h.right_start - right_boundary))),
    )

    deduped: List[RepeatHit] = []
    for hit in hits:
        keep = True
        for prev in deduped:
            if abs(hit.left_end - prev.left_end) <= 3 and abs(hit.right_start - prev.right_start) <= 3:
                keep = False
                break
        if keep:
            deduped.append(hit)
        if len(deduped) >= max_hits:
            break
    return deduped


def find_direct_repeat_hits(
    seq: str,
    left_boundary: int,
    right_boundary: int,
    flank_bp: int,
    min_len: int,
    max_len: int,
    max_hits: int,
    args,
) -> List[RepeatHit]:
    return find_direct_repeat_hits_asymmetric(
        seq=seq,
        left_boundary=left_boundary,
        right_boundary=right_boundary,
        left_flank_bp=flank_bp,
        right_flank_bp=flank_bp,
        min_len=min_len,
        max_len=max_len,
        max_hits=max_hits,
        args=args,
    )


def _coarse_candidate(boundary: int) -> Candidate:
    return Candidate(pos=boundary, method="coarse", score=0.0, distance_bp=0, feature_label="", evidence="original prediction")


def build_annotation_candidates_for_side(
    boundary: int,
    side: str,
    seq_len: int,
    features: List[AnnFeature],
    transitions: List[int],
    search_radius_bp: int,
    max_shift_bp: int,
    weights: dict,
    trna_mode: str,
    integrase_mode: str,
    args,
) -> List[Candidate]:
    assert side in {"left", "right"}
    out: List[Candidate] = [_coarse_candidate(boundary)]

    nearby_integrase = False
    for feat in features:
        if feat.class_name == "integrase":
            if feat.end >= boundary - args.integrase_override_radius_bp and feat.start <= boundary + args.integrase_override_radius_bp:
                nearby_integrase = True
                break

    def add_candidate(pos: int, method: str, base_weight: float, label: str = "", evidence: str = ""):
        if pos < 0 or pos > seq_len:
            return
        dist = abs(pos - boundary)
        if dist > search_radius_bp or dist > max_shift_bp:
            return
        score = base_weight - dist / 250.0
        if side == "left" and pos >= boundary:
            score += 0.35
        if side == "right" and pos <= boundary:
            score += 0.35
        score += METHOD_PRIORITY.get(method, 0) * 0.01
        out.append(Candidate(pos=pos, method=method, score=score, distance_bp=dist, feature_label=label, evidence=evidence))

    for feat in features:
        if feat.end < boundary - search_radius_bp or feat.start > boundary + search_radius_bp:
            continue

        generic_weight = weights["generic"]
        if is_hypothetical_label(feat.label):
            generic_weight -= args.generic_hypothetical_penalty
        elif is_weak_generic_label(feat.label):
            generic_weight -= args.generic_weak_gene_penalty
        if nearby_integrase and feat.class_name == "annotated_feature":
            generic_weight -= args.generic_penalty_when_integrase_present
        add_candidate(feat.start, "generic_feature_boundary", generic_weight, feat.label, f"{feat.class_name}:start")
        add_candidate(feat.end, "generic_feature_boundary", generic_weight, feat.label, f"{feat.class_name}:end")

        if feat.class_name == "integrase":
            if integrase_mode in {"inside", "both"}:
                pos = feat.start if side == "left" else feat.end
                add_candidate(pos, "integrase_inside", weights["mobile"] + args.integrase_inside_bonus, feat.label, "integrase:inside:preferred")
            if integrase_mode in {"outside", "both"}:
                pos = feat.end if side == "left" else feat.start
                penalty = 0.5 if integrase_mode == "both" else 0.0
                add_candidate(pos, "integrase_outside", weights["mobile"] - penalty, feat.label, "integrase:outside:secondary")
        elif feat.class_name == "mobile":
            if is_mobile_blacklisted(feat.label):
                continue
            add_candidate(feat.start, "mobile_gene", weights["mobile"], feat.label, "mobile:start")
            add_candidate(feat.end, "mobile_gene", weights["mobile"], feat.label, "mobile:end")
        elif feat.class_name == "tRNA":
            if trna_mode in {"outside", "both"}:
                pos = feat.end if side == "left" else feat.start
                add_candidate(pos, "tRNA", weights["trna"], feat.label, f"tRNA:{trna_mode}:preferred")
            if trna_mode in {"inside", "both"}:
                pos = feat.start if side == "left" else feat.end
                penalty = 0.5 if trna_mode == "both" else 0.0
                add_candidate(pos, "tRNA", weights["trna"] - penalty, feat.label, f"tRNA:{trna_mode}:secondary")
        elif feat.class_name == "repeat_region":
            add_candidate(feat.start, "repeat_region", weights["transition"], feat.label, "repeat_region:start")
            add_candidate(feat.end, "repeat_region", weights["transition"], feat.label, "repeat_region:end")

    for pos in transitions:
        add_candidate(pos, "feature_transition", weights["transition"], "annotation_transition", "class-change boundary")

    out.sort(key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos))
    return out


def build_repeat_candidates_for_side(
    boundary: int,
    side: str,
    repeat_hits: List[RepeatHit],
    search_radius_bp: int,
    max_shift_bp: int,
    repeat_weight: float,
    repeat_mode: str,
) -> List[Candidate]:
    out: List[Candidate] = []

    def add_repeat_candidate(pos: int, method: str, hit: RepeatHit, mode: str):
        dist = abs(pos - boundary)
        if dist > search_radius_bp or dist > max_shift_bp:
            return
        score = (
            repeat_weight
            + 0.20 * hit.repeat_len
            + 4.0 * hit.identity
            - 0.03 * dist
            - 0.20 * hit.mismatches
            + METHOD_PRIORITY.get(method, 0) * 0.01
        )
        evidence = (
            f"repeat_mode={mode}; len={hit.repeat_len}; identity={hit.identity:.3f}; mismatches={hit.mismatches}; "
            f"left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}"
        )
        out.append(
            Candidate(
                pos=pos,
                method=method,
                score=score,
                distance_bp=dist,
                feature_label=hit.consensus_seq,
                evidence=evidence,
            )
        )

    for hit in repeat_hits:
        if repeat_mode in {"both", "inner_only"}:
            if side == "left":
                add_repeat_candidate(hit.left_end, "direct_repeat_inner", hit, "inner")
            else:
                add_repeat_candidate(hit.right_start, "direct_repeat_inner", hit, "inner")
        if repeat_mode in {"both", "outer_only"}:
            if side == "left":
                add_repeat_candidate(hit.left_start, "direct_repeat_outer", hit, "outer")
            else:
                add_repeat_candidate(hit.right_end, "direct_repeat_outer", hit, "outer")

    out.sort(key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos))
    return out


def pair_category(left_method: str, right_method: str) -> str:
    if left_method.startswith("integrase_") and right_method.startswith("integrase_"):
        return "integrase_pair"
    if left_method == "mobile_gene" and right_method == "mobile_gene":
        return "mobile_pair"
    if {left_method, right_method} == {"mobile_gene", "tRNA"}:
        return "mobile_trna_pair"
    return "default"


def _best_annotation_pair(left_candidates: List[Candidate], right_candidates: List[Candidate], min_refined_len_bp: int):
    best_pair = None
    best_score = None
    best_method = "coarse"
    for lc in left_candidates[:25]:
        for rc in right_candidates[:25]:
            if rc.pos <= lc.pos:
                continue
            if rc.pos - lc.pos < min_refined_len_bp:
                continue
            cat = pair_category(lc.method, rc.method)
            pair_score = lc.score + rc.score + PAIR_PRIORITY_BONUS[cat]
            if best_score is None or pair_score > best_score:
                best_score = pair_score
                best_pair = (lc, rc)
                best_method = cat if cat != "default" else f"{lc.method}+{rc.method}"
    return best_pair, best_method, (best_score if best_score is not None else float("-inf"))


def _annotation_support(pos: int, candidates: List[Candidate], radius_bp: int, cap: float) -> float:
    best = 0.0
    for c in candidates:
        if c.method == "coarse" or c.method.startswith("direct_repeat"):
            continue
        d = abs(c.pos - pos)
        if d > radius_bp:
            continue
        decay = max(0.2, 1.0 - d / float(max(1, radius_bp)))
        best = max(best, max(0.0, c.score) * decay)
    return min(best, cap)


def _repeat_pair_options_from_hit(hit: RepeatHit, repeat_mode: str):
    options = []
    if repeat_mode in {"both", "inner_only"}:
        options.append((hit.left_end, hit.right_start, "direct_repeat_inner", "direct_repeat_inner", "direct_repeat_inner_pair"))
    if repeat_mode in {"both", "outer_only"}:
        options.append((hit.left_start, hit.right_end, "direct_repeat_outer", "direct_repeat_outer", "direct_repeat_outer_pair"))
    return options


def infer_repeat_confidence_mode(row: dict, args) -> Tuple[str, bool, int]:
    n_windows = int(float(row.get("n_windows", 0) or 0))
    mean_raw = float(row.get("mean_raw_probability", 0.0) or 0.0)
    peak_raw = float(row.get("peak_raw_probability", 0.0) or 0.0)

    if n_windows <= 1 and mean_raw < args.single_window_repeat_max_mean_raw:
        return "single_window_blocked", False, 0
    if n_windows >= args.repeat_min_windows and (mean_raw >= args.repeat_min_mean_raw_prob or peak_raw >= args.repeat_min_peak_raw_prob):
        return "high_conf", True, args.max_shift_bp
    return "low_conf_limited", True, args.repeat_max_shift_if_lowconf_bp


def _choose_repeat_pair(
    repeat_hits: List[RepeatHit],
    coarse_left: int,
    coarse_right: int,
    coarse_len: int,
    min_refined_len_bp: int,
    effective_max_shift_bp: int,
    repeat_mode: str,
    left_annotation_candidates: List[Candidate],
    right_annotation_candidates: List[Candidate],
    support_radius_bp: int,
    support_cap: float,
    args,
):
    best = None
    best_score = None
    for hit in repeat_hits:
        for left_pos, right_pos, left_method, right_method, refine_method in _repeat_pair_options_from_hit(hit, repeat_mode):
            if right_pos <= left_pos:
                continue
            if right_pos - left_pos < min_refined_len_bp:
                continue
            if abs(left_pos - coarse_left) > effective_max_shift_bp:
                continue
            if abs(right_pos - coarse_right) > effective_max_shift_bp:
                continue

            left_support = _annotation_support(left_pos, left_annotation_candidates, support_radius_bp, support_cap)
            right_support = _annotation_support(right_pos, right_annotation_candidates, support_radius_bp, support_cap)
            if max(left_support, right_support) < args.repeat_support_min_one_side:
                continue
            if left_support + right_support < args.repeat_support_min_total:
                continue

            refined_len = right_pos - left_pos
            length_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
            move_penalty = args.repeat_move_penalty * (abs(left_pos - coarse_left) + abs(right_pos - coarse_right))
            pair_score = hit.score + left_support + right_support - move_penalty - args.length_prior_weight * length_dev

            left_cand = Candidate(
                pos=left_pos,
                method=left_method,
                score=pair_score / 2.0,
                distance_bp=abs(left_pos - coarse_left),
                feature_label=hit.consensus_seq,
                evidence=(
                    f"repeat_pair; mode={refine_method}; len={hit.repeat_len}; identity={hit.identity:.3f}; "
                    f"mismatches={hit.mismatches}; left_repeat={hit.left_start}-{hit.left_end}; "
                    f"right_repeat={hit.right_start}-{hit.right_end}; left_support={left_support:.3f}; "
                    f"right_support={right_support:.3f}; refined_len={refined_len}; coarse_len={coarse_len}; len_dev={length_dev:.3f}"
                ),
            )
            right_cand = Candidate(
                pos=right_pos,
                method=right_method,
                score=pair_score / 2.0,
                distance_bp=abs(right_pos - coarse_right),
                feature_label=hit.consensus_seq,
                evidence=(
                    f"repeat_pair; mode={refine_method}; len={hit.repeat_len}; identity={hit.identity:.3f}; "
                    f"mismatches={hit.mismatches}; left_repeat={hit.left_start}-{hit.left_end}; "
                    f"right_repeat={hit.right_start}-{hit.right_end}; left_support={left_support:.3f}; "
                    f"right_support={right_support:.3f}; refined_len={refined_len}; coarse_len={coarse_len}; len_dev={length_dev:.3f}"
                ),
            )

            if best_score is None or pair_score > best_score:
                best_score = pair_score
                best = (left_cand, right_cand, refine_method, hit, pair_score)
    return best


def _support_score_for_method(pos: int, candidates: List[Candidate], method_prefixes: Tuple[str, ...], radius_bp: int) -> float:
    best = 0.0
    for c in candidates:
        if not c.method.startswith(method_prefixes):
            continue
        d = abs(c.pos - pos)
        if d > radius_bp:
            continue
        decay = max(0.2, 1.0 - d / float(max(1, radius_bp)))
        best = max(best, max(0.0, c.score) * decay)
    return best


def _find_boundary_integrases(features: List[AnnFeature], coarse_left: int, coarse_right: int, radius_bp: int) -> Tuple[List[AnnFeature], List[AnnFeature]]:
    left_feats = []
    right_feats = []
    for feat in features:
        if feat.class_name != "integrase":
            continue
        if abs(feat.start - coarse_left) <= radius_bp or abs(feat.end - coarse_left) <= radius_bp:
            left_feats.append(feat)
        if abs(feat.start - coarse_right) <= radius_bp or abs(feat.end - coarse_right) <= radius_bp:
            right_feats.append(feat)
    return left_feats, right_feats


def choose_integrase_guided_att_pair(
    seq: str,
    features: List[AnnFeature],
    coarse_left: int,
    coarse_right: int,
    coarse_len: int,
    min_refined_len_bp: int,
    left_annotation_candidates: List[Candidate],
    right_annotation_candidates: List[Candidate],
    args,
):
    if not seq or not args.enable_integrase_guided_att:
        return None

    best = None
    best_score = None
    left_ints, right_ints = _find_boundary_integrases(features, coarse_left, coarse_right, args.integrase_template_radius_bp)

    for feat in left_ints:
        anchor_left = feat.start if args.integrase_mode in {"inside", "both"} else feat.end
        hits = find_direct_repeat_hits_asymmetric(
            seq=seq,
            left_boundary=anchor_left,
            right_boundary=coarse_right,
            left_flank_bp=args.integrase_att_flank_bp,
            right_flank_bp=args.att_search_flank_bp,
            min_len=args.repeat_min_len,
            max_len=args.repeat_max_len,
            max_hits=max(4, args.max_repeat_hits),
            args=args,
        )
        for hit in hits:
            options = _repeat_pair_options_from_hit(hit, args.repeat_mode)
            for left_pos, right_pos, _, _, _ in options:
                if right_pos <= left_pos or right_pos - left_pos < min_refined_len_bp:
                    continue
                if abs(left_pos - coarse_left) > args.max_shift_bp or abs(right_pos - coarse_right) > args.max_shift_bp:
                    continue
                if left_pos > feat.start:
                    continue  # keep integrase inside on the left
                refined_len = right_pos - left_pos
                len_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
                right_trna_support = _support_score_for_method(right_pos, right_annotation_candidates, ("tRNA",), args.repeat_support_radius_bp)
                right_transition_support = _support_score_for_method(right_pos, right_annotation_candidates, ("feature_transition",), args.repeat_support_radius_bp)
                support_total = right_trna_support + right_transition_support
                if hit.identity < args.template_min_identity or hit.repeat_len < args.template_min_repeat_len:
                    continue
                if support_total < args.template_support_min_total:
                    continue
                dist_to_integrase = abs(left_pos - feat.start)
                pair_score = (
                    hit.score
                    + args.integrase_att_bonus
                    + args.trna_att_bonus * min(1.0, right_trna_support / max(1.0, args.trna_weight))
                    + 0.5 * right_transition_support
                    + 0.35 * support_total
                    - 0.015 * dist_to_integrase
                    - args.template_length_prior_weight * len_dev
                )
                lc = Candidate(
                    pos=left_pos,
                    method="integrase_guided_att_left",
                    score=pair_score / 2.0,
                    distance_bp=abs(left_pos - coarse_left),
                    feature_label=feat.label,
                    evidence=(
                        f"integrase_guided_att:left; integrase={feat.label}; integrase_pos={feat.start}-{feat.end}; "
                        f"att_len={hit.repeat_len}; identity={hit.identity:.3f}; right_support={support_total:.3f}; "
                        f"left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}"
                    ),
                )
                rc = Candidate(
                    pos=right_pos,
                    method="integrase_guided_att_right",
                    score=pair_score / 2.0,
                    distance_bp=abs(right_pos - coarse_right),
                    feature_label=hit.consensus_seq,
                    evidence=(
                        f"integrase_guided_att:right; repeat={hit.consensus_seq}; len={hit.repeat_len}; identity={hit.identity:.3f}; "
                        f"right_trna_support={right_trna_support:.3f}; right_transition_support={right_transition_support:.3f}"
                    ),
                )
                if best_score is None or pair_score > best_score:
                    best_score = pair_score
                    best = (lc, rc, "integrase_guided_att_pair", hit, pair_score)

    for feat in right_ints:
        anchor_right = feat.end if args.integrase_mode in {"inside", "both"} else feat.start
        hits = find_direct_repeat_hits_asymmetric(
            seq=seq,
            left_boundary=coarse_left,
            right_boundary=anchor_right,
            left_flank_bp=args.att_search_flank_bp,
            right_flank_bp=args.integrase_att_flank_bp,
            min_len=args.repeat_min_len,
            max_len=args.repeat_max_len,
            max_hits=max(4, args.max_repeat_hits),
            args=args,
        )
        for hit in hits:
            options = _repeat_pair_options_from_hit(hit, args.repeat_mode)
            for left_pos, right_pos, _, _, _ in options:
                if right_pos <= left_pos or right_pos - left_pos < min_refined_len_bp:
                    continue
                if abs(left_pos - coarse_left) > args.max_shift_bp or abs(right_pos - coarse_right) > args.max_shift_bp:
                    continue
                if right_pos < feat.end:
                    continue  # keep integrase inside on the right
                refined_len = right_pos - left_pos
                len_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
                left_trna_support = _support_score_for_method(left_pos, left_annotation_candidates, ("tRNA",), args.repeat_support_radius_bp)
                left_transition_support = _support_score_for_method(left_pos, left_annotation_candidates, ("feature_transition",), args.repeat_support_radius_bp)
                support_total = left_trna_support + left_transition_support
                if hit.identity < args.template_min_identity or hit.repeat_len < args.template_min_repeat_len:
                    continue
                if support_total < args.template_support_min_total:
                    continue
                dist_to_integrase = abs(right_pos - feat.end)
                pair_score = (
                    hit.score
                    + args.integrase_att_bonus
                    + args.trna_att_bonus * min(1.0, left_trna_support / max(1.0, args.trna_weight))
                    + 0.5 * left_transition_support
                    + 0.35 * support_total
                    - 0.015 * dist_to_integrase
                    - args.template_length_prior_weight * len_dev
                )
                lc = Candidate(
                    pos=left_pos,
                    method="integrase_guided_att_left",
                    score=pair_score / 2.0,
                    distance_bp=abs(left_pos - coarse_left),
                    feature_label=hit.consensus_seq,
                    evidence=(
                        f"integrase_guided_att:left; repeat={hit.consensus_seq}; len={hit.repeat_len}; identity={hit.identity:.3f}; "
                        f"left_trna_support={left_trna_support:.3f}; left_transition_support={left_transition_support:.3f}"
                    ),
                )
                rc = Candidate(
                    pos=right_pos,
                    method="integrase_guided_att_right",
                    score=pair_score / 2.0,
                    distance_bp=abs(right_pos - coarse_right),
                    feature_label=feat.label,
                    evidence=(
                        f"integrase_guided_att:right; integrase={feat.label}; integrase_pos={feat.start}-{feat.end}; "
                        f"att_len={hit.repeat_len}; identity={hit.identity:.3f}; left_support={support_total:.3f}; "
                        f"left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}"
                    ),
                )
                if best_score is None or pair_score > best_score:
                    best_score = pair_score
                    best = (lc, rc, "integrase_guided_att_pair", hit, pair_score)

    return best


def is_strong_boundary_method(method: str) -> bool:
    return (
        method.startswith("integrase_")
        or method.startswith("integrase_guided_att")
        or method.startswith("direct_repeat")
        or method in {"tRNA", "feature_transition"}
    )


def is_weak_generic_candidate(c: Candidate) -> bool:
    if c.method != "generic_feature_boundary":
        return False
    return is_weak_generic_label(c.feature_label)


def apply_weak_generic_fallback(
    left_c: Candidate,
    right_c: Candidate,
    coarse_left: int,
    coarse_right: int,
) -> Tuple[Candidate, Candidate, str]:
    changed = False
    if is_strong_boundary_method(left_c.method) and is_weak_generic_candidate(right_c):
        right_c = Candidate(coarse_right, "coarse", 0.0, 0, "", "fallback_from_weak_generic_right")
        changed = True
    if is_strong_boundary_method(right_c.method) and is_weak_generic_candidate(left_c):
        left_c = Candidate(coarse_left, "coarse", 0.0, 0, "", "fallback_from_weak_generic_left")
        changed = True
    suffix = "+coarse_fallback" if changed else ""
    return left_c, right_c, suffix


def should_freeze_single_window_blocked(
    repeat_confidence_mode: str,
    template_best,
    ann_pair,
) -> bool:
    if repeat_confidence_mode != "single_window_blocked":
        return False
    if template_best is not None:
        return False
    if ann_pair is None:
        return True
    left_c, right_c = ann_pair
    strong_left = is_strong_boundary_method(left_c.method)
    strong_right = is_strong_boundary_method(right_c.method)
    return not (strong_left or strong_right)


def choose_refined_pair(
    row: dict,
    seq: str,
    features: List[AnnFeature],
    left_annotation_candidates: List[Candidate],
    right_annotation_candidates: List[Candidate],
    repeat_hits: List[RepeatHit],
    coarse_left: int,
    coarse_right: int,
    min_refined_len_bp: int,
    repeat_mode: str,
    repeat_support_radius_bp: int,
    repeat_support_cap: float,
    args,
):
    coarse_len = coarse_right - coarse_left
    repeat_confidence_mode, repeat_allowed, effective_max_shift_bp = infer_repeat_confidence_mode(row, args)

    template_best = choose_integrase_guided_att_pair(
        seq=seq,
        features=features,
        coarse_left=coarse_left,
        coarse_right=coarse_right,
        coarse_len=coarse_len,
        min_refined_len_bp=min_refined_len_bp,
        left_annotation_candidates=left_annotation_candidates,
        right_annotation_candidates=right_annotation_candidates,
        args=args,
    )
    if template_best is not None:
        left_c, right_c, method, chosen_hit, score = template_best
        left_c, right_c, suffix = apply_weak_generic_fallback(left_c, right_c, coarse_left, coarse_right)
        if suffix:
            method = f"{method}{suffix}"
        return left_c, right_c, method, chosen_hit, "template_locked", score, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)

    repeat_best = None
    if repeat_allowed:
        repeat_best = _choose_repeat_pair(
            repeat_hits=repeat_hits,
            coarse_left=coarse_left,
            coarse_right=coarse_right,
            coarse_len=coarse_len,
            min_refined_len_bp=min_refined_len_bp,
            effective_max_shift_bp=effective_max_shift_bp,
            repeat_mode=repeat_mode,
            left_annotation_candidates=left_annotation_candidates,
            right_annotation_candidates=right_annotation_candidates,
            support_radius_bp=repeat_support_radius_bp,
            support_cap=repeat_support_cap,
            args=args,
        )

    ann_pair, ann_method, ann_score = _best_annotation_pair(left_annotation_candidates, right_annotation_candidates, min_refined_len_bp)

    if should_freeze_single_window_blocked(repeat_confidence_mode, template_best, ann_pair):
        return (
            _coarse_candidate(coarse_left),
            _coarse_candidate(coarse_right),
            "single_window_frozen",
            None,
            "coarse_frozen",
            0.0,
            repeat_confidence_mode,
            effective_max_shift_bp,
            int(repeat_allowed),
        )

    candidates = []
    if template_best is not None:
        candidates.append(("template", template_best[4], template_best))
    if repeat_best is not None:
        candidates.append(("repeat", repeat_best[4], repeat_best))
    if ann_pair is not None:
        candidates.append(("annotation_only", ann_score, (ann_pair[0], ann_pair[1], ann_method, None, ann_score)))

    if candidates:
        source, score, choice = max(candidates, key=lambda x: x[1])
        left_c, right_c, method, chosen_hit, _ = choice
        left_c, right_c, suffix = apply_weak_generic_fallback(left_c, right_c, coarse_left, coarse_right)
        if suffix:
            method = f"{method}{suffix}"
        return left_c, right_c, method, chosen_hit, source, score, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)

    return (
        _coarse_candidate(coarse_left),
        _coarse_candidate(coarse_right),
        "coarse_fallback",
        None,
        "coarse",
        0.0,
        repeat_confidence_mode,
        effective_max_shift_bp,
        int(repeat_allowed),
    )


def main():
    args = parse_args()

    gi_rows = load_gi_intervals(args.gi_tsv)
    fasta_seqs = load_fasta_sequences(args.fasta)
    seqs, seq_lens, features_by_seq, transitions_by_seq, missing_sequence_ids = parse_genbank(args.genbank, fasta_seqs)

    if missing_sequence_ids:
        print(
            f"[WARN] {len(missing_sequence_ids)} record(s) in GenBank have undefined sequence. "
            f"Direct-repeat refinement will be disabled for those records unless --fasta is provided."
        )

    weights = {
        "generic": args.generic_boundary_weight,
        "transition": args.transition_weight,
        "trna": args.trna_weight,
        "mobile": args.mobile_weight,
        "repeat": args.repeat_weight,
    }

    refined_rows = []
    report_rows = []

    for idx, row in enumerate(gi_rows, start=1):
        seq_id = row["seq_id"]
        if seq_id not in seqs:
            raise KeyError(f"seq_id {seq_id} from GI TSV not found in GenBank")

        seq = seqs.get(seq_id, "")
        seq_len = seq_lens.get(seq_id, len(seq))
        if seq_len <= 0:
            raise ValueError(
                f"Could not determine sequence length for {seq_id}. Please provide --fasta with the real genome sequence."
            )

        coarse_left = int(row["gi_start"])
        coarse_right = int(row["gi_end"])
        feats = features_by_seq.get(seq_id, [])
        transitions = transitions_by_seq.get(seq_id, [])

        repeat_hits: List[RepeatHit] = []
        if seq:
            repeat_hits = find_direct_repeat_hits(
                seq=seq,
                left_boundary=coarse_left,
                right_boundary=coarse_right,
                flank_bp=args.direct_repeat_flank_bp,
                min_len=args.repeat_min_len,
                max_len=args.repeat_max_len,
                max_hits=args.max_repeat_hits,
                args=args,
            )

        left_annotation_candidates = build_annotation_candidates_for_side(
            boundary=coarse_left,
            side="left",
            seq_len=seq_len,
            features=feats,
            transitions=transitions,
            search_radius_bp=args.search_radius_bp,
            max_shift_bp=args.max_shift_bp,
            weights=weights,
            trna_mode=args.trna_mode,
            integrase_mode=args.integrase_mode,
            args=args,
        )
        right_annotation_candidates = build_annotation_candidates_for_side(
            boundary=coarse_right,
            side="right",
            seq_len=seq_len,
            features=feats,
            transitions=transitions,
            search_radius_bp=args.search_radius_bp,
            max_shift_bp=args.max_shift_bp,
            weights=weights,
            trna_mode=args.trna_mode,
            integrase_mode=args.integrase_mode,
            args=args,
        )

        left_repeat_candidates = build_repeat_candidates_for_side(
            boundary=coarse_left,
            side="left",
            repeat_hits=repeat_hits,
            search_radius_bp=args.search_radius_bp,
            max_shift_bp=args.max_shift_bp,
            repeat_weight=args.repeat_weight,
            repeat_mode=args.repeat_mode,
        )
        right_repeat_candidates = build_repeat_candidates_for_side(
            boundary=coarse_right,
            side="right",
            repeat_hits=repeat_hits,
            search_radius_bp=args.search_radius_bp,
            max_shift_bp=args.max_shift_bp,
            repeat_weight=args.repeat_weight,
            repeat_mode=args.repeat_mode,
        )

        (
            best_left,
            best_right,
            refine_method,
            chosen_repeat_hit,
            selection_source,
            selection_score,
            repeat_confidence_mode,
            repeat_effective_max_shift_bp,
            repeat_allowed,
        ) = choose_refined_pair(
            row=row,
            seq=seq,
            features=feats,
            left_annotation_candidates=left_annotation_candidates,
            right_annotation_candidates=right_annotation_candidates,
            repeat_hits=repeat_hits,
            coarse_left=coarse_left,
            coarse_right=coarse_right,
            min_refined_len_bp=args.min_refined_len_bp,
            repeat_mode=args.repeat_mode,
            repeat_support_radius_bp=args.repeat_support_radius_bp,
            repeat_support_cap=args.repeat_support_cap,
            args=args,
        )

        refined_left = best_left.pos
        refined_right = best_right.pos
        coarse_len = coarse_right - coarse_left
        refined_len = refined_right - refined_left

        top_repeat = chosen_repeat_hit if chosen_repeat_hit is not None else (repeat_hits[0] if repeat_hits else None)
        repeat_selected = int(chosen_repeat_hit is not None and selection_source in {"repeat", "template"})

        out = dict(row)
        out.update(
            {
                "island_index": idx,
                "coarse_gi_start": coarse_left,
                "coarse_gi_end": coarse_right,
                "refined_gi_start": refined_left,
                "refined_gi_end": refined_right,
                "coarse_len_bp": coarse_len,
                "refined_len_bp": refined_len,
                "left_shift_bp": refined_left - coarse_left,
                "right_shift_bp": refined_right - coarse_right,
                "refine_method": refine_method,
                "selection_source": selection_source,
                "selection_score": f"{selection_score:.4f}",
                "repeat_confidence_mode": repeat_confidence_mode,
                "repeat_effective_max_shift_bp": repeat_effective_max_shift_bp,
                "left_anchor_method": best_left.method,
                "left_anchor_distance_bp": best_left.distance_bp,
                "left_anchor_feature": best_left.feature_label,
                "left_anchor_evidence": best_left.evidence,
                "right_anchor_method": best_right.method,
                "right_anchor_distance_bp": best_right.distance_bp,
                "right_anchor_feature": best_right.feature_label,
                "right_anchor_evidence": best_right.evidence,
                "repeat_selected": repeat_selected,
                "repeat_allowed": repeat_allowed,
                "repeat_mode_setting": args.repeat_mode,
                "trna_mode_setting": args.trna_mode,
                "integrase_mode_setting": args.integrase_mode,
                "direct_repeat_seq": top_repeat.consensus_seq if top_repeat else "",
                "direct_repeat_len": top_repeat.repeat_len if top_repeat else 0,
                "direct_repeat_identity": f"{top_repeat.identity:.3f}" if top_repeat else "",
                "direct_repeat_matches": top_repeat.matches if top_repeat else 0,
                "direct_repeat_mismatches": top_repeat.mismatches if top_repeat else 0,
                "direct_repeat_left_seq": top_repeat.repeat_seq_left if top_repeat else "",
                "direct_repeat_right_seq": top_repeat.repeat_seq_right if top_repeat else "",
                "direct_repeat_left_start": top_repeat.left_start if top_repeat else "",
                "direct_repeat_left_end": top_repeat.left_end if top_repeat else "",
                "direct_repeat_right_start": top_repeat.right_start if top_repeat else "",
                "direct_repeat_right_end": top_repeat.right_end if top_repeat else "",
            }
        )
        refined_rows.append(out)

        left_report_candidates = sorted(
            left_annotation_candidates + left_repeat_candidates,
            key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos),
        )
        right_report_candidates = sorted(
            right_annotation_candidates + right_repeat_candidates,
            key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos),
        )

        for rank, cand in enumerate(left_report_candidates[:10], start=1):
            report_rows.append(
                {
                    "island_index": idx,
                    "seq_id": seq_id,
                    "side": "left",
                    "rank": rank,
                    "candidate_pos": cand.pos,
                    "candidate_method": cand.method,
                    "score": f"{cand.score:.4f}",
                    "distance_bp": cand.distance_bp,
                    "feature": cand.feature_label,
                    "evidence": cand.evidence,
                    "chosen": int(cand.pos == best_left.pos and cand.method == best_left.method),
                }
            )
        for rank, cand in enumerate(right_report_candidates[:10], start=1):
            report_rows.append(
                {
                    "island_index": idx,
                    "seq_id": seq_id,
                    "side": "right",
                    "rank": rank,
                    "candidate_pos": cand.pos,
                    "candidate_method": cand.method,
                    "score": f"{cand.score:.4f}",
                    "distance_bp": cand.distance_bp,
                    "feature": cand.feature_label,
                    "evidence": cand.evidence,
                    "chosen": int(cand.pos == best_right.pos and cand.method == best_right.method),
                }
            )

    fieldnames = [
        "seq_id",
        "island_index",
        "coarse_gi_start",
        "coarse_gi_end",
        "refined_gi_start",
        "refined_gi_end",
        "coarse_len_bp",
        "refined_len_bp",
        "left_shift_bp",
        "right_shift_bp",
        "refine_method",
        "selection_source",
        "selection_score",
        "repeat_confidence_mode",
        "repeat_effective_max_shift_bp",
        "left_anchor_method",
        "left_anchor_distance_bp",
        "left_anchor_feature",
        "left_anchor_evidence",
        "right_anchor_method",
        "right_anchor_distance_bp",
        "right_anchor_feature",
        "right_anchor_evidence",
        "repeat_selected",
        "repeat_allowed",
        "repeat_mode_setting",
        "trna_mode_setting",
        "integrase_mode_setting",
        "direct_repeat_seq",
        "direct_repeat_len",
        "direct_repeat_identity",
        "direct_repeat_matches",
        "direct_repeat_mismatches",
        "direct_repeat_left_seq",
        "direct_repeat_right_seq",
        "direct_repeat_left_start",
        "direct_repeat_left_end",
        "direct_repeat_right_start",
        "direct_repeat_right_end",
        "mean_raw_probability",
        "mean_smoothed_probability",
        "peak_raw_probability",
        "peak_smoothed_probability",
        "n_windows",
        "core_window_count",
        "flank_window_count",
        "bridge_window_count",
    ]

    out_dir = os.path.dirname(args.out_tsv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in refined_rows:
            w.writerow(row)

    if args.report_tsv:
        rep_fields = [
            "island_index",
            "seq_id",
            "side",
            "rank",
            "candidate_pos",
            "candidate_method",
            "score",
            "distance_bp",
            "feature",
            "evidence",
            "chosen",
        ]
        rep_dir = os.path.dirname(args.report_tsv)
        if rep_dir:
            os.makedirs(rep_dir, exist_ok=True)
        with open(args.report_tsv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rep_fields, delimiter="\t")
            w.writeheader()
            for row in report_rows:
                w.writerow(row)

    print(f"[OK] refined GI intervals saved to: {args.out_tsv}")
    if args.report_tsv:
        print(f"[OK] candidate report saved to: {args.report_tsv}")
    print(
        f"[INFO] integrase-guided template mode={'on' if args.enable_integrase_guided_att else 'off'}; "
        f"search_radius_bp={args.search_radius_bp} max_shift_bp={args.max_shift_bp} "
        f"integrase_mode={args.integrase_mode} trna_mode={args.trna_mode} repeat_mode={args.repeat_mode}"
    )


if __name__ == "__main__":
    main()
