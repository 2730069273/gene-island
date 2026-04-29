#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified GI prediction + boundary refinement script.

Supports:
  1) GenBank-only input (sequence + annotation from GBK/GBFF)
  2) FASTA-only input (sequence-only refinement)
  3) GenBank + FASTA (annotation from GenBank, sequence from FASTA)

Pipeline:
  - load model/config/checkpoint
  - extract genome sequence(s)
  - sliding-window prediction
  - smoothing + hysteresis merge -> coarse GI intervals
  - optional refinement
      * full: annotation-aware refinement
      * sequence_only: repeat-only refinement
      * none: skip refinement

Assumes the following project modules exist:
  - src.models.transformer.GIPredictor
  - src.data.dataset.compute_bio_feats
  - src.data.collate.collate_pad_with_feats
"""

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from Bio import SeqIO
from Bio.Seq import UndefinedSequenceError

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.models.transformer import GIPredictor
from src.data.dataset import compute_bio_feats
from src.data.collate import collate_pad_with_feats


# =========================================================
# sequence / annotation patterns
# =========================================================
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
    "rna_anchor": 80,
    "host_mobile_transition": 70,
    "rna_linked_transition": 65,
    "mobile_gene": 60,
    "feature_transition": 40,
    "repeat_region": 35,
    "generic_feature_boundary": 20,
    "coarse": 0,
}

PAIR_PRIORITY_BONUS = {
    "integrase_guided_att_pair": 120.0,
    "integrase_pair": 90.0,
    "integrase_rna_pair": 75.0,
    "integrase_transition_pair": 60.0,
    "mobile_pair": 60.0,
    "mobile_rna_pair": 50.0,
    "rna_transition_pair": 40.0,
    "default": 0.0,
}


# =========================================================
# dataclasses
# =========================================================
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


# =========================================================
# CLI
# =========================================================
def parse_args():
    p = argparse.ArgumentParser(description="Unified GI prediction and boundary refinement")

    # input / output
    p.add_argument("--genbank", default=None, help="GenBank file with annotations and optionally sequence")
    p.add_argument("--fasta", default=None, help="Genome FASTA")
    p.add_argument("--weights", required=True, help="Model checkpoint")
    p.add_argument("--config", required=True, help="YAML config")
    p.add_argument("--mge_tsv", default=None, help="Optional precomputed MGE TSV")
    p.add_argument("--out_prefix", required=True, help="Output prefix")

    # prediction
    p.add_argument("--device", default=None, help="cuda / cuda:0 / cpu; default auto")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.50, help="Window-level threshold placeholder (not used in coarse merge)")

    # coarse merge
    p.add_argument("--upper_threshold", type=float, default=0.85)
    p.add_argument("--lower_threshold", type=float, default=0.70)
    p.add_argument("--smooth_k", type=int, default=6)
    p.add_argument("--min_island_bp", type=int, default=3000)
    p.add_argument("--gap_tolerance_bp", type=int, default=500)
    p.add_argument("--max_bridge_neg_windows", type=int, default=0)

    # refinement control
    p.add_argument("--do_refine", dest="do_refine", action="store_true")
    p.add_argument("--no_refine", dest="do_refine", action="store_false")
    p.set_defaults(do_refine=True)
    p.add_argument("--refine_mode", choices=["auto", "none", "sequence_only", "full"], default="auto")

    # refinement shared
    p.add_argument("--search_radius_bp", type=int, default=5000)
    p.add_argument("--max_shift_bp", type=int, default=3000)
    p.add_argument("--min_refined_len_bp", type=int, default=3000)
    p.add_argument("--direct_repeat_flank_bp", type=int, default=2000)
    p.add_argument("--repeat_min_len", type=int, default=10)
    p.add_argument("--repeat_max_len", type=int, default=30)
    p.add_argument("--repeat_mode", choices=["both", "inner_only", "outer_only"], default="both")
    p.add_argument("--max_repeat_hits", type=int, default=8)
    p.add_argument("--repeat_identity_10_11", type=float, default=1.00)
    p.add_argument("--repeat_identity_12_15", type=float, default=0.90)
    p.add_argument("--repeat_identity_16_20", type=float, default=0.85)
    p.add_argument("--repeat_identity_21_30", type=float, default=0.80)
    p.add_argument("--repeat_move_penalty", type=float, default=0.025)
    p.add_argument("--length_prior_weight", type=float, default=8.0)
    p.add_argument("--repeat_min_windows", type=int, default=2)
    p.add_argument("--repeat_min_mean_raw_prob", type=float, default=0.80)
    p.add_argument("--repeat_min_peak_raw_prob", type=float, default=0.95)
    p.add_argument("--repeat_max_shift_if_lowconf_bp", type=int, default=0)
    p.add_argument("--single_window_repeat_max_mean_raw", type=float, default=0.10)
    p.add_argument("--adaptive_radius_by_confidence", action="store_true", default=True)

    # full refinement
    p.add_argument("--rna_anchor_mode", choices=["outside", "inside", "both"], default="outside")
    p.add_argument("--integrase_mode", choices=["inside", "outside", "both"], default="inside")
    p.add_argument("--repeat_support_radius_bp", type=int, default=800)
    p.add_argument("--repeat_support_cap", type=float, default=6.0)
    p.add_argument("--repeat_support_min_one_side", type=float, default=1.5)
    p.add_argument("--repeat_support_min_total", type=float, default=2.5)

    p.add_argument("--generic_boundary_weight", type=float, default=2.0)
    p.add_argument("--transition_weight", type=float, default=4.0)
    p.add_argument("--rna_anchor_weight", type=float, default=5.0)
    p.add_argument("--mobile_weight", type=float, default=6.0)
    p.add_argument("--repeat_weight", type=float, default=8.0)

    p.add_argument("--coding_cross_penalty", type=float, default=3.0)
    p.add_argument("--coding_midpoint_fraction", type=float, default=0.20)
    p.add_argument("--mobile_cluster_radius_bp", type=int, default=2000)
    p.add_argument("--mobile_cluster_bonus", type=float, default=2.5)
    p.add_argument("--annotation_length_prior_weight", type=float, default=6.0)

    p.add_argument("--integrase_inside_bonus", type=float, default=1.8)
    p.add_argument("--integrase_override_radius_bp", type=int, default=1200)
    p.add_argument("--generic_penalty_when_integrase_present", type=float, default=2.0)
    p.add_argument("--generic_hypothetical_penalty", type=float, default=2.5)
    p.add_argument("--generic_weak_gene_penalty", type=float, default=1.5)

    p.add_argument("--enable_integrase_guided_att", dest="enable_integrase_guided_att", action="store_true")
    p.add_argument("--disable_integrase_guided_att", dest="enable_integrase_guided_att", action="store_false")
    p.set_defaults(enable_integrase_guided_att=True)

    p.add_argument("--integrase_template_radius_bp", type=int, default=4000)
    p.add_argument("--integrase_att_flank_bp", type=int, default=1500)
    p.add_argument("--att_search_flank_bp", type=int, default=8000)
    p.add_argument("--integrase_att_bonus", type=float, default=10.0)
    p.add_argument("--rna_anchor_att_bonus", type=float, default=5.0)
    p.add_argument("--template_length_prior_weight", type=float, default=8.0)
    p.add_argument("--template_support_min_total", type=float, default=0.0)
    p.add_argument("--template_min_identity", type=float, default=0.90)
    p.add_argument("--template_min_repeat_len", type=int, default=12)

    return p.parse_args()


# =========================================================
# basic utils
# =========================================================
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def moving_average(arr: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(arr) == 0:
        return arr.copy()
    k = int(k)
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = np.pad(arr, (pad_l, pad_r), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(padded, kernel, mode="valid")


def normalize_seq_id(x: str) -> str:
    x = str(x or "").strip()
    return x.split()[0] if x else x


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_checkpoint_like_dict(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return False
    checkpoint_keys = {
        "model_state_dict", "state_dict", "model_cfg", "data_cfg",
        "dataset_meta", "config", "training_cfg", "bio_mean", "bio_std", "mge_mean", "mge_std"
    }
    return any(k in obj for k in checkpoint_keys)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    obj = torch.load(path, map_location=map_location)
    if not isinstance(obj, dict):
        return {"model_state_dict": obj}
    if is_checkpoint_like_dict(obj):
        return obj
    # 兼容“纯 state_dict”旧权重
    return {"model_state_dict": obj}


def torch_device_type(device_str: str) -> str:
    return torch.device(device_str).type


def pin_memory_enabled(device_str: str) -> bool:
    return torch_device_type(device_str) == "cuda"


# =========================================================
# sequence loading
# =========================================================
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


# =========================================================
# annotation parsing
# =========================================================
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


def classify_feature(feature_type: str, text: str, gene: str = "", product: str = "") -> str:
    feature_type = feature_type or ""
    text_l = (text or "").lower()
    gene_l = (gene or "").lower()
    product_l = (product or "").lower()

    if feature_type == "tRNA":
        return "rna_anchor"
    if feature_type == "tmRNA":
        return "rna_anchor"
    if feature_type in {"ncRNA", "rRNA"}:
        if "ssra" in gene_l or "ssra" in product_l or "tmrna" in text_l:
            return "rna_anchor"
        return "rna_anchor_weak"
    if feature_type == "repeat_region":
        return "repeat_region"
    if feature_type == "mobile_element":
        return "mobile"
    if any(p.search(text or "") for p in INTEGRASE_PATTERNS):
        return "integrase"
    if not is_mobile_blacklisted(text or "") and any(p.search(text or "") for p in MOBILE_PATTERNS):
        return "mobile"
    if feature_type in {"CDS", "gene", "misc_feature"}:
        return "host_feature"
    return "other"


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
            class_name = classify_feature(feat.type, text, gene=gene, product=product)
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


def resolve_sequences(args) -> Tuple[Dict[str, str], Dict[str, List[AnnFeature]], Dict[str, List[int]], str, str]:
    fasta_seqs = load_fasta_sequences(args.fasta)

    if args.genbank:
        gbk_seqs, _, features_by_seq, transitions_by_seq, missing = parse_genbank(args.genbank, fasta_seqs)
        seqs = {}
        for sid, gbk_seq in gbk_seqs.items():
            if sid in fasta_seqs and fasta_seqs[sid]:
                seqs[sid] = fasta_seqs[sid]
            elif gbk_seq:
                seqs[sid] = gbk_seq
            else:
                ext = _lookup_external_sequence(
                    type("R", (), {"id": sid, "name": sid, "description": sid, "annotations": {"accessions": []}}),
                    fasta_seqs,
                )
                if ext:
                    seqs[sid] = ext
                else:
                    seqs[sid] = gbk_seq
        seq_source = "fasta" if args.fasta else "genbank"
        ann_source = "genbank"
        return seqs, features_by_seq, transitions_by_seq, seq_source, ann_source

    if not args.fasta:
        raise ValueError("At least one of --genbank or --fasta must be provided.")

    seqs = {k: v for k, v in fasta_seqs.items() if k == normalize_seq_id(k)}
    primary = {}
    for rec in SeqIO.parse(args.fasta, "fasta"):
        rid = rec.id
        if rid not in primary:
            primary[rid] = str(rec.seq).upper()
    return primary, defaultdict(list), defaultdict(list), "fasta", "none"


# =========================================================
# tokenization / mge loading / dataset
# =========================================================
def build_kmer_vocab(k: int) -> Dict[str, int]:
    from itertools import product
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    idx = 4
    for p in product("ATCG", repeat=k):
        vocab["".join(p)] = idx
        idx += 1
    return vocab


def seq_to_kmer_tokens(seq: str, k: int, vocab: Dict[str, int], add_special: bool = True) -> List[int]:
    toks = []
    if add_special:
        toks.append(vocab["<CLS>"])
    for i in range(0, max(0, len(seq) - k + 1)):
        km = seq[i:i + k]
        toks.append(vocab.get(km, vocab["<UNK>"]))
    if add_special:
        toks.append(vocab["<SEP>"])
    return toks


def load_mge_tsv(path: Optional[str]) -> Dict[Tuple[str, int, int], np.ndarray]:
    if not path:
        return {}
    out = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        columns = [c for c in reader.fieldnames if c not in {"seq_id", "start", "end"}]
        for row in reader:
            sid = row["seq_id"]
            start = int(float(row["start"]))
            end = int(float(row["end"]))
            vec = np.array([float(row[c]) for c in columns], dtype=np.float32)
            out[(sid, start, end)] = vec
    return out


class GenomeWindowDataset(Dataset):
    def __init__(
        self,
        seqs: Dict[str, str],
        window_bp: int,
        stride_bp: int,
        kmer_size: int,
        mge_map: Optional[Dict[Tuple[str, int, int], np.ndarray]] = None,
        mge_dim_default: int = 8,
        use_mge_feats: bool = True,
    ):
        self.rows: List[dict] = []
        self.vocab = build_kmer_vocab(kmer_size)
        self.kmer_size = kmer_size
        self.mge_map = mge_map or {}
        self.use_mge_feats = use_mge_feats
        self.mge_dim_default = int(mge_dim_default)

        for seq_id, seq in seqs.items():
            n = len(seq)
            if n < window_bp:
                continue
            for start in range(0, n - window_bp + 1, stride_bp):
                end = start + window_bp
                sub = seq[start:end]
                toks = seq_to_kmer_tokens(sub, kmer_size, self.vocab, add_special=True)
                attn = [1] * len(toks)
                bio = np.array(compute_bio_feats(sub), dtype=np.float32)

                if self.use_mge_feats:
                    mge = self.mge_map.get((seq_id, start, end))
                    if mge is None:
                        mge = np.zeros((self.mge_dim_default,), dtype=np.float32)
                    else:
                        mge = np.asarray(mge, dtype=np.float32)
                        if mge.ndim != 1 or mge.shape[0] != self.mge_dim_default:
                            raise ValueError(
                                f"MGE feature dim mismatch for {(seq_id, start, end)}: "
                                f"got {tuple(mge.shape)}, expect ({self.mge_dim_default},)"
                            )
                else:
                    mge = np.zeros((self.mge_dim_default,), dtype=np.float32)

                self.rows.append(
                    {
                        "seq_id": seq_id,
                        "start": start,
                        "end": end,
                        "input_ids": torch.tensor(toks, dtype=torch.long),
                        "attention_mask": torch.tensor(attn, dtype=torch.long),
                        "bio_feats": torch.tensor(bio, dtype=torch.float32),
                        "mge_feats": torch.tensor(mge, dtype=torch.float32),
                    }
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return r["input_ids"], r["attention_mask"], r["bio_feats"], r["mge_feats"], torch.tensor(0.0)


# =========================================================
# model loading / prediction
# =========================================================
def infer_device(arg_device: Optional[str]) -> str:
    if arg_device:
        return arg_device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_runtime_cfg(cfg: dict, ckpt: dict) -> Tuple[dict, dict, dict]:
    ckpt_model_cfg = ckpt.get("model_cfg", {}) if isinstance(ckpt, dict) else {}
    ckpt_data_cfg = ckpt.get("data_cfg", {}) if isinstance(ckpt, dict) else {}
    ckpt_dataset_meta = ckpt.get("dataset_meta", {}) if isinstance(ckpt, dict) else {}

    yaml_model_cfg = cfg.get("model", {})
    yaml_data_cfg = cfg.get("data", {})

    model_cfg = dict(yaml_model_cfg)
    model_cfg.update(ckpt_model_cfg)

    data_cfg = dict(yaml_data_cfg)
    data_cfg.update(ckpt_data_cfg)

    dataset_meta = dict(ckpt_dataset_meta)
    return model_cfg, data_cfg, dataset_meta


def _to_numpy_or_none(x):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def build_model_from_config(cfg: dict, ckpt: dict, device: str):
    model_cfg, data_cfg, dataset_meta = resolve_runtime_cfg(cfg, ckpt)

    kmer_size = int(data_cfg.get("k", data_cfg.get("kmer_size", model_cfg.get("kmer_size", 4))))
    vocab_size = int(dataset_meta.get("vocab_size", 4 + 4 ** kmer_size))
    pad_id = int(dataset_meta.get("pad_id", model_cfg.get("pad_id", 0)))
    mge_dim = int(dataset_meta.get("mge_dim", model_cfg.get("mge_feature_dim", 8)))

    bio_mean = _to_numpy_or_none(ckpt.get("bio_mean"))
    bio_std = _to_numpy_or_none(ckpt.get("bio_std"))
    mge_mean = _to_numpy_or_none(ckpt.get("mge_mean"))
    mge_std = _to_numpy_or_none(ckpt.get("mge_std"))

    model = GIPredictor(
        vocab_size=vocab_size,
        bio_feature_dim=int(model_cfg.get("bio_feature_dim", 21)),
        mge_feature_dim=mge_dim,
        d_model=int(model_cfg.get("d_model", 256)),
        nhead=int(model_cfg.get("nhead", 4)),
        num_layers=int(model_cfg.get("num_layers", 6)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 512)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        pad_id=pad_id,
        max_len=int(model_cfg.get("max_len", 5000)),
        use_seq=bool(model_cfg.get("use_seq", True)),
        use_bio_feats=bool(model_cfg.get("use_bio_feats", True)),
        use_mge_feats=bool(model_cfg.get("use_mge_feats", True)),
        use_mge_branch=bool(model_cfg.get("use_mge_branch", model_cfg.get("use_mge_feats", True))),
        use_mge_gating=bool(model_cfg.get("use_mge_gating", True)),
        seq_pooling=str(model_cfg.get("seq_pooling", "mean_max")),
        bio_fusion=str(model_cfg.get("bio_fusion", "film")),
        bio_hidden_dim=int(model_cfg.get("bio_hidden_dim", 64)),
        mge_hidden_dim=int(model_cfg.get("mge_hidden_dim", 64)),
        use_bio_norm=bool(model_cfg.get("use_bio_norm", True)),
        bio_mean=bio_mean,
        bio_std=bio_std,
        use_mge_norm=bool(model_cfg.get("use_mge_norm", True)),
        mge_mean=mge_mean,
        mge_std=mge_std,
        film_scale=float(model_cfg.get("film_scale", 0.30)),
    )

    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)

    if missing:
        print(f"[WARN] missing state_dict keys: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    if unexpected:
        print(f"[WARN] unexpected state_dict keys: {unexpected[:10]}{' ...' if len(unexpected) > 10 else ''}")

    model.to(device)
    model.eval()
    return model, model_cfg, data_cfg, dataset_meta


def predict_windows(args, seqs: Dict[str, str], cfg: dict, device: str) -> List[dict]:
    ckpt = load_checkpoint(args.weights, map_location="cpu")
    model, model_cfg, data_cfg, dataset_meta = build_model_from_config(cfg, ckpt, device)

    kmer_size = int(data_cfg.get("k", data_cfg.get("kmer_size", 4)))
    window_bp = int(data_cfg.get("window_bp", 4000))
    stride_bp = int(data_cfg.get("stride_bp", 1500))
    use_mge_feats = bool(model_cfg.get("use_mge_feats", True))

    mge_map = load_mge_tsv(args.mge_tsv)
    mge_dim_default = int(dataset_meta.get("mge_dim", model_cfg.get("mge_feature_dim", 8)))

    if mge_map:
        observed_dim = len(next(iter(mge_map.values())))
        if observed_dim != mge_dim_default:
            print(
                f"[WARN] MGE TSV dim ({observed_dim}) != checkpoint mge_dim ({mge_dim_default}). "
                f"Using checkpoint mge_dim={mge_dim_default}; please verify your TSV."
            )

    ds = GenomeWindowDataset(
        seqs=seqs,
        window_bp=window_bp,
        stride_bp=stride_bp,
        kmer_size=kmer_size,
        mge_map=mge_map,
        mge_dim_default=mge_dim_default,
        use_mge_feats=use_mge_feats,
    )

    if len(ds) == 0:
        return []

    collate_fn = lambda b: collate_pad_with_feats(
        b,
        pad_id=int(dataset_meta.get("pad_id", 0)),
        default_mge_dim=mge_dim_default,
    )

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory_enabled(device),
    )

    rows = []
    cursor = 0

    with torch.no_grad():
        for batch in dl:
            if len(batch) == 5:
                input_ids, attention_mask, bio_feats, mge_feats, _ = batch
            elif len(batch) == 6:
                input_ids, attention_mask, bio_feats, mge_feats, _, _ = batch
            else:
                raise ValueError(f"Unexpected collate output length={len(batch)}")

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            bio_feats = bio_feats.to(device)
            mge_feats = mge_feats.to(device)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                bio_feats=bio_feats,
                mge_feats=mge_feats,
            )
            if logits.ndim > 1:
                logits = logits.squeeze(-1)

            probs = torch.sigmoid(logits).detach().cpu().numpy()

            bs = len(probs)
            for i in range(bs):
                meta = ds.rows[cursor + i]
                rows.append(
                    {
                        "seq_id": meta["seq_id"],
                        "start": int(meta["start"]),
                        "end": int(meta["end"]),
                        "raw_probability": float(probs[i]),
                    }
                )
            cursor += bs

    return rows


# =========================================================
# coarse GI merging
# =========================================================
def build_window_tables(window_rows: List[dict], args) -> Tuple[List[dict], List[dict]]:
    by_seq = defaultdict(list)
    for r in window_rows:
        by_seq[r["seq_id"]].append(r)
    for sid in by_seq:
        by_seq[sid].sort(key=lambda x: (x["start"], x["end"]))

    full_window_rows = []
    interval_rows = []

    for seq_id, rows in by_seq.items():
        raw = np.array([r["raw_probability"] for r in rows], dtype=np.float32)
        sm = moving_average(raw, args.smooth_k)

        states = []
        active = False
        for p in sm:
            if not active and p >= args.upper_threshold:
                active = True
            elif active and p < args.lower_threshold:
                active = False
            states.append(1 if active else 0)

        for i, r in enumerate(rows):
            rr = dict(r)
            rr["smoothed_probability"] = float(sm[i])
            rr["window_state"] = int(states[i])
            rr["mge_matched"] = 0
            rr["used_zero_mge"] = 0
            rr["is_seed"] = int(sm[i] >= args.upper_threshold)
            rr["is_above_lower"] = int(sm[i] >= args.lower_threshold)
            full_window_rows.append(rr)

        n = len(rows)
        i = 0
        while i < n:
            if states[i] == 0:
                i += 1
                continue
            j = i
            neg_run = 0
            while j + 1 < n:
                gap_bp = rows[j + 1]["start"] - rows[j]["end"]
                nxt_active = states[j + 1] == 1
                if nxt_active:
                    neg_run = 0
                    j += 1
                    continue
                if gap_bp <= args.gap_tolerance_bp and neg_run < args.max_bridge_neg_windows:
                    neg_run += 1
                    j += 1
                    continue
                break

            block = rows[i:j + 1]
            block_states = states[i:j + 1]
            core_idx = [k for k, s in enumerate(block_states) if s == 1]
            if not core_idx:
                i = j + 1
                continue

            gi_start = block[0]["start"]
            gi_end = block[-1]["end"]
            if gi_end - gi_start >= args.min_island_bp:
                block_raw = [x["raw_probability"] for x in block]
                block_sm = [sm[i + t] for t in range(len(block))]
                interval_rows.append(
                    {
                        "seq_id": seq_id,
                        "gi_start": int(gi_start),
                        "gi_end": int(gi_end),
                        "mean_raw_probability": float(np.mean(block_raw)),
                        "mean_smoothed_probability": float(np.mean(block_sm)),
                        "peak_raw_probability": float(np.max(block_raw)),
                        "peak_smoothed_probability": float(np.max(block_sm)),
                        "n_windows": int(len(block)),
                        "core_window_count": int(sum(1 for s in block_states if s == 1)),
                        "flank_window_count": 0,
                        "bridge_window_count": int(sum(1 for s in block_states if s == 0)),
                    }
                )
            i = j + 1

    return full_window_rows, interval_rows


# =========================================================
# repeat utilities
# =========================================================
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
        key=lambda h: (
            -h.score,
            -h.repeat_len,
            -h.identity,
            abs((h.left_end - left_boundary)) + abs((h.right_start - right_boundary)),
        ),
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


def find_direct_repeat_hits(seq: str, left_boundary: int, right_boundary: int, flank_bp: int, min_len: int, max_len: int, max_hits: int, args) -> List[RepeatHit]:
    return find_direct_repeat_hits_asymmetric(seq, left_boundary, right_boundary, flank_bp, flank_bp, min_len, max_len, max_hits, args)


# =========================================================
# refinement shared helpers
# =========================================================
def choose_dynamic_radius(row: dict, args) -> Tuple[int, int]:
    if not args.adaptive_radius_by_confidence:
        return args.search_radius_bp, args.max_shift_bp
    n_windows = int(float(row.get("n_windows", 0) or 0))
    mean_raw = float(row.get("mean_raw_probability", 0.0) or 0.0)
    peak_raw = float(row.get("peak_raw_probability", 0.0) or 0.0)
    if n_windows >= 4 and mean_raw >= 0.90 and peak_raw >= 0.98:
        return min(args.search_radius_bp, 3000), min(args.max_shift_bp, 1500)
    if n_windows >= 2 and mean_raw >= 0.80:
        return min(args.search_radius_bp, 5000), min(args.max_shift_bp, 2500)
    return args.search_radius_bp, args.max_shift_bp


def infer_repeat_confidence_mode(row: dict, args) -> Tuple[str, bool, int]:
    n_windows = int(float(row.get("n_windows", 0) or 0))
    mean_raw = float(row.get("mean_raw_probability", 0.0) or 0.0)
    peak_raw = float(row.get("peak_raw_probability", 0.0) or 0.0)
    if n_windows <= 1 and mean_raw < args.single_window_repeat_max_mean_raw:
        return "single_window_blocked", False, 0
    if n_windows >= args.repeat_min_windows and (mean_raw >= args.repeat_min_mean_raw_prob or peak_raw >= args.repeat_min_peak_raw_prob):
        return "high_conf", True, args.max_shift_bp
    return "low_conf_limited", True, args.repeat_max_shift_if_lowconf_bp


def _coarse_candidate(boundary: int) -> Candidate:
    return Candidate(pos=boundary, method="coarse", score=0.0, distance_bp=0, feature_label="", evidence="original prediction")


# =========================================================
# full refinement helpers
# =========================================================
def boundary_inside_feature_penalty(pos: int, features: List[AnnFeature], args) -> float:
    penalty = 0.0
    for feat in features:
        if feat.start < pos < feat.end:
            feat_len = feat.end - feat.start
            if feat_len <= 0:
                continue
            rel = (pos - feat.start) / float(feat_len)
            near_edge = rel <= args.coding_midpoint_fraction or rel >= (1.0 - args.coding_midpoint_fraction)
            if near_edge:
                continue
            if feat.class_name == "host_feature":
                penalty = max(penalty, args.coding_cross_penalty)
            elif feat.class_name in {"mobile", "integrase", "rna_anchor", "rna_anchor_weak"}:
                penalty = max(penalty, args.coding_cross_penalty * 0.5)
    return penalty


def local_mobile_support(pos: int, features: List[AnnFeature], radius_bp: int) -> float:
    score = 0.0
    for feat in features:
        center = (feat.start + feat.end) // 2
        d = abs(center - pos)
        if d > radius_bp:
            continue
        decay = max(0.2, 1.0 - d / float(max(1, radius_bp)))
        if feat.class_name == "integrase":
            score += 2.0 * decay
        elif feat.class_name == "mobile":
            score += 1.2 * decay
        elif feat.class_name in {"rna_anchor", "rna_anchor_weak"}:
            score += 1.0 * decay
    return score


def summarize_local_context(boundary: int, features: List[AnnFeature], radius_bp: int = 2500) -> dict:
    left_mobile = right_mobile = left_host = right_host = 0
    left_integrase = right_integrase = left_rna = right_rna = 0
    for feat in features:
        center = (feat.start + feat.end) // 2
        d = center - boundary
        if abs(d) > radius_bp:
            continue
        side = "left" if d < 0 else "right"
        if feat.class_name == "mobile":
            if side == "left":
                left_mobile += 1
            else:
                right_mobile += 1
        elif feat.class_name == "integrase":
            if side == "left":
                left_integrase += 1
            else:
                right_integrase += 1
        elif feat.class_name in {"rna_anchor", "rna_anchor_weak"}:
            if side == "left":
                left_rna += 1
            else:
                right_rna += 1
        elif feat.class_name == "host_feature":
            if side == "left":
                left_host += 1
            else:
                right_host += 1
    return {
        "left_mobile": left_mobile,
        "right_mobile": right_mobile,
        "left_host": left_host,
        "right_host": right_host,
        "left_integrase": left_integrase,
        "right_integrase": right_integrase,
        "left_rna": left_rna,
        "right_rna": right_rna,
    }


def infer_transition_type(boundary: int, features: List[AnnFeature], radius_bp: int = 2500) -> str:
    ctx = summarize_local_context(boundary, features, radius_bp=radius_bp)
    left_mobile_total = ctx["left_mobile"] + ctx["left_integrase"]
    right_mobile_total = ctx["right_mobile"] + ctx["right_integrase"]
    if left_mobile_total >= 1 and ctx["right_host"] >= 2:
        return "mobile_to_host_transition"
    if right_mobile_total >= 1 and ctx["left_host"] >= 2:
        return "host_to_mobile_transition"
    if ctx["left_rna"] + ctx["right_rna"] >= 1 and (left_mobile_total + right_mobile_total) >= 1:
        return "rna_linked_transition"
    return "generic_transition"


def pair_category(left_method: str, right_method: str) -> str:
    if left_method.startswith("integrase_") and right_method.startswith("integrase_"):
        return "integrase_pair"
    if left_method == "mobile_gene" and right_method == "mobile_gene":
        return "mobile_pair"
    if {left_method, right_method} == {"mobile_gene", "rna_anchor"}:
        return "mobile_rna_pair"
    if (
        (left_method.startswith("integrase_") and right_method == "rna_anchor") or
        (right_method.startswith("integrase_") and left_method == "rna_anchor")
    ):
        return "integrase_rna_pair"
    if (
        (left_method.startswith("integrase_") and right_method == "host_mobile_transition") or
        (right_method.startswith("integrase_") and left_method == "host_mobile_transition")
    ):
        return "integrase_transition_pair"
    if {left_method, right_method} == {"rna_anchor", "host_mobile_transition"}:
        return "rna_transition_pair"
    return "default"


def host_label_signature(label: str) -> str:
    s = (label or "").lower()
    s = re.sub(r"\b(locus_tag|gene|cds)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_locus_support(left_c: Candidate, right_c: Candidate) -> float:
    if not left_c.feature_label or not right_c.feature_label:
        return 0.0
    ls = host_label_signature(left_c.feature_label)
    rs = host_label_signature(right_c.feature_label)
    if not ls or not rs:
        return 0.0
    left_tokens = set(ls.split())
    right_tokens = set(rs.split())
    inter = left_tokens & right_tokens
    if len(inter) >= 2:
        return 2.5
    if len(inter) == 1:
        return 1.0
    return 0.0


def insertion_hotspot_score(pos: int, candidates: List[Candidate], radius_bp: int = 800) -> float:
    score = 0.0
    for c in candidates:
        d = abs(c.pos - pos)
        if d > radius_bp:
            continue
        decay = max(0.2, 1.0 - d / float(max(1, radius_bp)))
        if c.method.startswith("integrase_"):
            score += 2.5 * decay
        elif c.method == "rna_anchor":
            score += 2.0 * decay
        elif c.method == "host_mobile_transition":
            score += 1.8 * decay
        elif c.method == "rna_linked_transition":
            score += 1.5 * decay
        elif c.method == "mobile_gene":
            score += 1.2 * decay
        elif c.method.startswith("direct_repeat"):
            score += 2.2 * decay
    return score


def build_annotation_candidates_for_side(
    boundary: int,
    side: str,
    seq_len: int,
    features: List[AnnFeature],
    transitions: List[int],
    search_radius_bp: int,
    max_shift_bp: int,
    weights: dict,
    rna_anchor_mode: str,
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
        if side == "left" and pos <= boundary:
            score += 0.35
        if side == "right" and pos >= boundary:
            score += 0.35
        score += METHOD_PRIORITY.get(method, 0) * 0.01
        score -= boundary_inside_feature_penalty(pos, features, args)
        cluster_bonus = min(args.mobile_cluster_bonus, local_mobile_support(pos, features, args.mobile_cluster_radius_bp))
        if method in {"mobile_gene", "rna_anchor", "host_mobile_transition", "rna_linked_transition", "feature_transition"} or method.startswith("integrase_"):
            score += cluster_bonus
        out.append(Candidate(pos=pos, method=method, score=score, distance_bp=dist, feature_label=label, evidence=evidence))

    for feat in features:
        if feat.end < boundary - search_radius_bp or feat.start > boundary + search_radius_bp:
            continue
        generic_weight = weights["generic"]
        if is_hypothetical_label(feat.label):
            generic_weight -= args.generic_hypothetical_penalty
        elif is_weak_generic_label(feat.label):
            generic_weight -= args.generic_weak_gene_penalty
        if nearby_integrase and feat.class_name == "host_feature":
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
            if not is_mobile_blacklisted(feat.label):
                add_candidate(feat.start, "mobile_gene", weights["mobile"], feat.label, "mobile:start")
                add_candidate(feat.end, "mobile_gene", weights["mobile"], feat.label, "mobile:end")
        elif feat.class_name in {"rna_anchor", "rna_anchor_weak"}:
            anchor_weight = weights["rna"] if feat.class_name == "rna_anchor" else (weights["rna"] - 1.0)
            if rna_anchor_mode in {"outside", "both"}:
                pos = feat.end if side == "left" else feat.start
                add_candidate(pos, "rna_anchor", anchor_weight, feat.label, f"rna_anchor:{rna_anchor_mode}:preferred")
            if rna_anchor_mode in {"inside", "both"}:
                pos = feat.start if side == "left" else feat.end
                penalty = 0.5 if rna_anchor_mode == "both" else 0.0
                add_candidate(pos, "rna_anchor", anchor_weight - penalty, feat.label, f"rna_anchor:{rna_anchor_mode}:secondary")
        elif feat.class_name == "repeat_region":
            add_candidate(feat.start, "repeat_region", weights["transition"], feat.label, "repeat_region:start")
            add_candidate(feat.end, "repeat_region", weights["transition"], feat.label, "repeat_region:end")

    for pos in transitions:
        ttype = infer_transition_type(pos, features, radius_bp=2500)
        if ttype in {"host_to_mobile_transition", "mobile_to_host_transition"}:
            add_candidate(pos, "host_mobile_transition", weights["transition"] + 1.5, ttype, "contextual transition")
        elif ttype == "rna_linked_transition":
            add_candidate(pos, "rna_linked_transition", weights["transition"] + 1.0, ttype, "rna-associated transition")
        else:
            add_candidate(pos, "feature_transition", weights["transition"], "annotation_transition", "class-change boundary")

    out.sort(key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos))
    return out


def build_repeat_candidates_for_side(boundary: int, side: str, repeat_hits: List[RepeatHit], search_radius_bp: int, max_shift_bp: int, repeat_weight: float, repeat_mode: str) -> List[Candidate]:
    out = []

    def add_repeat_candidate(pos: int, method: str, hit: RepeatHit, mode: str):
        dist = abs(pos - boundary)
        if dist > search_radius_bp or dist > max_shift_bp:
            return
        score = repeat_weight + 0.20 * hit.repeat_len + 4.0 * hit.identity - 0.03 * dist - 0.20 * hit.mismatches + METHOD_PRIORITY.get(method, 0) * 0.01
        evidence = f"repeat_mode={mode}; len={hit.repeat_len}; identity={hit.identity:.3f}; mismatches={hit.mismatches}; left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}"
        out.append(Candidate(pos=pos, method=method, score=score, distance_bp=dist, feature_label=hit.consensus_seq, evidence=evidence))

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


def is_strong_boundary_method(method: str) -> bool:
    return method.startswith("integrase_") or method.startswith("integrase_guided_att") or method.startswith("direct_repeat") or method in {"rna_anchor", "host_mobile_transition", "rna_linked_transition", "feature_transition"}


def is_weak_generic_candidate(c: Candidate) -> bool:
    return c.method == "generic_feature_boundary" and is_weak_generic_label(c.feature_label)


def apply_weak_generic_fallback(left_c: Candidate, right_c: Candidate, coarse_left: int, coarse_right: int) -> Tuple[Candidate, Candidate, str]:
    changed = False
    if is_strong_boundary_method(left_c.method) and is_weak_generic_candidate(right_c):
        right_c = Candidate(coarse_right, "coarse", 0.0, 0, "", "fallback_from_weak_generic_right")
        changed = True
    if is_strong_boundary_method(right_c.method) and is_weak_generic_candidate(left_c):
        left_c = Candidate(coarse_left, "coarse", 0.0, 0, "", "fallback_from_weak_generic_left")
        changed = True
    return left_c, right_c, "+coarse_fallback" if changed else ""


def _annotation_support(pos: int, candidates: List[Candidate], radius_bp: int, cap: float) -> float:
    best = 0.0
    for c in candidates:
        if c.method == "coarse" or c.method.startswith("direct_repeat"):
            continue
        d = abs(c.pos - pos)
        if d > radius_bp:
            continue
        decay = max(0.2, 1.0 - d / float(max(1, radius_bp)))
        method_weight = 1.0
        if c.method.startswith("integrase_"):
            method_weight = 1.35
        elif c.method == "rna_anchor":
            method_weight = 1.25
        elif c.method == "host_mobile_transition":
            method_weight = 1.20
        elif c.method == "rna_linked_transition":
            method_weight = 1.15
        elif c.method == "mobile_gene":
            method_weight = 1.10
        best = max(best, max(0.0, c.score) * decay * method_weight)
    return min(best, cap)


def _repeat_pair_options_from_hit(hit: RepeatHit, repeat_mode: str):
    options = []
    if repeat_mode in {"both", "inner_only"}:
        options.append((hit.left_end, hit.right_start, "direct_repeat_inner", "direct_repeat_inner", "direct_repeat_inner_pair"))
    if repeat_mode in {"both", "outer_only"}:
        options.append((hit.left_start, hit.right_end, "direct_repeat_outer", "direct_repeat_outer", "direct_repeat_outer_pair"))
    return options


def _best_annotation_pair(left_candidates: List[Candidate], right_candidates: List[Candidate], min_refined_len_bp: int, coarse_left: int, coarse_right: int, features: List[AnnFeature], args):
    coarse_len = coarse_right - coarse_left
    best_pair = None
    best_score = None
    best_method = "coarse"
    for lc in left_candidates[:25]:
        for rc in right_candidates[:25]:
            if rc.pos <= lc.pos:
                continue
            refined_len = rc.pos - lc.pos
            if refined_len < min_refined_len_bp:
                continue
            cat = pair_category(lc.method, rc.method)
            length_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
            move_penalty = 0.010 * (abs(lc.pos - coarse_left) + abs(rc.pos - coarse_right))
            left_hot = insertion_hotspot_score(lc.pos, left_candidates, radius_bp=800)
            right_hot = insertion_hotspot_score(rc.pos, right_candidates, radius_bp=800)
            split_bonus = split_locus_support(lc, rc)
            weak_penalty = (1.5 if is_weak_generic_candidate(lc) else 0.0) + (1.5 if is_weak_generic_candidate(rc) else 0.0)
            pair_score = lc.score + rc.score + PAIR_PRIORITY_BONUS.get(cat, 0.0) + 0.6 * (left_hot + right_hot) + split_bonus - args.annotation_length_prior_weight * length_dev - move_penalty - weak_penalty
            if best_score is None or pair_score > best_score:
                best_score = pair_score
                best_pair = (lc, rc)
                best_method = cat if cat != "default" else f"{lc.method}+{rc.method}"
    return best_pair, best_method, (best_score if best_score is not None else float("-inf"))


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


def _find_boundary_integrases(features: List[AnnFeature], coarse_left: int, coarse_right: int, radius_bp: int):
    left_feats, right_feats = [], []
    for feat in features:
        if feat.class_name != "integrase":
            continue
        if abs(feat.start - coarse_left) <= radius_bp or abs(feat.end - coarse_left) <= radius_bp:
            left_feats.append(feat)
        if abs(feat.start - coarse_right) <= radius_bp or abs(feat.end - coarse_right) <= radius_bp:
            right_feats.append(feat)
    return left_feats, right_feats


def choose_integrase_guided_att_pair(seq: str, features: List[AnnFeature], coarse_left: int, coarse_right: int, coarse_len: int, min_refined_len_bp: int, left_annotation_candidates: List[Candidate], right_annotation_candidates: List[Candidate], args):
    if not seq or not args.enable_integrase_guided_att:
        return None
    best = None
    best_score = None
    left_ints, right_ints = _find_boundary_integrases(features, coarse_left, coarse_right, args.integrase_template_radius_bp)

    for feat in left_ints:
        anchor_left = feat.start if args.integrase_mode in {"inside", "both"} else feat.end
        hits = find_direct_repeat_hits_asymmetric(seq, anchor_left, coarse_right, args.integrase_att_flank_bp, args.att_search_flank_bp, args.repeat_min_len, args.repeat_max_len, max(4, args.max_repeat_hits), args)
        for hit in hits:
            for left_pos, right_pos, _, _, _ in _repeat_pair_options_from_hit(hit, args.repeat_mode):
                if right_pos <= left_pos or right_pos - left_pos < min_refined_len_bp:
                    continue
                if abs(left_pos - coarse_left) > args.max_shift_bp or abs(right_pos - coarse_right) > args.max_shift_bp:
                    continue
                if left_pos > feat.start:
                    continue
                refined_len = right_pos - left_pos
                len_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
                right_rna_support = _support_score_for_method(right_pos, right_annotation_candidates, ("rna_anchor",), args.repeat_support_radius_bp)
                right_transition_support = _support_score_for_method(right_pos, right_annotation_candidates, ("host_mobile_transition", "rna_linked_transition", "feature_transition"), args.repeat_support_radius_bp)
                support_total = right_rna_support + right_transition_support
                if hit.identity < args.template_min_identity or hit.repeat_len < args.template_min_repeat_len:
                    continue
                if support_total < args.template_support_min_total:
                    continue
                dist_to_integrase = abs(left_pos - feat.start)
                pair_score = hit.score + args.integrase_att_bonus + args.rna_anchor_att_bonus * min(1.0, right_rna_support / max(1.0, args.rna_anchor_weight)) + 0.6 * right_transition_support + 0.35 * support_total - 0.015 * dist_to_integrase - args.template_length_prior_weight * len_dev
                lc = Candidate(left_pos, "integrase_guided_att_left", pair_score / 2.0, abs(left_pos - coarse_left), feat.label, f"integrase_guided_att:left; integrase={feat.label}; integrase_pos={feat.start}-{feat.end}; att_len={hit.repeat_len}; identity={hit.identity:.3f}; right_support={support_total:.3f}; left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}")
                rc = Candidate(right_pos, "integrase_guided_att_right", pair_score / 2.0, abs(right_pos - coarse_right), hit.consensus_seq, f"integrase_guided_att:right; repeat={hit.consensus_seq}; len={hit.repeat_len}; identity={hit.identity:.3f}; right_rna_support={right_rna_support:.3f}; right_transition_support={right_transition_support:.3f}")
                if best_score is None or pair_score > best_score:
                    best_score = pair_score
                    best = (lc, rc, "integrase_guided_att_pair", hit, pair_score)

    for feat in right_ints:
        anchor_right = feat.end if args.integrase_mode in {"inside", "both"} else feat.start
        hits = find_direct_repeat_hits_asymmetric(seq, coarse_left, anchor_right, args.att_search_flank_bp, args.integrase_att_flank_bp, args.repeat_min_len, args.repeat_max_len, max(4, args.max_repeat_hits), args)
        for hit in hits:
            for left_pos, right_pos, _, _, _ in _repeat_pair_options_from_hit(hit, args.repeat_mode):
                if right_pos <= left_pos or right_pos - left_pos < min_refined_len_bp:
                    continue
                if abs(left_pos - coarse_left) > args.max_shift_bp or abs(right_pos - coarse_right) > args.max_shift_bp:
                    continue
                if right_pos < feat.end:
                    continue
                refined_len = right_pos - left_pos
                len_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
                left_rna_support = _support_score_for_method(left_pos, left_annotation_candidates, ("rna_anchor",), args.repeat_support_radius_bp)
                left_transition_support = _support_score_for_method(left_pos, left_annotation_candidates, ("host_mobile_transition", "rna_linked_transition", "feature_transition"), args.repeat_support_radius_bp)
                support_total = left_rna_support + left_transition_support
                if hit.identity < args.template_min_identity or hit.repeat_len < args.template_min_repeat_len:
                    continue
                if support_total < args.template_support_min_total:
                    continue
                dist_to_integrase = abs(right_pos - feat.end)
                pair_score = hit.score + args.integrase_att_bonus + args.rna_anchor_att_bonus * min(1.0, left_rna_support / max(1.0, args.rna_anchor_weight)) + 0.6 * left_transition_support + 0.35 * support_total - 0.015 * dist_to_integrase - args.template_length_prior_weight * len_dev
                lc = Candidate(left_pos, "integrase_guided_att_left", pair_score / 2.0, abs(left_pos - coarse_left), hit.consensus_seq, f"integrase_guided_att:left; repeat={hit.consensus_seq}; len={hit.repeat_len}; identity={hit.identity:.3f}; left_rna_support={left_rna_support:.3f}; left_transition_support={left_transition_support:.3f}")
                rc = Candidate(right_pos, "integrase_guided_att_right", pair_score / 2.0, abs(right_pos - coarse_right), feat.label, f"integrase_guided_att:right; integrase={feat.label}; integrase_pos={feat.start}-{feat.end}; att_len={hit.repeat_len}; identity={hit.identity:.3f}; left_support={support_total:.3f}; left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}")
                if best_score is None or pair_score > best_score:
                    best_score = pair_score
                    best = (lc, rc, "integrase_guided_att_pair", hit, pair_score)
    return best


def _choose_repeat_pair(repeat_hits: List[RepeatHit], coarse_left: int, coarse_right: int, coarse_len: int, min_refined_len_bp: int, effective_max_shift_bp: int, repeat_mode: str, left_annotation_candidates: List[Candidate], right_annotation_candidates: List[Candidate], support_radius_bp: int, support_cap: float, args):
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
            left_cand = Candidate(left_pos, left_method, pair_score / 2.0, abs(left_pos - coarse_left), hit.consensus_seq, f"repeat_pair; mode={refine_method}; len={hit.repeat_len}; identity={hit.identity:.3f}; mismatches={hit.mismatches}; left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}; left_support={left_support:.3f}; right_support={right_support:.3f}; refined_len={refined_len}; coarse_len={coarse_len}; len_dev={length_dev:.3f}")
            right_cand = Candidate(right_pos, right_method, pair_score / 2.0, abs(right_pos - coarse_right), hit.consensus_seq, f"repeat_pair; mode={refine_method}; len={hit.repeat_len}; identity={hit.identity:.3f}; mismatches={hit.mismatches}; left_repeat={hit.left_start}-{hit.left_end}; right_repeat={hit.right_start}-{hit.right_end}; left_support={left_support:.3f}; right_support={right_support:.3f}; refined_len={refined_len}; coarse_len={coarse_len}; len_dev={length_dev:.3f}")
            if best_score is None or pair_score > best_score:
                best_score = pair_score
                best = (left_cand, right_cand, refine_method, hit, pair_score)
    return best


def should_freeze_single_window_blocked(repeat_confidence_mode: str, template_best, ann_pair) -> bool:
    if repeat_confidence_mode != "single_window_blocked":
        return False
    if template_best is not None:
        return False
    if ann_pair is None:
        return True
    left_c, right_c = ann_pair
    return not (is_strong_boundary_method(left_c.method) or is_strong_boundary_method(right_c.method))


def choose_refined_pair_full(row: dict, seq: str, features: List[AnnFeature], left_annotation_candidates: List[Candidate], right_annotation_candidates: List[Candidate], repeat_hits: List[RepeatHit], coarse_left: int, coarse_right: int, min_refined_len_bp: int, repeat_mode: str, repeat_support_radius_bp: int, repeat_support_cap: float, args):
    coarse_len = coarse_right - coarse_left
    repeat_confidence_mode, repeat_allowed, effective_max_shift_bp = infer_repeat_confidence_mode(row, args)
    template_best = choose_integrase_guided_att_pair(seq, features, coarse_left, coarse_right, coarse_len, min_refined_len_bp, left_annotation_candidates, right_annotation_candidates, args)
    if template_best is not None:
        left_c, right_c, method, chosen_hit, score = template_best
        left_c, right_c, suffix = apply_weak_generic_fallback(left_c, right_c, coarse_left, coarse_right)
        if suffix:
            method += suffix
        return left_c, right_c, method, chosen_hit, "template_locked", score, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)
    repeat_best = None
    if repeat_allowed:
        repeat_best = _choose_repeat_pair(repeat_hits, coarse_left, coarse_right, coarse_len, min_refined_len_bp, effective_max_shift_bp, repeat_mode, left_annotation_candidates, right_annotation_candidates, repeat_support_radius_bp, repeat_support_cap, args)
    ann_pair, ann_method, ann_score = _best_annotation_pair(left_annotation_candidates, right_annotation_candidates, min_refined_len_bp, coarse_left, coarse_right, features, args)
    if should_freeze_single_window_blocked(repeat_confidence_mode, template_best, ann_pair):
        return _coarse_candidate(coarse_left), _coarse_candidate(coarse_right), "single_window_frozen", None, "coarse_frozen", 0.0, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)
    candidates = []
    if repeat_best is not None:
        candidates.append(("repeat", repeat_best[4], repeat_best))
    if ann_pair is not None:
        candidates.append(("annotation_only", ann_score, (ann_pair[0], ann_pair[1], ann_method, None, ann_score)))
    if candidates:
        source, score, choice = max(candidates, key=lambda x: x[1])
        left_c, right_c, method, chosen_hit, _ = choice
        left_c, right_c, suffix = apply_weak_generic_fallback(left_c, right_c, coarse_left, coarse_right)
        if suffix:
            method += suffix
        return left_c, right_c, method, chosen_hit, source, score, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)
    return _coarse_candidate(coarse_left), _coarse_candidate(coarse_right), "coarse_fallback", None, "coarse", 0.0, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)


# =========================================================
# sequence-only refinement
# =========================================================
def choose_refined_pair_sequence_only(row: dict, seq: str, repeat_hits: List[RepeatHit], coarse_left: int, coarse_right: int, min_refined_len_bp: int, repeat_mode: str, args):
    coarse_len = coarse_right - coarse_left
    repeat_confidence_mode, repeat_allowed, effective_max_shift_bp = infer_repeat_confidence_mode(row, args)
    if repeat_confidence_mode == "single_window_blocked" or not repeat_allowed or not repeat_hits:
        return _coarse_candidate(coarse_left), _coarse_candidate(coarse_right), "coarse_fallback", None, "coarse", 0.0, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)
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
            refined_len = right_pos - left_pos
            length_dev = abs(refined_len - coarse_len) / float(max(1, coarse_len))
            move_penalty = args.repeat_move_penalty * (abs(left_pos - coarse_left) + abs(right_pos - coarse_right))
            pair_score = hit.score - move_penalty - args.length_prior_weight * length_dev
            if best_score is None or pair_score > best_score:
                best_score = pair_score
                best = (
                    Candidate(left_pos, left_method, pair_score / 2.0, abs(left_pos - coarse_left), hit.consensus_seq, f"sequence_only_repeat; len={hit.repeat_len}; identity={hit.identity:.3f}; mismatches={hit.mismatches}"),
                    Candidate(right_pos, right_method, pair_score / 2.0, abs(right_pos - coarse_right), hit.consensus_seq, f"sequence_only_repeat; len={hit.repeat_len}; identity={hit.identity:.3f}; mismatches={hit.mismatches}"),
                    refine_method,
                    hit,
                    pair_score,
                )
    if best is None:
        return _coarse_candidate(coarse_left), _coarse_candidate(coarse_right), "coarse_fallback", None, "coarse", 0.0, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)
    left_c, right_c, method, chosen_hit, score = best
    return left_c, right_c, method, chosen_hit, "repeat", score, repeat_confidence_mode, effective_max_shift_bp, int(repeat_allowed)


# =========================================================
# refinement entrypoints
# =========================================================
def refine_gi_boundaries_full(gi_rows: List[dict], seqs: Dict[str, str], features_by_seq: Dict[str, List[AnnFeature]], transitions_by_seq: Dict[str, List[int]], args):
    weights = {
        "generic": args.generic_boundary_weight,
        "transition": args.transition_weight,
        "rna": args.rna_anchor_weight,
        "mobile": args.mobile_weight,
        "repeat": args.repeat_weight,
    }

    refined_rows, report_rows = [], []
    for idx, row in enumerate(gi_rows, start=1):
        seq_id = row["seq_id"]
        seq = seqs.get(seq_id, "")
        coarse_left = int(row["gi_start"])
        coarse_right = int(row["gi_end"])
        feats = features_by_seq.get(seq_id, [])
        transitions = transitions_by_seq.get(seq_id, [])
        dynamic_search_radius_bp, dynamic_max_shift_bp = choose_dynamic_radius(row, args)

        repeat_hits = []
        if seq:
            repeat_hits = find_direct_repeat_hits(seq, coarse_left, coarse_right, args.direct_repeat_flank_bp, args.repeat_min_len, args.repeat_max_len, args.max_repeat_hits, args)

        left_annotation_candidates = build_annotation_candidates_for_side(coarse_left, "left", len(seq), feats, transitions, dynamic_search_radius_bp, dynamic_max_shift_bp, weights, args.rna_anchor_mode, args.integrase_mode, args)
        right_annotation_candidates = build_annotation_candidates_for_side(coarse_right, "right", len(seq), feats, transitions, dynamic_search_radius_bp, dynamic_max_shift_bp, weights, args.rna_anchor_mode, args.integrase_mode, args)
        left_repeat_candidates = build_repeat_candidates_for_side(coarse_left, "left", repeat_hits, dynamic_search_radius_bp, dynamic_max_shift_bp, args.repeat_weight, args.repeat_mode)
        right_repeat_candidates = build_repeat_candidates_for_side(coarse_right, "right", repeat_hits, dynamic_search_radius_bp, dynamic_max_shift_bp, args.repeat_weight, args.repeat_mode)

        best_left, best_right, refine_method, chosen_repeat_hit, selection_source, selection_score, repeat_confidence_mode, repeat_effective_max_shift_bp, repeat_allowed = choose_refined_pair_full(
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

        top_repeat = chosen_repeat_hit if chosen_repeat_hit is not None else (repeat_hits[0] if repeat_hits else None)
        out = dict(row)
        out.update({
            "island_index": idx,
            "coarse_gi_start": coarse_left,
            "coarse_gi_end": coarse_right,
            "refined_gi_start": best_left.pos,
            "refined_gi_end": best_right.pos,
            "coarse_len_bp": coarse_right - coarse_left,
            "refined_len_bp": best_right.pos - best_left.pos,
            "left_shift_bp": best_left.pos - coarse_left,
            "right_shift_bp": best_right.pos - coarse_right,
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
            "repeat_selected": int(chosen_repeat_hit is not None and selection_source in {"repeat", "template"}),
            "repeat_allowed": repeat_allowed,
            "refine_mode": "full",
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
        })
        refined_rows.append(out)

        left_report_candidates = sorted(left_annotation_candidates + left_repeat_candidates, key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos))
        right_report_candidates = sorted(right_annotation_candidates + right_repeat_candidates, key=lambda x: (-METHOD_PRIORITY.get(x.method, 0), -x.score, x.distance_bp, x.pos))
        for rank, cand in enumerate(left_report_candidates[:10], start=1):
            report_rows.append({"island_index": idx, "seq_id": seq_id, "side": "left", "rank": rank, "candidate_pos": cand.pos, "candidate_method": cand.method, "score": f"{cand.score:.4f}", "distance_bp": cand.distance_bp, "feature": cand.feature_label, "evidence": cand.evidence, "chosen": int(cand.pos == best_left.pos and cand.method == best_left.method)})
        for rank, cand in enumerate(right_report_candidates[:10], start=1):
            report_rows.append({"island_index": idx, "seq_id": seq_id, "side": "right", "rank": rank, "candidate_pos": cand.pos, "candidate_method": cand.method, "score": f"{cand.score:.4f}", "distance_bp": cand.distance_bp, "feature": cand.feature_label, "evidence": cand.evidence, "chosen": int(cand.pos == best_right.pos and cand.method == best_right.method)})

    return refined_rows, report_rows


def refine_gi_boundaries_sequence_only(gi_rows: List[dict], seqs: Dict[str, str], args):
    refined_rows, report_rows = [], []
    for idx, row in enumerate(gi_rows, start=1):
        seq_id = row["seq_id"]
        seq = seqs.get(seq_id, "")
        coarse_left = int(row["gi_start"])
        coarse_right = int(row["gi_end"])
        dynamic_search_radius_bp, dynamic_max_shift_bp = choose_dynamic_radius(row, args)
        repeat_hits = []
        if seq:
            repeat_hits = find_direct_repeat_hits(seq, coarse_left, coarse_right, args.direct_repeat_flank_bp, args.repeat_min_len, args.repeat_max_len, args.max_repeat_hits, args)
        best_left, best_right, refine_method, chosen_repeat_hit, selection_source, selection_score, repeat_confidence_mode, repeat_effective_max_shift_bp, repeat_allowed = choose_refined_pair_sequence_only(
            row=row,
            seq=seq,
            repeat_hits=repeat_hits,
            coarse_left=coarse_left,
            coarse_right=coarse_right,
            min_refined_len_bp=args.min_refined_len_bp,
            repeat_mode=args.repeat_mode,
            args=args,
        )
        top_repeat = chosen_repeat_hit if chosen_repeat_hit is not None else (repeat_hits[0] if repeat_hits else None)
        out = dict(row)
        out.update({
            "island_index": idx,
            "coarse_gi_start": coarse_left,
            "coarse_gi_end": coarse_right,
            "refined_gi_start": best_left.pos,
            "refined_gi_end": best_right.pos,
            "coarse_len_bp": coarse_right - coarse_left,
            "refined_len_bp": best_right.pos - best_left.pos,
            "left_shift_bp": best_left.pos - coarse_left,
            "right_shift_bp": best_right.pos - coarse_right,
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
            "repeat_selected": int(chosen_repeat_hit is not None and selection_source == "repeat"),
            "repeat_allowed": repeat_allowed,
            "refine_mode": "sequence_only",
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
        })
        refined_rows.append(out)
        for rank, hit in enumerate(repeat_hits[:10], start=1):
            report_rows.append({
                "island_index": idx,
                "seq_id": seq_id,
                "side": "pair",
                "rank": rank,
                "candidate_pos": f"{hit.left_end}-{hit.right_start}",
                "candidate_method": "direct_repeat_inner_pair",
                "score": f"{hit.score:.4f}",
                "distance_bp": abs(hit.left_end - coarse_left) + abs(hit.right_start - coarse_right),
                "feature": hit.consensus_seq,
                "evidence": f"sequence_only_repeat len={hit.repeat_len} identity={hit.identity:.3f}",
                "chosen": int(chosen_repeat_hit is not None and hit.left_end == chosen_repeat_hit.left_end and hit.right_start == chosen_repeat_hit.right_start),
            })
    return refined_rows, report_rows


# =========================================================
# output
# =========================================================
def save_tsv(path: str, rows: List[dict], fieldnames: List[str]):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def build_final_rows(coarse_rows: List[dict], refined_rows: List[dict]) -> List[dict]:
    out = []
    for c, r in zip(coarse_rows, refined_rows):
        row = dict(c)
        row.update({
            "coarse_gi_start": c["gi_start"],
            "coarse_gi_end": c["gi_end"],
            "refined_gi_start": r.get("refined_gi_start", c["gi_start"]),
            "refined_gi_end": r.get("refined_gi_end", c["gi_end"]),
            "refine_method": r.get("refine_method", "none"),
            "selection_source": r.get("selection_source", "none"),
            "selection_score": r.get("selection_score", "0.0000"),
            "left_anchor_method": r.get("left_anchor_method", "coarse"),
            "right_anchor_method": r.get("right_anchor_method", "coarse"),
            "repeat_selected": r.get("repeat_selected", 0),
            "direct_repeat_seq": r.get("direct_repeat_seq", ""),
            "direct_repeat_len": r.get("direct_repeat_len", 0),
            "refine_mode": r.get("refine_mode", "none"),
        })
        out.append(row)
    return out


# =========================================================
# main
# =========================================================
def main():
    args = parse_args()
    if not args.genbank and not args.fasta:
        raise ValueError("At least one of --genbank or --fasta must be provided.")

    if args.refine_mode == "auto":
        effective_refine_mode = "full" if args.genbank else "sequence_only"
    else:
        effective_refine_mode = args.refine_mode

    if effective_refine_mode == "full" and not args.genbank:
        raise ValueError("refine_mode=full requires --genbank")

    seqs, features_by_seq, transitions_by_seq, seq_source, ann_source = resolve_sequences(args)
    cfg = load_yaml(args.config)
    device = infer_device(args.device)

    print(f"[INFO] device={device}")
    print(f"[INFO] sequence_source={seq_source}")
    print(f"[INFO] annotation_source={ann_source}")
    print(f"[INFO] effective_refine_mode={effective_refine_mode}")

    window_rows = predict_windows(args, seqs, cfg, device)
    if not window_rows:
        raise RuntimeError("No windows were generated. Check input sequence lengths and window_bp in config.")

    full_window_rows, coarse_rows = build_window_tables(window_rows, args)

    window_fields = [
        "seq_id", "start", "end", "raw_probability", "smoothed_probability",
        "window_state", "mge_matched", "used_zero_mge", "is_seed", "is_above_lower"
    ]
    coarse_fields = [
        "seq_id", "gi_start", "gi_end",
        "mean_raw_probability", "mean_smoothed_probability",
        "peak_raw_probability", "peak_smoothed_probability",
        "n_windows", "core_window_count", "flank_window_count", "bridge_window_count"
    ]

    save_tsv(f"{args.out_prefix}_window_probs.tsv", full_window_rows, window_fields)
    save_tsv(f"{args.out_prefix}_coarse_gi_intervals.tsv", coarse_rows, coarse_fields)

    if args.do_refine and effective_refine_mode != "none":
        if effective_refine_mode == "full":
            refined_rows, report_rows = refine_gi_boundaries_full(coarse_rows, seqs, features_by_seq, transitions_by_seq, args)
        else:
            refined_rows, report_rows = refine_gi_boundaries_sequence_only(coarse_rows, seqs, args)
    else:
        refined_rows = []
        for idx, row in enumerate(coarse_rows, start=1):
            rr = dict(row)
            rr.update({
                "island_index": idx,
                "coarse_gi_start": row["gi_start"],
                "coarse_gi_end": row["gi_end"],
                "refined_gi_start": row["gi_start"],
                "refined_gi_end": row["gi_end"],
                "coarse_len_bp": row["gi_end"] - row["gi_start"],
                "refined_len_bp": row["gi_end"] - row["gi_start"],
                "left_shift_bp": 0,
                "right_shift_bp": 0,
                "refine_method": "none",
                "selection_source": "none",
                "selection_score": "0.0000",
                "repeat_confidence_mode": "none",
                "repeat_effective_max_shift_bp": 0,
                "left_anchor_method": "coarse",
                "left_anchor_distance_bp": 0,
                "left_anchor_feature": "",
                "left_anchor_evidence": "",
                "right_anchor_method": "coarse",
                "right_anchor_distance_bp": 0,
                "right_anchor_feature": "",
                "right_anchor_evidence": "",
                "repeat_selected": 0,
                "repeat_allowed": 0,
                "refine_mode": "none",
                "direct_repeat_seq": "",
                "direct_repeat_len": 0,
                "direct_repeat_identity": "",
                "direct_repeat_matches": 0,
                "direct_repeat_mismatches": 0,
                "direct_repeat_left_seq": "",
                "direct_repeat_right_seq": "",
                "direct_repeat_left_start": "",
                "direct_repeat_left_end": "",
                "direct_repeat_right_start": "",
                "direct_repeat_right_end": "",
            })
            refined_rows.append(rr)
        report_rows = []

    refined_fields = [
        "seq_id", "island_index",
        "coarse_gi_start", "coarse_gi_end",
        "refined_gi_start", "refined_gi_end",
        "coarse_len_bp", "refined_len_bp",
        "left_shift_bp", "right_shift_bp",
        "refine_method", "selection_source", "selection_score",
        "repeat_confidence_mode", "repeat_effective_max_shift_bp",
        "left_anchor_method", "left_anchor_distance_bp", "left_anchor_feature", "left_anchor_evidence",
        "right_anchor_method", "right_anchor_distance_bp", "right_anchor_feature", "right_anchor_evidence",
        "repeat_selected", "repeat_allowed", "refine_mode",
        "direct_repeat_seq", "direct_repeat_len", "direct_repeat_identity",
        "direct_repeat_matches", "direct_repeat_mismatches",
        "direct_repeat_left_seq", "direct_repeat_right_seq",
        "direct_repeat_left_start", "direct_repeat_left_end",
        "direct_repeat_right_start", "direct_repeat_right_end",
        "mean_raw_probability", "mean_smoothed_probability",
        "peak_raw_probability", "peak_smoothed_probability",
        "n_windows", "core_window_count", "flank_window_count", "bridge_window_count",
    ]
    report_fields = [
        "island_index", "seq_id", "side", "rank", "candidate_pos", "candidate_method",
        "score", "distance_bp", "feature", "evidence", "chosen"
    ]

    save_tsv(f"{args.out_prefix}_refined_gi_intervals.tsv", refined_rows, refined_fields)
    save_tsv(f"{args.out_prefix}_refine_report.tsv", report_rows, report_fields)

    final_rows = build_final_rows(coarse_rows, refined_rows)
    final_fields = [
        "seq_id", "gi_start", "gi_end", "coarse_gi_start", "coarse_gi_end",
        "refined_gi_start", "refined_gi_end", "refine_method", "selection_source",
        "selection_score", "left_anchor_method", "right_anchor_method", "repeat_selected",
        "direct_repeat_seq", "direct_repeat_len", "refine_mode",
        "mean_raw_probability", "mean_smoothed_probability", "peak_raw_probability",
        "peak_smoothed_probability", "n_windows", "core_window_count", "flank_window_count",
        "bridge_window_count"
    ]
    save_tsv(f"{args.out_prefix}_final_gi.tsv", final_rows, final_fields)

    print(f"[OK] window probabilities saved to: {args.out_prefix}_window_probs.tsv")
    print(f"[OK] coarse GI intervals saved to: {args.out_prefix}_coarse_gi_intervals.tsv")
    print(f"[OK] refined GI intervals saved to: {args.out_prefix}_refined_gi_intervals.tsv")
    print(f"[OK] refine report saved to: {args.out_prefix}_refine_report.tsv")
    print(f"[OK] final GI table saved to: {args.out_prefix}_final_gi.tsv")


if __name__ == "__main__":
    main()


# 示例：
# python scripts/predict_fasta_best_v4.py \
#   --genbank 43097.gbk \
#   --weights checkpoints/seq_bio_film/best_gi_model.pth \
#   --config configs/seq_bio_film.yaml \
#   --mge_tsv data/ann/43097_window_mge.tsv \
#   --out_prefix results/43097_v4

# python scripts/predict_fasta_best_v4.py \
#   --fasta 43097.fasta \
#   --weights checkpoints/seq_bio_film/best_gi_model.pth \
#   --config configs/seq_bio_film.yaml \
#   --mge_tsv data/ann/43097_window_mge.tsv \
#   --out_prefix results/43097_v4

# python scripts/predict_fasta_best_v4.py \
#   --genbank 43097.gbk \
#   --fasta 43097.fasta \
#   --weights checkpoints/seq_bio_film/best_gi_model.pth \
#   --config configs/seq_bio_film.yaml \
#   --mge_tsv data/ann/43097_window_mge.tsv \
#   --out_prefix results/43097_v4