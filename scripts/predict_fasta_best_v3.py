import os
import sys
import csv
import yaml
import argparse
import re
from typing import List, Tuple, Dict, Optional, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from Bio import SeqIO

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import (
    compute_bio_feats,
)
from src.data.composition import (
    build_composition_plan,
    compute_comp_feats_with_plan,
    public_comp_feature_groups,
)
from src.data.collate import collate_pad_with_feats
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


# -----------------------------
# basic utils
# -----------------------------

def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_vocab(k: int):
    import itertools
    bases = ["A", "T", "C", "G"]
    kmers = ["".join(p) for p in itertools.product(bases, repeat=k)]
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    for idx, kmer in enumerate(kmers):
        vocab[kmer] = idx + 4
    return vocab


def _pick_col(fieldnames: List[str], candidates: List[str], required: bool = True):
    for c in candidates:
        if c in fieldnames:
            return c
    if required:
        raise KeyError(f"Missing required columns {candidates}, got fieldnames={fieldnames}")
    return None


# -----------------------------
# MGE features: TSV
# -----------------------------

def load_mge_features(tsv_path: Optional[str]) -> Dict[Tuple[str, int, int], np.ndarray]:
    """
    读取 window_mge_features.tsv，只取 ratio4 + has4 => 8维
    兼容列名:
      seq_id
      start/end   或   win_start/win_end
    key: (seq_id, start, end)
    """
    if not tsv_path:
        return {}

    m = {}
    with open(tsv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"MGE TSV has no header: {tsv_path}")

        fieldnames = [x.strip() if x is not None else "" for x in reader.fieldnames]
        reader.fieldnames = fieldnames

        seq_col = _pick_col(fieldnames, ["seq_id"])
        start_col = _pick_col(fieldnames, ["start", "win_start", "window_start"])
        end_col = _pick_col(fieldnames, ["end", "win_end", "window_end"])

        for row in reader:
            row = {
                (k.strip() if isinstance(k, str) else k):
                (v.strip() if isinstance(v, str) else v)
                for k, v in row.items()
            }

            key = (row[seq_col], int(row[start_col]), int(row[end_col]))
            feats = [
                float(row.get("ratio_transposase", 0.0) or 0.0),
                float(row.get("ratio_integrase", 0.0) or 0.0),
                float(row.get("ratio_relaxase", 0.0) or 0.0),
                float(row.get("ratio_conjugation", 0.0) or 0.0),
                float(row.get("has_transposase", 0.0) or 0.0),
                float(row.get("has_integrase", 0.0) or 0.0),
                float(row.get("has_relaxase", 0.0) or 0.0),
                float(row.get("has_conjugation", 0.0) or 0.0),
            ]
            m[key] = np.array(feats, dtype=np.float32)
    return m


# -----------------------------
# MGE features: GenBank
# -----------------------------

def classify_mge_type(text: str) -> Optional[str]:
    """
    根据 product/gene/note 文本将注释归类为 4 类 MGE:
      transposase / integrase / relaxase / conjugation
    """
    if not text:
        return None

    s = text.lower()

    # 简单去噪
    s = s.replace("integral membrane", " ")
    if "transferase" in s and "conjug" not in s:
        s = s.replace("transferase", " ")

    if re.search(r"\b(transposase|insertion sequence|is element|transposon|dde transposase|tnp[a-z0-9_-]*)\b", s):
        return "transposase"

    if re.search(r"\b(integrase|site-specific recombinase|recombinase|inti\b|int\b)\b", s):
        return "integrase"

    if re.search(r"\b(relaxase|mob[a-z0-9_-]*|trw[c]\b|trai\b)\b", s):
        return "relaxase"

    if re.search(r"\b(conjug|type\s*iv|t4ss|virb[0-9a-z_-]*|tra[a-z0-9_-]*|mating pair formation)\b", s):
        return "conjugation"

    return None


def _extract_mge_annotations_from_gb(
    gb_path: str
) -> Dict[str, List[Tuple[int, int, str]]]:
    """
    从 gb/gbff 中抽取:
      seq_id -> [(start, end, mge_type), ...]
    坐标使用 0-based, end-exclusive
    """
    ann_by_seq: Dict[str, List[Tuple[int, int, str]]] = {}

    for rec in SeqIO.parse(gb_path, "genbank"):
        seq_id = rec.id
        ann_by_seq.setdefault(seq_id, [])

        for feat in rec.features:
            if feat.type != "CDS":
                continue

            try:
                start = int(feat.location.start)
                end = int(feat.location.end)
            except Exception:
                continue

            qualifiers = feat.qualifiers if feat.qualifiers else {}
            product = " ".join(qualifiers.get("product", []))
            gene = " ".join(qualifiers.get("gene", []))
            note = " ".join(qualifiers.get("note", []))
            locus_tag = " ".join(qualifiers.get("locus_tag", []))

            text = " ".join([product, gene, note, locus_tag]).strip()
            mge_type = classify_mge_type(text)

            if mge_type is not None and end > start:
                ann_by_seq[seq_id].append((start, end, mge_type))

    return ann_by_seq


def _iter_windows_for_length(seq_len: int, window_bp: int, stride_bp: int, drop_last: bool):
    """
    生成与 PredictWindowDataset 完全一致的窗口。
    """
    if seq_len < window_bp:
        if (not drop_last):
            yield 0, seq_len
        return

    starts = list(range(0, seq_len - window_bp + 1, stride_bp))
    for start in starts:
        yield start, start + window_bp

    if not drop_last:
        tail_start = seq_len - window_bp
        if tail_start >= 0 and (len(starts) == 0 or tail_start != starts[-1]):
            yield tail_start, tail_start + window_bp


def load_mge_features_from_gb(
    gb_path: str,
    window_bp: int,
    stride_bp: int,
    drop_last: bool = True,
    dump_tsv_path: Optional[str] = None,
) -> Dict[Tuple[str, int, int], np.ndarray]:
    """
    从 gb/gbff 中直接生成 window-level 8维 MGE features:
      [ratio_transposase, ratio_integrase, ratio_relaxase, ratio_conjugation,
       has_transposase, has_integrase, has_relaxase, has_conjugation]
    """
    ann_by_seq = _extract_mge_annotations_from_gb(gb_path)
    m: Dict[Tuple[str, int, int], np.ndarray] = {}

    rows_to_dump = []

    for rec in SeqIO.parse(gb_path, "genbank"):
        seq_id = rec.id
        seq_len = len(rec.seq)
        anns = ann_by_seq.get(seq_id, [])

        for win_start, win_end in _iter_windows_for_length(seq_len, window_bp, stride_bp, drop_last):
            total_len = max(1, win_end - win_start)

            counts = {
                "transposase": 0,
                "integrase": 0,
                "relaxase": 0,
                "conjugation": 0,
            }

            for feat_start, feat_end, feat_type in anns:
                overlap = max(0, min(win_end, feat_end) - max(win_start, feat_start))
                if overlap > 0:
                    counts[feat_type] += overlap

            ratio_transposase = counts["transposase"] / total_len
            ratio_integrase = counts["integrase"] / total_len
            ratio_relaxase = counts["relaxase"] / total_len
            ratio_conjugation = counts["conjugation"] / total_len

            has_transposase = 1.0 if counts["transposase"] > 0 else 0.0
            has_integrase = 1.0 if counts["integrase"] > 0 else 0.0
            has_relaxase = 1.0 if counts["relaxase"] > 0 else 0.0
            has_conjugation = 1.0 if counts["conjugation"] > 0 else 0.0

            feat_vec = np.array([
                ratio_transposase,
                ratio_integrase,
                ratio_relaxase,
                ratio_conjugation,
                has_transposase,
                has_integrase,
                has_relaxase,
                has_conjugation,
            ], dtype=np.float32)

            key = (seq_id, int(win_start), int(win_end))
            m[key] = feat_vec

            rows_to_dump.append({
                "seq_id": seq_id,
                "start": int(win_start),
                "end": int(win_end),
                "ratio_transposase": ratio_transposase,
                "ratio_integrase": ratio_integrase,
                "ratio_relaxase": ratio_relaxase,
                "ratio_conjugation": ratio_conjugation,
                "has_transposase": int(has_transposase),
                "has_integrase": int(has_integrase),
                "has_relaxase": int(has_relaxase),
                "has_conjugation": int(has_conjugation),
            })

    if dump_tsv_path:
        dump_dir = os.path.dirname(dump_tsv_path)
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)

        with open(dump_tsv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow([
                "seq_id",
                "start",
                "end",
                "ratio_transposase",
                "ratio_integrase",
                "ratio_relaxase",
                "ratio_conjugation",
                "has_transposase",
                "has_integrase",
                "has_relaxase",
                "has_conjugation",
            ])
            for row in rows_to_dump:
                w.writerow([
                    row["seq_id"],
                    row["start"],
                    row["end"],
                    f"{row['ratio_transposase']:.6f}",
                    f"{row['ratio_integrase']:.6f}",
                    f"{row['ratio_relaxase']:.6f}",
                    f"{row['ratio_conjugation']:.6f}",
                    row["has_transposase"],
                    row["has_integrase"],
                    row["has_relaxase"],
                    row["has_conjugation"],
                ])

        print(f"[OK] Derived window MGE TSV saved to: {dump_tsv_path}")

    return m


# -----------------------------
# dataset
# -----------------------------
class PredictWindowDataset(Dataset):
    """
    对输入 fasta 做窗口切分，用于预测。

    返回：
      input_ids, attention_mask, bio_feats, mge_feats, comp_feats, dummy_y,
      seq_id, start, end, mge_matched, used_zero_mge
    """

    def __init__(
        self,
        fasta_path: str,
        k: int = 4,
        window_bp: int = 3000,
        stride_bp: int = 500,
        drop_last: bool = True,
        mge_tsv: Optional[str] = None,
        mge_gb: Optional[str] = None,
        derived_mge_dump_tsv: Optional[str] = None,
        mge_default_zero: bool = True,
        strict_mge: bool = False,
        use_comp_feats: bool = True,
        rckmer_k: int = 5,
        use_zcurve_feats: bool = True,
        composition_features=None,
    ):
        self.fasta_path = fasta_path
        self.k = int(k)
        self.window_bp = int(window_bp)
        self.stride_bp = int(stride_bp)
        self.drop_last = bool(drop_last)
        self.mge_default_zero = bool(mge_default_zero)
        self.strict_mge = bool(strict_mge)
        self.use_comp_feats = bool(use_comp_feats)
        self.rckmer_k = int(rckmer_k)
        self.use_zcurve_feats = bool(use_zcurve_feats)
        self.composition_features = composition_features

        self.vocab = build_vocab(self.k)
        self.pad_id = self.vocab["<PAD>"]
        self.unk_id = self.vocab["<UNK>"]
        self.cls_id = self.vocab["<CLS>"]
        self.sep_id = self.vocab["<SEP>"]

        if mge_tsv and mge_gb:
            raise ValueError("Please provide only one of --mge_tsv or --mge_gb, not both.")

        if mge_gb:
            print(f"[INFO] loading MGE features from GenBank: {mge_gb}")
            self.mge_map = load_mge_features_from_gb(
                gb_path=mge_gb,
                window_bp=self.window_bp,
                stride_bp=self.stride_bp,
                drop_last=self.drop_last,
                dump_tsv_path=derived_mge_dump_tsv,
            )
        else:
            self.mge_map = load_mge_features(mge_tsv)

        self.mge_dim = 8

        if self.use_comp_feats:
            self.comp_feature_plan = build_composition_plan(
                rckmer_k=self.rckmer_k,
                use_zcurve_feats=self.use_zcurve_feats,
                composition_features=self.composition_features,
            )
            self.comp_feature_groups = public_comp_feature_groups(self.comp_feature_plan)
            self.comp_dim = sum(g["dim"] for g in self.comp_feature_groups)
            rckmer_specs = [s for s in self.comp_feature_plan if s["name"] == "rckmer"]
            self.rckmer_vocab = rckmer_specs[0].get("vocab") if rckmer_specs else None
            self.rckmer_dim = sum(s["dim"] for s in self.comp_feature_plan if s["name"] == "rckmer")
            self.zcurve_dim = sum(s["dim"] for s in self.comp_feature_plan if s["name"].startswith("zcurve"))
        else:
            self.rckmer_vocab = None
            self.rckmer_dim = 0
            self.zcurve_dim = 0
            self.comp_dim = 0
            self.comp_feature_plan = []
            self.comp_feature_groups = []

        self.samples: List[Tuple[str, int, int, str]] = []
        self.total_windows = 0
        self.short_seq_kept = 0

        for rec in SeqIO.parse(self.fasta_path, "fasta"):
            seq_id = rec.id
            seq = str(rec.seq).upper().strip()

            if len(seq) < self.window_bp:
                if (not self.drop_last) and len(seq) >= self.k:
                    self.samples.append((seq_id, 0, len(seq), seq))
                    self.short_seq_kept += 1
                continue

            starts = list(range(0, len(seq) - self.window_bp + 1, self.stride_bp))
            for start in starts:
                end = start + self.window_bp
                self.samples.append((seq_id, start, end, seq[start:end]))

            if not self.drop_last:
                tail_start = len(seq) - self.window_bp
                if tail_start >= 0 and (len(starts) == 0 or tail_start != starts[-1]):
                    self.samples.append((seq_id, tail_start, tail_start + self.window_bp, seq[tail_start:tail_start + self.window_bp]))

        self.total_windows = len(self.samples)

    def encode(self, seq: str) -> torch.Tensor:
        seq = seq.upper()
        token_ids = [self.cls_id]
        for i in range(len(seq) - self.k + 1):
            kmer = seq[i:i + self.k]
            if all(c in "ATCG" for c in kmer):
                token_ids.append(self.vocab.get(kmer, self.unk_id))
            else:
                token_ids.append(self.unk_id)
        token_ids.append(self.sep_id)
        return torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def __getitem__(self, idx: int):
        seq_id, start, end, window_seq = self.samples[idx]

        input_ids = self.encode(window_seq)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        bio_feats = compute_bio_feats(window_seq)

        key = (seq_id, int(start), int(end))
        arr = self.mge_map.get(key)
        mge_matched = arr is not None
        used_zero_mge = False

        if arr is None:
            if self.strict_mge or (not self.mge_default_zero):
                raise KeyError(
                    f"MGE feature not found for window {key}. "
                    f"Check: same window_bp/stride_bp, same seq_id, 0-based end-exclusive coordinates."
                )
            arr = np.zeros(self.mge_dim, dtype=np.float32)
            used_zero_mge = True

        mge_feats = torch.tensor(arr, dtype=torch.float32)

        if self.use_comp_feats:
            comp_feats = compute_comp_feats_with_plan(window_seq, self.comp_feature_plan)
        else:
            comp_feats = torch.zeros(self.comp_dim, dtype=torch.float32)

        dummy_y = torch.tensor(0.0, dtype=torch.float32)

        return (
            input_ids,
            attention_mask,
            bio_feats,
            mge_feats,
            comp_feats,
            dummy_y,
            seq_id,
            start,
            end,
            int(mge_matched),
            int(used_zero_mge),
        )


def collate_with_seqinfo(batch, pad_id=0):
    base_batch = [(x[0], x[1], x[2], x[3], x[4], x[5]) for x in batch]
    seq_ids = [x[6] for x in batch]
    starts = [x[7] for x in batch]
    ends = [x[8] for x in batch]
    mge_matched = [x[9] for x in batch]
    used_zero_mge = [x[10] for x in batch]

    input_ids, attn, bio, mge, comp, y = collate_pad_with_feats(base_batch, pad_id=pad_id)
    return input_ids, attn, bio, mge, comp, y, seq_ids, starts, ends, mge_matched, used_zero_mge


def load_weights_flexibly(model, weights_path, device):
    ckpt = torch.load(weights_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt
    validate_checkpoint_matches_model(model, state_dict, weights_path)
    model.load_state_dict(state_dict, strict=True)
    return model


def _checkpoint_comp_arch(state_dict: Dict[str, torch.Tensor]) -> str:
    if any(k.startswith("comp_feature_") for k in state_dict):
        return "feature_branches"
    if any(k.startswith(("comp_branch.", "comp_residual.", "comp_film.")) for k in state_dict):
        return "legacy_comp"
    return "no_comp"


def _model_comp_arch(model) -> str:
    if not getattr(model, "use_comp_feats", False):
        return "no_comp"
    if getattr(model, "use_comp_feature_branches", False):
        return "feature_branches"
    return "legacy_comp"


def _shape_mismatches(model_state: Dict[str, torch.Tensor], ckpt_state: Dict[str, torch.Tensor]):
    mismatches = []
    for key, ckpt_value in ckpt_state.items():
        model_value = model_state.get(key)
        if model_value is None:
            continue
        if tuple(model_value.shape) != tuple(ckpt_value.shape):
            mismatches.append((key, tuple(model_value.shape), tuple(ckpt_value.shape)))
    return mismatches


def validate_checkpoint_matches_model(model, state_dict: Dict[str, torch.Tensor], weights_path: str):
    model_state = model.state_dict()
    missing = [k for k in model_state.keys() if k not in state_dict]
    unexpected = [k for k in state_dict.keys() if k not in model_state]
    mismatches = _shape_mismatches(model_state, state_dict)

    model_arch = _model_comp_arch(model)
    ckpt_arch = _checkpoint_comp_arch(state_dict)

    if missing or unexpected or mismatches or model_arch != ckpt_arch:
        details = [
            f"Checkpoint/model mismatch: weights={weights_path}",
            f"  config/model composition arch: {model_arch}",
            f"  checkpoint composition arch: {ckpt_arch}",
        ]
        if missing:
            details.append(f"  missing keys ({len(missing)}): {missing[:12]}")
        if unexpected:
            details.append(f"  unexpected keys ({len(unexpected)}): {unexpected[:12]}")
        if mismatches:
            details.append(f"  shape mismatches ({len(mismatches)}): {mismatches[:12]}")
        if model_arch != ckpt_arch:
            details.append("  hint: use configs/k7.yaml with checkpoints/k7, or configs/k7_plus.yaml with checkpoints/k7_plus.")
        raise RuntimeError("\n".join(details))

    print(
        f"[INFO] checkpoint architecture OK: comp_arch={ckpt_arch} "
        f"keys={len(state_dict)} weights={weights_path}"
    )


# -----------------------------
# postprocess helpers (coarse island only)
# -----------------------------

def smooth_probs(probs: List[float], k: int = 5) -> List[float]:
    if k <= 1:
        return list(probs)
    out = []
    n = len(probs)
    left_span = (k - 1) // 2
    right_span = k - left_span - 1
    for i in range(n):
        a = max(0, i - left_span)
        b = min(n, i + right_span + 1)
        out.append(float(sum(probs[a:b]) / max(1, (b - a))))
    return out


def _window_gap_ok(prev_end: int, next_start: int, gap_tolerance_bp: int) -> bool:
    return next_start <= prev_end + gap_tolerance_bp


def decode_candidate_blocks(
    starts: List[int],
    ends: List[int],
    raw_probs: List[float],
    upper_threshold: float,
    lower_threshold: float,
    smooth_k: int,
    gap_tolerance_bp: int,
    max_bridge_neg_windows: int,
    raw_seed_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[float], List[str]]:
    if not starts:
        return [], [], []

    smoothed = smooth_probs(raw_probs, smooth_k)
    n = len(smoothed)
    labels = ["bg"] * n
    candidates: List[Dict[str, Any]] = []
    i = 0

    while i < n:
        seed_ok = (smoothed[i] >= upper_threshold) and (raw_probs[i] >= raw_seed_threshold)
        if not seed_ok:
            i += 1
            continue

        left = i
        right = i
        labels[i] = "core"

        neg_used = 0
        j = i - 1
        while j >= 0:
            if not _window_gap_ok(ends[j], starts[left], gap_tolerance_bp):
                break

            if smoothed[j] >= lower_threshold:
                left = j
                labels[j] = "flank" if smoothed[j] < upper_threshold else "core"
                neg_used = 0
            else:
                neg_used += 1
                if neg_used > max_bridge_neg_windows:
                    break
                left = j
                if labels[j] == "bg":
                    labels[j] = "bridge"
            j -= 1

        neg_used = 0
        j = i + 1
        while j < n:
            if not _window_gap_ok(ends[right], starts[j], gap_tolerance_bp):
                break

            if smoothed[j] >= lower_threshold:
                right = j
                labels[j] = "flank" if smoothed[j] < upper_threshold else "core"
                neg_used = 0
            else:
                neg_used += 1
                if neg_used > max_bridge_neg_windows:
                    break
                right = j
                if labels[j] == "bg":
                    labels[j] = "bridge"
            j += 1

        candidates.append({
            "left": left,
            "right": right,
        })
        i = right + 1

    return candidates, smoothed, labels


def _compute_between_valley(
    left_idx: int,
    right_idx: int,
    raw_probs: List[float],
    smoothed_probs: List[float],
) -> Tuple[Optional[float], Optional[float], float, float]:
    a = left_idx + 1
    b = right_idx
    if a >= b:
        return None, None, 1.0, 1.0

    raw_slice = raw_probs[a:b]
    smooth_slice = smoothed_probs[a:b]
    if not raw_slice:
        return None, None, 1.0, 1.0

    return (
        float(np.min(raw_slice)),
        float(np.min(smooth_slice)),
        float(np.mean(raw_slice)),
        float(np.mean(smooth_slice)),
    )


def merge_candidate_blocks(
    candidates: List[Dict[str, Any]],
    starts: List[int],
    ends: List[int],
    raw_probs: List[float],
    smoothed_probs: List[float],
    upper_threshold: float,
    lower_threshold: float,
    labels: List[str],
    gap_tolerance_bp: int,
    max_bridge_neg_windows: int,
    min_island_bp: int,
    merge_valley_raw_floor: float,
    merge_valley_smoothed_floor: float,
) -> List[Dict[str, Any]]:
    if not candidates:
        return []

    candidates = sorted(candidates, key=lambda x: (x["left"], x["right"]))
    merged_ranges: List[Tuple[int, int]] = []

    cur_left = candidates[0]["left"]
    cur_right = candidates[0]["right"]

    for cand in candidates[1:]:
        nxt_left = cand["left"]
        nxt_right = cand["right"]

        gap_bp = starts[nxt_left] - ends[cur_right]
        neg_windows_between = max(0, nxt_left - cur_right - 1)

        valley_min_raw, valley_min_smoothed, _, _ = _compute_between_valley(
            cur_right, nxt_left, raw_probs, smoothed_probs
        )

        valley_ok = True
        if valley_min_raw is not None:
            valley_ok = (
                valley_min_raw >= merge_valley_raw_floor
                and valley_min_smoothed >= merge_valley_smoothed_floor
            )

        can_merge = (
            (gap_bp <= gap_tolerance_bp)
            and (neg_windows_between <= max_bridge_neg_windows)
            and valley_ok
        )

        if can_merge:
            cur_right = max(cur_right, nxt_right)
        else:
            merged_ranges.append((cur_left, cur_right))
            cur_left, cur_right = nxt_left, nxt_right

    merged_ranges.append((cur_left, cur_right))

    out: List[Dict[str, Any]] = []
    for left, right in merged_ranges:
        gi_start = starts[left]
        gi_end = ends[right]
        if gi_end - gi_start < min_island_bp:
            continue

        raw_slice = raw_probs[left:right + 1]
        smooth_slice = smoothed_probs[left:right + 1]
        label_slice = labels[left:right + 1]

        out.append({
            "left": left,
            "right": right,
            "gi_start": gi_start,
            "gi_end": gi_end,
            "mean_raw_probability": float(np.mean(raw_slice)),
            "mean_smoothed_probability": float(np.mean(smooth_slice)),
            "peak_raw_probability": float(np.max(raw_slice)),
            "peak_smoothed_probability": float(np.max(smooth_slice)),
            "n_windows": int(right - left + 1),
            "core_window_count": int(sum(1 for x in smooth_slice if x >= upper_threshold)),
            "flank_window_count": int(sum(1 for x in smooth_slice if lower_threshold <= x < upper_threshold)),
            "bridge_window_count": int(sum(1 for x in label_slice if x == "bridge")),
        })
    return out


def summarize_sequence_predictions(
    rows: List[Dict[str, Any]],
    smoothed_probs: List[float],
    upper_threshold: float,
    lower_threshold: float,
    islands: List[Dict[str, Any]],
    ood_ratio_threshold: float,
):
    raw_probs = [r["raw_probability"] for r in rows]
    n = len(raw_probs)
    if n == 0:
        return {
            "n_windows": 0,
            "raw_pos_ratio": 0.0,
            "smooth_upper_ratio": 0.0,
            "smooth_lower_ratio": 0.0,
            "n_islands": 0,
            "ood_warning": False,
            "mge_matched_windows": 0,
            "mge_missing_windows": 0,
            "zero_mge_windows": 0,
        }

    raw_pos_ratio = float(sum(p >= upper_threshold for p in raw_probs) / n)
    smooth_upper_ratio = float(sum(p >= upper_threshold for p in smoothed_probs) / n)
    smooth_lower_ratio = float(sum(p >= lower_threshold for p in smoothed_probs) / n)
    ood_warning = bool(n >= 6 and smooth_lower_ratio >= ood_ratio_threshold)

    mge_matched_windows = int(sum(int(r["mge_matched"]) for r in rows))
    zero_mge_windows = int(sum(int(r["used_zero_mge"]) for r in rows))

    return {
        "n_windows": n,
        "raw_pos_ratio": raw_pos_ratio,
        "smooth_upper_ratio": smooth_upper_ratio,
        "smooth_lower_ratio": smooth_lower_ratio,
        "n_islands": len(islands),
        "ood_warning": ood_warning,
        "mge_matched_windows": mge_matched_windows,
        "mge_missing_windows": zero_mge_windows,
        "zero_mge_windows": zero_mge_windows,
    }


# -----------------------------
# main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True, help="input fasta to predict")
    parser.add_argument("--weights", required=True, help="trained model weights")
    parser.add_argument("--config", required=True, help="config yaml")

    parser.add_argument("--mge_tsv", default=None, help="optional window_mge_features.tsv for this fasta")
    parser.add_argument("--mge_gb", default=None, help="optional GenBank (.gb/.gbff), derive window MGE features on the fly")
    parser.add_argument("--derived_mge_dump_tsv", default=None, help="optional path to save derived window MGE TSV when using --mge_gb")

    parser.add_argument("--strict_mge", action="store_true", help="fail if any inference window has no matching MGE feature")
    parser.add_argument("--out_prefix", default="gi_prediction", help="output prefix")
    parser.add_argument("--batch_size", type=int, default=32, help="prediction batch size")

    parser.add_argument("--threshold", type=float, default=None, help="legacy threshold, used as upper_threshold if upper not provided")
    parser.add_argument("--upper_threshold", type=float, default=None, help="core GI threshold")
    parser.add_argument("--lower_threshold", type=float, default=0.60, help="flanking extension threshold")

    parser.add_argument("--smooth_k", type=int, default=5, help="centered smoothing window size")
    parser.add_argument("--min_island_bp", type=int, default=8000, help="minimum merged island length (applied after merge)")
    parser.add_argument("--gap_tolerance_bp", type=int, default=500, help="merge gap tolerance")
    parser.add_argument("--max_bridge_neg_windows", type=int, default=0, help="allow up to N consecutive low-score windows inside one candidate GI")
    parser.add_argument("--ood_ratio_threshold", type=float, default=0.80, help="warn if too many windows exceed lower_threshold")

    parser.add_argument("--raw_seed_threshold", type=float, default=None, help="minimum raw prob required for a seed window; default=max(lower, upper-0.10)")
    parser.add_argument("--merge_valley_raw_floor", type=float, default=None, help="minimum raw probability allowed in the valley between two candidate islands before merge")
    parser.add_argument("--merge_valley_smoothed_floor", type=float, default=None, help="minimum smoothed probability allowed in the valley between two candidate islands before merge")
    args = parser.parse_args()

    if args.mge_tsv and args.mge_gb:
        raise ValueError("Please provide only one of --mge_tsv or --mge_gb.")

    cfg = load_config(args.config)

    if torch.cuda.is_available():
        device = torch.device(cfg["training"].get("device", "cuda"))
    else:
        device = torch.device("cpu")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    base_threshold = args.threshold if args.threshold is not None else cfg["training"].get("threshold", 0.5)
    upper_threshold = args.upper_threshold if args.upper_threshold is not None else base_threshold
    lower_threshold = args.lower_threshold
    if upper_threshold < lower_threshold:
        raise ValueError(f"upper_threshold ({upper_threshold}) must be >= lower_threshold ({lower_threshold})")

    raw_seed_threshold = args.raw_seed_threshold
    if raw_seed_threshold is None:
        raw_seed_threshold = max(lower_threshold, upper_threshold - 0.10)

    merge_valley_raw_floor = args.merge_valley_raw_floor
    if merge_valley_raw_floor is None:
        merge_valley_raw_floor = max(0.0, lower_threshold - 0.20)

    merge_valley_smoothed_floor = args.merge_valley_smoothed_floor
    if merge_valley_smoothed_floor is None:
        merge_valley_smoothed_floor = max(0.0, lower_threshold - 0.10)

    mge_tsv = args.mge_tsv if args.mge_tsv is not None else data_cfg.get("mge_window_tsv", None)
    mge_gb = args.mge_gb

    derived_mge_dump_tsv = args.derived_mge_dump_tsv
    if derived_mge_dump_tsv is None and mge_gb:
        derived_mge_dump_tsv = f"{args.out_prefix}_derived_window_mge.tsv"

    ds = PredictWindowDataset(
        fasta_path=args.fasta,
        k=data_cfg["kmer_size"],
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        mge_tsv=mge_tsv,
        mge_gb=mge_gb,
        derived_mge_dump_tsv=derived_mge_dump_tsv,
        mge_default_zero=data_cfg.get("mge_default_zero", True),
        strict_mge=args.strict_mge,
        use_comp_feats=data_cfg.get("use_comp_feats", True),
        rckmer_k=data_cfg.get("rckmer_k", 5),
        use_zcurve_feats=data_cfg.get("use_zcurve_feats", True),
        composition_features=data_cfg.get("composition_features", None),
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda b: collate_with_seqinfo(b, pad_id=ds.pad_id),
    )

    model = build_model_from_cfg(cfg, dataset=ds, vocab_size=len(ds.vocab), pad_id=ds.pad_id).to(device)
    model = load_weights_flexibly(model, args.weights, device)
    model.eval()

    all_rows: List[Dict[str, Any]] = []
    total_mge_matched = 0
    total_zero_mge = 0

    with torch.no_grad():
        for input_ids, attn, bio, mge, comp, _, seq_ids, starts, ends, mge_matched, used_zero_mge in loader:
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            bio = bio.to(device)
            mge = mge.to(device)
            comp = comp.to(device)

            logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
            probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()

            for sid, s, e, p, mm, uz in zip(seq_ids, starts, ends, probs, mge_matched, used_zero_mge):
                total_mge_matched += int(mm)
                total_zero_mge += int(uz)
                all_rows.append({
                    "seq_id": sid,
                    "start": int(s),
                    "end": int(e),
                    "raw_probability": float(p),
                    "mge_matched": int(mm),
                    "used_zero_mge": int(uz),
                })

    all_rows.sort(key=lambda x: (x["seq_id"], x["start"], x["end"]))

    by_seq: Dict[str, List[Dict[str, Any]]] = {}
    for row in all_rows:
        by_seq.setdefault(row["seq_id"], []).append(row)

    per_seq_results: Dict[str, Dict[str, Any]] = {}
    for sid, rows in by_seq.items():
        rows = sorted(rows, key=lambda x: x["start"])
        starts = [x["start"] for x in rows]
        ends = [x["end"] for x in rows]
        raw_probs = [x["raw_probability"] for x in rows]

        candidates, smoothed_probs, labels = decode_candidate_blocks(
            starts=starts,
            ends=ends,
            raw_probs=raw_probs,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            smooth_k=args.smooth_k,
            gap_tolerance_bp=args.gap_tolerance_bp,
            max_bridge_neg_windows=args.max_bridge_neg_windows,
            raw_seed_threshold=raw_seed_threshold,
        )

        islands = merge_candidate_blocks(
            candidates=candidates,
            starts=starts,
            ends=ends,
            raw_probs=raw_probs,
            smoothed_probs=smoothed_probs,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            labels=labels,
            gap_tolerance_bp=args.gap_tolerance_bp,
            max_bridge_neg_windows=args.max_bridge_neg_windows,
            min_island_bp=args.min_island_bp,
            merge_valley_raw_floor=merge_valley_raw_floor,
            merge_valley_smoothed_floor=merge_valley_smoothed_floor,
        )

        summary = summarize_sequence_predictions(
            rows=rows,
            smoothed_probs=smoothed_probs,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            islands=islands,
            ood_ratio_threshold=args.ood_ratio_threshold,
        )

        per_seq_results[sid] = {
            "rows": rows,
            "smoothed_probs": smoothed_probs,
            "labels": labels,
            "islands": islands,
            "summary": summary,
        }

    window_out = f"{args.out_prefix}_window_probs.tsv"
    with open(window_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "seq_id",
            "start",
            "end",
            "raw_probability",
            "smoothed_probability",
            "window_state",
            "mge_matched",
            "used_zero_mge",
            "is_seed",
            "is_above_lower",
        ])
        for sid in sorted(per_seq_results.keys()):
            rows = per_seq_results[sid]["rows"]
            smoothed_probs = per_seq_results[sid]["smoothed_probs"]
            labels = per_seq_results[sid]["labels"]
            for row, sp, lb in zip(rows, smoothed_probs, labels):
                is_seed = int((sp >= upper_threshold) and (row["raw_probability"] >= raw_seed_threshold))
                w.writerow([
                    sid,
                    row["start"],
                    row["end"],
                    f"{row['raw_probability']:.6f}",
                    f"{sp:.6f}",
                    lb,
                    row["mge_matched"],
                    row["used_zero_mge"],
                    is_seed,
                    int(sp >= lower_threshold),
                ])

    interval_out = f"{args.out_prefix}_gi_intervals.tsv"
    with open(interval_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "seq_id",
            "gi_start",
            "gi_end",
            "mean_raw_probability",
            "mean_smoothed_probability",
            "peak_raw_probability",
            "peak_smoothed_probability",
            "n_windows",
            "core_window_count",
            "flank_window_count",
            "bridge_window_count",
        ])
        for sid in sorted(per_seq_results.keys()):
            for gi in per_seq_results[sid]["islands"]:
                w.writerow([
                    sid,
                    gi["gi_start"],
                    gi["gi_end"],
                    f"{gi['mean_raw_probability']:.6f}",
                    f"{gi['mean_smoothed_probability']:.6f}",
                    f"{gi['peak_raw_probability']:.6f}",
                    f"{gi['peak_smoothed_probability']:.6f}",
                    gi["n_windows"],
                    gi["core_window_count"],
                    gi["flank_window_count"],
                    gi["bridge_window_count"],
                ])

    summary_out = f"{args.out_prefix}_seq_summary.tsv"
    with open(summary_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "seq_id",
            "n_windows",
            "raw_pos_ratio",
            "smooth_upper_ratio",
            "smooth_lower_ratio",
            "n_islands",
            "mge_matched_windows",
            "mge_missing_windows",
            "zero_mge_windows",
            "ood_warning",
        ])
        for sid in sorted(per_seq_results.keys()):
            s = per_seq_results[sid]["summary"]
            w.writerow([
                sid,
                s["n_windows"],
                f"{s['raw_pos_ratio']:.6f}",
                f"{s['smooth_upper_ratio']:.6f}",
                f"{s['smooth_lower_ratio']:.6f}",
                s["n_islands"],
                s["mge_matched_windows"],
                s["mge_missing_windows"],
                s["zero_mge_windows"],
                int(s["ood_warning"]),
            ])

    print(f"[OK] Window probabilities saved to: {window_out}")
    print(f"[OK] Merged GI intervals saved to: {interval_out}")
    print(f"[OK] Sequence summary saved to: {summary_out}")
    print(f"[INFO] device={device}")
    print(
        f"[INFO] coarse decode: upper_threshold={upper_threshold} lower_threshold={lower_threshold} "
        f"raw_seed_threshold={raw_seed_threshold:.3f} smooth_k={args.smooth_k} "
        f"min_island_bp={args.min_island_bp} gap_tolerance_bp={args.gap_tolerance_bp} "
        f"max_bridge_neg_windows={args.max_bridge_neg_windows}"
    )
    print(
        f"[INFO] merge valley guard: raw_floor={merge_valley_raw_floor:.3f} "
        f"smoothed_floor={merge_valley_smoothed_floor:.3f}"
    )
    print(
        f"[INFO] model flags: use_seq={model_cfg.get('use_seq', True)} "
        f"use_bio_feats={model_cfg.get('use_bio_feats', True)} "
        f"use_mge_feats={model_cfg.get('use_mge_feats', True)} "
        f"use_comp_feats={model_cfg.get('use_comp_feats', data_cfg.get('use_comp_feats', True))} "
        f"use_mge_branch={model_cfg.get('use_mge_branch', True)} "
        f"use_mge_gating={model_cfg.get('use_mge_gating', True)} "
        f"bio_fusion={model_cfg.get('bio_fusion', 'concat')} "
        f"comp_fusion={model_cfg.get('comp_fusion', 'concat')} "
        f"use_comp_feature_branches={model_cfg.get('use_comp_feature_branches', False)}"
    )
    print(
        f"[INFO] composition features: comp_dim={getattr(ds, 'comp_dim', 0)} "
        f"groups={getattr(ds, 'comp_feature_groups', [])}"
    )
    if getattr(model, "use_comp_feature_branches", False):
        print(f"[INFO] composition branch slices: {getattr(model, 'comp_feature_slices', {})}")
        print(f"[INFO] composition branch fusions: {getattr(model, 'comp_feature_fusions', {})}")
    print(f"[INFO] loaded MGE rows: {len(ds.mge_map)}")
    print(f"[INFO] total inference windows: {ds.total_windows}")
    print(f"[INFO] matched MGE windows: {total_mge_matched}")
    print(f"[INFO] zero-filled MGE windows: {total_zero_mge}")
    if total_zero_mge > 0:
        print("[WARN] Some windows used zero MGE features. Check whether the MGE source matches this exact FASTA and window geometry.")


if __name__ == "__main__":
    main()