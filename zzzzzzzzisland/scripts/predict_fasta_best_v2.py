import os
import sys
import csv
import yaml
import argparse
from functools import partial
from contextlib import nullcontext
from typing import List, Tuple, Dict, Optional, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from Bio import SeqIO

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.models.transformer import GIPredictor
from src.data.dataset import compute_bio_feats
from src.data.collate import collate_pad_with_feats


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


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


# -----------------------------
# MGE features
# -----------------------------

MGE_FEATURE_PREFIX_ORDER = (
    "bp_",
    "count_",
    "ratio_",
    "has_",
    "context_count_",
    "context_density_",
    "nearest_",
    "diversity_",
)


def infer_mge_feature_columns(fieldnames: List[str]) -> List[str]:
    feature_cols = []
    for prefix in MGE_FEATURE_PREFIX_ORDER:
        feature_cols.extend(sorted(col for col in fieldnames if col.startswith(prefix)))
    if not feature_cols:
        raise ValueError(
            "No MGE feature columns found. Expect columns starting with one of "
            f"{MGE_FEATURE_PREFIX_ORDER}."
        )
    return feature_cols


def load_mge_features(tsv_path: Optional[str]) -> Tuple[Dict[Tuple[str, int, int], np.ndarray], int]:
    """
    读取 window_mge_features.tsv，自动读取所有 ratio_* + has_* 特征列
    兼容列名:
      seq_id
      start/end   或   win_start/win_end
    key: (seq_id, start, end)
    """
    if not tsv_path:
        return {}, 0

    m = {}
    with open(tsv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"MGE TSV has no header: {tsv_path}")

        fieldnames = [x.strip() if x is not None else "" for x in reader.fieldnames]
        reader.fieldnames = fieldnames
        feature_cols = infer_mge_feature_columns(fieldnames)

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
            feats = [float(row.get(col, 0.0) or 0.0) for col in feature_cols]
            m[key] = np.array(feats, dtype=np.float32)
    return m, len(feature_cols)


# -----------------------------
# dataset
# -----------------------------
class PredictWindowDataset(Dataset):
    """
    对输入 fasta 做窗口切分，用于预测。

    返回：
      input_ids, attention_mask, bio_feats, mge_feats, dummy_y,
      seq_id, start, end, mge_matched, used_zero_mge, window_index
    """

    def __init__(
        self,
        fasta_path: str,
        k: int = 4,
        window_bp: int = 3000,
        stride_bp: int = 500,
        drop_last: bool = True,
        mge_tsv: Optional[str] = None,
        mge_default_zero: bool = True,
        strict_mge: bool = False,
    ):
        self.fasta_path = fasta_path
        self.k = int(k)
        self.window_bp = int(window_bp)
        self.stride_bp = int(stride_bp)
        self.drop_last = bool(drop_last)
        self.mge_default_zero = bool(mge_default_zero)
        self.strict_mge = bool(strict_mge)

        self.vocab = build_vocab(self.k)
        self.pad_id = self.vocab["<PAD>"]
        self.unk_id = self.vocab["<UNK>"]
        self.cls_id = self.vocab["<CLS>"]
        self.sep_id = self.vocab["<SEP>"]

        self.mge_map, self.mge_dim = load_mge_features(mge_tsv)

        self.samples: List[Tuple[str, int, int, str, int]] = []
        self.total_windows = 0
        self.short_seq_kept = 0

        running_idx = 0
        for rec in SeqIO.parse(self.fasta_path, "fasta"):
            seq_id = rec.id
            seq = str(rec.seq).upper().strip()

            if len(seq) < self.window_bp:
                if (not self.drop_last) and len(seq) >= self.k:
                    self.samples.append((seq_id, 0, len(seq), seq, running_idx))
                    running_idx += 1
                    self.short_seq_kept += 1
                continue

            starts = list(range(0, len(seq) - self.window_bp + 1, self.stride_bp))
            for start in starts:
                end = start + self.window_bp
                self.samples.append((seq_id, start, end, seq[start:end], running_idx))
                running_idx += 1

            if not self.drop_last:
                tail_start = len(seq) - self.window_bp
                if tail_start >= 0 and (len(starts) == 0 or tail_start != starts[-1]):
                    self.samples.append(
                        (seq_id, tail_start, tail_start + self.window_bp, seq[tail_start:tail_start + self.window_bp], running_idx)
                    )
                    running_idx += 1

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

    def __getitem__(self, idx: int):
        seq_id, start, end, window_seq, window_index = self.samples[idx]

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
        dummy_y = torch.tensor(0.0, dtype=torch.float32)

        return (
            input_ids,
            attention_mask,
            bio_feats,
            mge_feats,
            dummy_y,
            seq_id,
            start,
            end,
            int(mge_matched),
            int(used_zero_mge),
            int(window_index),
        )


def collate_with_seqinfo(batch, pad_id=0, default_mge_dim=0):
    base_batch = [(x[0], x[1], x[2], x[3], x[4]) for x in batch]
    seq_ids = [x[5] for x in batch]
    starts = [x[6] for x in batch]
    ends = [x[7] for x in batch]
    mge_matched = [x[8] for x in batch]
    used_zero_mge = [x[9] for x in batch]
    window_indices = [x[10] for x in batch]

    input_ids, attn, bio, mge, y = collate_pad_with_feats(
        base_batch,
        pad_id=pad_id,
        default_mge_dim=default_mge_dim,
    )
    return input_ids, attn, bio, mge, y, seq_ids, starts, ends, mge_matched, used_zero_mge, window_indices


# -----------------------------
# model
# -----------------------------

def model_forward_by_flags(model, input_ids, attn, bio, mge):
    kwargs = {}
    if getattr(model, "use_seq", True):
        kwargs["input_ids"] = input_ids
        kwargs["attention_mask"] = attn
    if getattr(model, "use_bio_feats", True):
        kwargs["bio_feats"] = bio
    if getattr(model, "use_mge_feats", True):
        kwargs["mge_feats"] = mge
    return model(**kwargs)


def load_model_from_config(cfg, vocab_size, pad_id, device, mge_feature_dim):
    model_cfg = cfg["model"]

    model = GIPredictor(
        vocab_size=vocab_size,
        bio_feature_dim=21,
        mge_feature_dim=mge_feature_dim,
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        pad_id=pad_id,
        max_len=model_cfg.get("max_len", 5000),
        use_seq=model_cfg.get("use_seq", True),
        use_bio_feats=model_cfg.get("use_bio_feats", True),
        use_mge_feats=model_cfg.get("use_mge_feats", True),
        use_mge_branch=model_cfg.get("use_mge_branch", True),
        use_mge_gating=model_cfg.get("use_mge_gating", True),
        bio_fusion=model_cfg.get("bio_fusion", "concat"),
        bio_hidden_dim=model_cfg.get("bio_hidden_dim", 64),
        mge_hidden_dim=model_cfg.get("mge_hidden_dim", 64),
        use_bio_norm=model_cfg.get("use_bio_norm", False),
        use_mge_norm=model_cfg.get("use_mge_norm", True),
        bio_mean=model_cfg.get("bio_mean", None),
        bio_std=model_cfg.get("bio_std", None),
        mge_mean=model_cfg.get("mge_mean", None),
        mge_std=model_cfg.get("mge_std", None),
        film_scale=model_cfg.get("film_scale", 0.30),
        branch_importance_gate=model_cfg.get("branch_importance_gate", False),
        branch_gate_hidden_dim=model_cfg.get("branch_gate_hidden_dim", 64),
        cross_attention_fusion=model_cfg.get("cross_attention_fusion", False),
        cross_attention_heads=model_cfg.get("cross_attention_heads", None),
        cross_attention_dropout=model_cfg.get("cross_attention_dropout", 0.1),
    ).to(device)
    return model


def load_weights_flexibly(model, weights_path, device):
    ckpt = torch.load(weights_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        print(f"[INFO] checkpoint keys: {list(ckpt.keys())}")
        if "best_epoch" in ckpt:
            print(f"[INFO] checkpoint best_epoch: {ckpt['best_epoch']}")
        if "best_score" in ckpt:
            print(f"[INFO] checkpoint best_score: {ckpt['best_score']}")
    else:
        state_dict = ckpt
        ckpt = {}
        print("[INFO] raw state_dict checkpoint loaded")

    model.load_state_dict(state_dict, strict=True)
    return model, ckpt


def merge_model_config(cfg, ckpt):
    merged_cfg = dict(cfg["model"])
    ckpt_model_cfg = ckpt.get("model_cfg", {}) if isinstance(ckpt, dict) else {}
    if ckpt_model_cfg:
        merged_cfg.update(ckpt_model_cfg)
    return merged_cfg


# -----------------------------
# postprocess helpers (coarse island only)
# -----------------------------

def smooth_probs(probs: List[float], k: int = 5, mode: str = "mean") -> List[float]:
    """Centered smoothing with correct right boundary semantics."""
    if k <= 1:
        return list(probs)

    out = []
    n = len(probs)
    left_span = (k - 1) // 2
    right_span = k - left_span - 1

    for i in range(n):
        a = max(0, i - left_span)
        b = min(n, i + right_span + 1)
        window = probs[a:b]
        if mode == "median":
            out.append(float(np.median(window)))
        else:
            out.append(float(np.mean(window)))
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
    smooth_mode: str,
    gap_tolerance_bp: int,
    max_bridge_neg_windows: int,
    raw_seed_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[float], List[str]]:
    """
    先找候选区间，不在此阶段做 min_island_bp 过滤。
    seed 需要同时满足 smoothed 和 raw，减少纯平滑制造的假种子。
    """
    if not starts:
        return [], [], []

    smoothed = smooth_probs(raw_probs, smooth_k, mode=smooth_mode)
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

        # 向左扩展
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

        # 向右扩展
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
    """
    只看两个候选块之间真正“中间”的窗口，不含两侧块本身。
    返回：
      valley_min_raw, valley_min_smoothed, valley_mean_raw, valley_mean_smoothed
    若中间没有窗口，则 valley_* 为 None。
    """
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
    min_core_windows: int,
    merge_valley_raw_floor: float,
    merge_valley_smoothed_floor: float,
    merge_valley_mean_smoothed_floor: Optional[float],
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

        valley_min_raw, valley_min_smoothed, valley_mean_raw, valley_mean_smoothed = _compute_between_valley(
            cur_right, nxt_left, raw_probs, smoothed_probs
        )

        valley_ok = True
        if valley_min_raw is not None:
            valley_ok = (
                valley_min_raw >= merge_valley_raw_floor
                and valley_min_smoothed >= merge_valley_smoothed_floor
            )

        if merge_valley_mean_smoothed_floor is not None and valley_mean_smoothed is not None:
            valley_ok = valley_ok and (valley_mean_smoothed >= merge_valley_mean_smoothed_floor)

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

        core_window_count = int(sum(1 for x in smooth_slice if x >= upper_threshold))
        if core_window_count < min_core_windows:
            continue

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
            "core_window_count": core_window_count,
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
            "too_many_zero_mge_warning": False,
            "too_sparse_windows_warning": True,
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
    too_many_zero_mge_warning = (zero_mge_windows / max(1, n)) > 0.5
    too_sparse_windows_warning = n < 5

    return {
        "n_windows": n,
        "raw_pos_ratio": raw_pos_ratio,
        "smooth_upper_ratio": smooth_upper_ratio,
        "smooth_lower_ratio": smooth_lower_ratio,
        "n_islands": len(islands),
        "ood_warning": ood_warning,
        "too_many_zero_mge_warning": too_many_zero_mge_warning,
        "too_sparse_windows_warning": too_sparse_windows_warning,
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
    parser.add_argument("--strict_mge", action="store_true", help="fail if any inference window has no matching MGE feature")
    parser.add_argument("--out_prefix", default="gi_prediction", help="output prefix")
    parser.add_argument("--batch_size", type=int, default=32, help="prediction batch size")
    parser.add_argument("--device", default=None, help="override device, e.g. cpu, cuda, cuda:0")
    parser.add_argument("--use_amp", action="store_true", help="use autocast on CUDA")

    parser.add_argument("--threshold", type=float, default=None, help="deprecated legacy threshold; use --upper_threshold/--lower_threshold or config decode section")
    parser.add_argument("--upper_threshold", type=float, default=None, help="core GI threshold")
    parser.add_argument("--lower_threshold", type=float, default=None, help="flanking extension threshold")

    parser.add_argument("--smooth_k", type=int, default=None, help="centered smoothing window size")
    parser.add_argument("--smooth_mode", choices=["mean", "median"], default=None, help="smoothing mode")
    parser.add_argument("--min_island_bp", type=int, default=None, help="minimum merged island length (applied after merge)")
    parser.add_argument("--min_core_windows", type=int, default=None, help="minimum number of core windows in a merged island")
    parser.add_argument("--gap_tolerance_bp", type=int, default=None, help="merge gap tolerance")
    parser.add_argument("--max_bridge_neg_windows", type=int, default=None, help="allow up to N consecutive low-score windows inside one candidate GI")
    parser.add_argument("--ood_ratio_threshold", type=float, default=None, help="warn if too many windows exceed lower_threshold")

    parser.add_argument("--raw_seed_threshold", type=float, default=None, help="minimum raw prob required for a seed window; default=max(lower, upper-0.10)")
    parser.add_argument("--merge_valley_raw_floor", type=float, default=None, help="minimum raw probability allowed in the valley between two candidate islands before merge")
    parser.add_argument("--merge_valley_smoothed_floor", type=float, default=None, help="minimum smoothed probability allowed in the valley between two candidate islands before merge")
    parser.add_argument("--merge_valley_mean_smoothed_floor", type=float, default=None, help="minimum mean smoothed probability allowed in the valley between two candidate islands before merge")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device(cfg["training"].get("device", "cuda"))
        else:
            device = torch.device("cpu")

    data_cfg = cfg["data"]
    decode_cfg = cfg.get("decode", {})

    if args.threshold is not None:
        print("[WARN] --threshold is deprecated and is only used as a legacy fallback for upper_threshold.")

    upper_threshold = (
        args.upper_threshold
        if args.upper_threshold is not None
        else decode_cfg.get("upper_threshold", args.threshold if args.threshold is not None else 0.85)
    )
    lower_threshold = (
        args.lower_threshold
        if args.lower_threshold is not None
        else decode_cfg.get("lower_threshold", 0.70)
    )
    if upper_threshold < lower_threshold:
        raise ValueError(f"upper_threshold ({upper_threshold}) must be >= lower_threshold ({lower_threshold})")

    raw_seed_threshold = args.raw_seed_threshold
    if raw_seed_threshold is None:
        raw_seed_threshold = decode_cfg.get("raw_seed_threshold", max(lower_threshold, upper_threshold - 0.10))

    merge_valley_raw_floor = args.merge_valley_raw_floor
    if merge_valley_raw_floor is None:
        merge_valley_raw_floor = max(0.0, lower_threshold - 0.20)

    merge_valley_smoothed_floor = args.merge_valley_smoothed_floor
    if merge_valley_smoothed_floor is None:
        merge_valley_smoothed_floor = max(0.0, lower_threshold - 0.10)

    smooth_k = args.smooth_k if args.smooth_k is not None else int(decode_cfg.get("smooth_k", 5))
    smooth_mode = args.smooth_mode if args.smooth_mode is not None else decode_cfg.get("smooth_mode", "mean")
    min_island_bp = args.min_island_bp if args.min_island_bp is not None else int(decode_cfg.get("min_island_bp", 8000))
    min_core_windows = args.min_core_windows if args.min_core_windows is not None else int(decode_cfg.get("min_core_windows", 1))
    gap_tolerance_bp = args.gap_tolerance_bp if args.gap_tolerance_bp is not None else int(decode_cfg.get("gap_tolerance_bp", 500))
    max_bridge_neg_windows = (
        args.max_bridge_neg_windows
        if args.max_bridge_neg_windows is not None
        else int(decode_cfg.get("max_bridge_neg_windows", 0))
    )
    ood_ratio_threshold = (
        args.ood_ratio_threshold
        if args.ood_ratio_threshold is not None
        else float(decode_cfg.get("ood_ratio_threshold", 0.80))
    )

    mge_tsv = args.mge_tsv if args.mge_tsv is not None else data_cfg.get("mge_window_tsv", None)

    ds = PredictWindowDataset(
        fasta_path=args.fasta,
        k=data_cfg["kmer_size"],
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        mge_tsv=mge_tsv,
        mge_default_zero=data_cfg.get("mge_default_zero", True),
        strict_mge=args.strict_mge,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=partial(collate_with_seqinfo, pad_id=ds.pad_id, default_mge_dim=ds.mge_dim),
    )

    ckpt_probe = torch.load(args.weights, map_location=device)
    merged_model_cfg = merge_model_config(cfg, ckpt_probe if isinstance(ckpt_probe, dict) else {})
    model_cfg = merged_model_cfg
    model = load_model_from_config(
        cfg={**cfg, "model": merged_model_cfg},
        vocab_size=len(ds.vocab),
        pad_id=ds.pad_id,
        device=device,
        mge_feature_dim=ds.mge_dim,
    )
    model, ckpt = load_weights_flexibly(model, args.weights, device)
    model.eval()

    all_rows: List[Dict[str, Any]] = []
    total_mge_matched = 0
    total_zero_mge = 0

    with torch.no_grad():
        for input_ids, attn, bio, mge, _, seq_ids, starts, ends, mge_matched, used_zero_mge, window_indices in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)

            with autocast_context(device, args.use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge)
                probs = torch.sigmoid(logits).detach().float().cpu().numpy().tolist()

            for sid, s, e, p, mm, uz, widx in zip(seq_ids, starts, ends, probs, mge_matched, used_zero_mge, window_indices):
                total_mge_matched += int(mm)
                total_zero_mge += int(uz)
                all_rows.append({
                    "seq_id": sid,
                    "window_index": int(widx),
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
            smooth_k=smooth_k,
            smooth_mode=smooth_mode,
            gap_tolerance_bp=gap_tolerance_bp,
            max_bridge_neg_windows=max_bridge_neg_windows,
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
            gap_tolerance_bp=gap_tolerance_bp,
            max_bridge_neg_windows=max_bridge_neg_windows,
            min_island_bp=min_island_bp,
            min_core_windows=min_core_windows,
            merge_valley_raw_floor=merge_valley_raw_floor,
            merge_valley_smoothed_floor=merge_valley_smoothed_floor,
            merge_valley_mean_smoothed_floor=args.merge_valley_mean_smoothed_floor,
        )

        summary = summarize_sequence_predictions(
            rows=rows,
            smoothed_probs=smoothed_probs,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
            islands=islands,
            ood_ratio_threshold=ood_ratio_threshold,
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
            "window_index",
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
                    row["window_index"],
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
            "island_index",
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
            for island_idx, gi in enumerate(per_seq_results[sid]["islands"], start=1):
                w.writerow([
                    sid,
                    island_idx,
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
            "too_many_zero_mge_warning",
            "too_sparse_windows_warning",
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
                int(s["too_many_zero_mge_warning"]),
                int(s["too_sparse_windows_warning"]),
            ])

    meta_out = f"{args.out_prefix}_run_meta.yaml"
    with open(meta_out, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "args": vars(args),
                "device": str(device),
                "config": cfg,
                "effective_model_cfg": merged_model_cfg,
                "checkpoint_keys": list(ckpt.keys()) if isinstance(ckpt, dict) else [],
                "decode": {
                    "upper_threshold": float(upper_threshold),
                    "lower_threshold": float(lower_threshold),
                    "smooth_k": int(smooth_k),
                    "smooth_mode": smooth_mode,
                    "raw_seed_threshold": float(raw_seed_threshold),
                    "min_island_bp": int(min_island_bp),
                    "min_core_windows": int(min_core_windows),
                    "gap_tolerance_bp": int(gap_tolerance_bp),
                    "max_bridge_neg_windows": int(max_bridge_neg_windows),
                    "ood_ratio_threshold": float(ood_ratio_threshold),
                    "merge_valley_raw_floor": float(merge_valley_raw_floor),
                    "merge_valley_smoothed_floor": float(merge_valley_smoothed_floor),
                    "merge_valley_mean_smoothed_floor": args.merge_valley_mean_smoothed_floor,
                },
                "coordinate_system": {
                    "window": "0-based, end-exclusive",
                    "gi_intervals": "0-based, end-exclusive",
                },
                "window_count": ds.total_windows,
                "mge_dim": ds.mge_dim,
                "loaded_mge_rows": len(ds.mge_map),
            },
            f,
            sort_keys=False,
            allow_unicode=False,
        )

    print(f"[OK] Window probabilities saved to: {window_out}")
    print(f"[OK] Merged GI intervals saved to: {interval_out}")
    print(f"[OK] Sequence summary saved to: {summary_out}")
    print(f"[OK] Run metadata saved to: {meta_out}")
    print(f"[INFO] device={device}")
    print(
        f"[INFO] coarse decode: upper_threshold={upper_threshold} lower_threshold={lower_threshold} "
        f"raw_seed_threshold={raw_seed_threshold:.3f} smooth_k={smooth_k} "
        f"smooth_mode={smooth_mode} min_island_bp={min_island_bp} "
        f"min_core_windows={min_core_windows} gap_tolerance_bp={gap_tolerance_bp} "
        f"max_bridge_neg_windows={max_bridge_neg_windows}"
    )
    print(
        f"[INFO] merge valley guard: raw_floor={merge_valley_raw_floor:.3f} "
        f"smoothed_floor={merge_valley_smoothed_floor:.3f} "
        f"mean_smoothed_floor={args.merge_valley_mean_smoothed_floor}"
    )
    print(
        f"[INFO] model flags: use_seq={model_cfg.get('use_seq', True)} "
        f"use_bio_feats={model_cfg.get('use_bio_feats', True)} "
        f"use_mge_feats={model_cfg.get('use_mge_feats', True)} "
        f"use_mge_branch={model_cfg.get('use_mge_branch', True)} "
        f"use_mge_gating={model_cfg.get('use_mge_gating', True)} "
        f"bio_fusion={model_cfg.get('bio_fusion', 'concat')}"
    )
    print(f"[INFO] loaded MGE rows: {len(ds.mge_map)}")
    print(f"[INFO] total inference windows: {ds.total_windows}")
    print(f"[INFO] matched MGE windows: {total_mge_matched}")
    print(f"[INFO] zero-filled MGE windows: {total_zero_mge}")
    if total_zero_mge > 0:
        print("[WARN] Some windows used zero MGE features. Check whether the MGE TSV was generated for this exact FASTA and window geometry.")


if __name__ == "__main__":
    main()
