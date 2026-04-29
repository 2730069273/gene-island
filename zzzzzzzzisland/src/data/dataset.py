# src/data/dataset.py
import itertools
import csv
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from Bio import SeqIO

from src.utils.logger import setup_logger

logger = setup_logger()


# ---------------- 21-dim bio features ----------------
def _gc_content(seq: str) -> float:
    seq = seq.upper()
    gc = seq.count("G") + seq.count("C")
    valid = sum(seq.count(b) for b in "ATCG")
    return gc / (valid + 1e-8)


def _skew(seq: str, a: str, b: str) -> float:
    seq = seq.upper()
    na, nb = seq.count(a), seq.count(b)
    return (na - nb) / (na + nb + 1e-8)


def _entropy(seq: str) -> float:
    seq = seq.upper()
    counts = np.array([seq.count(b) for b in "ATCG"], dtype=np.float32)
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _dinuc_freq(seq: str) -> np.ndarray:
    seq = seq.upper()
    dinucs = [a + b for a in "ATCG" for b in "ATCG"]  # 16
    idx = {d: i for i, d in enumerate(dinucs)}
    counts = np.zeros(16, dtype=np.float32)
    valid = 0
    for i in range(len(seq) - 1):
        d = seq[i:i + 2]
        if all(c in "ATCG" for c in d):
            counts[idx[d]] += 1
            valid += 1
    if valid > 0:
        counts /= valid
    return counts


def _end_repeat_score(seq: str, flank: int = 20) -> float:
    seq = seq.upper()
    if len(seq) < 2 * flank:
        return 0.0
    L = seq[:flank]
    R = seq[-flank:]
    m = 0
    for i in range(1, flank + 1):
        if L[:i] == R[:i]:
            m = i
        else:
            break
    return m / flank


def compute_bio_feats(seq: str) -> torch.Tensor:
    gc = _gc_content(seq)
    gc_skew = _skew(seq, "G", "C")
    at_skew = _skew(seq, "A", "T")
    ent = _entropy(seq)
    rep = _end_repeat_score(seq, 20)
    dinuc = _dinuc_freq(seq)
    feats = np.concatenate([[gc, gc_skew, at_skew, ent, rep], dinuc]).astype(np.float32)  # 21
    return torch.tensor(feats, dtype=torch.float32)


# ---------------- MGE window features ----------------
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
    """
    自动读取 window-level MGE 特征列。

    为了兼容更丰富的 MGE subtype / context 特征，这里支持多类前缀。
    """
    feature_cols = []
    for prefix in MGE_FEATURE_PREFIX_ORDER:
        feature_cols.extend(sorted(col for col in fieldnames if col.startswith(prefix)))
    if not feature_cols:
        raise ValueError(
            "No MGE feature columns found. Expect columns starting with one of "
            f"{MGE_FEATURE_PREFIX_ORDER}."
        )
    return feature_cols


def load_window_mge_features(tsv_path: str) -> Tuple[Dict[Tuple[str, int, int], np.ndarray], List[str]]:
    """
    读取 window-level MGE 特征。

    必需列:
      - seq_id
      - start / win_start / window_start
      - end / win_end / window_end

    特征列:
      - 所有 ratio_* 列
      - 所有 has_* 列
    """
    m: Dict[Tuple[str, int, int], np.ndarray] = {}

    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"MGE TSV has no header: {tsv_path}")

        fieldnames = [name.strip() for name in reader.fieldnames]
        reader.fieldnames = fieldnames
        feature_cols = infer_mge_feature_columns(fieldnames)

        seq_col = "seq_id"
        start_col = next(
            (col for col in ("start", "win_start", "window_start") if col in fieldnames),
            None,
        )
        end_col = next(
            (col for col in ("end", "win_end", "window_end") if col in fieldnames),
            None,
        )
        if start_col is None or end_col is None:
            raise ValueError(
                f"MGE TSV must contain start/end columns. Got fieldnames={fieldnames}"
            )

        for row in reader:
            sid = row[seq_col]
            ws = int(row[start_col])
            we = int(row[end_col])

            feats = [float(row.get(col, 0.0) or 0.0) for col in feature_cols]
            m[(sid, ws, we)] = np.array(feats, dtype=np.float32)

    return m, feature_cols


# ---------------- Windowed Dataset ----------------
class WindowedGIDataset(Dataset):
    """
    将每条序列按 window_bp 切成多个窗口，每个窗口作为一个样本。

    返回（启用 MGE 时）：
      input_ids: (L,) 变长
      attention_mask: (L,) 全1（padding交给collate）
      bio_feats: (21,)
      mge_feats: (mge_dim,)
      label: float

    如果不传 mge_window_tsv，则 mge_feats 全 0。
    """

    def __init__(
        self,
        pos_fasta: str,
        neg_fasta: str,
        k: int = 4,
        window_bp: int = 1000,
        stride_bp: int = 500,
        drop_last: bool = True,
        strict_atcg: bool = False,
        mge_window_tsv: Optional[str] = None,
        mge_default_zero: bool = True,
        cache_bio_feats: bool = True,
        use_comp_feats: bool = False,
        rckmer_k: int = 5,
        use_zcurve_feats: bool = True,
        composition_features=None,
        **_ignored_kwargs,
    ):
        self.k = k
        self.window_bp = int(window_bp)
        self.stride_bp = int(stride_bp)
        self.drop_last = drop_last
        self.strict_atcg = strict_atcg

        self.vocab = self._build_vocab()
        self.pad_id = self.vocab["<PAD>"]
        self.unk_id = self.vocab["<UNK>"]
        self.cls_id = self.vocab["<CLS>"]
        self.sep_id = self.vocab["<SEP>"]

        # MGE feature map
        self.mge_map: Optional[Dict[Tuple[str, int, int], np.ndarray]] = None
        self.mge_feature_cols: List[str] = []
        self.mge_dim = 0
        self.mge_default_zero = mge_default_zero
        self.cache_bio_feats = bool(cache_bio_feats)
        self._bio_feat_cache: Optional[torch.Tensor] = None
        self.use_comp_feats = bool(use_comp_feats)
        self.comp_dim = 0
        self.comp_feature_groups = []

        if mge_window_tsv:
            logger.info(f"Load MGE window features: {mge_window_tsv}")
            self.mge_map, self.mge_feature_cols = load_window_mge_features(mge_window_tsv)
            self.mge_dim = len(self.mge_feature_cols)
            logger.info(
                f"MGE map loaded: n={len(self.mge_map)} mge_dim={self.mge_dim} "
                f"cols={self.mge_feature_cols}"
            )
        else:
            logger.info("MGE window features: None (disabled)")

        # samples: (seq_id, start0, end0, window_seq, label)
        self.samples: List[Tuple[str, int, int, str, int]] = []

        logger.info(f"Load pos windows: {pos_fasta}")
        self._load_and_split(pos_fasta, label=1)

        logger.info(f"Load neg windows: {neg_fasta}")
        self._load_and_split(neg_fasta, label=0)

        logger.info(
            f"Windowed dataset ready: windows={len(self.samples)} "
            f"k={self.k} window_bp={self.window_bp} stride_bp={self.stride_bp}"
        )

        if self.cache_bio_feats and self.samples:
            logger.info("Precomputing bio feature cache ...")
            cached = [compute_bio_feats(sample[3]) for sample in self.samples]
            self._bio_feat_cache = torch.stack(cached, dim=0).contiguous()
            logger.info(f"Bio feature cache ready: shape={tuple(self._bio_feat_cache.shape)}")

    def _build_vocab(self):
        bases = ["A", "T", "C", "G"]
        kmers = ["".join(p) for p in itertools.product(bases, repeat=self.k)]
        vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
        for idx, kmer in enumerate(kmers):
            vocab[kmer] = idx + 4
        return vocab

    @property
    def vocab_size(self):
        return len(self.vocab)

    def _load_and_split(self, fasta_file: str, label: int):
        kept_seq = 0
        kept_win = 0

        for rec in SeqIO.parse(fasta_file, "fasta"):
            seq_id = rec.id
            seq = str(rec.seq).upper().strip()

            if len(seq) < self.window_bp:
                if not self.drop_last and len(seq) >= self.k:
                    self.samples.append((seq_id, 0, len(seq), seq, label))
                    kept_win += 1
                continue

            if self.strict_atcg and (not all(b in "ATCG" for b in seq)):
                continue

            kept_seq += 1

            # 按窗口切
            for start in range(0, len(seq) - self.window_bp + 1, self.stride_bp):
                end = start + self.window_bp
                window_seq = seq[start:end]

                if self.strict_atcg and (not all(b in "ATCG" for b in window_seq)):
                    continue

                self.samples.append((seq_id, start, end, window_seq, label))
                kept_win += 1

            # 末尾不足window_bp的处理
            if not self.drop_last:
                tail_start = (len(seq) - self.window_bp)
                if tail_start > 0 and (tail_start % self.stride_bp != 0):
                    window_seq = seq[tail_start:tail_start + self.window_bp]
                    self.samples.append((seq_id, tail_start, tail_start + self.window_bp, window_seq, label))
                    kept_win += 1

        logger.info(f"{fasta_file}: seq_kept={kept_seq}, windows_kept={kept_win}")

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
        seq_id, start, end, window_seq, label = self.samples[idx]

        input_ids = self.encode(window_seq)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        if self._bio_feat_cache is not None:
            bio_feats = self._bio_feat_cache[idx]
        else:
            bio_feats = compute_bio_feats(window_seq)

        # --- MGE feats ---
        if self.mge_map is None:
            mge_feats = torch.zeros(self.mge_dim, dtype=torch.float32)
        else:
            key = (seq_id, int(start), int(end))
            arr = self.mge_map.get(key)

            if arr is None:
                if self.mge_default_zero:
                    arr = np.zeros(self.mge_dim, dtype=np.float32)
                else:
                    raise KeyError(
                        f"MGE feature not found for window {key}. "
                        f"Check: (1) window_bp/stride_bp same as feature generation; "
                        f"(2) seq_id identical between FASTA and TSV; "
                        f"(3) coordinate system 0-based end-exclusive."
                    )

            mge_feats = torch.tensor(arr, dtype=torch.float32)

        return input_ids, attention_mask, bio_feats, mge_feats, torch.tensor(label, dtype=torch.float)


# ---------------- (optional) old collate kept here not used ----------------
def gi_collate_fn(batch, pad_id: int = 0):
    """
    batch item:
      (input_ids, attention_mask, bio_feats, mge_feats, label)

    returns dict:
      input_ids: (B, Lmax)
      attention_mask: (B, Lmax)
      bio_feats: (B, 21)
      mge_feats: (B, mge_dim)
      labels: (B,)
    """
    input_ids_list, attn_list, bio_list, mge_list, y_list = zip(*batch)

    max_len = max(x.size(0) for x in input_ids_list)
    B = len(batch)

    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)

    for i, (ids, mask) in enumerate(zip(input_ids_list, attn_list)):
        L = ids.size(0)
        input_ids[i, :L] = ids
        attention_mask[i, :L] = mask

    bio_feats = torch.stack(bio_list, dim=0)   # (B, 21)
    mge_feats = torch.stack(mge_list, dim=0)   # (B, mge_dim)
    labels = torch.stack(y_list, dim=0).view(-1)  # (B,)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "bio_feats": bio_feats,
        "mge_feats": mge_feats,
        "labels": labels,
    }
