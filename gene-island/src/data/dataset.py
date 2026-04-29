import os
import itertools
import numpy as np
import torch
from torch.utils.data import Dataset
from collections import OrderedDict


# ---------------- 21-dim bio features (real biological signals) ----------------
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


def compute_bio_feats(seq: str, k: int = 4) -> torch.Tensor:
    """
    Compute 21-dimensional biological features for a DNA sequence:
      [0]     GC content
      [1]     GC skew
      [2]     AT skew
      [3]     Shannon entropy
      [4]     End-repeat score (first/last 20bp)
      [5:21]  Dinucleotide frequencies (16)
    """
    gc = _gc_content(seq)
    gc_skew = _skew(seq, "G", "C")
    at_skew = _skew(seq, "A", "T")
    ent = _entropy(seq)
    rep = _end_repeat_score(seq, 20)
    dinuc = _dinuc_freq(seq)
    feats = np.concatenate([[gc, gc_skew, at_skew, ent, rep], dinuc]).astype(np.float32)
    return torch.tensor(feats, dtype=torch.float32)


class WindowedGIDataset(Dataset):
    """
    Gene Island windowed dataset.

    Supports:
      - Reverse complement augmentation (aug_revcomp)
      - MGE feature normalization (external compute_train_mge_stats)
      - Bio feature caching for speed
    """

    def __init__(
        self,
        pos_fasta,
        neg_fasta,
        k=4,
        window_bp=2000,
        stride_bp=1000,
        drop_last=True,
        strict_atcg=False,
        mge_window_tsv=None,
        mge_default_zero=True,
        aug_revcomp=False,
        cache_bio_feats=True,
        **kwargs
    ):
        super().__init__()
        self.k = k
        self.window_bp = window_bp
        self.stride_bp = stride_bp
        self.drop_last = drop_last
        self.strict_atcg = strict_atcg
        self.mge_window_tsv = mge_window_tsv
        self.mge_default_zero = mge_default_zero
        self.aug_revcomp = aug_revcomp
        self.cache_bio_feats = cache_bio_feats
        self._bio_feat_cache = None

        # Load fasta
        pos_seqs = self._load_fasta(pos_fasta)
        neg_seqs = self._load_fasta(neg_fasta)

        self.pos_seq_list = [(sid, seq) for sid, seq in pos_seqs.items()]
        self.neg_seq_list = [(sid, seq) for sid, seq in neg_seqs.items()]

        # Build k-mer vocab
        self.vocab = self._build_vocab(k)
        self.vocab_size = len(self.vocab) + 1
        self.pad_id = 0

        # Load MGE features (key: "seq_id:start-end")
        self.mge_feature_dict = {}
        self.mge_dim = 0
        if mge_window_tsv and os.path.exists(mge_window_tsv):
            self.mge_feature_dict, self.mge_feature_cols = self._load_mge_tsv(mge_window_tsv)
            if self.mge_feature_dict:
                first_key = next(iter(self.mge_feature_dict))
                self.mge_dim = len(self.mge_feature_dict[first_key])

        # Generate window samples
        self.samples = []
        for sid, seq in self.pos_seq_list:
            self._add_windows(sid, seq, label=1)
        for sid, seq in self.neg_seq_list:
            self._add_windows(sid, seq, label=0)

        # Reverse complement augmentation
        if self.aug_revcomp:
            self._add_reverse_complement_augmentation()

        # Precompute bio features
        if self.cache_bio_feats and self.samples:
            cached = [compute_bio_feats(s[3], self.k) for s in self.samples]
            self._bio_feat_cache = torch.stack(cached, dim=0).contiguous()

    def _load_fasta(self, path):
        seqs = OrderedDict()
        with open(path, 'r') as f:
            current_id = None
            current_seq = []
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if current_id is not None:
                        seqs[current_id] = ''.join(current_seq)
                    current_id = line[1:].split()[0]
                    current_seq = []
                else:
                    current_seq.append(line.upper())
            if current_id is not None:
                seqs[current_id] = ''.join(current_seq)
        return seqs

    def _build_vocab(self, k):
        bases = ['A', 'T', 'C', 'G']
        kmers = [''.join(p) for p in itertools.product(bases, repeat=k)]
        vocab = {kmer: i + 1 for i, kmer in enumerate(kmers)}
        return vocab

    def _load_mge_tsv(self, path):
        mge_dict = {}
        mge_cols = []
        with open(path, 'r') as f:
            header = f.readline().strip().split('\t')
            # Identify feature columns: skip seq_id, start, end
            skip = {'seq_id', 'start', 'end', 'win_start', 'win_end', 'window_start', 'window_end'}
            mge_cols = [c for c in header if c.strip().lower() not in skip and c.strip() != '']
            feat_indices = [header.index(c) for c in mge_cols]

            for line in f:
                parts = line.strip().split('\t')
                key = parts[0]
                feats = [float(parts[i]) for i in feat_indices]
                mge_dict[key] = np.array(feats, dtype=np.float32)
        return mge_dict, mge_cols

    def _add_windows(self, seq_id, seq, label):
        L = len(seq)
        for start in range(0, L - self.window_bp + 1, self.stride_bp):
            end = start + self.window_bp
            window_seq = seq[start:end]
            if self.strict_atcg and not all(c in 'ATCG' for c in window_seq):
                continue
            self.samples.append((seq_id, start, end, window_seq, label))
        if not self.drop_last and L % self.stride_bp != 0:
            start = L - self.window_bp
            if start >= 0:
                end = L
                window_seq = seq[start:end]
                if not (self.strict_atcg and not all(c in 'ATCG' for c in window_seq)):
                    self.samples.append((seq_id, start, end, window_seq, label))

    def _add_reverse_complement_augmentation(self):
        comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
        def revcomp(seq):
            return ''.join(comp[c] for c in reversed(seq) if c in comp)
        new_samples = []
        for sample in self.samples:
            seq_id, start, end, window_seq, label = sample
            rc_seq = revcomp(window_seq)
            new_samples.append((seq_id, start, end, rc_seq, label))
        self.samples.extend(new_samples)

    def __getitem__(self, idx):
        seq_id, start, end, window_seq, label = self.samples[idx]

        # tokenize
        kmers = [window_seq[i:i+self.k] for i in range(len(window_seq)-self.k+1)]
        token_ids = [self.vocab.get(kmer, 0) for kmer in kmers]

        # bio features (cached or compute on the fly)
        if self._bio_feat_cache is not None:
            bio_feats = self._bio_feat_cache[idx]
        else:
            bio_feats = compute_bio_feats(window_seq, self.k)

        # MGE features
        window_key = f"{seq_id}:{start}-{end}"
        if self.mge_dim > 0 and window_key in self.mge_feature_dict:
            mge_feats = self.mge_feature_dict[window_key]
        else:
            mge_feats = np.zeros(self.mge_dim, dtype=np.float32) if self.mge_dim > 0 else np.array([], dtype=np.float32)

        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.ones(len(token_ids), dtype=torch.long),
            'bio_feats': bio_feats,
            'mge_feats': torch.from_numpy(mge_feats),
            'label': torch.tensor(label, dtype=torch.float32)
        }

    def __len__(self):
        return len(self.samples)