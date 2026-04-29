#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import csv
import math
import yaml
import json
import random
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Sequence

import numpy as np
import torch
from Bio import SeqIO

# 按你的工程路径调整
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.models.transformer import GIPredictor
from src.data.dataset import compute_bio_feats
from src.data.collate import collate_pad_with_feats
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags

from interpret_attention import load_dataset_from_cfg, load_weights_flexibly, unpack_item

try:
    from src.data.composition import compute_comp_feats_with_plan
except Exception:
    compute_comp_feats_with_plan = None


IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]",
    "K": "[GT]", "M": "[AC]", "B": "[CGT]", "D": "[AGT]",
    "H": "[ACT]", "V": "[ACG]", "N": "[ACGT]",
}

IUPAC_BASES = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "GC", "W": "AT",
    "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
    "H": "ACT", "V": "ACG", "N": "ACGT",
}

DEGENERACY_TO_CODES = defaultdict(list)
for _code, _bases in IUPAC_BASES.items():
    DEGENERACY_TO_CODES[len(_bases)].append(_code)


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_kmer_vocab(k: int) -> Dict[str, int]:
    # 与你常用工程约定一致：<PAD>=0,<UNK>=1,<CLS>=2,<SEP>=3
    from itertools import product
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    idx = 4
    for p in product("ACGT", repeat=k):
        vocab["".join(p)] = idx
        idx += 1
    return vocab


def encode_sequence_to_ids(seq: str, k: int, vocab: Dict[str, int], max_len: Optional[int] = None):
    seq = seq.upper().replace("U", "T")
    toks = [seq[i:i+k] for i in range(len(seq) - k + 1)] if len(seq) >= k else []
    ids = [vocab["<CLS>"]]
    for t in toks:
        ids.append(vocab.get(t, vocab["<UNK>"]))
    ids.append(vocab["<SEP>"])
    if max_len is not None:
        ids = ids[:max_len]
    attn = [1] * len(ids)
    return ids, attn


def pad_1d(x: List[int], target_len: int, pad_val: int):
    return x + [pad_val] * (target_len - len(x))


def iupac_to_regex(motif: str) -> str:
    parts = []
    for ch in motif.upper():
        if ch not in IUPAC:
            raise ValueError(f"Unsupported motif char: {ch}")
        parts.append(IUPAC[ch])
    return "".join(parts)


def revcomp(seq: str) -> str:
    comp = str.maketrans("ACGTacgt", "TGCAtgca")
    return seq.translate(comp)[::-1]


def gc_fraction(seq: str) -> float:
    seq = seq.upper()
    if not seq:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq)


def expected_gc_fraction_for_code(code: str) -> float:
    bases = IUPAC_BASES[code.upper()]
    gc = sum(1 for base in bases if base in "GC")
    return gc / len(bases)


def motif_expected_gc_fraction(motif: str) -> float:
    if not motif:
        return 0.0
    return sum(expected_gc_fraction_for_code(ch) for ch in motif.upper()) / len(motif)


def motif_degeneracy_signature(motif: str) -> Tuple[int, ...]:
    return tuple(len(IUPAC_BASES[ch]) for ch in motif.upper())


def random_gc_matched(length: int, gc: float, rng: random.Random) -> str:
    n_gc = int(round(length * gc))
    n_at = max(0, length - n_gc)
    arr = [rng.choice("GC") for _ in range(n_gc)] + [rng.choice("AT") for _ in range(n_at)]
    rng.shuffle(arr)
    return "".join(arr)


def perturb_subseq(subseq: str, mode: str, rng: random.Random) -> str:
    if mode == "shuffle":
        arr = list(subseq)
        rng.shuffle(arr)
        return "".join(arr)
    if mode == "random_gc_matched":
        return random_gc_matched(len(subseq), gc_fraction(subseq), rng)
    if mode == "mask_N":
        return "N" * len(subseq)
    raise ValueError(f"Unsupported perturb mode: {mode}")


def generate_control_motif(
    motif: str,
    rng: random.Random,
    strategy: str = "degeneracy_gc_matched",
    max_tries: int = 200,
) -> str:
    motif = motif.upper()
    target_gc = motif_expected_gc_fraction(motif)
    signature = motif_degeneracy_signature(motif)

    if strategy == "shuffle":
        arr = list(motif)
        for _ in range(max_tries):
            rng.shuffle(arr)
            cand = "".join(arr)
            if cand != motif:
                return cand
        return motif

    if strategy == "gc_matched":
        concrete = random_gc_matched(len(motif), target_gc, rng)
        if concrete == motif:
            concrete = concrete[::-1]
        return concrete

    def sample_degenerate() -> str:
        chars = []
        for ch in motif:
            card = len(IUPAC_BASES[ch])
            pool = DEGENERACY_TO_CODES[card]
            if len(pool) == 1:
                chars.append(pool[0])
            else:
                choices = [code for code in pool if code != ch]
                chars.append(rng.choice(choices or pool))
        return "".join(chars)

    if strategy == "degeneracy_matched":
        for _ in range(max_tries):
            cand = sample_degenerate()
            if cand != motif:
                return cand
        return motif

    if strategy == "degeneracy_gc_matched":
        best = motif
        best_gap = float("inf")
        for _ in range(max_tries):
            cand = sample_degenerate()
            if cand == motif:
                continue
            gap = abs(motif_expected_gc_fraction(cand) - target_gc)
            if gap < best_gap:
                best = cand
                best_gap = gap
            if gap <= (0.5 / max(1, len(motif))):
                return cand
        return best

    raise ValueError(f"Unsupported control strategy: {strategy}")


def log_choose(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_test_greater(k: int, n: int, p: float = 0.5) -> float:
    if n <= 0:
        return 1.0
    if p <= 0:
        return 1.0 if k <= 0 else 0.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    logs = []
    log_p = math.log(p)
    log_q = math.log1p(-p)
    for x in range(k, n + 1):
        logs.append(log_choose(n, x) + x * log_p + (n - x) * log_q)
    max_log = max(logs)
    return min(1.0, sum(math.exp(value - max_log) for value in logs) * math.exp(max_log))


def read_table(path: str) -> List[Dict[str, str]]:
    delimiter = "\t" if path.lower().endswith(".tsv") else ","
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def motif_rows_to_patterns(rows: List[Dict[str, str]]) -> List[Tuple[str, str]]:
    patterns: List[Tuple[str, str]] = []
    for row in rows:
        motif_id = row.get("motif_id", "")
        label = motif_id or row.get("seed", "")
        pattern = motif_id.split("-", 1)[1] if "-" in motif_id else row.get("seed", label)
        if pattern:
            patterns.append((label, pattern))
    return patterns


def canonical_motif_label(label: str) -> str:
    label = (label or "").strip()
    if "-" in label:
        left, right = label.split("-", 1)
        if left.isdigit():
            return right
    return label


def load_motif_patterns(args) -> List[Tuple[str, str]]:
    patterns: List[Tuple[str, str]] = []
    if args.motifs:
        for motif in args.motifs:
            patterns.append((motif, motif))

    if args.motif_summary:
        rows = read_table(args.motif_summary)
        if args.only_test_evalue is not None:
            filtered = []
            for row in rows:
                try:
                    test_evalue = float(row.get("test_evalue", "nan"))
                except Exception:
                    test_evalue = float("nan")
                if test_evalue <= args.only_test_evalue:
                    filtered.append(row)
            rows = filtered
        if args.top_motifs > 0:
            rows = rows[:args.top_motifs]
        patterns.extend(motif_rows_to_patterns(rows))

    seen = set()
    unique: List[Tuple[str, str]] = []
    for label, pattern in patterns:
        key = (label, pattern)
        if key in seen:
            continue
        seen.add(key)
        unique.append((label, pattern))
    if not unique:
        raise ValueError("No motifs were provided. Use --motifs and/or --motif_summary.")
    return unique


def find_motif_hits(seq: str, motif: str, both_strands: bool = True) -> List[Tuple[int, int, str, str]]:
    """
    return: (start, end, strand, matched_seq)
    start/end 为 0-based half-open
    """
    seq_u = seq.upper()
    pat_f = re.compile(iupac_to_regex(motif))
    hits = []
    for m in pat_f.finditer(seq_u):
        hits.append((m.start(), m.end(), "+", m.group(0)))
    if both_strands:
        rc_motif = revcomp(motif.upper())
        if rc_motif != motif.upper():
            pat_r = re.compile(iupac_to_regex(rc_motif))
            for m in pat_r.finditer(seq_u):
                hits.append((m.start(), m.end(), "-", m.group(0)))
    hits.sort(key=lambda x: (x[0], x[1], x[2]))
    return hits


def build_export_lookup(export_rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    lookup = defaultdict(list)
    for row in export_rows:
        fasta_header = row.get("fasta_header", "")
        if fasta_header:
            parts = fasta_header.split("|")[:6]
            if len(parts) >= 6:
                parts[5] = parts[5].split(":", 1)[0]
            key = "|".join(parts)
            lookup[key].append(row)
        seq_id = row.get("seq_id", "")
        if seq_id:
            parts = seq_id.split("|")[:6]
            if len(parts) >= 3:
                parts[-1] = parts[-1].split(":", 1)[0]
            lookup["|".join(parts)].append(row)
    return lookup


def safe_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def parse_seq_region(seq_id: str) -> Optional[Tuple[int, int]]:
    if not seq_id:
        return None
    tail = seq_id.split("|")[-1]
    if ":" not in tail or "-" not in tail:
        return None
    try:
        coords = tail.split(":", 1)[1]
        start_s, end_s = coords.split("-", 1)
        return int(start_s), int(end_s)
    except Exception:
        return None


def summarize_controls(control_values: List[float], real_value: float) -> Dict[str, float]:
    arr = np.asarray(control_values, dtype=np.float64)
    if arr.size == 0:
        return {
            "n_controls": 0,
            "control_mean_of_means": float("nan"),
            "control_std_of_means": float("nan"),
            "control_median_of_means": float("nan"),
            "real_minus_control_mean": float("nan"),
            "empirical_p_ge_real": float("nan"),
            "real_percentile_vs_controls": float("nan"),
        }
    ge_count = int(np.sum(arr >= real_value))
    lt_count = int(np.sum(arr < real_value))
    return {
        "n_controls": int(arr.size),
        "control_mean_of_means": float(arr.mean()),
        "control_std_of_means": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "control_median_of_means": float(np.median(arr)),
        "real_minus_control_mean": float(real_value - arr.mean()),
        "empirical_p_ge_real": float((ge_count + 1) / (arr.size + 1)),
        "real_percentile_vs_controls": float(lt_count / arr.size),
    }


def load_model(weights_path: str, config: dict, device: torch.device):
    import inspect

    model_cfg = dict(config.get("model", {}))
    data_cfg = dict(config.get("data", {}))

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)

    # ---------- vocab_size ----------
    if "vocab_size" not in model_cfg or model_cfg["vocab_size"] in (None, 0):
        kmer_size = int(data_cfg.get("kmer_size", config.get("kmer_size", 4)))
        model_cfg["vocab_size"] = 4 + (4 ** kmer_size)

    for k in ["embedding.weight", "token_embedding.weight", "embeddings.weight"]:
        if k in state:
            model_cfg["vocab_size"] = int(state[k].shape[0])
            break

    # ---------- 自动反推 MGE 维度 ----------
    inferred_mge_dim = None
    if "mge_mean" in state:
        inferred_mge_dim = int(state["mge_mean"].shape[0])
    elif "mge_std" in state:
        inferred_mge_dim = int(state["mge_std"].shape[0])
    elif "mge_branch.0.weight" in state:
        inferred_mge_dim = int(state["mge_branch.0.weight"].shape[1])

    # 看 GIPredictor.__init__ 到底接受哪个名字
    sig = inspect.signature(GIPredictor.__init__)
    valid_keys = set(sig.parameters.keys()) - {"self"}

    if inferred_mge_dim is not None:
        # 常见命名挨个试填
        for candidate_key in [
            "mge_feat_dim",
            "mge_input_dim",
            "mge_dim",
            "num_mge_feats",
        ]:
            if candidate_key in valid_keys:
                model_cfg[candidate_key] = inferred_mge_dim

    # 过滤 config 里无效参数
    model_cfg = {k: v for k, v in model_cfg.items() if k in valid_keys}

    print("[DEBUG] final model_cfg =", model_cfg)
    if inferred_mge_dim is not None:
        print(f"[DEBUG] inferred_mge_dim from checkpoint = {inferred_mge_dim}")

    model = GIPredictor(**model_cfg)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def load_project_model(weights_path: str, cfg: dict, dataset, device: torch.device):
    model = build_model_from_cfg(cfg, dataset=dataset).to(device)
    model = load_weights_flexibly(model, weights_path, device)
    model.eval()
    return model


def infer_prob_from_tensors(model, input_ids, attention_mask, bio_feats, mge_feats, comp_feats):
    with torch.inference_mode():
        logits = model_forward_by_flags(
            model,
            input_ids=input_ids,
            attn=attention_mask,
            bio=bio_feats,
            mge=mge_feats,
            comp=comp_feats,
        )
        if logits.ndim > 1:
            logits = logits.view(-1)
        return float(torch.sigmoid(logits)[0].detach().cpu().item())


def infer_scores_from_tensors(model, input_ids, attention_mask, bio_feats, mge_feats, comp_feats) -> Tuple[float, float]:
    with torch.inference_mode():
        logits = model_forward_by_flags(
            model,
            input_ids=input_ids,
            attn=attention_mask,
            bio=bio_feats,
            mge=mge_feats,
            comp=comp_feats,
        )
        if logits.ndim > 1:
            logits = logits.view(-1)
        logit = float(logits[0].detach().cpu().item())
        prob = float(torch.sigmoid(logits)[0].detach().cpu().item())
    return prob, logit


def make_window_tensors(dataset, base_idx: int, seq: str, device: torch.device):
    original_item = dataset[base_idx]
    _orig_ids, _orig_attn, _orig_bio, orig_mge, orig_comp, _label = unpack_item(
        original_item,
        getattr(dataset, "comp_dim", 0),
    )

    input_ids = dataset.encode(seq).unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    bio_feats = compute_bio_feats(seq).unsqueeze(0).to(device)
    mge_feats = orig_mge.unsqueeze(0).to(device)

    if getattr(dataset, "use_comp_feats", False):
        if compute_comp_feats_with_plan is None:
            raise RuntimeError("Composition features are enabled but compute_comp_feats_with_plan is unavailable.")
        comp_feats = compute_comp_feats_with_plan(seq, dataset.comp_feature_plan).unsqueeze(0).to(device)
    else:
        comp_feats = torch.zeros((1, getattr(dataset, "comp_dim", 0)), dtype=torch.float32, device=device)

    return input_ids, attention_mask, bio_feats, mge_feats, comp_feats


def infer_window_prob(model, dataset, base_idx: int, seq: str, device: torch.device) -> float:
    tensors = make_window_tensors(dataset, base_idx, seq, device)
    return infer_prob_from_tensors(model, *tensors)


def infer_window_scores(model, dataset, base_idx: int, seq: str, device: torch.device) -> Tuple[float, float]:
    tensors = make_window_tensors(dataset, base_idx, seq, device)
    return infer_scores_from_tensors(model, *tensors)


def infer_window_scores_batch(
    model,
    dataset,
    jobs: Sequence[Tuple[int, str]],
    device: torch.device,
    batch_size: int = 64,
) -> List[Tuple[float, float]]:
    results: List[Tuple[float, float]] = []
    if not jobs:
        return results

    model.eval()
    comp_dim = getattr(dataset, "comp_dim", 0)
    use_comp = getattr(dataset, "use_comp_feats", False)

    with torch.inference_mode():
        for offset in range(0, len(jobs), max(1, int(batch_size))):
            batch_jobs = jobs[offset:offset + max(1, int(batch_size))]
            batch_items = []
            for base_idx, seq in batch_jobs:
                original_item = dataset[base_idx]
                _orig_ids, _orig_attn, _orig_bio, orig_mge, orig_comp, _label = unpack_item(
                    original_item,
                    comp_dim,
                )
                input_ids = dataset.encode(seq)
                attention_mask = torch.ones_like(input_ids, dtype=torch.long)
                bio_feats = compute_bio_feats(seq)
                if use_comp:
                    if compute_comp_feats_with_plan is None:
                        raise RuntimeError("Composition features are enabled but compute_comp_feats_with_plan is unavailable.")
                    comp_feats = compute_comp_feats_with_plan(seq, dataset.comp_feature_plan)
                else:
                    comp_feats = torch.zeros(comp_dim, dtype=torch.float32)
                batch_items.append((
                    input_ids,
                    attention_mask,
                    bio_feats,
                    orig_mge,
                    comp_feats,
                    torch.tensor(0.0, dtype=torch.float32),
                ))

            input_ids, attention_mask, bio_feats, mge_feats, comp_feats, _y = collate_pad_with_feats(
                batch_items,
                pad_id=dataset.pad_id,
            )
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            bio_feats = bio_feats.to(device)
            mge_feats = mge_feats.to(device)
            comp_feats = comp_feats.to(device)

            logits = model_forward_by_flags(
                model,
                input_ids=input_ids,
                attn=attention_mask,
                bio=bio_feats,
                mge=mge_feats,
                comp=comp_feats,
            )
            logits = logits.view(-1).detach().float().cpu()
            probs = torch.sigmoid(logits)
            results.extend((float(prob), float(logit)) for prob, logit in zip(probs, logits))

    return results


def infer_prob(model, seq: str, kmer_size: int, device: torch.device, max_len: int = 5000,
               use_bio_feats: bool = True, use_mge_feats: bool = False, mge_dim: int = 8):
    vocab = build_kmer_vocab(kmer_size)
    ids, attn = encode_sequence_to_ids(seq, kmer_size, vocab, max_len=max_len)

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.tensor([attn], dtype=torch.long, device=device)

    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    if use_bio_feats:
        bio = np.asarray(compute_bio_feats(seq), dtype=np.float32)
        kwargs["bio_feats"] = torch.tensor([bio], dtype=torch.float32, device=device)

    if use_mge_feats:
        mge = np.zeros((1, mge_dim), dtype=np.float32)
        kwargs["mge_feats"] = torch.tensor(mge, dtype=torch.float32, device=device)

    with torch.no_grad():
        logits = model(**kwargs)
        if logits.ndim > 1:
            logits = logits.view(-1)
        prob = torch.sigmoid(logits)[0].item()
    return prob


def run_export_csv_ablation(args) -> None:
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_yaml(args.config)
    project_root = os.path.dirname(os.path.dirname(__file__))
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dataset = load_dataset_from_cfg(cfg, project_root)
    model = load_project_model(args.weights, cfg, dataset, device)
    motifs = load_motif_patterns(args)

    rows = read_table(args.export_csv)
    if args.max_records > 0:
        rows = rows[:args.max_records]

    detail_path = args.out_prefix + "_details.tsv"
    summary_path = args.out_prefix + "_summary.tsv"
    meta_path = args.out_prefix + "_meta.json"
    os.makedirs(os.path.dirname(detail_path) or ".", exist_ok=True)

    score_orig_cache: Dict[int, Tuple[float, float]] = {}
    window_seq_cache: Dict[int, str] = {}
    detail_rows = []
    by_motif_delta = defaultdict(list)
    by_motif_logit_delta = defaultdict(list)
    by_motif_windows = defaultdict(set)
    seen_events = set()

    for row_idx, row in enumerate(rows, start=1):
        try:
            base_idx = int(float(row["base_idx"]))
            context_start = int(float(row.get("context_start_in_window", 0)))
            context_seq = row.get("context_seq", "").upper()
        except Exception:
            continue
        if not context_seq:
            continue

        if base_idx not in window_seq_cache:
            _seq_id, _start, _end, window_seq, _label = dataset.samples[base_idx]
            window_seq_cache[base_idx] = window_seq.upper()
            score_orig_cache[base_idx] = infer_window_scores(
                model,
                dataset,
                base_idx,
                window_seq_cache[base_idx],
                device,
            )

        window_seq = window_seq_cache[base_idx]
        p_orig, logit_orig = score_orig_cache[base_idx]

        for motif_label, motif_pattern in motifs:
            hits = find_motif_hits(context_seq, motif_pattern, both_strands=args.both_strands)
            if not hits:
                continue
            for hit_idx, (s, e, strand, matched_seq) in enumerate(hits, start=1):
                full_start = context_start + s
                full_end = context_start + e
                if full_start < 0 or full_end > len(window_seq) or full_end <= full_start:
                    continue

                event_key = (base_idx, motif_label, full_start, full_end, strand)
                if event_key in seen_events:
                    continue
                seen_events.add(event_key)

                original_subseq = window_seq[full_start:full_end]
                pert = perturb_subseq(original_subseq, args.perturb_mode, rng)
                seq_mut = window_seq[:full_start] + pert + window_seq[full_end:]
                p_mut, logit_mut = infer_window_scores(model, dataset, base_idx, seq_mut, device)
                delta = p_orig - p_mut
                delta_logit = logit_orig - logit_mut

                by_motif_delta[motif_label].append(delta)
                by_motif_logit_delta[motif_label].append(delta_logit)
                by_motif_windows[motif_label].add(base_idx)
                detail_rows.append({
                    "source_row": row_idx,
                    "base_idx": base_idx,
                    "seq_id": row.get("seq_id", ""),
                    "window_start": row.get("window_start", ""),
                    "window_end": row.get("window_end", ""),
                    "label": row.get("label", ""),
                    "motif": motif_label,
                    "motif_pattern": motif_pattern,
                    "hit_index": hit_idx,
                    "context_start_in_window": context_start,
                    "context_hit_start_0based": s,
                    "context_hit_end_0based": e,
                    "window_hit_start_0based": full_start,
                    "window_hit_end_0based": full_end,
                    "strand": strand,
                    "matched_seq": matched_seq,
                    "original_subseq": original_subseq,
                    "perturbed_subseq": pert,
                    "perturb_mode": args.perturb_mode,
                    "p_orig": f"{p_orig:.8f}",
                    "p_mut": f"{p_mut:.8f}",
                    "delta_prob": f"{delta:.8f}",
                    "logit_orig": f"{logit_orig:.8f}",
                    "logit_mut": f"{logit_mut:.8f}",
                    "delta_logit": f"{delta_logit:.8f}",
                })

        if row_idx % 100 == 0:
            print(f"[INFO] processed {row_idx}/{len(rows)} exported subsequence rows; events={len(detail_rows)}")

    detail_fields = [
        "source_row", "base_idx", "seq_id", "window_start", "window_end", "label",
        "motif", "motif_pattern", "hit_index", "context_start_in_window",
        "context_hit_start_0based", "context_hit_end_0based",
        "window_hit_start_0based", "window_hit_end_0based", "strand",
        "matched_seq", "original_subseq", "perturbed_subseq", "perturb_mode",
        "p_orig", "p_mut", "delta_prob", "logit_orig", "logit_mut", "delta_logit",
    ]
    with open(detail_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_fields = [
        "motif", "motif_pattern", "n_hits", "n_windows", "mean_delta", "median_delta",
        "std_delta", "min_delta", "max_delta", "frac_delta_positive", "sign_test_p_greater",
        "mean_delta_logit", "median_delta_logit", "std_delta_logit",
        "frac_delta_logit_positive", "sign_test_logit_p_greater",
    ]
    with open(summary_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, delimiter="\t")
        writer.writeheader()
        for motif_label, motif_pattern in motifs:
            values = by_motif_delta.get(motif_label, [])
            logit_values = by_motif_logit_delta.get(motif_label, [])
            stats = summarize(values)
            logit_stats = summarize(logit_values)
            n_pos = sum(1 for value in values if value > 0)
            n_nonzero = sum(1 for value in values if value != 0)
            n_logit_pos = sum(1 for value in logit_values if value > 0)
            n_logit_nonzero = sum(1 for value in logit_values if value != 0)
            writer.writerow({
                "motif": motif_label,
                "motif_pattern": motif_pattern,
                "n_hits": stats["n"],
                "n_windows": len(by_motif_windows.get(motif_label, set())),
                "mean_delta": f"{stats['mean']:.8f}" if stats["n"] else "nan",
                "median_delta": f"{stats['median']:.8f}" if stats["n"] else "nan",
                "std_delta": f"{stats['std']:.8f}" if stats["n"] else "nan",
                "min_delta": f"{stats['min']:.8f}" if stats["n"] else "nan",
                "max_delta": f"{stats['max']:.8f}" if stats["n"] else "nan",
                "frac_delta_positive": f"{(n_pos / stats['n']):.8f}" if stats["n"] else "nan",
                "sign_test_p_greater": f"{binom_test_greater(n_pos, n_nonzero):.8g}" if n_nonzero else "nan",
                "mean_delta_logit": f"{logit_stats['mean']:.8f}" if logit_stats["n"] else "nan",
                "median_delta_logit": f"{logit_stats['median']:.8f}" if logit_stats["n"] else "nan",
                "std_delta_logit": f"{logit_stats['std']:.8f}" if logit_stats["n"] else "nan",
                "frac_delta_logit_positive": f"{(n_logit_pos / logit_stats['n']):.8f}" if logit_stats["n"] else "nan",
                "sign_test_logit_p_greater": (
                    f"{binom_test_greater(n_logit_pos, n_logit_nonzero):.8g}"
                    if n_logit_nonzero else "nan"
                ),
            })

    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump({
            "mode": "export_csv_full_window",
            "export_csv": args.export_csv,
            "weights": args.weights,
            "config": args.config,
            "motif_summary": args.motif_summary,
            "motifs": motifs,
            "perturb_mode": args.perturb_mode,
            "both_strands": args.both_strands,
            "max_records": args.max_records,
            "n_input_rows": len(rows),
            "n_detail_rows": len(detail_rows),
            "seed": args.seed,
        }, handle, ensure_ascii=False, indent=2)

    print(f"[OK] detail:  {detail_path}")
    print(f"[OK] summary: {summary_path}")
    print(f"[OK] meta:    {meta_path}")


def run_site_hits_ablation(args) -> None:
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_yaml(args.config)
    project_root = os.path.dirname(os.path.dirname(__file__))
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dataset = load_dataset_from_cfg(cfg, project_root)
    model = load_project_model(args.weights, cfg, dataset, device)

    real_motifs = load_motif_patterns(args)
    real_motif_map = dict(real_motifs)
    canonical_to_requested = {}
    for label, pattern in real_motifs:
        canonical_to_requested[canonical_motif_label(label)] = (label, pattern)
        canonical_to_requested[canonical_motif_label(pattern)] = (label, pattern)

    export_rows = read_table(args.export_csv)
    export_lookup = build_export_lookup(export_rows)

    site_rows = read_table(args.site_hits_csv)
    if args.max_records > 0:
        site_rows = site_rows[:args.max_records]

    detail_path = args.out_prefix + "_details.tsv"
    summary_path = args.out_prefix + "_summary.tsv"
    control_summary_path = args.out_prefix + "_control_summary.tsv"
    meta_path = args.out_prefix + "_meta.json"
    os.makedirs(os.path.dirname(detail_path) or ".", exist_ok=True)

    score_orig_cache: Dict[int, Tuple[float, float]] = {}
    window_seq_cache: Dict[int, str] = {}
    selected_windows_by_motif = defaultdict(set)
    detail_rows = []
    real_jobs = []
    by_motif_delta = defaultdict(list)
    by_motif_logit_delta = defaultdict(list)
    by_motif_windows = defaultdict(set)
    seen_events = set()
    unmatched_site_rows = 0
    used_site_rows = 0

    def ensure_window_loaded(base_idx: int):
        if base_idx not in window_seq_cache:
            _seq_id, _start, _end, window_seq, _label = dataset.samples[base_idx]
            window_seq_cache[base_idx] = window_seq.upper()
            score_orig_cache[base_idx] = infer_window_scores(
                model,
                dataset,
                base_idx,
                window_seq_cache[base_idx],
                device,
            )

    for row_idx, row in enumerate(site_rows, start=1):
        raw_motif_label = row.get("motif_ID", "")
        motif_key = canonical_motif_label(raw_motif_label)
        if motif_key not in canonical_to_requested:
            continue
        motif_label, motif_pattern = canonical_to_requested[motif_key]
        export_key = "|".join(row.get("seq_ID", "").split("|")[:6])
        matched_export_rows = export_lookup.get(export_key, [])
        if not matched_export_rows:
            unmatched_site_rows += 1
            continue

        site_start = safe_int(row.get("site_Start"))
        site_end_inclusive = safe_int(row.get("site_End"))
        matched_any = False
        for export_row in matched_export_rows:
            base_idx = safe_int(export_row.get("base_idx"), default=-1)
            region_coords = parse_seq_region(export_row.get("seq_id", ""))
            context_start = safe_int(export_row.get("context_start_in_window"))
            context_seq = export_row.get("context_seq", "").upper()
            if base_idx < 0:
                continue
            if region_coords is None or not context_seq:
                continue
            region_start, _region_end = region_coords
            local_start = site_start - region_start
            local_end = site_end_inclusive - region_start + 1
            if not (0 <= local_start < local_end <= len(context_seq)):
                continue
            full_start = context_start + local_start
            full_end = context_start + local_end
            ensure_window_loaded(base_idx)
            window_seq = window_seq_cache[base_idx]
            if full_start < 0 or full_end > len(window_seq) or full_end <= full_start:
                continue

            matched_any = True
            used_site_rows += 1
            selected_windows_by_motif[motif_label].add(base_idx)
            p_orig, logit_orig = score_orig_cache[base_idx]
            strand = row.get("site_Strand", "")
            event_key = (base_idx, motif_label, full_start, full_end, strand)
            if event_key in seen_events:
                continue
            seen_events.add(event_key)

            original_subseq = window_seq[full_start:full_end]
            pert = perturb_subseq(original_subseq, args.perturb_mode, rng)
            seq_mut = window_seq[:full_start] + pert + window_seq[full_end:]
            real_jobs.append({
                "base_idx": base_idx,
                "seq_mut": seq_mut,
                "motif": motif_label,
                "motif_pattern": motif_pattern,
                "source_row": row_idx,
                "seq_id": export_row.get("seq_id", ""),
                "site_seq_id": row.get("seq_ID", ""),
                "window_start": export_row.get("window_start", ""),
                "window_end": export_row.get("window_end", ""),
                "label": export_row.get("label", ""),
                "full_start": full_start,
                "full_end": full_end,
                "strand": strand,
                "matched_seq": row.get("site_Sequence", original_subseq),
                "original_subseq": original_subseq,
                "perturbed_subseq": pert,
                "p_orig": p_orig,
                "logit_orig": logit_orig,
            })
            break

        if not matched_any:
            unmatched_site_rows += 1

        if row_idx % 100 == 0:
            print(f"[INFO] processed {row_idx}/{len(site_rows)} site rows; real_events={len(real_jobs)}")

    real_scores = infer_window_scores_batch(
        model,
        dataset,
        [(job["base_idx"], job["seq_mut"]) for job in real_jobs],
        device,
        batch_size=args.ablation_batch_size,
    )
    for job, (p_mut, logit_mut) in zip(real_jobs, real_scores):
        p_orig = job["p_orig"]
        logit_orig = job["logit_orig"]
        delta = p_orig - p_mut
        delta_logit = logit_orig - logit_mut
        motif_label = job["motif"]

        by_motif_delta[motif_label].append(delta)
        by_motif_logit_delta[motif_label].append(delta_logit)
        by_motif_windows[motif_label].add(job["base_idx"])
        detail_rows.append({
            "mode": "real",
            "control_of": "",
            "control_index": "",
            "source_row": job["source_row"],
            "base_idx": job["base_idx"],
            "seq_id": job["seq_id"],
            "site_seq_id": job["site_seq_id"],
            "window_start": job["window_start"],
            "window_end": job["window_end"],
            "label": job["label"],
            "motif": motif_label,
            "motif_pattern": job["motif_pattern"],
            "hit_index": 1,
            "window_hit_start_0based": job["full_start"],
            "window_hit_end_0based": job["full_end"],
            "strand": job["strand"],
            "matched_seq": job["matched_seq"],
            "original_subseq": job["original_subseq"],
            "perturbed_subseq": job["perturbed_subseq"],
            "perturb_mode": args.perturb_mode,
            "p_orig": f"{p_orig:.8f}",
            "p_mut": f"{p_mut:.8f}",
            "delta_prob": f"{delta:.8f}",
            "logit_orig": f"{logit_orig:.8f}",
            "logit_mut": f"{logit_mut:.8f}",
            "delta_logit": f"{delta_logit:.8f}",
        })
    print(f"[INFO] scored {len(real_jobs)} real motif ablation events in batches")

    control_rows = []
    if args.control_count > 0:
        for motif_label, motif_pattern in real_motifs:
            selected_base_idxs = sorted(selected_windows_by_motif.get(motif_label, set()))
            if not selected_base_idxs:
                continue
            for control_idx in range(1, args.control_count + 1):
                control_seed = args.seed + 1000003 * control_idx + sum(ord(ch) for ch in motif_label)
                control_rng = random.Random(control_seed)
                control_pattern = generate_control_motif(
                    motif_pattern,
                    control_rng,
                    strategy=args.control_strategy,
                )
                control_deltas = []
                control_logit_deltas = []
                control_windows = set()
                control_hits = 0
                control_seen_events = set()
                control_jobs = []

                for base_idx in selected_base_idxs:
                    ensure_window_loaded(base_idx)
                    window_seq = window_seq_cache[base_idx]
                    p_orig, logit_orig = score_orig_cache[base_idx]
                    hits = find_motif_hits(window_seq, control_pattern, both_strands=args.both_strands)
                    if args.max_control_hits_per_window > 0 and len(hits) > args.max_control_hits_per_window:
                        hits = hits[:args.max_control_hits_per_window]
                    for hit_index, (full_start, full_end, strand, matched_seq) in enumerate(hits, start=1):
                        event_key = (base_idx, full_start, full_end, strand)
                        if event_key in control_seen_events:
                            continue
                        control_seen_events.add(event_key)
                        original_subseq = window_seq[full_start:full_end]
                        pert = perturb_subseq(original_subseq, args.perturb_mode, control_rng)
                        seq_mut = window_seq[:full_start] + pert + window_seq[full_end:]
                        control_jobs.append({
                            "base_idx": base_idx,
                            "seq_mut": seq_mut,
                            "hit_index": hit_index,
                            "full_start": full_start,
                            "full_end": full_end,
                            "strand": strand,
                            "matched_seq": matched_seq,
                            "original_subseq": original_subseq,
                            "perturbed_subseq": pert,
                            "p_orig": p_orig,
                            "logit_orig": logit_orig,
                        })

                control_scores = infer_window_scores_batch(
                    model,
                    dataset,
                    [(job["base_idx"], job["seq_mut"]) for job in control_jobs],
                    device,
                    batch_size=args.ablation_batch_size,
                )
                for job, (p_mut, logit_mut) in zip(control_jobs, control_scores):
                    base_idx = job["base_idx"]
                    p_orig = job["p_orig"]
                    logit_orig = job["logit_orig"]
                    delta = p_orig - p_mut
                    delta_logit = logit_orig - logit_mut
                    control_deltas.append(delta)
                    control_logit_deltas.append(delta_logit)
                    control_windows.add(base_idx)
                    control_hits += 1
                    if args.write_control_details:
                        detail_rows.append({
                            "mode": "control",
                            "control_of": motif_label,
                            "control_index": control_idx,
                            "source_row": "",
                            "base_idx": base_idx,
                            "seq_id": dataset.samples[base_idx][0],
                            "site_seq_id": "",
                            "window_start": dataset.samples[base_idx][1],
                            "window_end": dataset.samples[base_idx][2],
                            "label": dataset.samples[base_idx][4],
                            "motif": f"{motif_label}__ctrl{control_idx:03d}",
                            "motif_pattern": control_pattern,
                            "hit_index": job["hit_index"],
                            "window_hit_start_0based": job["full_start"],
                            "window_hit_end_0based": job["full_end"],
                            "strand": job["strand"],
                            "matched_seq": job["matched_seq"],
                            "original_subseq": job["original_subseq"],
                            "perturbed_subseq": job["perturbed_subseq"],
                            "perturb_mode": args.perturb_mode,
                            "p_orig": f"{p_orig:.8f}",
                            "p_mut": f"{p_mut:.8f}",
                            "delta_prob": f"{delta:.8f}",
                            "logit_orig": f"{logit_orig:.8f}",
                            "logit_mut": f"{logit_mut:.8f}",
                            "delta_logit": f"{delta_logit:.8f}",
                        })

                if control_hits >= args.min_control_hits:
                    control_stats = summarize(control_deltas)
                    control_logit_stats = summarize(control_logit_deltas)
                    control_rows.append({
                        "motif": motif_label,
                        "motif_pattern": motif_pattern,
                        "control_index": control_idx,
                        "control_pattern": control_pattern,
                        "control_strategy": args.control_strategy,
                        "n_hits": control_stats["n"],
                        "n_windows": len(control_windows),
                        "mean_delta": control_stats["mean"],
                        "mean_delta_logit": control_logit_stats["mean"],
                    })

                if control_idx % 25 == 0:
                    print(
                        f"[INFO] motif={motif_label} controls {control_idx}/{args.control_count}; "
                        f"accepted={sum(1 for row in control_rows if row['motif'] == motif_label)}"
                    )

    detail_fields = [
        "mode", "control_of", "control_index", "source_row", "base_idx", "seq_id", "site_seq_id",
        "window_start", "window_end", "label", "motif", "motif_pattern", "hit_index",
        "window_hit_start_0based", "window_hit_end_0based", "strand", "matched_seq",
        "original_subseq", "perturbed_subseq", "perturb_mode", "p_orig", "p_mut",
        "delta_prob", "logit_orig", "logit_mut", "delta_logit",
    ]
    with open(detail_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_fields = [
        "motif", "motif_pattern", "n_hits", "n_windows", "mean_delta", "median_delta",
        "std_delta", "min_delta", "max_delta", "frac_delta_positive", "sign_test_p_greater",
        "mean_delta_logit", "median_delta_logit", "std_delta_logit",
        "frac_delta_logit_positive", "sign_test_logit_p_greater",
        "n_controls", "control_mean_of_means", "control_std_of_means", "control_median_of_means",
        "real_minus_control_mean", "empirical_p_ge_real", "real_percentile_vs_controls",
    ]
    with open(summary_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, delimiter="\t")
        writer.writeheader()
        for motif_label, motif_pattern in real_motifs:
            values = by_motif_delta.get(motif_label, [])
            logit_values = by_motif_logit_delta.get(motif_label, [])
            stats = summarize(values)
            logit_stats = summarize(logit_values)
            n_pos = sum(1 for value in values if value > 0)
            n_nonzero = sum(1 for value in values if value != 0)
            n_logit_pos = sum(1 for value in logit_values if value > 0)
            n_logit_nonzero = sum(1 for value in logit_values if value != 0)
            motif_control_rows = [row for row in control_rows if row["motif"] == motif_label]
            control_cmp = summarize_controls(
                [row["mean_delta_logit"] for row in motif_control_rows],
                logit_stats["mean"],
            )
            writer.writerow({
                "motif": motif_label,
                "motif_pattern": motif_pattern,
                "n_hits": stats["n"],
                "n_windows": len(by_motif_windows.get(motif_label, set())),
                "mean_delta": f"{stats['mean']:.8f}" if stats["n"] else "nan",
                "median_delta": f"{stats['median']:.8f}" if stats["n"] else "nan",
                "std_delta": f"{stats['std']:.8f}" if stats["n"] else "nan",
                "min_delta": f"{stats['min']:.8f}" if stats["n"] else "nan",
                "max_delta": f"{stats['max']:.8f}" if stats["n"] else "nan",
                "frac_delta_positive": f"{(n_pos / stats['n']):.8f}" if stats["n"] else "nan",
                "sign_test_p_greater": f"{binom_test_greater(n_pos, n_nonzero):.8g}" if n_nonzero else "nan",
                "mean_delta_logit": f"{logit_stats['mean']:.8f}" if logit_stats["n"] else "nan",
                "median_delta_logit": f"{logit_stats['median']:.8f}" if logit_stats["n"] else "nan",
                "std_delta_logit": f"{logit_stats['std']:.8f}" if logit_stats["n"] else "nan",
                "frac_delta_logit_positive": f"{(n_logit_pos / logit_stats['n']):.8f}" if logit_stats["n"] else "nan",
                "sign_test_logit_p_greater": (
                    f"{binom_test_greater(n_logit_pos, n_logit_nonzero):.8g}"
                    if n_logit_nonzero else "nan"
                ),
                "n_controls": control_cmp["n_controls"],
                "control_mean_of_means": f"{control_cmp['control_mean_of_means']:.8f}" if control_cmp["n_controls"] else "nan",
                "control_std_of_means": f"{control_cmp['control_std_of_means']:.8f}" if control_cmp["n_controls"] else "nan",
                "control_median_of_means": f"{control_cmp['control_median_of_means']:.8f}" if control_cmp["n_controls"] else "nan",
                "real_minus_control_mean": f"{control_cmp['real_minus_control_mean']:.8f}" if control_cmp["n_controls"] else "nan",
                "empirical_p_ge_real": f"{control_cmp['empirical_p_ge_real']:.8g}" if control_cmp["n_controls"] else "nan",
                "real_percentile_vs_controls": f"{control_cmp['real_percentile_vs_controls']:.8f}" if control_cmp["n_controls"] else "nan",
            })

    with open(control_summary_path, "w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "motif", "motif_pattern", "control_index", "control_pattern",
            "control_strategy", "n_hits", "n_windows", "mean_delta", "mean_delta_logit",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in control_rows:
            writer.writerow({
                "motif": row["motif"],
                "motif_pattern": row["motif_pattern"],
                "control_index": row["control_index"],
                "control_pattern": row["control_pattern"],
                "control_strategy": row["control_strategy"],
                "n_hits": row["n_hits"],
                "n_windows": row["n_windows"],
                "mean_delta": f"{row['mean_delta']:.8f}",
                "mean_delta_logit": f"{row['mean_delta_logit']:.8f}",
            })

    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump({
            "mode": "site_hits_full_window",
            "site_hits_csv": args.site_hits_csv,
            "export_csv": args.export_csv,
            "weights": args.weights,
            "config": args.config,
            "motif_summary": args.motif_summary,
            "motifs": real_motifs,
            "perturb_mode": args.perturb_mode,
            "both_strands": args.both_strands,
            "max_records": args.max_records,
            "n_input_site_rows": len(site_rows),
            "n_real_detail_rows": sum(1 for row in detail_rows if row["mode"] == "real"),
            "n_control_detail_rows": sum(1 for row in detail_rows if row["mode"] == "control"),
            "n_control_rows": len(control_rows),
            "control_count": args.control_count,
            "control_strategy": args.control_strategy,
            "min_control_hits": args.min_control_hits,
            "max_control_hits_per_window": args.max_control_hits_per_window,
            "unmatched_site_rows": unmatched_site_rows,
            "used_site_rows": used_site_rows,
            "seed": args.seed,
        }, handle, ensure_ascii=False, indent=2)

    print(f"[OK] detail:          {detail_path}")
    print(f"[OK] summary:         {summary_path}")
    print(f"[OK] control_summary: {control_summary_path}")
    print(f"[OK] meta:            {meta_path}")


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", default="", help="Legacy mode: candidate FASTA to score directly.")
    ap.add_argument(
        "--export_csv",
        default="",
        help="Preferred mode: attention_exported_subsequences.csv; perturb motifs in the original full window.",
    )
    ap.add_argument(
        "--site_hits_csv",
        default="",
        help="STREME streme_site_hits.csv; recover original 4000bp windows through --export_csv and ablate true motif sites.",
    )
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--motifs", nargs="+", default=[], help="一个或多个 motif，如 CMGGCC CCGGVG")
    ap.add_argument("--motif_summary", default="", help="STREME streme_motif_summary.csv to load motifs from.")
    ap.add_argument("--top_motifs", type=int, default=0, help="Use first N motifs from --motif_summary; 0 means all.")
    ap.add_argument("--only_test_evalue", type=float, default=None, help="Keep motifs with test_evalue <= this cutoff.")
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--perturb_mode", default="random_gc_matched", choices=["shuffle", "random_gc_matched", "mask_N"])
    ap.add_argument("--control_count", type=int, default=0, help="Number of random control motifs per real motif in --site_hits_csv mode.")
    ap.add_argument(
        "--control_strategy",
        default="degeneracy_gc_matched",
        choices=["shuffle", "gc_matched", "degeneracy_matched", "degeneracy_gc_matched"],
        help="How random control motifs are generated.",
    )
    ap.add_argument("--min_control_hits", type=int, default=5, help="Keep a control motif only if it yields at least this many hits.")
    ap.add_argument("--max_control_hits_per_window", type=int, default=3, help="Cap control hits per full window to avoid repetitive motifs dominating.")
    ap.add_argument("--write_control_details", action="store_true", help="Also write per-hit detail rows for control motifs.")
    ap.add_argument("--ablation_batch_size", type=int, default=64, help="Batch size for mutated-window model inference.")
    ap.add_argument("--both_strands", action="store_true")
    ap.add_argument("--max_records", type=int, default=0, help="0 表示全部")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    if args.site_hits_csv:
        if not args.export_csv:
            raise ValueError("--site_hits_csv mode requires --export_csv for seq_ID -> base_idx mapping.")
        run_site_hits_ablation(args)
        return
    if args.export_csv:
        run_export_csv_ablation(args)
        return
    if not args.fasta:
        raise ValueError("Either --export_csv or --fasta is required.")

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_yaml(args.config)
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    kmer_size = int(data_cfg.get("kmer_size", cfg.get("kmer_size", 4)))
    max_len = int(model_cfg.get("max_len", cfg.get("max_len", 5000)))
    use_bio_feats = bool(model_cfg.get("use_bio_feats", True))
    use_mge_feats = bool(model_cfg.get("use_mge_feats", False))

    # 尝试自动推断 mge_dim
    mge_dim = int(model_cfg.get("mge_input_dim", model_cfg.get("mge_dim", 8)))

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model(args.weights, cfg, device)

    detail_path = args.out_prefix + "_details.tsv"
    summary_path = args.out_prefix + "_summary.tsv"
    meta_path = args.out_prefix + "_meta.json"

    os.makedirs(os.path.dirname(detail_path) or ".", exist_ok=True)

    detail_rows = []
    by_motif_delta = defaultdict(list)

    records = list(SeqIO.parse(args.fasta, "fasta"))
    if args.max_records > 0:
        records = records[:args.max_records]

    for rec_idx, rec in enumerate(records, 1):
        seq = str(rec.seq).upper()
        try:
            p_orig = infer_prob(
                model=model,
                seq=seq,
                kmer_size=kmer_size,
                device=device,
                max_len=max_len,
                use_bio_feats=use_bio_feats,
                use_mge_feats=use_mge_feats,
                mge_dim=mge_dim,
            )
        except Exception as e:
            print(f"[WARN] skip {rec.id}: inference failed: {e}")
            continue

        for motif in args.motifs:
            hits = find_motif_hits(seq, motif, both_strands=args.both_strands)
            if not hits:
                continue
            for hit_idx, (s, e, strand, matched_seq) in enumerate(hits, 1):
                pert = perturb_subseq(seq[s:e], args.perturb_mode, rng)
                seq_mut = seq[:s] + pert + seq[e:]
                try:
                    p_mut = infer_prob(
                        model=model,
                        seq=seq_mut,
                        kmer_size=kmer_size,
                        device=device,
                        max_len=max_len,
                        use_bio_feats=use_bio_feats,
                        use_mge_feats=use_mge_feats,
                        mge_dim=mge_dim,
                    )
                except Exception as e2:
                    print(f"[WARN] {rec.id} motif={motif} hit={s}-{e} failed after perturb: {e2}")
                    continue

                delta = p_orig - p_mut
                by_motif_delta[motif].append(delta)
                detail_rows.append({
                    "seq_id": rec.id,
                    "record_index": rec_idx,
                    "motif": motif,
                    "hit_index": hit_idx,
                    "start_0based": s,
                    "end_0based": e,
                    "strand": strand,
                    "matched_seq": matched_seq,
                    "perturb_mode": args.perturb_mode,
                    "p_orig": f"{p_orig:.6f}",
                    "p_mut": f"{p_mut:.6f}",
                    "delta_prob": f"{delta:.6f}",
                })

    with open(detail_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()) if detail_rows else [
            "seq_id", "record_index", "motif", "hit_index", "start_0based", "end_0based", "strand",
            "matched_seq", "perturb_mode", "p_orig", "p_mut", "delta_prob"
        ], delimiter="\t")
        w.writeheader()
        for row in detail_rows:
            w.writerow(row)

    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["motif", "n_hits", "mean_delta", "median_delta", "std_delta", "min_delta", "max_delta"]
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for motif in args.motifs:
            s = summarize(by_motif_delta.get(motif, []))
            w.writerow({
                "motif": motif,
                "n_hits": s["n"],
                "mean_delta": f"{s['mean']:.6f}" if s["n"] else "nan",
                "median_delta": f"{s['median']:.6f}" if s["n"] else "nan",
                "std_delta": f"{s['std']:.6f}" if s["n"] else "nan",
                "min_delta": f"{s['min']:.6f}" if s["n"] else "nan",
                "max_delta": f"{s['max']:.6f}" if s["n"] else "nan",
            })

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "fasta": args.fasta,
            "weights": args.weights,
            "config": args.config,
            "motifs": args.motifs,
            "perturb_mode": args.perturb_mode,
            "both_strands": args.both_strands,
            "kmer_size": kmer_size,
            "max_len": max_len,
            "use_bio_feats": use_bio_feats,
            "use_mge_feats": use_mge_feats,
            "mge_dim": mge_dim,
            "n_records": len(records),
            "n_detail_rows": len(detail_rows),
        }, f, ensure_ascii=False, indent=2)

    print(f"[OK] detail:  {detail_path}")
    print(f"[OK] summary: {summary_path}")
    print(f"[OK] meta:    {meta_path}")


if __name__ == "__main__":
    main()
