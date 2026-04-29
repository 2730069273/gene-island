import os
import csv
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

from Bio import SeqIO

MGE_TYPES = ["transposase", "integrase", "relaxase", "conjugation"]


def classify_type(type_str: str) -> str:
    """从 type 字符串归一化到 4 类；不属于则返回空字符串"""
    s = (type_str or "").lower()
    if "transposase" in s:
        return "transposase"
    if "integrase" in s:
        return "integrase"
    if "relaxase" in s or "mob" in s:
        return "relaxase"
    # 你的注释里是 "conjugative transfer (...)"，统一成 conjugation
    if "conjug" in s or "t4ss" in s or "virb" in s or "tra" in s or "type iv" in s:
        return "conjugation"
    return ""


def overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    """overlap length for half-open intervals [a0,a1) and [b0,b1)"""
    x0 = max(a0, b0)
    x1 = min(a1, b1)
    return max(0, x1 - x0)


def load_annotations_tsv(path: str) -> Dict[str, List[Tuple[int, int, str]]]:
    """
    输入 TSV: seq_id start end type
    要求 start/end 为 0-based end-exclusive
    输出: seq_id -> [(start,end,mge_type), ...]
    """
    ann = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            sid = row["seq_id"].strip()
            st = int(row["start"])
            en = int(row["end"])
            t = row["type"]
            mt = classify_type(t)
            if not mt:
                continue
            if en <= st:
                continue
            ann[sid].append((st, en, mt))
    return ann


def make_windows(seq_len: int, window_bp: int, stride_bp: int, drop_last: bool) -> List[Tuple[int, int]]:
    wins = []
    if seq_len < window_bp:
        if not drop_last:
            wins.append((0, seq_len))
        return wins

    for st in range(0, seq_len - window_bp + 1, stride_bp):
        wins.append((st, st + window_bp))

    if not drop_last:
        tail_st = seq_len - window_bp
        if tail_st > 0 and (tail_st % stride_bp != 0):
            wins.append((tail_st, tail_st + window_bp))

    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, help="与你训练一致的 fasta（pos 或 neg 或 test）")
    ap.add_argument("--ann_tsv", required=True, help="mobile_elements_annotation.tsv")
    ap.add_argument("--window_bp", type=int, default=1000)
    ap.add_argument("--stride_bp", type=int, default=500)
    ap.add_argument("--drop_last", action="store_true", help="与训练一致：只用完整窗口")
    ap.add_argument("--out_tsv", required=True, help="输出 neg.tsv")
    args = ap.parse_args()

    ann = load_annotations_tsv(args.ann_tsv)

    bp_cols = [f"bp_{t}" for t in MGE_TYPES]
    ratio_cols = [f"ratio_{t}" for t in MGE_TYPES]
    has_cols = [f"has_{t}" for t in MGE_TYPES]
    header = ["seq_id", "win_start", "win_end"] + bp_cols + ratio_cols + has_cols

    os.makedirs(os.path.dirname(args.out_tsv) or ".", exist_ok=True)

    n_rows = 0
    with open(args.out_tsv, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo, delimiter="\t")
        w.writerow(header)

        for rec in SeqIO.parse(args.fasta, "fasta"):
            sid = rec.id
            seq_len = len(rec.seq)
            feats = ann.get(sid, [])

            wins = make_windows(seq_len, args.window_bp, args.stride_bp, args.drop_last)

            for ws, we in wins:
                bp = {t: 0 for t in MGE_TYPES}
                for st, en, mt in feats:
                    bp[mt] += overlap_len(ws, we, st, en)

                bp_vec = [bp[t] for t in MGE_TYPES]
                ratio_vec = [bp[t] / float(args.window_bp) for t in MGE_TYPES]
                has_vec = [1.0 if bp[t] > 0 else 0.0 for t in MGE_TYPES]

                w.writerow([sid, ws, we] + bp_vec + ratio_vec + has_vec)
                n_rows += 1

    print(f"[OK] wrote {n_rows} windows -> {args.out_tsv}")


if __name__ == "__main__":
    main()