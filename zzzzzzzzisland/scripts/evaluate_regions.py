# scripts/evaluate_regions.py
import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.utils.logger import setup_logger


def load_true_intervals(txt_path):
    true_intervals = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                seq_id = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                true_intervals.setdefault(seq_id, []).append((start, end))
    return true_intervals


def _pick_existing_column(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    raise KeyError(f"Missing expected columns {candidates}; available columns: {list(columns)}")


def load_pred_intervals(path, threshold=0.5, score_col="mean_smoothed_probability", sep="\t"):
    pred_intervals = {}
    df = pd.read_csv(path, sep=sep)

    seq_col = _pick_existing_column(df.columns, ["seq_id", "Seq_ID"])
    start_col = _pick_existing_column(df.columns, ["gi_start", "Start", "start"])
    end_col = _pick_existing_column(df.columns, ["gi_end", "End", "end"])

    active_score_col = None
    if score_col:
        active_score_col = score_col if score_col in df.columns else None
        if active_score_col is None and score_col == "mean_smoothed_probability":
            legacy_fallback = "Average_Probability"
            if legacy_fallback in df.columns:
                active_score_col = legacy_fallback
        if active_score_col is None:
            raise KeyError(f"score_col={score_col} not found in columns: {list(df.columns)}")
        df = df[df[active_score_col] >= threshold]

    for _, row in df.iterrows():
        seq_id = str(row[seq_col])
        start = int(row[start_col])
        end = int(row[end_col])
        pred_intervals.setdefault(seq_id, []).append((start, end))
    return pred_intervals, active_score_col


def _normalize_intervals(intervals, coord_mode):
    if not intervals:
        return []

    norm = []
    for start, end in intervals:
        s = int(start)
        e = int(end)
        if coord_mode == "1based_inclusive":
            if e >= s:
                norm.append((s, e))
        else:
            if e > s:
                norm.append((s, e))

    norm.sort(key=lambda x: x[0])
    merged = []
    cs, ce = norm[0]
    for s, e in norm[1:]:
        if coord_mode == "1based_inclusive":
            overlaps = s <= ce + 1
        else:
            overlaps = s <= ce
        if overlaps:
            ce = max(ce, e)
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged


def evaluate_nucleotide_level(true_dict, pred_dict, genome_lengths, buffer_bp=1000, coord_mode="0based_halfopen"):
    total_tp = total_fp = total_fn = 0
    all_seq_ids = set(true_dict.keys()).union(set(pred_dict.keys()))

    for seq_id in all_seq_ids:
        true_ints = _normalize_intervals(true_dict.get(seq_id, []), coord_mode=coord_mode)
        pred_ints = _normalize_intervals(pred_dict.get(seq_id, []), coord_mode=coord_mode)

        max_true_end = max([e for _, e in true_ints], default=0)
        max_pred_end = max([e for _, e in pred_ints], default=0)
        g_len = genome_lengths.get(seq_id, max(max_true_end, max_pred_end) + buffer_bp)
        if g_len <= 0:
            continue

        events = {}

        def add_event(pos, d_true=0, d_pred=0):
            pos = max(0, min(g_len, pos)) if coord_mode == "0based_halfopen" else max(1, min(g_len + 1, pos))
            if pos not in events:
                events[pos] = [0, 0]
            events[pos][0] += d_true
            events[pos][1] += d_pred

        for s, e in true_ints:
            if coord_mode == "1based_inclusive":
                s = max(1, s)
                e = min(g_len, e)
                if e >= s:
                    add_event(s, d_true=+1)
                    add_event(e + 1, d_true=-1)
            else:
                s = max(0, s)
                e = min(g_len, e)
                if e > s:
                    add_event(s, d_true=+1)
                    add_event(e, d_true=-1)

        for s, e in pred_ints:
            if coord_mode == "1based_inclusive":
                s = max(1, s)
                e = min(g_len, e)
                if e >= s:
                    add_event(s, d_pred=+1)
                    add_event(e + 1, d_pred=-1)
            else:
                s = max(0, s)
                e = min(g_len, e)
                if e > s:
                    add_event(s, d_pred=+1)
                    add_event(e, d_pred=-1)

        if not events:
            continue

        points = sorted(events.keys())
        terminal = g_len + 1 if coord_mode == "1based_inclusive" else g_len
        if points[-1] != terminal:
            points.append(terminal)

        cur_true = 0
        cur_pred = 0
        prev = 1 if coord_mode == "1based_inclusive" else 0

        for p in points:
            seg_len = max(0, p - prev)
            if seg_len > 0:
                t = cur_true > 0
                pr = cur_pred > 0
                if t and pr:
                    total_tp += seg_len
                elif (not t) and pr:
                    total_fp += seg_len
                elif t and (not pr):
                    total_fn += seg_len

            d_true, d_pred = events.get(p, [0, 0])
            cur_true += d_true
            cur_pred += d_pred
            prev = p

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "Total_TP_bases": int(total_tp),
        "Total_FP_bases": int(total_fp),
        "Total_FN_bases": int(total_fn),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1_Score": float(f1),
    }


def main():
    parser = argparse.ArgumentParser(description="Nucleotide-level Evaluation for Genomic Islands")
    parser.add_argument("--true_txt", required=True)
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--score_col", type=str, default="mean_smoothed_probability")
    parser.add_argument("--sep", type=str, default="\t")
    parser.add_argument("--coord_mode", choices=["0based_halfopen", "1based_inclusive"], default="0based_halfopen")
    parser.add_argument("--genome_len", type=int, default=0, help="如果只有一条染色体可给总长度；多contig不建议用")
    parser.add_argument("--buffer", type=int, default=1000)
    args = parser.parse_args()

    logger = setup_logger("evaluate.log")
    logger.info("启动碱基级别评估...")

    true_intervals = load_true_intervals(args.true_txt)
    pred_intervals, active_score_col = load_pred_intervals(
        args.pred_csv,
        threshold=args.threshold,
        score_col=args.score_col,
        sep=args.sep,
    )

    genome_lengths = {}
    if args.genome_len > 0:
        for seq_id in set(true_intervals.keys()).union(set(pred_intervals.keys())):
            genome_lengths[seq_id] = args.genome_len

    metrics = evaluate_nucleotide_level(
        true_intervals,
        pred_intervals,
        genome_lengths,
        buffer_bp=args.buffer,
        coord_mode=args.coord_mode,
    )

    logger.info("========== Nucleotide-level ==========")
    logger.info(f"coord_mode: {args.coord_mode}")
    logger.info(f"prediction_sep: {repr(args.sep)}")
    logger.info(f"score_col: {active_score_col}")
    logger.info(f"threshold: {args.threshold}")
    logger.info(f"TP: {metrics['Total_TP_bases']:,} bp")
    logger.info(f"FP: {metrics['Total_FP_bases']:,} bp")
    logger.info(f"FN: {metrics['Total_FN_bases']:,} bp")
    logger.info(f"Precision: {metrics['Precision']:.4f}")
    logger.info(f"Recall   : {metrics['Recall']:.4f}")
    logger.info(f"F1       : {metrics['F1_Score']:.4f}")
    logger.info("======================================")


if __name__ == "__main__":
    main()
