# scripts/evaluate_regions.py
import argparse
import pandas as pd
from src.utils.logger import setup_logger
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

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


def load_pred_intervals(csv_path, threshold=0.5):
    pred_intervals = {}
    df = pd.read_csv(csv_path)
    df = df[df["Average_Probability"] >= threshold]
    for _, row in df.iterrows():
        seq_id = str(row["Seq_ID"])
        start = int(row["Start"])
        end = int(row["End"])
        pred_intervals.setdefault(seq_id, []).append((start, end))
    return pred_intervals


def _normalize_intervals(intervals):
    if not intervals:
        return []
    intervals = [(int(s), int(e)) for s, e in intervals if int(e) >= int(s)]
    intervals.sort(key=lambda x: x[0])
    merged = []
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce + 1:
            ce = max(ce, e)
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged


def evaluate_nucleotide_level(true_dict, pred_dict, genome_lengths, buffer_bp=1000):
    """
    坐标约定：1-based inclusive [start, end]
    扫描线事件法：不建整条数组，省内存
    """
    total_tp = total_fp = total_fn = 0
    all_seq_ids = set(true_dict.keys()).union(set(pred_dict.keys()))

    for seq_id in all_seq_ids:
        true_ints = _normalize_intervals(true_dict.get(seq_id, []))
        pred_ints = _normalize_intervals(pred_dict.get(seq_id, []))

        max_true_end = max([e for _, e in true_ints], default=0)
        max_pred_end = max([e for _, e in pred_ints], default=0)
        g_len = genome_lengths.get(seq_id, max(max_true_end, max_pred_end) + buffer_bp)
        if g_len <= 0:
            continue

        events = {}

        def add_event(pos, d_true=0, d_pred=0):
            pos = max(1, min(g_len + 1, pos))
            if pos not in events:
                events[pos] = [0, 0]
            events[pos][0] += d_true
            events[pos][1] += d_pred

        for s, e in true_ints:
            s = max(1, s); e = min(g_len, e)
            if e >= s:
                add_event(s, d_true=+1)
                add_event(e + 1, d_true=-1)

        for s, e in pred_ints:
            s = max(1, s); e = min(g_len, e)
            if e >= s:
                add_event(s, d_pred=+1)
                add_event(e + 1, d_pred=-1)

        if not events:
            continue

        points = sorted(events.keys())
        if points[-1] != g_len + 1:
            points.append(g_len + 1)

        cur_true = 0
        cur_pred = 0
        prev = 1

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
    parser.add_argument("--genome_len", type=int, default=0, help="如果只有一条染色体可给总长度；多contig不建议用")
    parser.add_argument("--buffer", type=int, default=1000)
    args = parser.parse_args()

    logger = setup_logger("evaluate.log")
    logger.info("启动碱基级别评估...")

    true_intervals = load_true_intervals(args.true_txt)
    pred_intervals = load_pred_intervals(args.pred_csv, threshold=args.threshold)

    genome_lengths = {}
    if args.genome_len > 0:
        for seq_id in set(true_intervals.keys()).union(set(pred_intervals.keys())):
            genome_lengths[seq_id] = args.genome_len

    metrics = evaluate_nucleotide_level(true_intervals, pred_intervals, genome_lengths, buffer_bp=args.buffer)

    logger.info("========== Nucleotide-level ==========")
    logger.info(f"TP: {metrics['Total_TP_bases']:,} bp")
    logger.info(f"FP: {metrics['Total_FP_bases']:,} bp")
    logger.info(f"FN: {metrics['Total_FN_bases']:,} bp")
    logger.info(f"Precision: {metrics['Precision']:.4f}")
    logger.info(f"Recall   : {metrics['Recall']:.4f}")
    logger.info(f"F1       : {metrics['F1_Score']:.4f}")
    logger.info("======================================")


if __name__ == "__main__":
    main()