import argparse
import csv
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple


TARGET_PROPHAGES = ("CP4-6", "DLP12", "e14", "Rac", "Qin", "CP4-57")


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def smooth_probs(probs: List[float], k: int) -> List[float]:
    if k <= 1:
        return list(probs)
    out = []
    n = len(probs)
    left_span = (k - 1) // 2
    right_span = k - left_span - 1
    for i in range(n):
        a = max(0, i - left_span)
        b = min(n, i + right_span + 1)
        out.append(sum(probs[a:b]) / max(1, b - a))
    return out


def load_windows(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(
                {
                    "seq_id": row["seq_id"],
                    "start": int(row["start"]),
                    "end": int(row["end"]),
                    "raw_probability": float(row["raw_probability"]),
                }
            )
    rows.sort(key=lambda r: (str(r["seq_id"]), int(r["start"]), int(r["end"])))
    return rows


def parse_genbank_location(location: str) -> Optional[Tuple[int, int, int, int]]:
    nums = [int(x) for x in re.findall(r"\d+", location)]
    if not nums:
        return None
    gbff_start = min(nums)
    gbff_end = max(nums)
    return gbff_start, gbff_end, gbff_start - 1, gbff_end


def parse_cryptic_prophages(gbff_path: str) -> List[Dict[str, object]]:
    with open(gbff_path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    seq_id = ""
    for line in lines:
        if line.startswith("VERSION"):
            parts = line.split()
            if len(parts) >= 2:
                seq_id = parts[1]
                break
        if line.startswith("ACCESSION"):
            parts = line.split()
            if len(parts) >= 2:
                seq_id = parts[1]

    out: List[Dict[str, object]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        match = re.match(r"^\s{5}misc_feature\s+(.+?)\s*$", line)
        if not match:
            i += 1
            continue

        location = match.group(1).strip()
        block_lines = [line.strip()]
        i += 1
        while i < len(lines):
            next_line = lines[i]
            if re.match(r"^\s{5}\S", next_line) and not next_line.startswith("                     "):
                break
            block_lines.append(next_line.strip())
            i += 1

        block = " ".join(block_lines)
        if "cryptic prophage" not in block:
            continue

        loc = parse_genbank_location(location)
        if loc is None:
            continue
        gbff_start, gbff_end, start0, end0 = loc
        note_match = re.search(r'/note="([^"]+)"', block)
        note = note_match.group(1).strip() if note_match else ""
        name = re.sub(r"^cryptic prophage\s+", "", note, flags=re.I).strip() or note
        out.append(
            {
                "name": name,
                "seq_id": seq_id,
                "gbff_start": gbff_start,
                "gbff_end": gbff_end,
                "start": start0,
                "end": end0,
                "length": end0 - start0,
                "note": note,
            }
        )
    out.sort(key=lambda r: (str(r["seq_id"]), int(r["start"]), int(r["end"])))
    return out


def load_curated_prophages(path: str) -> List[Dict[str, object]]:
    curated: List[Dict[str, object]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            name = row.get("name", "").strip()
            if not name:
                continue

            gbff_start_text = row.get("gbff_start", "").strip()
            gbff_end_text = row.get("gbff_end", "").strip()
            start_text = row.get("start", "").strip()
            end_text = row.get("end", "").strip()

            if gbff_start_text and gbff_end_text:
                gbff_start = int(gbff_start_text)
                gbff_end = int(gbff_end_text)
                start0 = gbff_start - 1
                end0 = gbff_end
            elif start_text and end_text:
                start0 = int(start_text)
                end0 = int(end_text)
                gbff_start = start0 + 1
                gbff_end = end0
            else:
                raise ValueError(f"Curated row needs gbff_start/gbff_end or start/end: {row}")

            curated.append(
                {
                    "name": name,
                    "seq_id": row.get("seq_id", "").strip() or "CP009273.1",
                    "gbff_start": gbff_start,
                    "gbff_end": gbff_end,
                    "start": start0,
                    "end": end0,
                    "length": end0 - start0,
                    "note": row.get("note", "").strip() or f"curated prophage {name}",
                }
            )
    return curated


def apply_curated_overrides(
    golds: List[Dict[str, object]], curated: List[Dict[str, object]]
) -> List[Dict[str, object]]:
    if not curated:
        return golds

    def key(name: object) -> str:
        return str(name).strip().lower()

    by_name = {key(row["name"]): dict(row) for row in golds}
    for row in curated:
        by_name[key(row["name"])] = dict(row)
    out = list(by_name.values())
    out.sort(key=lambda r: (str(r["seq_id"]), int(r["start"]), int(r["end"])))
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
) -> Tuple[List[Dict[str, int]], List[float], List[str]]:
    if not starts:
        return [], [], []

    smoothed = smooth_probs(raw_probs, smooth_k)
    n = len(smoothed)
    labels = ["bg"] * n
    candidates: List[Dict[str, int]] = []
    i = 0

    while i < n:
        seed_ok = smoothed[i] >= upper_threshold and raw_probs[i] >= raw_seed_threshold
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

        candidates.append({"left": left, "right": right})
        i = right + 1

    return candidates, smoothed, labels


def _between_valley(left_idx: int, right_idx: int, raw_probs: List[float], smoothed_probs: List[float]):
    a = left_idx + 1
    b = right_idx
    if a >= b:
        return None, None, 1.0, 1.0
    raw_slice = raw_probs[a:b]
    smooth_slice = smoothed_probs[a:b]
    if not raw_slice:
        return None, None, 1.0, 1.0
    return min(raw_slice), min(smooth_slice), mean(raw_slice), mean(smooth_slice)


def merge_candidate_blocks(
    candidates: List[Dict[str, int]],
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
) -> List[Dict[str, object]]:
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
        valley_min_raw, valley_min_smoothed, _, _ = _between_valley(
            cur_right, nxt_left, raw_probs, smoothed_probs
        )
        valley_ok = True
        if valley_min_raw is not None:
            valley_ok = (
                valley_min_raw >= merge_valley_raw_floor
                and valley_min_smoothed >= merge_valley_smoothed_floor
            )
        can_merge = (
            gap_bp <= gap_tolerance_bp
            and neg_windows_between <= max_bridge_neg_windows
            and valley_ok
        )
        if can_merge:
            cur_right = max(cur_right, nxt_right)
        else:
            merged_ranges.append((cur_left, cur_right))
            cur_left, cur_right = nxt_left, nxt_right
    merged_ranges.append((cur_left, cur_right))

    islands: List[Dict[str, object]] = []
    for left, right in merged_ranges:
        gi_start = starts[left]
        gi_end = ends[right]
        if gi_end - gi_start < min_island_bp:
            continue

        raw_slice = raw_probs[left : right + 1]
        smooth_slice = smoothed_probs[left : right + 1]
        label_slice = labels[left : right + 1]
        islands.append(
            {
                "seq_id": "CP009273.1",
                "gi_start": gi_start,
                "gi_end": gi_end,
                "mean_raw_probability": mean(raw_slice),
                "mean_smoothed_probability": mean(smooth_slice),
                "peak_raw_probability": max(raw_slice) if raw_slice else 0.0,
                "peak_smoothed_probability": max(smooth_slice) if smooth_slice else 0.0,
                "n_windows": right - left + 1,
                "core_window_count": sum(1 for x in smooth_slice if x >= upper_threshold),
                "flank_window_count": sum(1 for x in smooth_slice if lower_threshold <= x < upper_threshold),
                "bridge_window_count": sum(1 for x in label_slice if x == "bridge"),
            }
        )
    return islands


def decode(
    rows: List[Dict[str, object]],
    upper_threshold: float,
    lower_threshold: float,
    smooth_k: int,
    gap_tolerance_bp: int,
    max_bridge_neg_windows: int,
    min_island_bp: int,
) -> List[Dict[str, object]]:
    starts = [int(r["start"]) for r in rows]
    ends = [int(r["end"]) for r in rows]
    raw_probs = [float(r["raw_probability"]) for r in rows]
    raw_seed_threshold = max(lower_threshold, upper_threshold - 0.10)
    merge_valley_raw_floor = max(0.0, lower_threshold - 0.20)
    merge_valley_smoothed_floor = max(0.0, lower_threshold - 0.10)
    candidates, smoothed_probs, labels = decode_candidate_blocks(
        starts,
        ends,
        raw_probs,
        upper_threshold,
        lower_threshold,
        smooth_k,
        gap_tolerance_bp,
        max_bridge_neg_windows,
        raw_seed_threshold,
    )
    islands = merge_candidate_blocks(
        candidates,
        starts,
        ends,
        raw_probs,
        smoothed_probs,
        upper_threshold,
        lower_threshold,
        labels,
        gap_tolerance_bp,
        max_bridge_neg_windows,
        min_island_bp,
        merge_valley_raw_floor,
        merge_valley_smoothed_floor,
    )
    seq_id = str(rows[0]["seq_id"]) if rows else ""
    for island in islands:
        island["seq_id"] = seq_id
    return islands


def overlap_bp(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def interval_union_bp(intervals: List[Tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals = sorted(intervals)
    merged = []
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return sum(e - s for s, e in merged)


def covered_bp(preds: List[Tuple[int, int]], golds: List[Tuple[int, int]]) -> int:
    pieces = []
    for ps, pe in preds:
        for gs, ge in golds:
            s = max(ps, gs)
            e = min(pe, ge)
            if e > s:
                pieces.append((s, e))
    return interval_union_bp(pieces)


def select_targets(golds: List[Dict[str, object]]) -> List[Dict[str, object]]:
    selected = []
    for row in golds:
        name = str(row["name"])
        if any(target.lower() in name.lower() for target in TARGET_PROPHAGES):
            selected.append(row)
    return selected


def evaluate(islands: List[Dict[str, object]], golds: List[Dict[str, object]], prefix: str) -> Dict[str, object]:
    preds = [(int(x["gi_start"]), int(x["gi_end"])) for x in islands]
    gold_intervals = [(int(x["start"]), int(x["end"])) for x in golds]
    pred_bp = interval_union_bp(preds)
    gold_bp = interval_union_bp(gold_intervals)
    overlap = covered_bp(preds, gold_intervals)
    precision = overlap / pred_bp if pred_bp else 0.0
    recall = overlap / gold_bp if gold_bp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    hit_count = 0
    strict_hit_count = 0
    coverages = []
    for gold in golds:
        gs, ge = int(gold["start"]), int(gold["end"])
        gold_len = ge - gs
        cov = covered_bp(preds, [(gs, ge)]) / gold_len if gold_len else 0.0
        coverages.append(cov)
        if cov > 0:
            hit_count += 1
        if cov >= 0.50:
            strict_hit_count += 1

    return {
        f"{prefix}_precision": precision,
        f"{prefix}_recall": recall,
        f"{prefix}_f1": f1,
        f"{prefix}_overlap_bp": overlap,
        f"{prefix}_gold_bp": gold_bp,
        f"{prefix}_pred_bp": pred_bp,
        f"{prefix}_hit_count": hit_count,
        f"{prefix}_strict_hit_count": strict_hit_count,
        f"{prefix}_mean_gold_coverage": mean(coverages),
        f"{prefix}_min_gold_coverage": min(coverages) if coverages else 0.0,
    }


def raw_stats(rows: List[Dict[str, object]], golds: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out = []
    for gold in golds:
        gs, ge = int(gold["start"]), int(gold["end"])
        overlapping = [
            float(row["raw_probability"])
            for row in rows
            if overlap_bp(int(row["start"]), int(row["end"]), gs, ge) > 0
        ]
        out.append(
            {
                "name": gold["name"],
                "gbff_start_1based": gold["gbff_start"],
                "gbff_end_1based": gold["gbff_end"],
                "start_0based": gs,
                "end_0based": ge,
                "length_bp": gold["length"],
                "n_windows": len(overlapping),
                "raw_mean": mean(overlapping),
                "raw_max": max(overlapping) if overlapping else 0.0,
                "raw_ge_050": sum(1 for x in overlapping if x >= 0.50),
                "raw_ge_090": sum(1 for x in overlapping if x >= 0.90),
                "raw_ge_097": sum(1 for x in overlapping if x >= 0.97),
            }
        )
    return out


def write_dicts(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fmt(v: object) -> object:
    if isinstance(v, float):
        return f"{v:.6f}"
    return v


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window_probs", required=True)
    parser.add_argument("--gbff", required=True)
    parser.add_argument(
        "--curated_prophages",
        default=None,
        help="Optional TSV with curated prophage coordinates to override GBFF-derived rows by name.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--top_n", type=int, default=50)
    args = parser.parse_args()

    rows = load_windows(args.window_probs)
    golds = parse_cryptic_prophages(args.gbff)
    if args.curated_prophages:
        golds = apply_curated_overrides(golds, load_curated_prophages(args.curated_prophages))
    target_golds = select_targets(golds)

    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_gbff_cryptic_prophages.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in golds],
        ["name", "seq_id", "gbff_start", "gbff_end", "start", "end", "length", "note"],
    )
    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_target_raw_stats.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in raw_stats(rows, target_golds)],
        [
            "name",
            "gbff_start_1based",
            "gbff_end_1based",
            "start_0based",
            "end_0based",
            "length_bp",
            "n_windows",
            "raw_mean",
            "raw_max",
            "raw_ge_050",
            "raw_ge_090",
            "raw_ge_097",
        ],
    )
    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_all_cryptic_raw_stats.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in raw_stats(rows, golds)],
        [
            "name",
            "gbff_start_1based",
            "gbff_end_1based",
            "start_0based",
            "end_0based",
            "length_bp",
            "n_windows",
            "raw_mean",
            "raw_max",
            "raw_ge_050",
            "raw_ge_090",
            "raw_ge_097",
        ],
    )

    scan_rows: List[Dict[str, object]] = []
    uppers = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.97, 0.99]
    lowers = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.76, 0.82, 0.88]
    smooths = [1, 3, 5, 6, 7, 9, 11]
    gaps = [500, 1000, 3000, 5000, 10000]
    bridges = [0, 1, 2, 3, 5, 8, 12]
    min_island_bp = 8000

    for upper in uppers:
        for lower in lowers:
            if lower > upper:
                continue
            for smooth_k in smooths:
                for gap in gaps:
                    for bridge in bridges:
                        islands = decode(rows, upper, lower, smooth_k, gap, bridge, min_island_bp)
                        metrics = {
                            "upper_threshold": upper,
                            "lower_threshold": lower,
                            "smooth_k": smooth_k,
                            "gap_tolerance_bp": gap,
                            "max_bridge_neg_windows": bridge,
                            "min_island_bp": min_island_bp,
                            "n_pred": len(islands),
                        }
                        metrics.update(evaluate(islands, target_golds, "target"))
                        metrics.update(evaluate(islands, golds, "all_cryptic"))
                        scan_rows.append(metrics)

    scan_rows.sort(
        key=lambda r: (
            float(r["target_f1"]),
            float(r["target_recall"]),
            -int(r["n_pred"]),
            float(r["all_cryptic_f1"]),
        ),
        reverse=True,
    )

    scan_fieldnames = [
        "upper_threshold",
        "lower_threshold",
        "smooth_k",
        "gap_tolerance_bp",
        "max_bridge_neg_windows",
        "min_island_bp",
        "n_pred",
        "target_precision",
        "target_recall",
        "target_f1",
        "target_hit_count",
        "target_strict_hit_count",
        "target_mean_gold_coverage",
        "target_min_gold_coverage",
        "target_overlap_bp",
        "target_gold_bp",
        "target_pred_bp",
        "all_cryptic_precision",
        "all_cryptic_recall",
        "all_cryptic_f1",
        "all_cryptic_hit_count",
        "all_cryptic_strict_hit_count",
        "all_cryptic_mean_gold_coverage",
        "all_cryptic_min_gold_coverage",
        "all_cryptic_overlap_bp",
        "all_cryptic_gold_bp",
        "all_cryptic_pred_bp",
    ]
    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_decode_scan.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in scan_rows],
        scan_fieldnames,
    )
    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_decode_scan_top.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in scan_rows[: args.top_n]],
        scan_fieldnames,
    )

    best = scan_rows[0]
    best_islands = decode(
        rows,
        float(best["upper_threshold"]),
        float(best["lower_threshold"]),
        int(best["smooth_k"]),
        int(best["gap_tolerance_bp"]),
        int(best["max_bridge_neg_windows"]),
        int(best["min_island_bp"]),
    )
    interval_fields = [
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
    ]
    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_best_scan_gi_intervals.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in best_islands],
        interval_fields,
    )

    detail_rows = []
    pred_intervals = [(int(x["gi_start"]), int(x["gi_end"])) for x in best_islands]
    for gold in target_golds:
        gs, ge = int(gold["start"]), int(gold["end"])
        overlapping = []
        for island in best_islands:
            ps, pe = int(island["gi_start"]), int(island["gi_end"])
            ov = overlap_bp(ps, pe, gs, ge)
            if ov:
                overlapping.append(f"{ps}-{pe}:{ov}")
        detail_rows.append(
            {
                "name": gold["name"],
                "gbff_start_1based": gold["gbff_start"],
                "gbff_end_1based": gold["gbff_end"],
                "start_0based": gs,
                "end_0based": ge,
                "length_bp": gold["length"],
                "covered_bp": covered_bp(pred_intervals, [(gs, ge)]),
                "coverage": covered_bp(pred_intervals, [(gs, ge)]) / (ge - gs),
                "overlapping_pred_intervals": ";".join(overlapping),
            }
        )
    write_dicts(
        os.path.join(args.out_dir, "gca_000750555_best_scan_target_overlap.tsv"),
        [{k: fmt(v) for k, v in row.items()} for row in detail_rows],
        [
            "name",
            "gbff_start_1based",
            "gbff_end_1based",
            "start_0based",
            "end_0based",
            "length_bp",
            "covered_bp",
            "coverage",
            "overlapping_pred_intervals",
        ],
    )

    print(f"[OK] cryptic prophages: {len(golds)} total, {len(target_golds)} target")
    print(f"[OK] scan rows: {len(scan_rows)}")
    print(
        "[BEST] "
        f"u={best['upper_threshold']} l={best['lower_threshold']} s={best['smooth_k']} "
        f"gap={best['gap_tolerance_bp']} bridge={best['max_bridge_neg_windows']} "
        f"n_pred={best['n_pred']} target_f1={best['target_f1']:.4f} "
        f"target_precision={best['target_precision']:.4f} target_recall={best['target_recall']:.4f} "
        f"all_cryptic_f1={best['all_cryptic_f1']:.4f}"
    )
    print(f"[OK] outputs written under: {args.out_dir}")


if __name__ == "__main__":
    main()
