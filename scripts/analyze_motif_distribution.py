import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class GIInterval:
    seq_id: str
    island_index: int
    start: int  # 0-based, inclusive
    end: int  # 0-based, exclusive
    refine_method: str
    selection_source: str
    left_anchor_method: str
    right_anchor_method: str

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)

    def boundary_segments(self, boundary_bp: int) -> List[Tuple[str, int, int]]:
        if self.length <= 0:
            return []
        left_end = min(self.end, self.start + boundary_bp)
        right_start = max(self.start, self.end - boundary_bp)
        segments = []
        if self.start < left_end:
            segments.append(("left_boundary_inner", self.start, left_end))
        if right_start < self.end:
            # Avoid double-counting very short islands.
            if not segments or right_start >= segments[-1][2]:
                segments.append(("right_boundary_inner", right_start, self.end))
            else:
                segments[-1] = ("boundary_inner", segments[-1][1], self.end)
        return segments

    def interior_segment(self, boundary_bp: int) -> Optional[Tuple[int, int]]:
        left_end = min(self.end, self.start + boundary_bp)
        right_start = max(self.start, self.end - boundary_bp)
        if left_end < right_start:
            return left_end, right_start
        return None


def run_command(cmd: List[str], cwd: Optional[str] = None) -> Tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout


def read_fasta_lengths(path: str) -> Dict[str, int]:
    lengths: Dict[str, int] = {}
    current_id = None
    current_len = 0
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    lengths[current_id] = current_len
                current_id = line[1:].split()[0]
                current_len = 0
            else:
                current_len += len(line)
    if current_id is not None:
        lengths[current_id] = current_len
    return lengths


def parse_motif_ids(path: str) -> List[str]:
    motif_ids: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith("MOTIF "):
                parts = line.split()
                if len(parts) >= 2:
                    motif_ids.append(parts[1])
    return motif_ids


def choose_interval_columns(fieldnames: Iterable[str]) -> Tuple[str, str]:
    names = set(fieldnames)
    if "refined_gi_start" in names and "refined_gi_end" in names:
        return "refined_gi_start", "refined_gi_end"
    if "gi_start" in names and "gi_end" in names:
        return "gi_start", "gi_end"
    raise KeyError("Could not find GI coordinate columns in GI TSV.")


def load_gi_intervals(path: str) -> Dict[str, List[GIInterval]]:
    by_seq: Dict[str, List[GIInterval]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        start_key, end_key = choose_interval_columns(reader.fieldnames or [])
        for idx, row in enumerate(reader, start=1):
            seq_id = row["seq_id"]
            island_index = int(row.get("island_index") or idx)
            interval = GIInterval(
                seq_id=seq_id,
                island_index=island_index,
                start=int(float(row[start_key])),
                end=int(float(row[end_key])),
                refine_method=row.get("refine_method", ""),
                selection_source=row.get("selection_source", ""),
                left_anchor_method=row.get("left_anchor_method", ""),
                right_anchor_method=row.get("right_anchor_method", ""),
            )
            if interval.end > interval.start:
                by_seq[seq_id].append(interval)
    for seq_id in by_seq:
        by_seq[seq_id].sort(key=lambda item: (item.start, item.end))
    return by_seq


def merge_segments(segments: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not segments:
        return []
    merged: List[List[int]] = []
    for start, end in sorted(segments):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def segment_length(segments: List[Tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_segments(segments))


def point_in_segment(pos: float, start: int, end: int) -> bool:
    return start <= pos < end


def point_in_segments(pos: float, segments: List[Tuple[int, int]]) -> bool:
    return any(point_in_segment(pos, start, end) for start, end in segments)


def log_choose(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_test_greater(k: int, n: int, p: float) -> float:
    if n <= 0:
        return 1.0
    if p <= 0:
        return 1.0 if k <= 0 else 0.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    logs = []
    for x in range(k, n + 1):
        logs.append(log_choose(n, x) + x * log_p + (n - x) * log_q)
    max_log = max(logs)
    return min(1.0, sum(math.exp(value - max_log) for value in logs) * math.exp(max_log))


def parse_fimo_tsv(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(
            (line for line in handle if line.strip() and not line.startswith("#")),
            delimiter="\t",
        )
        for row in reader:
            rows.append(row)
    return rows


def classify_hit(
    seq_id: str,
    center_pos: float,
    intervals: List[GIInterval],
    boundary_bp: int,
    outer_flank_bp: int,
) -> Dict[str, object]:
    nearest = None
    nearest_dist = None
    for interval in intervals:
        if center_pos < interval.start:
            dist = interval.start - center_pos
            side = "left_outside"
        elif center_pos >= interval.end:
            dist = center_pos - interval.end
            side = "right_outside"
        else:
            dist = min(center_pos - interval.start, interval.end - center_pos)
            side = "inside"
        if nearest_dist is None or dist < nearest_dist:
            nearest = (interval, side)
            nearest_dist = dist

    if nearest is None:
        return {
            "region_label": "non_gi",
            "island_index": "",
            "refine_method": "",
            "selection_source": "",
            "left_anchor_method": "",
            "right_anchor_method": "",
            "nearest_boundary_distance_bp": "",
        }

    interval, side = nearest
    for label, start, end in interval.boundary_segments(boundary_bp):
        if point_in_segment(center_pos, start, end):
            return {
                "region_label": label,
                "island_index": interval.island_index,
                "refine_method": interval.refine_method,
                "selection_source": interval.selection_source,
                "left_anchor_method": interval.left_anchor_method,
                "right_anchor_method": interval.right_anchor_method,
                "nearest_boundary_distance_bp": int(nearest_dist or 0),
            }

    interior = interval.interior_segment(boundary_bp)
    if interior and point_in_segment(center_pos, interior[0], interior[1]):
        return {
            "region_label": "gi_interior",
            "island_index": interval.island_index,
            "refine_method": interval.refine_method,
            "selection_source": interval.selection_source,
            "left_anchor_method": interval.left_anchor_method,
            "right_anchor_method": interval.right_anchor_method,
            "nearest_boundary_distance_bp": int(nearest_dist or 0),
        }

    if side != "inside" and nearest_dist is not None and nearest_dist <= outer_flank_bp:
        return {
            "region_label": "outside_near_boundary",
            "island_index": interval.island_index,
            "refine_method": interval.refine_method,
            "selection_source": interval.selection_source,
            "left_anchor_method": interval.left_anchor_method,
            "right_anchor_method": interval.right_anchor_method,
            "nearest_boundary_distance_bp": int(nearest_dist),
        }

    if interval.start <= center_pos < interval.end:
        return {
            "region_label": "gi_boundary_inner",
            "island_index": interval.island_index,
            "refine_method": interval.refine_method,
            "selection_source": interval.selection_source,
            "left_anchor_method": interval.left_anchor_method,
            "right_anchor_method": interval.right_anchor_method,
            "nearest_boundary_distance_bp": int(nearest_dist or 0),
        }

    return {
        "region_label": "non_gi",
        "island_index": "",
        "refine_method": "",
        "selection_source": "",
        "left_anchor_method": "",
        "right_anchor_method": "",
        "nearest_boundary_distance_bp": int(nearest_dist) if nearest_dist is not None else "",
    }


def compute_bp_totals(
    seq_lengths: Dict[str, int],
    intervals_by_seq: Dict[str, List[GIInterval]],
    boundary_bp: int,
) -> Dict[str, int]:
    total_bp = sum(seq_lengths.values())
    gi_bp = 0
    boundary_bp_total = 0
    interior_bp_total = 0
    subtype_bp: Dict[str, int] = defaultdict(int)

    for seq_id, intervals in intervals_by_seq.items():
        seq_gi_segments: List[Tuple[int, int]] = []
        seq_boundary_segments: List[Tuple[int, int]] = []
        seq_interior_segments: List[Tuple[int, int]] = []
        seq_subtype_segments: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for interval in intervals:
            seq_gi_segments.append((interval.start, interval.end))
            seq_subtype_segments[interval.refine_method or "unknown"].append((interval.start, interval.end))
            for _label, start, end in interval.boundary_segments(boundary_bp):
                seq_boundary_segments.append((start, end))
            interior = interval.interior_segment(boundary_bp)
            if interior is not None:
                seq_interior_segments.append(interior)

        gi_bp += segment_length(seq_gi_segments)
        boundary_bp_total += segment_length(seq_boundary_segments)
        interior_bp_total += segment_length(seq_interior_segments)
        for subtype_name, segments in seq_subtype_segments.items():
            subtype_bp[subtype_name] += segment_length(segments)

    non_gi_bp = max(0, total_bp - gi_bp)

    return {
        "genome_bp": total_bp,
        "gi_bp": gi_bp,
        "boundary_inner_bp": boundary_bp_total,
        "gi_interior_bp": interior_bp_total,
        "non_gi_bp": non_gi_bp,
        "subtype_bp": dict(subtype_bp),
    }


def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan the target genome with discovered motifs and summarize GI/boundary enrichment."
    )
    parser.add_argument("--motif_meme", required=True, help="Query motif MEME file, e.g. STREME streme.txt")
    parser.add_argument("--genome_fasta", required=True, help="Target genome FASTA")
    parser.add_argument("--gi_tsv", required=True, help="GI interval TSV (refined or coarse)")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--fimo_bin", default="fimo", help="Path to fimo binary")
    parser.add_argument("--fimo_thresh", default="1e-4", help="FIMO p-value threshold")
    parser.add_argument("--boundary_bp", type=int, default=1000, help="Inside-GI boundary flank size")
    parser.add_argument("--outer_flank_bp", type=int, default=1000, help="Outside-GI near-boundary flank size")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    seq_lengths = read_fasta_lengths(args.genome_fasta)
    intervals_by_seq = load_gi_intervals(args.gi_tsv)
    bp_totals = compute_bp_totals(seq_lengths, intervals_by_seq, args.boundary_bp)

    with tempfile.TemporaryDirectory(prefix="fimo_motif_dist_") as tmpdir:
        cmd = [
            args.fimo_bin,
            "--verbosity",
            "1",
            "--thresh",
            str(args.fimo_thresh),
            "--oc",
            tmpdir,
            os.path.abspath(args.motif_meme),
            os.path.abspath(args.genome_fasta),
        ]
        code, log = run_command(cmd)
        with open(os.path.join(out_dir, "fimo_command.log"), "w", encoding="utf-8") as handle:
            handle.write(log)
        if code != 0:
            raise RuntimeError(f"FIMO failed with exit code {code}. See fimo_command.log")

        raw_fimo = os.path.join(tmpdir, "fimo.tsv")
        if not os.path.exists(raw_fimo):
            raise FileNotFoundError(f"Missing FIMO TSV output: {raw_fimo}")
        shutil.copyfile(raw_fimo, os.path.join(out_dir, "fimo.tsv"))
        fimo_rows = parse_fimo_tsv(raw_fimo)

    hit_rows: List[Dict[str, object]] = []
    counts_by_motif = Counter()
    counts_by_motif_and_region = Counter()
    counts_by_motif_and_subtype = Counter()
    counts_by_motif_and_island = Counter()
    query_motif_ids = parse_motif_ids(args.motif_meme)

    for row in fimo_rows:
        seq_id = row["sequence_name"]
        intervals = intervals_by_seq.get(seq_id, [])
        start_1 = int(row["start"])
        stop_1 = int(row["stop"])
        hit_start = start_1 - 1
        hit_end = stop_1
        center_pos = (hit_start + hit_end) / 2.0
        classification = classify_hit(
            seq_id=seq_id,
            center_pos=center_pos,
            intervals=intervals,
            boundary_bp=args.boundary_bp,
            outer_flank_bp=args.outer_flank_bp,
        )
        motif_id = row["motif_id"]
        region_label = str(classification["region_label"])
        counts_by_motif[motif_id] += 1
        counts_by_motif_and_region[(motif_id, region_label)] += 1
        refine_method = str(classification["refine_method"] or "")
        island_index = str(classification["island_index"] or "")
        if region_label.startswith("gi_") or region_label == "gi_boundary_inner":
            counts_by_motif_and_subtype[(motif_id, refine_method or "unknown")] += 1
        if island_index:
            counts_by_motif_and_island[(motif_id, seq_id, island_index)] += 1

        hit_rows.append(
            {
                "motif_id": motif_id,
                "motif_alt_id": row.get("motif_alt_id", ""),
                "sequence_name": seq_id,
                "start_1based": start_1,
                "stop_1based": stop_1,
                "start_0based": hit_start,
                "end_0based": hit_end,
                "strand": row["strand"],
                "score": row["score"],
                "p_value": row["p-value"],
                "q_value": row.get("q-value", ""),
                "matched_sequence": row["matched_sequence"],
                "region_label": region_label,
                "island_index": classification["island_index"],
                "refine_method": classification["refine_method"],
                "selection_source": classification["selection_source"],
                "left_anchor_method": classification["left_anchor_method"],
                "right_anchor_method": classification["right_anchor_method"],
                "nearest_boundary_distance_bp": classification["nearest_boundary_distance_bp"],
            }
        )

    hit_rows.sort(key=lambda item: (item["motif_id"], item["sequence_name"], item["start_0based"]))
    write_csv(
        os.path.join(out_dir, "motif_hit_distribution.csv"),
        [
            "motif_id",
            "motif_alt_id",
            "sequence_name",
            "start_1based",
            "stop_1based",
            "start_0based",
            "end_0based",
            "strand",
            "score",
            "p_value",
            "q_value",
            "matched_sequence",
            "region_label",
            "island_index",
            "refine_method",
            "selection_source",
            "left_anchor_method",
            "right_anchor_method",
            "nearest_boundary_distance_bp",
        ],
        hit_rows,
    )

    motif_ids = sorted(set(query_motif_ids) | set(counts_by_motif))
    summary_rows: List[Dict[str, object]] = []
    for motif_id in motif_ids:
        total_hits = counts_by_motif[motif_id]
        gi_hits = (
            counts_by_motif_and_region[(motif_id, "left_boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "right_boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "gi_interior")]
            + counts_by_motif_and_region[(motif_id, "gi_boundary_inner")]
        )
        boundary_hits = (
            counts_by_motif_and_region[(motif_id, "left_boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "right_boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "gi_boundary_inner")]
        )
        interior_hits = counts_by_motif_and_region[(motif_id, "gi_interior")]
        outside_near_boundary_hits = counts_by_motif_and_region[(motif_id, "outside_near_boundary")]
        non_gi_hits = counts_by_motif_and_region[(motif_id, "non_gi")]

        gi_expected = total_hits * (bp_totals["gi_bp"] / bp_totals["genome_bp"]) if bp_totals["genome_bp"] else 0.0
        boundary_expected = gi_hits * (bp_totals["boundary_inner_bp"] / bp_totals["gi_bp"]) if bp_totals["gi_bp"] else 0.0
        gi_p = binom_test_greater(gi_hits, total_hits, bp_totals["gi_bp"] / bp_totals["genome_bp"]) if total_hits else 1.0
        boundary_p = binom_test_greater(boundary_hits, gi_hits, bp_totals["boundary_inner_bp"] / bp_totals["gi_bp"]) if gi_hits else 1.0

        summary_rows.append(
            {
                "motif_id": motif_id,
                "total_hits": total_hits,
                "gi_hits": gi_hits,
                "gi_hit_fraction": round(gi_hits / total_hits, 6) if total_hits else 0.0,
                "gi_expected_hits": round(gi_expected, 6),
                "gi_enrichment_ratio": round((gi_hits / gi_expected), 6) if gi_expected > 0 else "",
                "gi_enrichment_pvalue": gi_p,
                "boundary_inner_hits": boundary_hits,
                "gi_interior_hits": interior_hits,
                "outside_near_boundary_hits": outside_near_boundary_hits,
                "non_gi_hits": non_gi_hits,
                "boundary_expected_hits_within_gi": round(boundary_expected, 6),
                "boundary_enrichment_ratio_within_gi": round((boundary_hits / boundary_expected), 6) if boundary_expected > 0 else "",
                "boundary_enrichment_pvalue_within_gi": boundary_p,
                "gi_hits_per_kb": round(gi_hits / (bp_totals["gi_bp"] / 1000.0), 6) if bp_totals["gi_bp"] else 0.0,
                "non_gi_hits_per_kb": round(non_gi_hits / (bp_totals["non_gi_bp"] / 1000.0), 6) if bp_totals["non_gi_bp"] else 0.0,
                "boundary_inner_hits_per_kb": round(boundary_hits / (bp_totals["boundary_inner_bp"] / 1000.0), 6) if bp_totals["boundary_inner_bp"] else 0.0,
                "gi_interior_hits_per_kb": round(interior_hits / (bp_totals["gi_interior_bp"] / 1000.0), 6) if bp_totals["gi_interior_bp"] else 0.0,
            }
        )

    write_csv(
        os.path.join(out_dir, "motif_distribution_summary.csv"),
        [
            "motif_id",
            "total_hits",
            "gi_hits",
            "gi_hit_fraction",
            "gi_expected_hits",
            "gi_enrichment_ratio",
            "gi_enrichment_pvalue",
            "boundary_inner_hits",
            "gi_interior_hits",
            "outside_near_boundary_hits",
            "non_gi_hits",
            "boundary_expected_hits_within_gi",
            "boundary_enrichment_ratio_within_gi",
            "boundary_enrichment_pvalue_within_gi",
            "gi_hits_per_kb",
            "non_gi_hits_per_kb",
            "boundary_inner_hits_per_kb",
            "gi_interior_hits_per_kb",
        ],
        summary_rows,
    )

    subtype_rows: List[Dict[str, object]] = []
    subtype_bp = bp_totals["subtype_bp"]
    for motif_id in motif_ids:
        gi_hits = (
            counts_by_motif_and_region[(motif_id, "left_boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "right_boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "boundary_inner")]
            + counts_by_motif_and_region[(motif_id, "gi_interior")]
            + counts_by_motif_and_region[(motif_id, "gi_boundary_inner")]
        )
        for subtype_name in sorted(subtype_bp):
            subtype_hits = counts_by_motif_and_subtype[(motif_id, subtype_name)]
            expected_hits = gi_hits * (subtype_bp[subtype_name] / bp_totals["gi_bp"]) if bp_totals["gi_bp"] else 0.0
            pvalue = (
                binom_test_greater(subtype_hits, gi_hits, subtype_bp[subtype_name] / bp_totals["gi_bp"])
                if gi_hits and bp_totals["gi_bp"]
                else 1.0
            )
            subtype_rows.append(
                {
                    "motif_id": motif_id,
                    "refine_method": subtype_name,
                    "subtype_hits": subtype_hits,
                    "subtype_bp": subtype_bp[subtype_name],
                    "gi_hits": gi_hits,
                    "expected_hits_within_gi": round(expected_hits, 6),
                    "enrichment_ratio_within_gi": round((subtype_hits / expected_hits), 6) if expected_hits > 0 else "",
                    "enrichment_pvalue_within_gi": pvalue,
                    "hits_per_kb": round(subtype_hits / (subtype_bp[subtype_name] / 1000.0), 6) if subtype_bp[subtype_name] else 0.0,
                }
            )

    write_csv(
        os.path.join(out_dir, "motif_subtype_summary.csv"),
        [
            "motif_id",
            "refine_method",
            "subtype_hits",
            "subtype_bp",
            "gi_hits",
            "expected_hits_within_gi",
            "enrichment_ratio_within_gi",
            "enrichment_pvalue_within_gi",
            "hits_per_kb",
        ],
        subtype_rows,
    )

    island_rows: List[Dict[str, object]] = []
    interval_lookup = {
        (interval.seq_id, str(interval.island_index)): interval
        for seq_id, intervals in intervals_by_seq.items()
        for interval in intervals
    }
    for (motif_id, seq_id, island_index), hit_count in sorted(counts_by_motif_and_island.items()):
        interval = interval_lookup.get((seq_id, island_index))
        island_rows.append(
            {
                "motif_id": motif_id,
                "seq_id": seq_id,
                "island_index": island_index,
                "hit_count": hit_count,
                "refine_method": interval.refine_method if interval else "",
                "selection_source": interval.selection_source if interval else "",
                "left_anchor_method": interval.left_anchor_method if interval else "",
                "right_anchor_method": interval.right_anchor_method if interval else "",
                "gi_start": interval.start if interval else "",
                "gi_end": interval.end if interval else "",
                "gi_length_bp": interval.length if interval else "",
                "hits_per_kb": round(hit_count / (interval.length / 1000.0), 6) if interval and interval.length else 0.0,
            }
        )

    write_csv(
        os.path.join(out_dir, "motif_island_summary.csv"),
        [
            "motif_id",
            "seq_id",
            "island_index",
            "hit_count",
            "refine_method",
            "selection_source",
            "left_anchor_method",
            "right_anchor_method",
            "gi_start",
            "gi_end",
            "gi_length_bp",
            "hits_per_kb",
        ],
        island_rows,
    )

    metadata = {
        "motif_meme": os.path.abspath(args.motif_meme),
        "genome_fasta": os.path.abspath(args.genome_fasta),
        "gi_tsv": os.path.abspath(args.gi_tsv),
        "boundary_bp": args.boundary_bp,
        "outer_flank_bp": args.outer_flank_bp,
        "fimo_bin": args.fimo_bin,
        "fimo_thresh": args.fimo_thresh,
        "n_raw_fimo_hits": len(fimo_rows),
        "n_classified_hits": len(hit_rows),
        "bp_totals": bp_totals,
    }
    with open(os.path.join(out_dir, "motif_distribution_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Classified {len(hit_rows)} motif hits across {len(seq_lengths)} sequence(s).")
    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
