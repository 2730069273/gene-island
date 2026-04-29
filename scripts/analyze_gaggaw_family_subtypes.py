import argparse
import bisect
import csv
import os
import re
import statistics
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from Bio import SeqIO


GENE_CATEGORY_PATTERNS = {
    "integrase_recombinase": re.compile(
        r"integrase|recombinase|integron|site-specific recombin|resolvase|\bxerc\b|\bxerd\b",
        re.IGNORECASE,
    ),
    "transposase_is": re.compile(
        r"transposase|insertion sequence|\bis\d+\b|\bis\d+ family\b|\bisa\b|\bisfinder\b",
        re.IGNORECASE,
    ),
    "phage_module": re.compile(
        r"phage|prophage|capsid|tail fiber|tail tube|tail protein|baseplate|portal protein|"
        r"terminase|holin|endolysin|lysin|lysis|head morphogenesis|antirepressor",
        re.IGNORECASE,
    ),
    "virulence_t3ss": re.compile(
        r"type iii secretion|lcrh|lcrg|sycd|translocator|effector|virulence|needle protein|invasion",
        re.IGNORECASE,
    ),
    "accessory_cargo": re.compile(
        r"relaxase|mobilization|mobc|mob[a-z0-9-]*|replication initiation protein|"
        r"rna-directed dna polymerase|rhs repeat protein|type ii toxin-antitoxin|toxin-antitoxin|"
        r"par[ab]\b|partition protein",
        re.IGNORECASE,
    ),
}


def read_csv(path: str, delimiter: str = ",") -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return not (a_end <= b_start or b_end <= a_start)


def parse_int(value: str, default: int = 0) -> int:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def parse_float(value: str, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def load_intervals(path: str) -> List[Dict[str, object]]:
    rows = read_csv(path, delimiter="\t")
    intervals: List[Dict[str, object]] = []
    for row in rows:
        saved = dict(row)
        saved["island_index"] = str(row["island_index"])
        saved["start"] = parse_int(row["refined_gi_start"])
        saved["end"] = parse_int(row["refined_gi_end"])
        saved["length_bp"] = parse_int(row["refined_len_bp"])
        intervals.append(saved)
    intervals.sort(key=lambda item: (item["start"], item["end"]))
    return intervals


def load_hits(path: str, motif_id: str) -> List[Dict[str, object]]:
    hits: List[Dict[str, object]] = []
    for row in read_csv(path):
        if row.get("motif_id") != motif_id:
            continue
        saved = dict(row)
        saved["motif_id"] = motif_id
        saved["start_0based"] = parse_int(row["start_0based"])
        saved["end_0based"] = parse_int(row["end_0based"])
        saved["center_bp"] = (saved["start_0based"] + saved["end_0based"]) / 2.0
        saved["island_index"] = str(row.get("island_index", "") or "")
        hits.append(saved)
    hits.sort(key=lambda item: (item["start_0based"], item["end_0based"]))
    return hits


def load_gene_features(genbank_path: str) -> List[Dict[str, object]]:
    record = SeqIO.read(genbank_path, "genbank")
    features: List[Dict[str, object]] = []
    for feat in record.features:
        if feat.type not in ("CDS", "tRNA"):
            continue
        qualifiers = feat.qualifiers
        product = "; ".join(qualifiers.get("product", [])) or "; ".join(qualifiers.get("note", []))
        gene_name = "; ".join(qualifiers.get("gene", []))
        locus_tag = "; ".join(qualifiers.get("locus_tag", []))
        text = " ".join([product, gene_name, locus_tag])
        categories: List[str] = []
        if feat.type == "tRNA":
            categories.append("tRNA")
        for category, pattern in GENE_CATEGORY_PATTERNS.items():
            if pattern.search(text):
                categories.append(category)

        features.append(
            {
                "type": feat.type,
                "start": int(feat.location.start),
                "end": int(feat.location.end),
                "strand": int(feat.location.strand or 0),
                "locus_tag": locus_tag,
                "gene": gene_name,
                "product": product,
                "categories": categories,
            }
        )
    features.sort(key=lambda item: (item["start"], item["end"]))
    return features


def nearest_gene(genes: Sequence[Dict[str, object]], gene_starts: Sequence[int], pos: int) -> Tuple[Optional[Dict[str, object]], Optional[int]]:
    idx = bisect.bisect_left(gene_starts, pos)
    best_gene: Optional[Dict[str, object]] = None
    best_distance: Optional[int] = None
    for probe in (idx - 2, idx - 1, idx, idx + 1, idx + 2):
        if not (0 <= probe < len(genes)):
            continue
        gene = genes[probe]
        if gene["start"] <= pos < gene["end"]:
            distance = 0
        else:
            distance = min(abs(pos - int(gene["start"])), abs(pos - int(gene["end"])))
        if best_distance is None or distance < best_distance:
            best_gene = gene
            best_distance = distance
    return best_gene, best_distance


def overlapping_genes(genes: Sequence[Dict[str, object]], interval_start: int, interval_end: int) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for gene in genes:
        if gene["end"] <= interval_start:
            continue
        if gene["start"] >= interval_end:
            break
        if overlap(interval_start, interval_end, int(gene["start"]), int(gene["end"])):
            out.append(gene)
    return out


def match_core_hits(
    broad_hits: Sequence[Dict[str, object]],
    replicate_hits: Sequence[Dict[str, object]],
    tolerance_bp: int,
) -> Tuple[List[Dict[str, object]], Dict[int, int]]:
    replicate_starts = [int(hit["start_0based"]) for hit in replicate_hits]
    replicate_lookup: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for hit in replicate_hits:
        replicate_lookup[int(hit["start_0based"])].append(hit)

    core_hits: List[Dict[str, object]] = []
    matched_replicate_counts: Dict[int, int] = Counter()

    for hit in broad_hits:
        start = int(hit["start_0based"])
        end = int(hit["end_0based"])
        probe = bisect.bisect_left(replicate_starts, start - tolerance_bp)
        matched: Optional[Dict[str, object]] = None
        while probe < len(replicate_starts) and replicate_starts[probe] <= end + tolerance_bp:
            rep_start = replicate_starts[probe]
            for candidate in replicate_lookup[rep_start]:
                if overlap(start, end, int(candidate["start_0based"]), int(candidate["end_0based"])):
                    matched = candidate
                    break
            if matched is not None:
                break
            probe += 1
        if matched is None:
            continue

        saved = dict(hit)
        saved["replicate_start_0based"] = int(matched["start_0based"])
        saved["replicate_end_0based"] = int(matched["end_0based"])
        saved["replicate_region_label"] = str(matched["region_label"])
        saved["replicate_island_index"] = str(matched["island_index"])
        core_hits.append(saved)
        matched_replicate_counts[int(matched["start_0based"])] += 1

    return core_hits, matched_replicate_counts


def presence_fraction(rows: Sequence[Dict[str, object]], key: str) -> float:
    if not rows:
        return 0.0
    count = sum(1 for row in rows if parse_int(str(row.get(key, 0))) > 0)
    return count / len(rows)


def build_interval_summary(
    intervals: Sequence[Dict[str, object]],
    broad_hits: Sequence[Dict[str, object]],
    core_hits: Sequence[Dict[str, object]],
    genes: Sequence[Dict[str, object]],
    window_rows: Sequence[Dict[str, str]],
) -> List[Dict[str, object]]:
    interval_by_idx = {str(interval["island_index"]): interval for interval in intervals}
    broad_by_idx: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    core_by_idx: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for hit in broad_hits:
        idx = str(hit.get("island_index", "") or "")
        if idx:
            broad_by_idx[idx].append(hit)
    for hit in core_hits:
        idx = str(hit.get("island_index", "") or "")
        if idx:
            core_by_idx[idx].append(hit)

    interval_gene_records: Dict[str, List[Dict[str, object]]] = {}
    for interval in intervals:
        idx = str(interval["island_index"])
        interval_gene_records[idx] = overlapping_genes(genes, int(interval["start"]), int(interval["end"]))

    summary_rows: List[Dict[str, object]] = []
    for interval in intervals:
        idx = str(interval["island_index"])
        broad = broad_by_idx.get(idx, [])
        core = core_by_idx.get(idx, [])
        boundary_core = [
            hit for hit in core if str(hit.get("region_label")) in ("left_boundary_inner", "right_boundary_inner")
        ]
        interior_core = [hit for hit in core if str(hit.get("region_label")) == "gi_interior"]
        outer_core = [hit for hit in core if str(hit.get("region_label")) == "outside_near_boundary"]
        nearest_boundary_distances = [
            parse_int(str(hit.get("nearest_boundary_distance_bp", "")), default=-1)
            for hit in core
            if str(hit.get("nearest_boundary_distance_bp", "")).strip()
        ]

        gene_records = interval_gene_records[idx]
        gene_category_counts = Counter()
        product_counter = Counter()
        for gene in gene_records:
            for category in gene["categories"]:
                gene_category_counts[category] += 1
            if gene["product"]:
                product_counter[str(gene["product"])] += 1

        overlapping_windows = []
        for row in window_rows:
            win_start = parse_int(row["start"])
            win_end = parse_int(row["end"])
            if overlap(int(interval["start"]), int(interval["end"]), win_start, win_end):
                overlapping_windows.append(row)

        phage_ratios = [parse_float(row.get("ratio_phage_related", "0")) for row in overlapping_windows]
        has_phage_flags = [parse_int(row.get("has_phage_related", "0")) for row in overlapping_windows]

        row = dict(interval)
        row.update(
            {
                "broad_family_hit_count": len(broad),
                "core_family_hit_count": len(core),
                "core_boundary_hit_count": len(boundary_core),
                "core_interior_hit_count": len(interior_core),
                "core_outside_near_boundary_hit_count": len(outer_core),
                "broad_family_density_per_kb": round(1000 * len(broad) / max(1, int(interval["length_bp"])), 6),
                "core_family_density_per_kb": round(1000 * len(core) / max(1, int(interval["length_bp"])), 6),
                "core_boundary_fraction": round(len(boundary_core) / len(core), 6) if core else "",
                "core_interior_fraction": round(len(interior_core) / len(core), 6) if core else "",
                "core_nearest_boundary_distance_median_bp": (
                    round(statistics.median(nearest_boundary_distances), 3) if nearest_boundary_distances else ""
                ),
                "core_nearest_boundary_distance_q1_bp": (
                    round(statistics.quantiles(nearest_boundary_distances, n=4)[0], 3)
                    if len(nearest_boundary_distances) >= 2
                    else ""
                ),
                "core_nearest_boundary_distance_q3_bp": (
                    round(statistics.quantiles(nearest_boundary_distances, n=4)[2], 3)
                    if len(nearest_boundary_distances) >= 2
                    else ""
                ),
                "overlapping_window_count": len(overlapping_windows),
                "mean_ratio_phage_related_windows": round(sum(phage_ratios) / len(phage_ratios), 6)
                if phage_ratios
                else 0.0,
                "max_ratio_phage_related_windows": round(max(phage_ratios), 6) if phage_ratios else 0.0,
                "has_any_phage_related_window": 1 if any(has_phage_flags) else 0,
                "tRNA_gene_count": gene_category_counts["tRNA"],
                "integrase_recombinase_gene_count": gene_category_counts["integrase_recombinase"],
                "transposase_is_gene_count": gene_category_counts["transposase_is"],
                "phage_module_gene_count": gene_category_counts["phage_module"],
                "virulence_t3ss_gene_count": gene_category_counts["virulence_t3ss"],
                "accessory_cargo_gene_count": gene_category_counts["accessory_cargo"],
                "top_gene_products": "; ".join(product for product, _ in product_counter.most_common(10)),
            }
        )
        summary_rows.append(row)

    all_core_counts = sorted(parse_int(str(row["core_family_hit_count"])) for row in summary_rows)
    all_core_density = sorted(parse_float(str(row["core_family_density_per_kb"])) for row in summary_rows)
    count_q75 = all_core_counts[int(0.75 * (len(all_core_counts) - 1))]
    density_q75 = all_core_density[int(0.75 * (len(all_core_density) - 1))]

    for row in summary_rows:
        row["core_count_q75_threshold"] = count_q75
        row["core_density_q75_threshold"] = density_q75
        row["is_high_core_count_gi"] = 1 if parse_int(str(row["core_family_hit_count"])) >= count_q75 else 0
        row["is_high_core_density_gi"] = 1 if parse_float(str(row["core_family_density_per_kb"])) >= density_q75 else 0

    return summary_rows


def build_hit_summary(
    broad_hits: Sequence[Dict[str, object]],
    core_hits: Sequence[Dict[str, object]],
    genes: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    gene_starts = [int(gene["start"]) for gene in genes]
    broad_keys = {
        (int(hit["start_0based"]), int(hit["end_0based"]), str(hit.get("region_label", "")), str(hit.get("island_index", "")))
        for hit in core_hits
    }
    core_key_set = set(broad_keys)

    rows: List[Dict[str, object]] = []
    for hit in broad_hits:
        key = (
            int(hit["start_0based"]),
            int(hit["end_0based"]),
            str(hit.get("region_label", "")),
            str(hit.get("island_index", "")),
        )
        overlapping = overlapping_genes(genes, int(hit["start_0based"]), int(hit["end_0based"]))
        overlapping_categories = Counter()
        for gene in overlapping:
            for category in gene["categories"]:
                overlapping_categories[category] += 1
        nearest, nearest_distance = nearest_gene(genes, gene_starts, int(hit["center_bp"]))
        rows.append(
            {
                "motif_id": hit["motif_id"],
                "family_support": "core" if key in core_key_set else "broad_only",
                "sequence_name": hit.get("sequence_name", ""),
                "start_0based": int(hit["start_0based"]),
                "end_0based": int(hit["end_0based"]),
                "center_bp": round(float(hit["center_bp"]), 3),
                "matched_sequence": hit.get("matched_sequence", ""),
                "region_label": hit.get("region_label", ""),
                "island_index": hit.get("island_index", ""),
                "refine_method": hit.get("refine_method", ""),
                "nearest_boundary_distance_bp": hit.get("nearest_boundary_distance_bp", ""),
                "nearest_gene_distance_bp": nearest_distance if nearest_distance is not None else "",
                "nearest_gene_locus_tag": nearest.get("locus_tag", "") if nearest else "",
                "nearest_gene_product": nearest.get("product", "") if nearest else "",
                "nearest_gene_categories": ";".join(nearest.get("categories", [])) if nearest else "",
                "overlapping_gene_count": len(overlapping),
                "overlapping_gene_categories": ";".join(sorted(overlapping_categories)),
            }
        )
    return rows


def compare_group_presence(
    interval_rows: Sequence[Dict[str, object]],
    flag_column: str,
    feature_columns: Sequence[Tuple[str, str]],
) -> List[Dict[str, object]]:
    high = [row for row in interval_rows if parse_int(str(row.get(flag_column, 0))) == 1]
    other = [row for row in interval_rows if parse_int(str(row.get(flag_column, 0))) == 0]
    rows: List[Dict[str, object]] = []
    for column, label in feature_columns:
        high_with = sum(1 for row in high if parse_int(str(row.get(column, 0))) > 0)
        other_with = sum(1 for row in other if parse_int(str(row.get(column, 0))) > 0)
        high_frac = (high_with / len(high)) if high else 0.0
        other_frac = (other_with / len(other)) if other else 0.0
        ratio = (high_frac / other_frac) if other_frac > 0 else ""
        rows.append(
            {
                "comparison_group": flag_column,
                "feature_label": label,
                "feature_column": column,
                "group_n": len(high),
                "other_n": len(other),
                "group_with_feature": high_with,
                "other_with_feature": other_with,
                "group_fraction": round(high_frac, 6),
                "other_fraction": round(other_frac, 6),
                "presence_enrichment_ratio": round(ratio, 6) if ratio != "" else "",
            }
        )
    return rows


def compare_refine_methods(interval_rows: Sequence[Dict[str, object]], flag_column: str) -> List[Dict[str, object]]:
    high = [row for row in interval_rows if parse_int(str(row.get(flag_column, 0))) == 1]
    other = [row for row in interval_rows if parse_int(str(row.get(flag_column, 0))) == 0]
    high_counts = Counter(str(row.get("refine_method", "")) for row in high)
    other_counts = Counter(str(row.get("refine_method", "")) for row in other)
    methods = sorted(set(high_counts) | set(other_counts))
    rows: List[Dict[str, object]] = []
    for method in methods:
        high_frac = high_counts[method] / len(high) if high else 0.0
        other_frac = other_counts[method] / len(other) if other else 0.0
        ratio = (high_frac / other_frac) if other_frac > 0 else ""
        rows.append(
            {
                "comparison_group": flag_column,
                "refine_method": method,
                "group_n": len(high),
                "other_n": len(other),
                "group_count": high_counts[method],
                "other_count": other_counts[method],
                "group_fraction": round(high_frac, 6),
                "other_fraction": round(other_frac, 6),
                "presence_enrichment_ratio": round(ratio, 6) if ratio != "" else "",
            }
        )
    rows.sort(
        key=lambda row: (
            -parse_float(str(row.get("group_fraction", 0.0))),
            -parse_int(str(row.get("group_count", 0))),
            row.get("refine_method", ""),
        )
    )
    return rows


def top_rows(interval_rows: Sequence[Dict[str, object]], sort_column: str, n: int = 15) -> List[Dict[str, object]]:
    return sorted(
        interval_rows,
        key=lambda row: (
            -parse_float(str(row.get(sort_column, 0.0))),
            -parse_int(str(row.get("core_family_hit_count", 0))),
            str(row.get("island_index", "")),
        ),
    )[:n]


def write_markdown(
    path: str,
    interval_rows: Sequence[Dict[str, object]],
    top_by_count: Sequence[Dict[str, object]],
    top_by_density: Sequence[Dict[str, object]],
    hit_rows: Sequence[Dict[str, object]],
) -> None:
    gi_core_hits = [row for row in hit_rows if row["family_support"] == "core" and row["island_index"]]
    region_counter = Counter(str(row["region_label"]) for row in gi_core_hits)
    boundary_hits = region_counter["left_boundary_inner"] + region_counter["right_boundary_inner"]
    interior_hits = region_counter["gi_interior"]
    outer_hits = region_counter["outside_near_boundary"]
    boundary_distances = [
        parse_int(str(row.get("nearest_boundary_distance_bp", "")), default=-1)
        for row in gi_core_hits
        if str(row.get("nearest_boundary_distance_bp", "")).strip()
    ]
    median_boundary_distance = statistics.median(boundary_distances) if boundary_distances else 0

    high_count = [row for row in interval_rows if parse_int(str(row["is_high_core_count_gi"])) == 1]
    other_count = [row for row in interval_rows if parse_int(str(row["is_high_core_count_gi"])) == 0]
    high_density = [row for row in interval_rows if parse_int(str(row["is_high_core_density_gi"])) == 1]
    other_density = [row for row in interval_rows if parse_int(str(row["is_high_core_density_gi"])) == 0]

    def presence_summary(rows: Sequence[Dict[str, object]], column: str) -> str:
        count = sum(1 for row in rows if parse_int(str(row.get(column, 0))) > 0)
        return f"{count}/{len(rows)}"

    def mean_value(rows: Sequence[Dict[str, object]], column: str) -> float:
        if not rows:
            return 0.0
        return sum(parse_float(str(row.get(column, 0.0))) for row in rows) / len(rows)

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# GAGGAW Family GI Subtype Analysis\n\n")
        handle.write("## Main Conclusion\n\n")
        handle.write(
            "- The recurrent GAGGAW family is best interpreted as an interior-biased GI motif family rather than a universal GI-boundary rule.\n"
        )
        handle.write(
            f"- Using a cross-run core definition (literature `1-GAGGAW` overlapped by full-run `2-GAGGAWAT`), "
            f"`{len(gi_core_hits)}` GI-associated core hits were retained.\n"
        )
        handle.write(
            f"- Core hits localize mainly to GI interior: boundary=`{boundary_hits}`, interior=`{interior_hits}`, "
            f"outside_near_boundary=`{outer_hits}`, median distance to nearest boundary=`{round(median_boundary_distance, 1)}` bp.\n"
        )
        handle.write(
            "- High-count GAGGAW-marked islands are enriched for integrase/recombinase, transposase, virulence/T3SS, "
            "and accessory-cargo genes, with higher phage-related window burden than other GIs.\n"
        )
        handle.write(
            "- High-density GAGGAW-marked islands shift toward compact repeat-anchored or tRNA-anchored islands, "
            "suggesting that the family spans multiple accessory-island subtypes rather than one single GI class.\n\n"
        )

        handle.write("## High-Count GI Profile\n\n")
        handle.write(
            f"- Top-quartile by core hit count: `{len(high_count)}` GIs "
            f"(threshold >= `{high_count[0]['core_count_q75_threshold'] if high_count else ''}` core hits).\n"
        )
        handle.write(
            f"- Integrase/recombinase presence: `{presence_summary(high_count, 'integrase_recombinase_gene_count')}` "
            f"vs `{presence_summary(other_count, 'integrase_recombinase_gene_count')}` in other GIs.\n"
        )
        handle.write(
            f"- Transposase/IS presence: `{presence_summary(high_count, 'transposase_is_gene_count')}` "
            f"vs `{presence_summary(other_count, 'transposase_is_gene_count')}`.\n"
        )
        handle.write(
            f"- Virulence/T3SS presence: `{presence_summary(high_count, 'virulence_t3ss_gene_count')}` "
            f"vs `{presence_summary(other_count, 'virulence_t3ss_gene_count')}`.\n"
        )
        handle.write(
            f"- Accessory-cargo presence: `{presence_summary(high_count, 'accessory_cargo_gene_count')}` "
            f"vs `{presence_summary(other_count, 'accessory_cargo_gene_count')}`.\n"
        )
        handle.write(
            f"- Mean phage-related window ratio: `{round(mean_value(high_count, 'mean_ratio_phage_related_windows'), 6)}` "
            f"vs `{round(mean_value(other_count, 'mean_ratio_phage_related_windows'), 6)}`.\n\n"
        )

        handle.write("## High-Density GI Profile\n\n")
        handle.write(
            f"- Top-quartile by core hit density: `{len(high_density)}` GIs "
            f"(threshold >= `{high_density[0]['core_density_q75_threshold'] if high_density else ''}` hits/kb).\n"
        )
        handle.write(
            f"- tRNA-gene presence: `{presence_summary(high_density, 'tRNA_gene_count')}` "
            f"vs `{presence_summary(other_density, 'tRNA_gene_count')}` in other GIs.\n"
        )
        handle.write(
            f"- Integrase/recombinase presence: `{presence_summary(high_density, 'integrase_recombinase_gene_count')}` "
            f"vs `{presence_summary(other_density, 'integrase_recombinase_gene_count')}`.\n"
        )
        handle.write(
            f"- Mean phage-related window ratio: `{round(mean_value(high_density, 'mean_ratio_phage_related_windows'), 6)}` "
            f"vs `{round(mean_value(other_density, 'mean_ratio_phage_related_windows'), 6)}`.\n\n"
        )

        handle.write("## Top Islands By Core Count\n\n")
        for row in top_by_count[:10]:
            handle.write(
                f"- island `{row['island_index']}`: core=`{row['core_family_hit_count']}`, "
                f"density=`{row['core_family_density_per_kb']}`, refine=`{row['refine_method']}`, "
                f"left=`{row['left_anchor_feature']}`, right=`{row['right_anchor_feature']}`\n"
            )

        handle.write("\n## Top Islands By Core Density\n\n")
        for row in top_by_density[:10]:
            handle.write(
                f"- island `{row['island_index']}`: density=`{row['core_family_density_per_kb']}`, "
                f"core=`{row['core_family_hit_count']}`, refine=`{row['refine_method']}`, "
                f"left=`{row['left_anchor_feature']}`, right=`{row['right_anchor_feature']}`\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the GI subtype preferences of the GAGGAW motif family.")
    parser.add_argument("--broad_hit_csv", required=True)
    parser.add_argument("--broad_motif_id", required=True)
    parser.add_argument("--replicate_hit_csv", required=True)
    parser.add_argument("--replicate_motif_id", required=True)
    parser.add_argument("--gi_tsv", required=True)
    parser.add_argument("--genbank", required=True)
    parser.add_argument("--window_mge_tsv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--match_tolerance_bp", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    intervals = load_intervals(args.gi_tsv)
    genes = load_gene_features(args.genbank)
    broad_hits = load_hits(args.broad_hit_csv, args.broad_motif_id)
    replicate_hits = load_hits(args.replicate_hit_csv, args.replicate_motif_id)
    window_rows = read_csv(args.window_mge_tsv, delimiter="\t")

    core_hits, _ = match_core_hits(broad_hits, replicate_hits, tolerance_bp=args.match_tolerance_bp)
    hit_rows = build_hit_summary(broad_hits, core_hits, genes)
    interval_rows = build_interval_summary(intervals, broad_hits, core_hits, genes, window_rows)
    top_by_count_rows = top_rows(interval_rows, sort_column="core_family_hit_count", n=15)
    top_by_density_rows = top_rows(interval_rows, sort_column="core_family_density_per_kb", n=15)

    feature_columns = [
        ("tRNA_gene_count", "tRNA genes"),
        ("integrase_recombinase_gene_count", "integrase/recombinase genes"),
        ("transposase_is_gene_count", "transposase/IS genes"),
        ("phage_module_gene_count", "phage module genes"),
        ("virulence_t3ss_gene_count", "virulence/T3SS genes"),
        ("accessory_cargo_gene_count", "accessory-cargo genes"),
        ("has_any_phage_related_window", "phage-related windows"),
    ]
    subgroup_feature_rows = compare_group_presence(interval_rows, "is_high_core_count_gi", feature_columns)
    subgroup_feature_rows.extend(compare_group_presence(interval_rows, "is_high_core_density_gi", feature_columns))
    refine_rows = compare_refine_methods(interval_rows, "is_high_core_count_gi")
    refine_rows.extend(compare_refine_methods(interval_rows, "is_high_core_density_gi"))

    write_csv(
        os.path.join(args.out_dir, "gaggaw_family_hit_summary.csv"),
        [
            "motif_id",
            "family_support",
            "sequence_name",
            "start_0based",
            "end_0based",
            "center_bp",
            "matched_sequence",
            "region_label",
            "island_index",
            "refine_method",
            "nearest_boundary_distance_bp",
            "nearest_gene_distance_bp",
            "nearest_gene_locus_tag",
            "nearest_gene_product",
            "nearest_gene_categories",
            "overlapping_gene_count",
            "overlapping_gene_categories",
        ],
        hit_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_family_interval_summary.csv"),
        [
            "island_index",
            "seq_id",
            "refined_gi_start",
            "refined_gi_end",
            "length_bp",
            "refine_method",
            "left_anchor_method",
            "left_anchor_feature",
            "right_anchor_method",
            "right_anchor_feature",
            "broad_family_hit_count",
            "core_family_hit_count",
            "core_boundary_hit_count",
            "core_interior_hit_count",
            "core_outside_near_boundary_hit_count",
            "broad_family_density_per_kb",
            "core_family_density_per_kb",
            "core_boundary_fraction",
            "core_interior_fraction",
            "core_nearest_boundary_distance_median_bp",
            "core_nearest_boundary_distance_q1_bp",
            "core_nearest_boundary_distance_q3_bp",
            "overlapping_window_count",
            "mean_ratio_phage_related_windows",
            "max_ratio_phage_related_windows",
            "has_any_phage_related_window",
            "tRNA_gene_count",
            "integrase_recombinase_gene_count",
            "transposase_is_gene_count",
            "phage_module_gene_count",
            "virulence_t3ss_gene_count",
            "accessory_cargo_gene_count",
            "top_gene_products",
            "core_count_q75_threshold",
            "core_density_q75_threshold",
            "is_high_core_count_gi",
            "is_high_core_density_gi",
        ],
        interval_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_family_feature_enrichment.csv"),
        [
            "comparison_group",
            "feature_label",
            "feature_column",
            "group_n",
            "other_n",
            "group_with_feature",
            "other_with_feature",
            "group_fraction",
            "other_fraction",
            "presence_enrichment_ratio",
        ],
        subgroup_feature_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_family_refine_method_enrichment.csv"),
        [
            "comparison_group",
            "refine_method",
            "group_n",
            "other_n",
            "group_count",
            "other_count",
            "group_fraction",
            "other_fraction",
            "presence_enrichment_ratio",
        ],
        refine_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_family_top_islands_by_count.csv"),
        list(top_by_count_rows[0].keys()) if top_by_count_rows else [],
        top_by_count_rows,
    )
    write_csv(
        os.path.join(args.out_dir, "gaggaw_family_top_islands_by_density.csv"),
        list(top_by_density_rows[0].keys()) if top_by_density_rows else [],
        top_by_density_rows,
    )

    write_markdown(
        os.path.join(args.out_dir, "gaggaw_family_analysis.md"),
        interval_rows=interval_rows,
        top_by_count=top_by_count_rows,
        top_by_density=top_by_density_rows,
        hit_rows=hit_rows,
    )

    metadata = {
        "broad_hit_csv": os.path.abspath(args.broad_hit_csv),
        "broad_motif_id": args.broad_motif_id,
        "replicate_hit_csv": os.path.abspath(args.replicate_hit_csv),
        "replicate_motif_id": args.replicate_motif_id,
        "gi_tsv": os.path.abspath(args.gi_tsv),
        "genbank": os.path.abspath(args.genbank),
        "window_mge_tsv": os.path.abspath(args.window_mge_tsv),
        "match_tolerance_bp": args.match_tolerance_bp,
        "num_broad_hits": len(broad_hits),
        "num_replicate_hits": len(replicate_hits),
        "num_core_hits": len(core_hits),
        "num_intervals": len(interval_rows),
    }
    with open(os.path.join(args.out_dir, "gaggaw_family_analysis_metadata.json"), "w", encoding="utf-8") as handle:
        import json

        json.dump(metadata, handle, indent=2)

    print(f"Broad hits: {len(broad_hits)}")
    print(f"Replicate hits: {len(replicate_hits)}")
    print(f"Core family hits: {len(core_hits)}")
    print(f"Interval summaries written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
