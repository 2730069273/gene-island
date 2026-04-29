import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional


THEME_FLAG_COLUMNS = {
    "mobile_element_regulation": "has_mobile_element_support",
    "nucleoid_architecture_and_recombination": "has_nucleoid_support",
    "chromosome_domain_organization": "has_boundary_domain_support",
    "stress_response": "has_stress_support",
    "virulence_and_host_interaction": "has_virulence_support",
}


def read_csv(path: str, delimiter: str = ",") -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_float(value: str, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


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


def unique_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def summarize_hit_label(row: Dict[str, str]) -> str:
    parts = [f"rank{row['rank_within_query']}", row["Target_ID"]]
    details: List[str] = []
    if row.get("mechanism_category") and row["mechanism_category"] != "unclassified":
        details.append(row["mechanism_category"])
    if row.get("gi_relevance"):
        details.append(f"gi={row['gi_relevance']}")
    if details:
        parts.append(f"[{' / '.join(details)}]")
    return " ".join(parts)


def classify_region_interpretation(distribution_row: Dict[str, str]) -> str:
    total_hits = parse_int(distribution_row.get("total_hits", "0"))
    if total_hits <= 0:
        return "no_genome_hits_at_current_fimo_threshold"

    gi_ratio = parse_float(distribution_row.get("gi_enrichment_ratio"), 0.0) or 0.0
    gi_pvalue = parse_float(distribution_row.get("gi_enrichment_pvalue"), 1.0) or 1.0
    boundary_ratio = parse_float(distribution_row.get("boundary_enrichment_ratio_within_gi"), 0.0) or 0.0
    boundary_pvalue = parse_float(distribution_row.get("boundary_enrichment_pvalue_within_gi"), 1.0) or 1.0
    gi_hits = parse_int(distribution_row.get("gi_hits", "0"))
    boundary_hits = parse_int(distribution_row.get("boundary_inner_hits", "0"))
    interior_hits = parse_int(distribution_row.get("gi_interior_hits", "0"))
    non_gi_hits = parse_int(distribution_row.get("non_gi_hits", "0"))

    if gi_ratio > 1.0 and gi_pvalue < 0.05:
        if boundary_ratio > 1.0 and boundary_pvalue < 0.05:
            return "gi_and_boundary_enriched"
        if interior_hits >= boundary_hits:
            return "gi_enriched_but_not_boundary_skewed"
        return "gi_enriched_without_significant_boundary_bias"
    if non_gi_hits > gi_hits:
        return "non_gi_dominant_or_gi_depleted"
    return "mixed_without_significant_spatial_bias"


def choose_top_subtype(rows: List[Dict[str, str]]) -> Dict[str, str]:
    informative_rows = [row for row in rows if parse_int(row.get("subtype_hits", "0")) > 0]
    if not informative_rows:
        return {}

    def sort_key(row: Dict[str, str]) -> tuple:
        ratio = parse_float(row.get("enrichment_ratio_within_gi"), 0.0) or 0.0
        pvalue = parse_float(row.get("enrichment_pvalue_within_gi"), 1.0) or 1.0
        hits = parse_int(row.get("subtype_hits", "0"))
        return (-ratio, pvalue, -hits, row.get("refine_method", ""))

    return sorted(informative_rows, key=sort_key)[0]


def choose_supported_subtype(rows: List[Dict[str, str]]) -> Dict[str, str]:
    informative_rows = [
        row
        for row in rows
        if parse_int(row.get("subtype_hits", "0")) >= 5
        and (parse_float(row.get("enrichment_ratio_within_gi"), 0.0) or 0.0) > 1.0
    ]
    if not informative_rows:
        return {}

    def sort_key(row: Dict[str, str]) -> tuple:
        pvalue = parse_float(row.get("enrichment_pvalue_within_gi"), 1.0) or 1.0
        ratio = parse_float(row.get("enrichment_ratio_within_gi"), 0.0) or 0.0
        hits = parse_int(row.get("subtype_hits", "0"))
        return (pvalue, -ratio, -hits, row.get("refine_method", ""))

    return sorted(informative_rows, key=sort_key)[0]


def build_main_row(
    motif_row: Dict[str, str],
    top_rows: List[Dict[str, str]],
    distribution_row: Dict[str, str],
    subtype_rows: List[Dict[str, str]],
) -> Dict[str, object]:
    ordered_top_rows = sorted(top_rows, key=lambda row: parse_int(row["rank_within_query"], 999999))
    primary = ordered_top_rows[0] if ordered_top_rows else {}
    focus_hits = [row for row in ordered_top_rows if row.get("is_focus_mechanism") == "yes"]
    nonbest_focus_hits = [row for row in focus_hits if parse_int(row["rank_within_query"], 0) > 1]
    curated_hits = [row for row in ordered_top_rows if row.get("is_curated") == "yes"]

    primary_category = primary.get("mechanism_category", "")
    secondary_categories = unique_preserve_order(
        row["mechanism_category"]
        for row in nonbest_focus_hits
        if row.get("mechanism_category") and row["mechanism_category"] != primary_category
    )
    all_focus_categories = unique_preserve_order(
        row["mechanism_category"]
        for row in focus_hits
        if row.get("mechanism_category")
    )
    all_focus_labels = unique_preserve_order(
        row["mechanism_focus"]
        for row in focus_hits
        if row.get("mechanism_focus")
    )

    main_row: Dict[str, object] = dict(motif_row)
    main_row.update(
        {
            "primary_target_id": primary.get("Target_ID", ""),
            "primary_tf_name": primary.get("tf_name", ""),
            "primary_source_db": primary.get("source_db", ""),
            "primary_mechanism_category": primary_category,
            "primary_mechanism_focus": primary.get("mechanism_focus", ""),
            "primary_gi_relevance": primary.get("gi_relevance", ""),
            "primary_evidence_summary": primary.get("evidence_summary", ""),
            "top15_curated_hit_count": len(curated_hits),
            "top15_focus_hit_count": len(focus_hits),
            "top15_nonbest_focus_hit_count": len(nonbest_focus_hits),
            "top15_curated_hits": "; ".join(summarize_hit_label(row) for row in curated_hits),
            "top15_nonbest_focus_hits": "; ".join(summarize_hit_label(row) for row in nonbest_focus_hits),
            "all_focus_mechanism_categories": ";".join(all_focus_categories),
            "all_focus_mechanism_labels": ";".join(all_focus_labels),
            "recommended_secondary_mechanism_categories": ";".join(secondary_categories),
        }
    )

    focus_categories_present = set(all_focus_categories)
    for category, column in THEME_FLAG_COLUMNS.items():
        main_row[column] = "yes" if category in focus_categories_present else ""

    total_hits = parse_int(distribution_row.get("total_hits", "0"))
    gi_hits = parse_int(distribution_row.get("gi_hits", "0"))
    boundary_hits = parse_int(distribution_row.get("boundary_inner_hits", "0"))
    interior_hits = parse_int(distribution_row.get("gi_interior_hits", "0"))
    non_gi_hits = parse_int(distribution_row.get("non_gi_hits", "0"))

    boundary_fraction_within_gi = (boundary_hits / gi_hits) if gi_hits else None
    non_gi_fraction_of_total = (non_gi_hits / total_hits) if total_hits else None
    gi_fraction_of_total = (gi_hits / total_hits) if total_hits else None

    main_row.update(distribution_row)
    main_row["boundary_fraction_within_gi"] = round(boundary_fraction_within_gi, 6) if boundary_fraction_within_gi is not None else ""
    main_row["gi_fraction_of_total_hits"] = round(gi_fraction_of_total, 6) if gi_fraction_of_total is not None else ""
    main_row["non_gi_fraction_of_total_hits"] = round(non_gi_fraction_of_total, 6) if non_gi_fraction_of_total is not None else ""
    main_row["region_interpretation"] = classify_region_interpretation(distribution_row)

    best_subtype = choose_top_subtype(subtype_rows)
    supported_subtype = choose_supported_subtype(subtype_rows)
    main_row["top_gi_subtype_by_enrichment"] = best_subtype.get("refine_method", "")
    main_row["top_gi_subtype_ratio"] = best_subtype.get("enrichment_ratio_within_gi", "")
    main_row["top_gi_subtype_pvalue"] = best_subtype.get("enrichment_pvalue_within_gi", "")
    main_row["supported_gi_subtype_signal"] = supported_subtype.get("refine_method", "")
    main_row["supported_gi_subtype_ratio"] = supported_subtype.get("enrichment_ratio_within_gi", "")
    main_row["supported_gi_subtype_pvalue"] = supported_subtype.get("enrichment_pvalue_within_gi", "")
    return main_row


def build_focus_hit_rows(
    top_rows_by_query: Dict[str, List[Dict[str, str]]],
    distribution_by_motif: Dict[str, Dict[str, str]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for motif_id in sorted(top_rows_by_query):
        distribution_row = distribution_by_motif.get(motif_id, {})
        primary_category = ""
        ordered_hits = sorted(
            top_rows_by_query[motif_id],
            key=lambda row: parse_int(row["rank_within_query"], 999999),
        )
        if ordered_hits:
            primary_category = ordered_hits[0].get("mechanism_category", "")

        for hit in ordered_hits:
            if hit.get("is_focus_mechanism") != "yes":
                continue
            category = hit.get("mechanism_category", "")
            rows.append(
                {
                    "motif_id": motif_id,
                    "rank_within_query": hit.get("rank_within_query", ""),
                    "Target_ID": hit.get("Target_ID", ""),
                    "tf_name": hit.get("tf_name", ""),
                    "source_db": hit.get("source_db", ""),
                    "mechanism_category": category,
                    "mechanism_focus": hit.get("mechanism_focus", ""),
                    "gi_relevance": hit.get("gi_relevance", ""),
                    "is_primary_hit": "yes" if parse_int(hit.get("rank_within_query", "0")) == 1 else "",
                    "supports_secondary_label": (
                        "yes"
                        if parse_int(hit.get("rank_within_query", "0")) > 1 and category != primary_category
                        else ""
                    ),
                    "total_hits": distribution_row.get("total_hits", ""),
                    "gi_enrichment_ratio": distribution_row.get("gi_enrichment_ratio", ""),
                    "gi_enrichment_pvalue": distribution_row.get("gi_enrichment_pvalue", ""),
                    "boundary_enrichment_ratio_within_gi": distribution_row.get(
                        "boundary_enrichment_ratio_within_gi", ""
                    ),
                    "boundary_enrichment_pvalue_within_gi": distribution_row.get(
                        "boundary_enrichment_pvalue_within_gi", ""
                    ),
                    "region_interpretation": classify_region_interpretation(distribution_row) if distribution_row else "",
                }
            )
    return rows


def write_analysis(path: str, main_rows: List[Dict[str, object]]) -> None:
    gi_supported = [
        row
        for row in main_rows
        if (parse_float(str(row.get("gi_enrichment_ratio", "")), 0.0) or 0.0) > 1.0
        and (parse_float(str(row.get("gi_enrichment_pvalue", "")), 1.0) or 1.0) < 0.05
    ]
    boundary_supported = [
        row
        for row in main_rows
        if (parse_float(str(row.get("boundary_enrichment_ratio_within_gi", "")), 0.0) or 0.0) > 1.0
        and (parse_float(str(row.get("boundary_enrichment_pvalue_within_gi", "")), 1.0) or 1.0) < 0.05
    ]
    focus_supported = [
        row for row in main_rows if parse_int(str(row.get("top15_focus_hit_count", "")), 0) > 0
    ]

    strongest_gi = {}
    if gi_supported:
        strongest_gi = max(
            gi_supported,
            key=lambda row: parse_float(str(row.get("gi_enrichment_ratio", "")), 0.0) or 0.0,
        )

    strongest_boundary = {}
    if boundary_supported:
        strongest_boundary = max(
            boundary_supported,
            key=lambda row: parse_float(str(row.get("boundary_enrichment_ratio_within_gi", "")), 0.0) or 0.0,
        )

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# Motif Mechanism x Region Analysis\n\n")
        handle.write("## Main Conclusion\n\n")
        handle.write(
            f"- Integrated analysis covered `{len(main_rows)}` de novo motifs, combining TOMTOM top-15 "
            "mechanism hints with genome-wide motif localization.\n"
        )
        if strongest_gi:
            handle.write(
                f"- The strongest significant GI-enriched motif is `{strongest_gi['motif_id']}` "
                f"(GI enrichment=`{strongest_gi.get('gi_enrichment_ratio', '')}`, "
                f"p=`{strongest_gi.get('gi_enrichment_pvalue', '')}`), "
                f"with primary TOMTOM match `{strongest_gi.get('primary_target_id', '') or 'unclassified'}`.\n"
            )
        else:
            handle.write("- No motif shows significant overall GI enrichment at the current FIMO threshold.\n")
        if strongest_boundary:
            handle.write(
                f"- The strongest significant boundary-biased motif within GI is `{strongest_boundary['motif_id']}` "
                f"(boundary enrichment=`{strongest_boundary.get('boundary_enrichment_ratio_within_gi', '')}`, "
                f"p=`{strongest_boundary.get('boundary_enrichment_pvalue_within_gi', '')}`).\n"
            )
        else:
            handle.write("- No motif shows significant GI-boundary enrichment at the current threshold.\n")
        if focus_supported:
            motifs = ", ".join(f"`{row['motif_id']}`" for row in focus_supported)
            handle.write(
                f"- Curated focus-mechanism support is currently detected for {motifs}; "
                "motifs without focus labels should be interpreted cautiously because curation coverage is incomplete.\n\n"
            )
        else:
            handle.write(
                "- Curated focus-mechanism support is sparse in this run, indicating that the manual TF curation table "
                "does not yet cover many recurrent full-data TOMTOM matches.\n\n"
            )

        handle.write("## Per Motif Notes\n\n")
        for row in main_rows:
            motif_id = row["motif_id"]
            handle.write(f"### {motif_id}\n\n")
            handle.write(f"- Primary mechanism: `{row.get('primary_mechanism_category', '') or 'unclassified'}`\n")
            secondary = row.get("recommended_secondary_mechanism_categories", "") or "none"
            handle.write(f"- Recommended secondary mechanisms: `{secondary}`\n")
            handle.write(f"- Region interpretation: `{row.get('region_interpretation', '')}`\n")
            handle.write(
                f"- GI enrichment: `{row.get('gi_enrichment_ratio', '')}` "
                f"(p=`{row.get('gi_enrichment_pvalue', '')}`)\n"
            )
            handle.write(
                f"- Boundary enrichment within GI: `{row.get('boundary_enrichment_ratio_within_gi', '')}` "
                f"(p=`{row.get('boundary_enrichment_pvalue_within_gi', '')}`)\n"
            )
            handle.write(
                f"- Hits by region: boundary=`{row.get('boundary_inner_hits', '')}`, "
                f"interior=`{row.get('gi_interior_hits', '')}`, non_gi=`{row.get('non_gi_hits', '')}`\n"
            )
            if row.get("supported_gi_subtype_signal"):
                handle.write(
                    f"- Best supported GI subtype signal: `{row['supported_gi_subtype_signal']}` "
                    f"(ratio=`{row.get('supported_gi_subtype_ratio', '')}`, "
                    f"p=`{row.get('supported_gi_subtype_pvalue', '')}`)\n"
                )
            handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge top-K TOMTOM mechanism annotations with motif distribution summaries."
    )
    parser.add_argument("--streme_summary_csv", required=True)
    parser.add_argument("--topk_annotated_csv", required=True)
    parser.add_argument("--distribution_summary_csv", required=True)
    parser.add_argument("--subtype_summary_csv", required=True)
    parser.add_argument("--output_main_csv", required=True)
    parser.add_argument("--output_focus_hits_csv", required=True)
    parser.add_argument("--output_analysis_md", required=True)
    args = parser.parse_args()

    motif_rows = read_csv(args.streme_summary_csv)
    top_rows = read_csv(args.topk_annotated_csv)
    distribution_rows = read_csv(args.distribution_summary_csv)
    subtype_rows = read_csv(args.subtype_summary_csv)

    top_rows_by_query: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in top_rows:
        top_rows_by_query[row["Query_ID"]].append(row)

    distribution_by_motif = {row["motif_id"]: row for row in distribution_rows}
    subtype_by_motif: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in subtype_rows:
        subtype_by_motif[row["motif_id"]].append(row)

    main_rows = [
        build_main_row(
            motif_row=motif_row,
            top_rows=top_rows_by_query.get(motif_row["motif_id"], []),
            distribution_row=distribution_by_motif.get(motif_row["motif_id"], {}),
            subtype_rows=subtype_by_motif.get(motif_row["motif_id"], []),
        )
        for motif_row in motif_rows
    ]

    write_csv(
        args.output_main_csv,
        [
            "motif_id",
            "motif_alt_id",
            "consensus",
            "seed",
            "width",
            "train_pvalue",
            "test_evalue",
            "is_palindromic",
            "num_site_hits",
            "num_unique_sequences",
            "top_support_sequence",
            "top_support_sequence_hits",
            "top_support_token",
            "top_support_token_hits",
            "best_site_sequence",
            "best_site_score",
            "best_site_seq_id",
            "primary_target_id",
            "primary_tf_name",
            "primary_source_db",
            "primary_mechanism_category",
            "primary_mechanism_focus",
            "primary_gi_relevance",
            "primary_evidence_summary",
            "top15_curated_hit_count",
            "top15_focus_hit_count",
            "top15_nonbest_focus_hit_count",
            "top15_curated_hits",
            "top15_nonbest_focus_hits",
            "all_focus_mechanism_categories",
            "all_focus_mechanism_labels",
            "recommended_secondary_mechanism_categories",
            "has_mobile_element_support",
            "has_nucleoid_support",
            "has_boundary_domain_support",
            "has_stress_support",
            "has_virulence_support",
            "total_hits",
            "gi_hits",
            "boundary_inner_hits",
            "gi_interior_hits",
            "outside_near_boundary_hits",
            "non_gi_hits",
            "gi_enrichment_ratio",
            "gi_enrichment_pvalue",
            "boundary_enrichment_ratio_within_gi",
            "boundary_enrichment_pvalue_within_gi",
            "boundary_fraction_within_gi",
            "gi_fraction_of_total_hits",
            "non_gi_fraction_of_total_hits",
            "region_interpretation",
            "top_gi_subtype_by_enrichment",
            "top_gi_subtype_ratio",
            "top_gi_subtype_pvalue",
            "supported_gi_subtype_signal",
            "supported_gi_subtype_ratio",
            "supported_gi_subtype_pvalue",
        ],
        main_rows,
    )

    focus_hit_rows = build_focus_hit_rows(top_rows_by_query, distribution_by_motif)
    write_csv(
        args.output_focus_hits_csv,
        [
            "motif_id",
            "rank_within_query",
            "Target_ID",
            "tf_name",
            "source_db",
            "mechanism_category",
            "mechanism_focus",
            "gi_relevance",
            "is_primary_hit",
            "supports_secondary_label",
            "total_hits",
            "gi_enrichment_ratio",
            "gi_enrichment_pvalue",
            "boundary_enrichment_ratio_within_gi",
            "boundary_enrichment_pvalue_within_gi",
            "region_interpretation",
        ],
        focus_hit_rows,
    )

    write_analysis(args.output_analysis_md, main_rows)
    print(f"Wrote main summary to: {os.path.abspath(args.output_main_csv)}")
    print(f"Wrote focus-hit summary to: {os.path.abspath(args.output_focus_hits_csv)}")
    print(f"Wrote analysis notes to: {os.path.abspath(args.output_analysis_md)}")


if __name__ == "__main__":
    main()
