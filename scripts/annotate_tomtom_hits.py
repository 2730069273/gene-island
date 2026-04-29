import argparse
import csv
import os
from collections import Counter, defaultdict
from typing import Dict, Iterable, List


FOCUS_LABEL_BY_CATEGORY = {
    "mobile_element_regulation": "hgt_mobile_element",
    "nucleoid_architecture_and_recombination": "nucleoid_recombination",
    "chromosome_domain_organization": "boundary_chromosome_domain",
    "stress_response": "stress_response",
    "virulence_and_host_interaction": "virulence_host_interaction",
}


def read_tsv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_table(path: str) -> List[Dict[str, str]]:
    delimiter = "\t" if path.lower().endswith(".tsv") else ","
    with open(path, "r", encoding="utf-8") as handle:
        if delimiter == "\t":
            reader = csv.DictReader(
                (line for line in handle if line.strip() and not line.startswith("#")),
                delimiter="\t",
            )
        else:
            reader = csv.DictReader(handle, delimiter=",")
        return list(reader)


def sort_tomtom_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    return sorted(
        rows,
        key=lambda row: (
            float(row.get("q-value", row.get("qvalue", "1"))),
            float(row.get("E-value", row.get("evalue", "1e9"))),
            float(row.get("p-value", row.get("pvalue", "1e9"))),
        ),
    )


def select_top_k(rows: List[Dict[str, str]], top_k_per_query: int) -> List[Dict[str, str]]:
    if top_k_per_query <= 0:
        out = []
        rank_map: Dict[str, int] = Counter()
        for row in sort_tomtom_rows(rows):
            qid = row["Query_ID"]
            rank_map[qid] += 1
            saved = dict(row)
            saved["rank_within_query"] = str(rank_map[qid])
            out.append(saved)
        return out

    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["Query_ID"], []).append(row)

    out: List[Dict[str, str]] = []
    for query_id in sorted(grouped):
        ordered = sort_tomtom_rows(grouped[query_id])[:top_k_per_query]
        for rank, row in enumerate(ordered, start=1):
            saved = dict(row)
            saved["rank_within_query"] = str(rank)
            out.append(saved)
    return out


def parse_target_id(target_id: str) -> Dict[str, str]:
    parts = target_id.split("__")
    parsed = {
        "tf_name": parts[0] if parts else target_id,
        "organism": "",
        "source_db": "unknown",
    }
    if target_id.endswith("__CollecTF"):
        parsed["source_db"] = "CollecTF"
        parsed["organism"] = "__".join(parts[1:-1])
    elif parts and parts[-1].startswith("MX"):
        parsed["source_db"] = "PRODORIC"
        parsed["organism"] = "__".join(parts[1:-1])
    else:
        parsed["organism"] = "__".join(parts[1:])
    return parsed


def write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def classify_mechanism_focus(mechanism_category: str) -> str:
    return FOCUS_LABEL_BY_CATEGORY.get(mechanism_category, "")


def render_hit_label(row: Dict[str, str]) -> str:
    hit_name = row["Target_ID"]
    if row.get("tf_name"):
        hit_name = f"{row['tf_name']}@{row.get('source_db', 'unknown')}"

    details: List[str] = []
    if row.get("mechanism_focus"):
        details.append(row["mechanism_focus"])
    elif row.get("mechanism_category") and row["mechanism_category"] != "unclassified":
        details.append(row["mechanism_category"])
    if row.get("gi_relevance"):
        details.append(f"gi={row['gi_relevance']}")

    suffix = f" [{' / '.join(details)}]" if details else ""
    return f"rank{row['rank_within_query']}:{hit_name}{suffix}"


def build_mechanism_summary(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["mechanism_category"]].append(row)

    summary_rows: List[Dict[str, str]] = []
    for mechanism_category, hits in grouped.items():
        gi_levels = sorted({row["gi_relevance"] for row in hits if row.get("gi_relevance")})
        focus_labels = sorted({row["mechanism_focus"] for row in hits if row.get("mechanism_focus")})
        examples: List[str] = []
        seen_examples = set()
        for row in hits:
            example = render_hit_label(row)
            if example in seen_examples:
                continue
            examples.append(example)
            seen_examples.add(example)
            if len(examples) == 3:
                break

        summary_rows.append(
            {
                "mechanism_category": mechanism_category,
                "mechanism_focus": ";".join(focus_labels),
                "n_hits": str(len(hits)),
                "n_queries": str(len({row["Query_ID"] for row in hits})),
                "best_rank": str(min(int(row["rank_within_query"]) for row in hits)),
                "gi_relevance_levels": ";".join(gi_levels),
                "example_hits": "; ".join(examples),
            }
        )

    return sorted(
        summary_rows,
        key=lambda row: (
            int(row["best_rank"]),
            -int(row["n_hits"]),
            row["mechanism_category"],
        ),
    )


def build_query_summary(rows: List[Dict[str, str]], top_k_per_query: int) -> List[Dict[str, str]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["Query_ID"]].append(row)

    top_k_label = str(top_k_per_query) if top_k_per_query > 0 else "all"
    summary_rows: List[Dict[str, str]] = []
    for query_id in sorted(grouped):
        hits = sorted(grouped[query_id], key=lambda row: int(row["rank_within_query"]))
        curated_hits = [row for row in hits if row["is_curated"] == "yes"]
        nonbest_curated_hits = [row for row in curated_hits if int(row["rank_within_query"]) > 1]
        focus_hits = [row for row in hits if row["is_focus_mechanism"] == "yes"]
        nonbest_focus_hits = [row for row in focus_hits if int(row["rank_within_query"]) > 1]
        unclassified_hits = [row for row in hits if row["mechanism_category"] == "unclassified"]

        summary_rows.append(
            {
                "Query_ID": query_id,
                "top_k_considered": top_k_label,
                "n_retained_hits": str(len(hits)),
                "best_hit": render_hit_label(hits[0]) if hits else "",
                "curated_hit_count": str(len(curated_hits)),
                "curated_hits": "; ".join(render_hit_label(row) for row in curated_hits),
                "nonbest_curated_hit_count": str(len(nonbest_curated_hits)),
                "nonbest_curated_hits": "; ".join(render_hit_label(row) for row in nonbest_curated_hits),
                "focus_hit_count": str(len(focus_hits)),
                "focus_hits": "; ".join(render_hit_label(row) for row in focus_hits),
                "nonbest_focus_hit_count": str(len(nonbest_focus_hits)),
                "nonbest_focus_hits": "; ".join(render_hit_label(row) for row in nonbest_focus_hits),
                "unclassified_hit_count": str(len(unclassified_hits)),
                "unclassified_hits": "; ".join(render_hit_label(row) for row in unclassified_hits),
            }
        )

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Annotate TOMTOM hits with manually curated mechanism categories."
    )
    parser.add_argument("--tomtom_csv", required=True, help="TOMTOM CSV/TSV to annotate")
    parser.add_argument("--curation_tsv", required=True, help="Manual TF mechanism curation TSV")
    parser.add_argument("--output_csv", required=True, help="Annotated output CSV")
    parser.add_argument("--summary_csv", required=True, help="Mechanism summary output CSV")
    parser.add_argument(
        "--query_summary_csv",
        default="",
        help="Optional per-query summary CSV highlighting curated and focus mechanisms within top-K hits.",
    )
    parser.add_argument(
        "--top_k_per_query",
        type=int,
        default=0,
        help="If >0, keep only the top K TOMTOM hits per query before annotation.",
    )
    args = parser.parse_args()

    tomtom_rows = select_top_k(read_table(args.tomtom_csv), args.top_k_per_query)
    curation_rows = read_tsv(args.curation_tsv)
    curation_by_target = {row["target_id"]: row for row in curation_rows}

    annotated_rows: List[Dict[str, str]] = []
    for row in tomtom_rows:
        parsed = parse_target_id(row["Target_ID"])
        cur = curation_by_target.get(row["Target_ID"], {})
        mechanism_category = cur.get("mechanism_category", "unclassified")
        mechanism_focus = classify_mechanism_focus(mechanism_category)

        out = dict(row)
        out.update(parsed)
        out["is_curated"] = "yes" if cur else ""
        out["mechanism_focus"] = mechanism_focus
        out["is_focus_mechanism"] = "yes" if mechanism_focus else ""
        out["mechanism_category"] = mechanism_category
        out["mechanism_subcategory"] = cur.get("mechanism_subcategory", "")
        out["gi_relevance"] = cur.get("gi_relevance", "")
        out["evidence_summary"] = cur.get("evidence_summary", "")
        out["evidence_urls"] = cur.get("evidence_urls", "")
        annotated_rows.append(out)

    fieldnames = [
        "Query_ID",
        "rank_within_query",
        "Target_ID",
        "tf_name",
        "organism",
        "source_db",
        "is_curated",
        "mechanism_focus",
        "is_focus_mechanism",
        "mechanism_category",
        "mechanism_subcategory",
        "gi_relevance",
        "evidence_summary",
        "evidence_urls",
        "Optimal_offset",
        "p-value",
        "E-value",
        "q-value",
        "Overlap",
        "Query_consensus",
        "Target_consensus",
        "Orientation",
    ]
    write_csv(args.output_csv, fieldnames, annotated_rows)

    summary_rows = build_mechanism_summary(annotated_rows)
    write_csv(
        args.summary_csv,
        [
            "mechanism_category",
            "mechanism_focus",
            "n_hits",
            "n_queries",
            "best_rank",
            "gi_relevance_levels",
            "example_hits",
        ],
        summary_rows,
    )

    if args.query_summary_csv:
        write_csv(
            args.query_summary_csv,
            [
                "Query_ID",
                "top_k_considered",
                "n_retained_hits",
                "best_hit",
                "curated_hit_count",
                "curated_hits",
                "nonbest_curated_hit_count",
                "nonbest_curated_hits",
                "focus_hit_count",
                "focus_hits",
                "nonbest_focus_hit_count",
                "nonbest_focus_hits",
                "unclassified_hit_count",
                "unclassified_hits",
            ],
            build_query_summary(annotated_rows, args.top_k_per_query),
        )

    print(f"Annotated {len(annotated_rows)} TOMTOM hits.")
    print(f"Outputs written to: {os.path.abspath(args.output_csv)} and {os.path.abspath(args.summary_csv)}")
    if args.query_summary_csv:
        print(f"Per-query summary written to: {os.path.abspath(args.query_summary_csv)}")


if __name__ == "__main__":
    main()
