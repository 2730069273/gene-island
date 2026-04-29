import argparse
import csv
import json
import os
from typing import Dict, Iterator, List, Tuple


def read_fasta(path: str) -> Iterator[Tuple[str, str]]:
    header = ""
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header:
                    yield header, "".join(chunks).upper()
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if header:
        yield header, "".join(chunks).upper()


def write_fasta_record(handle, seq_id: str, seq: str) -> None:
    handle.write(f">{seq_id}\n")
    for idx in range(0, len(seq), 80):
        handle.write(seq[idx:idx + 80] + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build pseudo-genome FASTA and GI TSV for motif distribution analysis from "
            "positive GI-region FASTA and negative non-GI-region FASTA."
        )
    )
    parser.add_argument("--pos_fasta", required=True)
    parser.add_argument("--neg_fasta", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    combined_fasta = os.path.join(args.out_dir, "pseudo_genome.fa")
    gi_tsv = os.path.join(args.out_dir, "pseudo_gi_intervals.tsv")
    record_map_tsv = os.path.join(args.out_dir, "pseudo_record_map.tsv")
    metadata_path = os.path.join(args.out_dir, "pseudo_gi_metadata.json")

    summary: Dict[str, int] = {
        "positive_records": 0,
        "negative_records": 0,
        "positive_bp": 0,
        "negative_bp": 0,
    }

    with open(combined_fasta, "w", encoding="utf-8") as fasta_handle, open(
        gi_tsv, "w", encoding="utf-8", newline=""
    ) as gi_handle, open(record_map_tsv, "w", encoding="utf-8", newline="") as map_handle:
        writer = csv.DictWriter(
            gi_handle,
            fieldnames=[
                "seq_id",
                "island_index",
                "refined_gi_start",
                "refined_gi_end",
                "refined_len_bp",
                "refine_method",
                "selection_source",
                "left_anchor_method",
                "right_anchor_method",
                "original_header",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        map_writer = csv.DictWriter(
            map_handle,
            fieldnames=["seq_id", "source_label", "length_bp", "original_header"],
            delimiter="\t",
        )
        map_writer.writeheader()

        for index, (header, seq) in enumerate(read_fasta(args.pos_fasta), start=1):
            seq_id = f"{args.prefix}_pos_{index:06d}"
            write_fasta_record(fasta_handle, seq_id, seq)
            writer.writerow(
                {
                    "seq_id": seq_id,
                    "island_index": 1,
                    "refined_gi_start": 0,
                    "refined_gi_end": len(seq),
                    "refined_len_bp": len(seq),
                    "refine_method": "external_positive_region",
                    "selection_source": "positive_fasta",
                    "left_anchor_method": "record_start",
                    "right_anchor_method": "record_end",
                    "original_header": header,
                }
            )
            map_writer.writerow(
                {
                    "seq_id": seq_id,
                    "source_label": "positive_gi_region",
                    "length_bp": len(seq),
                    "original_header": header,
                }
            )
            summary["positive_records"] += 1
            summary["positive_bp"] += len(seq)

        for index, (header, seq) in enumerate(read_fasta(args.neg_fasta), start=1):
            seq_id = f"{args.prefix}_neg_{index:06d}"
            write_fasta_record(fasta_handle, seq_id, seq)
            map_writer.writerow(
                {
                    "seq_id": seq_id,
                    "source_label": "negative_non_gi_region",
                    "length_bp": len(seq),
                    "original_header": header,
                }
            )
            summary["negative_records"] += 1
            summary["negative_bp"] += len(seq)

    summary["total_records"] = summary["positive_records"] + summary["negative_records"]
    summary["total_bp"] = summary["positive_bp"] + summary["negative_bp"]
    summary["combined_fasta"] = combined_fasta
    summary["gi_tsv"] = gi_tsv
    summary["record_map_tsv"] = record_map_tsv

    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
