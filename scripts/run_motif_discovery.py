import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DNA = set("ACGT")


def resolve_tool(tool_name: str, explicit_path: str = "") -> str:
    if explicit_path:
        return explicit_path
    resolved = shutil.which(tool_name)
    if resolved:
        return resolved
    fallback = f"/var/conda/envs/nlp/bin/{tool_name}"
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(f"Could not find {tool_name}. Add it to PATH or pass --{tool_name}_bin.")


def read_fasta(path: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks).upper()))
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks).upper()))
    return records


def clean_sequence(seq: str) -> str:
    return "".join(base if base in DNA else "N" for base in seq.upper())


def write_filtered_fasta(
    in_path: str,
    out_path: str,
    min_len: int,
    max_n_fraction: float,
    max_records: int,
) -> Dict[str, int]:
    kept = 0
    skipped_short = 0
    skipped_ambiguous = 0
    total = 0
    total_bp = 0

    with open(out_path, "w", encoding="utf-8") as handle:
        for header, raw_seq in read_fasta(in_path):
            total += 1
            seq = clean_sequence(raw_seq)
            if len(seq) < min_len:
                skipped_short += 1
                continue
            n_fraction = seq.count("N") / max(1, len(seq))
            if n_fraction > max_n_fraction:
                skipped_ambiguous += 1
                continue
            handle.write(f">{header}\n")
            for i in range(0, len(seq), 80):
                handle.write(seq[i:i + 80] + "\n")
            kept += 1
            total_bp += len(seq)
            if max_records > 0 and kept >= max_records:
                break

    return {
        "input_records": total,
        "kept_records": kept,
        "kept_bp": total_bp,
        "skipped_short": skipped_short,
        "skipped_ambiguous": skipped_ambiguous,
    }


def run_command(cmd: Sequence[str], log_path: str) -> int:
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("COMMAND:\n")
        log.write(" ".join(cmd) + "\n\n")
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log.write(proc.stdout)
    return proc.returncode


def parse_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def parse_streme_xml(path: str) -> List[Dict[str, object]]:
    if not os.path.exists(path):
        return []
    root = ET.parse(path).getroot()
    rows: List[Dict[str, object]] = []
    for motif in root.findall(".//motif"):
        rows.append(
            {
                "motif_id": motif.attrib.get("id", ""),
                "alt": motif.attrib.get("alt", ""),
                "width": int(motif.attrib.get("width", 0) or 0),
                "seed": motif.attrib.get("seed", ""),
                "train_pvalue": parse_float(motif.attrib.get("train_pvalue", "")),
                "test_pvalue": parse_float(motif.attrib.get("test_pvalue", "")),
                "test_evalue": parse_float(motif.attrib.get("test_evalue", "")),
                "train_pos_count": int(float(motif.attrib.get("train_pos_count", 0) or 0)),
                "train_neg_count": int(float(motif.attrib.get("train_neg_count", 0) or 0)),
                "npassing": int(float(motif.attrib.get("npassing", 0) or 0)),
                "is_palindromic": motif.attrib.get("is_palindromic", ""),
            }
        )
    return rows


def read_tsv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(
            (line for line in handle if line.strip() and not line.startswith("#")),
            delimiter="\t",
        )
        return list(reader)


def write_csv(path: str, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def best_tomtom_hits(tomtom_tsv: str) -> List[Dict[str, str]]:
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in read_tsv_rows(tomtom_tsv):
        grouped.setdefault(row["Query_ID"], []).append(row)

    best_rows = []
    for query_id in sorted(grouped):
        ordered = sorted(
            grouped[query_id],
            key=lambda row: (
                parse_float(row.get("q-value", "1")),
                parse_float(row.get("E-value", "1e99")),
                parse_float(row.get("p-value", "1e99")),
            ),
        )
        if ordered:
            best_rows.append(ordered[0])
    return best_rows


def annotate_tomtom_hits(project_root: str, out_dir: str, top_k: int) -> None:
    tomtom_path = os.path.join(out_dir, "tomtom_out", "tomtom.tsv")
    curation_path = os.path.join(project_root, "data", "motif_db", "curation", "tf_mechanism_curation.tsv")
    script_path = os.path.join(project_root, "scripts", "annotate_tomtom_hits.py")
    if not (os.path.exists(tomtom_path) and os.path.exists(curation_path) and os.path.exists(script_path)):
        return
    cmd = [
        sys.executable,
        script_path,
        "--tomtom_csv",
        tomtom_path,
        "--curation_tsv",
        curation_path,
        "--output_csv",
        os.path.join(out_dir, f"tomtom_top{top_k}_matches_annotated.csv"),
        "--summary_csv",
        os.path.join(out_dir, f"tomtom_top{top_k}_mechanism_summary.csv"),
        "--query_summary_csv",
        os.path.join(out_dir, f"tomtom_top{top_k}_query_summary.csv"),
        "--top_k_per_query",
        str(top_k),
    ]
    run_command(cmd, os.path.join(out_dir, "annotate_tomtom_command.log"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STREME motif discovery plus optional TOMTOM annotation.")
    parser.add_argument("--positive_fasta", required=True)
    parser.add_argument("--negative_fasta", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--motif_db", default="")
    parser.add_argument("--streme_bin", default="")
    parser.add_argument("--tomtom_bin", default="")
    parser.add_argument("--min_len", type=int, default=12)
    parser.add_argument("--max_n_fraction", type=float, default=0.1)
    parser.add_argument("--max_positive_records", type=int, default=0)
    parser.add_argument("--max_negative_records", type=int, default=0)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--nmotifs", type=int, default=12)
    parser.add_argument("--minw", type=int, default=5)
    parser.add_argument("--maxw", type=int, default=16)
    parser.add_argument("--time", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tomtom_thresh", type=float, default=100.0)
    parser.add_argument("--tomtom_dist", default="pearson")
    parser.add_argument("--annotate_top_k", type=int, default=15)
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(__file__))
    os.makedirs(args.out_dir, exist_ok=True)
    filtered_pos = os.path.join(args.out_dir, "positive.filtered.fa")
    filtered_neg = os.path.join(args.out_dir, "negative.filtered.fa") if args.negative_fasta else ""

    pos_stats = write_filtered_fasta(
        args.positive_fasta,
        filtered_pos,
        min_len=args.min_len,
        max_n_fraction=args.max_n_fraction,
        max_records=args.max_positive_records,
    )
    neg_stats = None
    if args.negative_fasta:
        neg_stats = write_filtered_fasta(
            args.negative_fasta,
            filtered_neg,
            min_len=args.min_len,
            max_n_fraction=args.max_n_fraction,
            max_records=args.max_negative_records,
        )

    if pos_stats["kept_records"] == 0:
        raise ValueError("No positive sequences passed filtering.")
    if args.negative_fasta and neg_stats and neg_stats["kept_records"] == 0:
        raise ValueError("No negative sequences passed filtering.")

    streme_bin = resolve_tool("streme", args.streme_bin)
    streme_out = os.path.join(args.out_dir, "streme_out")
    streme_cmd = [
        streme_bin,
        "--p",
        filtered_pos,
        "--dna",
        "--order",
        str(args.order),
        "--nmotifs",
        str(args.nmotifs),
        "--minw",
        str(args.minw),
        "--maxw",
        str(args.maxw),
        "--time",
        str(args.time),
        "--seed",
        str(args.seed),
        "--oc",
        streme_out,
    ]
    if filtered_neg:
        streme_cmd.extend(["--n", filtered_neg])

    streme_exit = run_command(streme_cmd, os.path.join(args.out_dir, "streme_command.log"))
    if streme_exit != 0:
        raise RuntimeError(f"STREME failed with exit code {streme_exit}. See streme_command.log.")

    motif_rows = parse_streme_xml(os.path.join(streme_out, "streme.xml"))
    write_csv(os.path.join(args.out_dir, "streme_motif_summary.csv"), motif_rows)
    site_rows = read_tsv_rows(os.path.join(streme_out, "sites.tsv"))
    write_csv(os.path.join(args.out_dir, "streme_site_hits.csv"), site_rows)

    tomtom_exit = None
    tomtom_cmd: List[str] = []
    if args.motif_db:
        tomtom_bin = resolve_tool("tomtom", args.tomtom_bin)
        tomtom_out = os.path.join(args.out_dir, "tomtom_out")
        tomtom_cmd = [
            tomtom_bin,
            "-evalue",
            "-dist",
            args.tomtom_dist,
            "-thresh",
            str(args.tomtom_thresh),
            "-oc",
            tomtom_out,
            os.path.join(streme_out, "streme.txt"),
            args.motif_db,
        ]
        tomtom_exit = run_command(tomtom_cmd, os.path.join(args.out_dir, "tomtom_command.log"))
        if tomtom_exit != 0:
            raise RuntimeError(f"TOMTOM failed with exit code {tomtom_exit}. See tomtom_command.log.")
        write_csv(os.path.join(args.out_dir, "tomtom_best_matches.csv"), best_tomtom_hits(os.path.join(tomtom_out, "tomtom.tsv")))
        annotate_tomtom_hits(project_root, args.out_dir, args.annotate_top_k)

    metadata = {
        "positive_fasta": os.path.abspath(args.positive_fasta),
        "negative_fasta": os.path.abspath(args.negative_fasta) if args.negative_fasta else None,
        "filtered_positive_fasta": os.path.abspath(filtered_pos),
        "filtered_negative_fasta": os.path.abspath(filtered_neg) if filtered_neg else None,
        "positive_filter_stats": pos_stats,
        "negative_filter_stats": neg_stats,
        "streme_command": streme_cmd,
        "streme_exit_code": streme_exit,
        "num_motif_rows": len(motif_rows),
        "num_site_rows": len(site_rows),
        "tomtom_command": tomtom_cmd or None,
        "tomtom_exit_code": tomtom_exit,
        "motif_db": os.path.abspath(args.motif_db) if args.motif_db else None,
    }
    with open(os.path.join(args.out_dir, "motif_discovery_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    with open(os.path.join(args.out_dir, "run_overview.md"), "w", encoding="utf-8") as handle:
        handle.write("# Motif Discovery Overview\n\n")
        handle.write(f"- Positive records kept: {pos_stats['kept_records']}\n")
        if neg_stats:
            handle.write(f"- Negative records kept: {neg_stats['kept_records']}\n")
        handle.write(f"- STREME motifs: {len(motif_rows)}\n")
        handle.write(f"- STREME site hits: {len(site_rows)}\n")
        if args.motif_db:
            handle.write(f"- TOMTOM database: {os.path.abspath(args.motif_db)}\n")

    print(f"Motif discovery complete: {os.path.abspath(args.out_dir)}")
    print(f"STREME motifs={len(motif_rows)} sites={len(site_rows)}")


if __name__ == "__main__":
    main()
