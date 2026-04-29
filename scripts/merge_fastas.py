import argparse
import os
from typing import List


def append_fasta(in_path: str, out_handle) -> int:
    records = 0
    with open(in_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                records += 1
            out_handle.write(line)
            if line and not line.endswith("\n"):
                out_handle.write("\n")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Concatenate FASTA files and count records.")
    parser.add_argument("--out_fasta", required=True)
    parser.add_argument("input_fastas", nargs="+")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_fasta)), exist_ok=True)
    total = 0
    with open(args.out_fasta, "w", encoding="utf-8") as out_handle:
        for in_path in args.input_fastas:
            total += append_fasta(in_path, out_handle)

    print(f"Wrote {total} records to {args.out_fasta}")


if __name__ == "__main__":
    main()
