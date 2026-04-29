import argparse
import os
import re
from typing import List


def read_motif_blocks(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    blocks = re.findall(r"(?ms)^MOTIF .*?(?=^MOTIF |\Z)", text)
    return [block.strip() + "\n" for block in blocks]


def write_merged_meme(path: str, blocks: List[str]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("MEME version 4\n\n")
        handle.write("ALPHABET= ACGT\n\n")
        handle.write("strands: + -\n\n")
        handle.write("Background letter frequencies\n")
        handle.write("A 0.250000 C 0.250000 G 0.250000 T 0.250000\n\n")
        for block in blocks:
            handle.write(block)
            if not block.endswith("\n\n"):
                handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Merge multiple MEME motif databases.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input MEME files.")
    parser.add_argument("--output", required=True, help="Output merged MEME file.")
    args = parser.parse_args()

    seen = set()
    merged = []
    for path in args.inputs:
        for block in read_motif_blocks(path):
            first_line = block.splitlines()[0]
            motif_id = first_line.split()[1]
            if motif_id in seen:
                continue
            seen.add(motif_id)
            merged.append(block)

    if not merged:
        raise RuntimeError("No motif blocks found to merge.")
    write_merged_meme(args.output, merged)
    print(f"Merged {len(merged)} motifs into {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
