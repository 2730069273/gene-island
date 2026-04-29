import os
import argparse
from typing import List, Tuple


def parse_swissregulon(path: str) -> List[Tuple[str, List[List[float]]]]:
    motifs = []
    current_name = None
    current_rows: List[List[float]] = []

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line == "//":
                if current_name and current_rows:
                    motifs.append((current_name, current_rows))
                current_name = None
                current_rows = []
                continue

            if line.startswith("NA "):
                current_name = line.split(None, 1)[1].strip()
                continue

            if line.startswith("P0 "):
                continue

            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit():
                counts = [float(v) for v in parts[1:]]
                total = sum(counts)
                if total <= 0:
                    probs = [0.25, 0.25, 0.25, 0.25]
                else:
                    probs = [v / total for v in counts]
                current_rows.append(probs)

    if current_name and current_rows:
        motifs.append((current_name, current_rows))
    return motifs


def sanitize_identifier(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)


def write_meme(path: str, motifs: List[Tuple[str, List[List[float]]]], background=None):
    background = background or {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
    with open(path, "w", encoding="utf-8") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= ACGT\n\n")
        f.write("strands: + -\n\n")
        f.write("Background letter frequencies\n")
        f.write(
            "A {A:.6f} C {C:.6f} G {G:.6f} T {T:.6f}\n\n".format(**background)
        )

        for idx, (name, rows) in enumerate(motifs, start=1):
            motif_id = sanitize_identifier(name)
            alt_id = f"SwissRegulon_{idx}"
            f.write(f"MOTIF {motif_id} {alt_id}\n")
            f.write(
                f"letter-probability matrix: alength= 4 w= {len(rows)} nsites= 20 E= 0\n"
            )
            for probs in rows:
                f.write("  " + " ".join(f"{v:.6f}" for v in probs) + "\n")
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Convert SwissRegulon E. coli WM text format to MEME.")
    parser.add_argument("--input", required=True, help="SwissRegulon e.coli_WMs.txt path")
    parser.add_argument("--output", required=True, help="Output MEME file path")
    args = parser.parse_args()

    motifs = parse_swissregulon(args.input)
    if not motifs:
        raise ValueError(f"No motifs parsed from {args.input}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    write_meme(args.output, motifs)
    print(f"Converted {len(motifs)} motifs to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
