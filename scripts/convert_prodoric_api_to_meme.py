import argparse
import json
import os
import re
import urllib.request
from typing import Dict, Iterable, List


def sanitize_identifier(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return cleaned.strip("._-") or "motif"


def fetch_json(url: str):
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def column_probs(pwm: Dict[str, List[float]], idx: int) -> List[float]:
    values = [float(pwm[base][idx]) for base in ("A", "C", "G", "T")]
    total = sum(values)
    if total <= 0:
        return [0.25, 0.25, 0.25, 0.25]
    return [value / total for value in values]


def iter_motifs(rows: Iterable[Dict], include_deprecated: bool):
    for row in rows:
        if not include_deprecated and row.get("deprecated"):
            continue
        pwm = row.get("pwm") or {}
        if not all(base in pwm for base in ("A", "C", "G", "T")):
            continue
        width = len(pwm["A"])
        if width == 0 or any(len(pwm[base]) != width for base in ("C", "G", "T")):
            continue

        mx = f"MX{int(row['mx']):06d}"
        organism = ((row.get("organism") or {}).get("name") or "unknown_organism").strip()
        name = (row.get("name") or mx).strip()
        motif_id = sanitize_identifier(f"{name}__{organism}__{mx}")
        alt_id = sanitize_identifier(mx)
        probs = [column_probs(pwm, idx) for idx in range(width)]
        yield {
            "motif_id": motif_id,
            "alt_id": alt_id,
            "name": name,
            "organism": organism,
            "width": width,
            "probs": probs,
        }


def write_meme(path: str, motifs: List[Dict]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("MEME version 4\n\n")
        handle.write("ALPHABET= ACGT\n\n")
        handle.write("strands: + -\n\n")
        handle.write("Background letter frequencies\n")
        handle.write("A 0.250000 C 0.250000 G 0.250000 T 0.250000\n\n")
        for motif in motifs:
            handle.write(f"MOTIF {motif['motif_id']} {motif['alt_id']}\n")
            handle.write(
                f"letter-probability matrix: alength= 4 w= {motif['width']} nsites= 20 E= 0\n"
            )
            for col in motif["probs"]:
                handle.write("  " + " ".join(f"{value:.6f}" for value in col) + "\n")
            handle.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Convert PRODORIC API matrix collection to a MEME motif database."
    )
    parser.add_argument(
        "--api-url",
        default="https://www.prodoric.de/api/matrix",
        help="PRODORIC matrix collection endpoint.",
    )
    parser.add_argument("--output", required=True, help="Output MEME file path.")
    parser.add_argument(
        "--include-deprecated",
        action="store_true",
        help="Include deprecated motifs from the API payload.",
    )
    args = parser.parse_args()

    rows = fetch_json(args.api_url)
    motifs = list(iter_motifs(rows, include_deprecated=args.include_deprecated))
    if not motifs:
        raise RuntimeError(f"No motifs parsed from {args.api_url}")

    write_meme(args.output, motifs)
    print(f"Converted {len(motifs)} motifs to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
