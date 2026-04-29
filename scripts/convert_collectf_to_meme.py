import argparse
import html
import http.cookiejar
import json
import os
import re
import ssl
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Tuple


CURATION_LIST_URL = "https://www.collectf.org/browse/list_all_curations/"
SEARCH_URL = "https://www.collectf.org/browse/search_terms/?search-term={term}"
BASE_URL = "https://www.collectf.org"


def sanitize_identifier(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return cleaned.strip("._-") or "motif"


def strip_tags(text: str) -> str:
    return html.unescape(re.sub(r"<.*?>", "", text)).strip()


def open_text(opener, url: str, data: bytes = None, referer: str = None, timeout: int = 120) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    if referer:
        headers["Referer"] = referer
    request = urllib.request.Request(url, data=data, headers=headers)
    with opener.open(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "ignore")


def open_bytes(opener, url: str, data: bytes = None, referer: str = None, timeout: int = 120) -> bytes:
    headers = {"User-Agent": "Mozilla/5.0"}
    if referer:
        headers["Referer"] = referer
    request = urllib.request.Request(url, data=data, headers=headers)
    with opener.open(request, timeout=timeout) as response:
        return response.read()


def build_opener():
    ctx = ssl._create_unverified_context()
    cookies = http.cookiejar.CookieJar()
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ctx),
        urllib.request.HTTPCookieProcessor(cookies),
    )


def fetch_collectf_tfs(opener, timeout: int) -> List[str]:
    text = open_text(opener, CURATION_LIST_URL, timeout=timeout)
    rows = re.findall(
        r"<tr>\s*<td>\d+</td>\s*<td>(.*?)</td>\s*<td>(.*?)</td>",
        text,
        re.S,
    )
    unique = []
    seen = set()
    for tf_raw, _species_raw in rows:
        tf_name = strip_tags(tf_raw)
        if tf_name and tf_name not in seen:
            seen.add(tf_name)
            unique.append(tf_name)
    return unique


def parse_search_results(text: str) -> List[Dict]:
    pattern = re.compile(
        r"<tr>\s*"
        r"<td>(?P<tf>.*?)</td>\s*"
        r"<td>(?P<species>.*?)</td>\s*"
        r"<td>.*?"
        r"<form style=\"display:inline;\" method=\"post\"\s+"
        r"action=\"(?P<action>[^\"]+)\"[^>]*>"
        r"\s*<input type='hidden' name='csrfmiddlewaretoken' value='(?P<token>[^']+)' />"
        r"\s*<input type=\"hidden\" name=\"curation_site_instance_list\"\s+value=\"(?P<site_list>.*?)\"\s*/>",
        re.S,
    )
    reports = []
    for match in pattern.finditer(text):
        tf_name = strip_tags(match.group("tf"))
        species = strip_tags(match.group("species"))
        site_ids = re.findall(r"\d+", match.group("site_list"))
        if not site_ids:
            continue
        reports.append(
            {
                "tf_name": tf_name,
                "species": species,
                "action": match.group("action"),
                "csrf_token": match.group("token"),
                "curation_site_instance_ids": site_ids,
            }
        )
    return reports


def collect_report_specs(opener, tf_names: Iterable[str], timeout: int, progress_every: int) -> Tuple[List[Dict], List[Dict]]:
    unique = {}
    failures = []
    for index, tf_name in enumerate(tf_names, start=1):
        search_url = SEARCH_URL.format(term=urllib.parse.quote(tf_name))
        if progress_every and (index == 1 or index % progress_every == 0):
            print(
                f"[collectf] searched {index} TF terms; unique reports so far: {len(unique)}",
                flush=True,
            )
        try:
            text = open_text(opener, search_url, timeout=timeout)
        except Exception as exc:
            failures.append({"stage": "search", "tf_name": tf_name, "error": str(exc)})
            continue
        for report in parse_search_results(text):
            key = tuple(report["curation_site_instance_ids"])
            if key in unique:
                continue
            report["search_term"] = tf_name
            report["search_url"] = search_url
            unique[key] = report
    return list(unique.values()), failures


def parse_report_title(report_text: str, fallback_tf: str, fallback_species: str) -> str:
    match = re.search(r"<title>\s*(.*?)\s*</title>", report_text, re.S)
    if match:
        title = " ".join(strip_tags(match.group(1)).split())
        if title:
            return title
    return f"{fallback_tf} regulon and binding site collection in {fallback_species}"


def parse_export_form(report_text: str) -> Tuple[str, str, List[str]]:
    match = re.search(
        r"<form action=\"(?P<action>/browse/export/)\" method=\"POST\">"
        r"\s*<input type='hidden' name='csrfmiddlewaretoken' value='(?P<token>[^']+)' />"
        r"(?P<body>.*?)</form>",
        report_text,
        re.S,
    )
    if not match:
        raise RuntimeError("Failed to locate export form in CollecTF report page.")
    body = match.group("body")
    site_ids = re.findall(r'name="site_id"\s+value="(\d+)"', body)
    if not site_ids:
        raise RuntimeError("Failed to locate site IDs in CollecTF export form.")
    return match.group("action"), match.group("token"), site_ids


def parse_jaspar_counts(text: str) -> Dict[str, List[float]]:
    rows = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(">"):
            continue
        match = re.match(r"^([ACGT])\s*\[\s*(.*?)\s*\]$", line)
        if not match:
            continue
        base = match.group(1)
        values = [float(value) for value in match.group(2).split()]
        rows[base] = values
    if set(rows) != {"A", "C", "G", "T"}:
        raise RuntimeError("Unexpected JASPAR export format from CollecTF.")
    width = len(rows["A"])
    if width == 0 or any(len(rows[base]) != width for base in ("C", "G", "T")):
        raise RuntimeError("Inconsistent JASPAR column widths in CollecTF export.")
    return rows


def counts_to_probs(rows: Dict[str, List[float]]) -> List[List[float]]:
    width = len(rows["A"])
    probs = []
    for idx in range(width):
        column = [rows[base][idx] for base in ("A", "C", "G", "T")]
        total = sum(column)
        if total <= 0:
            probs.append([0.25, 0.25, 0.25, 0.25])
        else:
            probs.append([value / total for value in column])
    return probs


def export_collectf_jaspar(opener, report: Dict, timeout: int) -> Dict:
    report_data = urllib.parse.urlencode(
        [
            ("csrfmiddlewaretoken", report["csrf_token"]),
            ("curation_site_instance_list", " ".join(report["curation_site_instance_ids"])),
        ]
    ).encode()
    report_url = BASE_URL + report["action"]
    report_text = open_text(
        opener,
        report_url,
        data=report_data,
        referer=report["search_url"],
        timeout=timeout,
    )
    title = parse_report_title(report_text, report["tf_name"], report["species"])
    export_action, export_token, site_ids = parse_export_form(report_text)
    export_pairs = [("csrfmiddlewaretoken", export_token)]
    export_pairs.extend(("site_id", site_id) for site_id in site_ids)
    export_pairs.append(("PSFM-jaspar", "Download PSFM (JASPAR)"))
    export_data = urllib.parse.urlencode(export_pairs).encode()
    export_text = open_bytes(
        opener,
        BASE_URL + export_action,
        data=export_data,
        referer=report_url,
        timeout=timeout,
    ).decode("utf-8", "ignore")
    counts = parse_jaspar_counts(export_text)
    probs = counts_to_probs(counts)
    width = len(probs)
    nsites = int(round(sum(counts[base][0] for base in ("A", "C", "G", "T"))))
    motif_id = sanitize_identifier(f"{report['tf_name']}__{report['species']}__CollecTF")
    alt_id = sanitize_identifier(f"CollecTF_{report['tf_name']}__{report['species']}")
    return {
        "motif_id": motif_id,
        "alt_id": alt_id,
        "title": title,
        "tf_name": report["tf_name"],
        "species": report["species"],
        "width": width,
        "nsites": nsites,
        "site_ids": site_ids,
        "curation_site_instance_ids": report["curation_site_instance_ids"],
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
                f"letter-probability matrix: alength= 4 w= {motif['width']} nsites= {motif['nsites']} E= 0\n"
            )
            for column in motif["probs"]:
                handle.write("  " + " ".join(f"{value:.6f}" for value in column) + "\n")
            handle.write("\n")


def write_metadata(path: str, motifs: List[Dict], tf_count: int, failures: List[Dict]):
    payload = {
        "source": "CollecTF",
        "note": "Collected via CollecTF quick-search results and per-report JASPAR export.",
        "tf_search_count": tf_count,
        "motif_count": len(motifs),
        "failures": failures,
        "motifs": [
            {
                "motif_id": motif["motif_id"],
                "alt_id": motif["alt_id"],
                "title": motif["title"],
                "tf_name": motif["tf_name"],
                "species": motif["species"],
                "width": motif["width"],
                "nsites": motif["nsites"],
                "site_ids": motif["site_ids"],
                "curation_site_instance_ids": motif["curation_site_instance_ids"],
            }
            for motif in motifs
        ],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Convert CollecTF motif reports to a MEME motif database."
    )
    parser.add_argument("--output", required=True, help="Output MEME file path.")
    parser.add_argument(
        "--metadata-json",
        default=None,
        help="Optional JSON metadata path describing collected motifs.",
    )
    parser.add_argument(
        "--limit-tfs",
        type=int,
        default=None,
        help="Optional limit on the number of TF search terms to process.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Print progress every N TF terms / motif exports.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-request timeout in seconds.",
    )
    args = parser.parse_args()

    opener = build_opener()
    tf_names = fetch_collectf_tfs(opener, timeout=args.timeout)
    if args.limit_tfs is not None:
        tf_names = tf_names[: args.limit_tfs]
    report_specs, failures = collect_report_specs(
        opener,
        tf_names,
        timeout=args.timeout,
        progress_every=args.progress_every,
    )

    motifs = []
    seen_ids = set()
    for index, report in enumerate(report_specs, start=1):
        if args.progress_every and (index == 1 or index % args.progress_every == 0):
            print(
                f"[collectf] exported {index} / {len(report_specs)} report motifs; motifs kept: {len(motifs)}",
                flush=True,
            )
        try:
            motif = export_collectf_jaspar(opener, report, timeout=args.timeout)
        except Exception as exc:
            failures.append(
                {
                    "stage": "export",
                    "tf_name": report["tf_name"],
                    "species": report["species"],
                    "error": str(exc),
                }
            )
            continue
        if motif["motif_id"] in seen_ids:
            continue
        seen_ids.add(motif["motif_id"])
        motifs.append(motif)

    motifs.sort(key=lambda item: (item["tf_name"].lower(), item["species"].lower()))
    if not motifs:
        raise RuntimeError("No CollecTF motifs were collected.")

    write_meme(args.output, motifs)
    if args.metadata_json:
        write_metadata(args.metadata_json, motifs, tf_count=len(tf_names), failures=failures)
    print(f"Collected {len(motifs)} CollecTF motifs from {len(tf_names)} TF search terms.", flush=True)
    print(f"Encountered {len(failures)} recoverable failures.", flush=True)
    print(f"Wrote MEME database to {os.path.abspath(args.output)}", flush=True)


if __name__ == "__main__":
    main()
