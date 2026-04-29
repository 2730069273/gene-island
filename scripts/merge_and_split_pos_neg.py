# scripts/merge_and_split_pos_neg.py
import argparse
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq


LABEL_PATTERN = re.compile(r"^[^|]+\|([01])\|")
ACCESSION_PATTERN = re.compile(r"^([^|]+)\|[01]\|")
REGION_PATTERN = re.compile(r"^[^|]+\|[01]\|([^ ]+)")


def parse_label(header: str) -> int:
    m = LABEL_PATTERN.match(header)
    if not m:
        raise ValueError(f"无法从 header 解析标签: {header}")
    return int(m.group(1))


def parse_accession(header: str) -> str:
    m = ACCESSION_PATTERN.match(header)
    if not m:
        return "unknown"
    return m.group(1)


def parse_region(header: str) -> str:
    m = REGION_PATTERN.match(header)
    if not m:
        return "unknown_region"
    return m.group(1)


def normalize_seq(seq: str) -> str:
    seq = seq.upper().replace("U", "T")
    seq = re.sub(r"[^ATCGN]", "N", seq)
    return seq


def build_dedup_key(header: str, seq: str, dedup_mode: str) -> str:
    accession = parse_accession(header)
    region = parse_region(header)

    if dedup_mode == "header":
        return header
    elif dedup_mode == "region":
        return f"{accession}|{region}"
    elif dedup_mode == "sequence":
        return seq
    else:
        raise ValueError(f"未知 dedup_mode: {dedup_mode}")


def main():
    parser = argparse.ArgumentParser(description="合并多个GI数据集，并按标签拆分为 pos.fasta / neg.fasta")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="输入 FASTA 文件列表"
    )
    parser.add_argument(
        "--out_pos",
        required=True,
        help="输出正样本 fasta"
    )
    parser.add_argument(
        "--out_neg",
        required=True,
        help="输出负样本 fasta"
    )
    parser.add_argument(
        "--out_meta",
        required=True,
        help="输出 metadata tsv"
    )
    parser.add_argument(
        "--dedup_mode",
        choices=["none", "header", "region", "sequence"],
        default="region",
        help="去重方式，默认按 accession+region 去重"
    )
    parser.add_argument(
        "--keep_conflicts",
        action="store_true",
        help="若同一key存在标签冲突，保留第一条；默认丢弃"
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_pos), exist_ok=True) if os.path.dirname(args.out_pos) else None
    os.makedirs(os.path.dirname(args.out_neg), exist_ok=True) if os.path.dirname(args.out_neg) else None
    os.makedirs(os.path.dirname(args.out_meta), exist_ok=True) if os.path.dirname(args.out_meta) else None

    all_items = []
    raw_source_stats = defaultdict(lambda: {"total": 0, "pos": 0, "neg": 0, "bp": 0})

    for fasta_path in args.inputs:
        source = os.path.splitext(os.path.basename(fasta_path))[0]
        for rec in SeqIO.parse(fasta_path, "fasta"):
            header = rec.description.strip()
            label = parse_label(header)
            seq = normalize_seq(str(rec.seq))

            all_items.append({
                "source": source,
                "orig_header": header,
                "label": label,
                "accession": parse_accession(header),
                "region": parse_region(header),
                "seq": seq,
                "seq_len": len(seq),
            })

            raw_source_stats[source]["total"] += 1
            raw_source_stats[source]["bp"] += len(seq)
            if label == 1:
                raw_source_stats[source]["pos"] += 1
            else:
                raw_source_stats[source]["neg"] += 1

    print(f"[INFO] 原始总样本数: {len(all_items)}")
    print("[INFO] 各来源原始统计:")
    for source, st in raw_source_stats.items():
        avg_len = st["bp"] / st["total"] if st["total"] else 0
        print(
            f"  - {source}: total={st['total']} pos={st['pos']} neg={st['neg']} "
            f"pos_ratio={st['pos'] / st['total']:.4f} avg_len={avg_len:.1f}"
        )

    pos_records = []
    neg_records = []
    metadata_rows = []

    if args.dedup_mode == "none":
        for i, item in enumerate(all_items):
            new_id = f"{item['source']}__{i:07d}"
            new_header = (
                f"{new_id}|{item['label']}|{item['region']}"
                f"|source={item['source']}|accession={item['accession']}"
            )
            rec = SeqRecord(Seq(item["seq"]), id=new_header, description="")

            if item["label"] == 1:
                pos_records.append(rec)
            else:
                neg_records.append(rec)

            metadata_rows.append({
                "new_id": new_id,
                "label": item["label"],
                "source": item["source"],
                "accession": item["accession"],
                "region": item["region"],
                "seq_len": item["seq_len"],
                "dup_count": 1,
                "orig_header": item["orig_header"],
            })
    else:
        grouped = defaultdict(list)
        for item in all_items:
            key = build_dedup_key(item["orig_header"], item["seq"], args.dedup_mode)
            grouped[key].append(item)

        print(f"[INFO] 去重后候选 key 数量: {len(grouped)}")

        dropped_conflict = 0
        kept = 0

        for i, (key, items) in enumerate(grouped.items()):
            labels = {x["label"] for x in items}
            if len(labels) > 1:
                if args.keep_conflicts:
                    keep_item = items[0]
                else:
                    dropped_conflict += 1
                    continue
            else:
                keep_item = items[0]

            source_list = sorted({x["source"] for x in items})
            dup_count = len(items)

            new_id = f"{keep_item['source']}__{i:07d}"
            new_header = (
                f"{new_id}|{keep_item['label']}|{keep_item['region']}"
                f"|source={keep_item['source']}|accession={keep_item['accession']}"
                f"|dup={dup_count}"
            )
            rec = SeqRecord(Seq(keep_item["seq"]), id=new_header, description="")

            if keep_item["label"] == 1:
                pos_records.append(rec)
            else:
                neg_records.append(rec)

            metadata_rows.append({
                "new_id": new_id,
                "label": keep_item["label"],
                "source": keep_item["source"],
                "all_sources": ",".join(source_list),
                "accession": keep_item["accession"],
                "region": keep_item["region"],
                "seq_len": keep_item["seq_len"],
                "dup_count": dup_count,
                "dedup_key": key,
                "orig_header": keep_item["orig_header"],
            })
            kept += 1

        print(f"[INFO] 保留样本数: {kept}")
        print(f"[INFO] 标签冲突丢弃数: {dropped_conflict}")

    SeqIO.write(pos_records, args.out_pos, "fasta")
    SeqIO.write(neg_records, args.out_neg, "fasta")

    meta_fields = sorted({k for row in metadata_rows for k in row.keys()})
    with open(args.out_meta, "w", encoding="utf-8") as f:
        f.write("\t".join(meta_fields) + "\n")
        for row in metadata_rows:
            f.write("\t".join(str(row.get(col, "")) for col in meta_fields) + "\n")

    final_counter = Counter(row["label"] for row in metadata_rows)
    final_source_counter = defaultdict(lambda: {"total": 0, "pos": 0, "neg": 0, "bp": 0})

    for row in metadata_rows:
        src = row["source"]
        final_source_counter[src]["total"] += 1
        final_source_counter[src]["bp"] += int(row["seq_len"])
        if int(row["label"]) == 1:
            final_source_counter[src]["pos"] += 1
        else:
            final_source_counter[src]["neg"] += 1

    print(f"[OK] 正样本输出: {args.out_pos}")
    print(f"[OK] 负样本输出: {args.out_neg}")
    print(f"[OK] Metadata输出: {args.out_meta}")
    print(f"[INFO] 最终总计: pos={final_counter[1]} neg={final_counter[0]} total={final_counter[1] + final_counter[0]}")

    print("[INFO] 各来源最终统计:")
    for source, st in final_source_counter.items():
        avg_len = st["bp"] / st["total"] if st["total"] else 0
        print(
            f"  - {source}: total={st['total']} pos={st['pos']} neg={st['neg']} "
            f"pos_ratio={st['pos'] / st['total']:.4f} avg_len={avg_len:.1f}"
        )


if __name__ == "__main__":
    main()