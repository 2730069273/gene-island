import argparse
import csv
import os
import sys
from functools import partial
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from Bio import SeqIO
from torch.utils.data import DataLoader, Dataset


GENE_ISLAND4_ROOT = "/home/wangxing/wwl/gene-island4"
sys.path.insert(0, GENE_ISLAND4_ROOT)

from src.data.collate import collate_pad_with_feats
from src.data.dataset import compute_bio_feats
from src.models.transformer import GIPredictor


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_vocab(k: int) -> Dict[str, int]:
    import itertools

    bases = ["A", "T", "C", "G"]
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3}
    for idx, kmer in enumerate("".join(x) for x in itertools.product(bases, repeat=k)):
        vocab[kmer] = idx + 4
    return vocab


class FastaWindowDataset(Dataset):
    def __init__(self, fasta: str, k: int, window_bp: int, stride_bp: int, drop_last: bool, mge_dim: int):
        self.fasta = fasta
        self.k = int(k)
        self.window_bp = int(window_bp)
        self.stride_bp = int(stride_bp)
        self.drop_last = bool(drop_last)
        self.mge_dim = int(mge_dim)
        self.vocab = build_vocab(self.k)
        self.pad_id = self.vocab["<PAD>"]
        self.unk_id = self.vocab["<UNK>"]
        self.cls_id = self.vocab["<CLS>"]
        self.sep_id = self.vocab["<SEP>"]
        self.samples: List[Tuple[str, int, int, str]] = []

        for rec in SeqIO.parse(self.fasta, "fasta"):
            seq_id = rec.id
            seq = str(rec.seq).upper().strip()
            if len(seq) < self.window_bp:
                if (not self.drop_last) and len(seq) >= self.k:
                    self.samples.append((seq_id, 0, len(seq), seq))
                continue

            starts = list(range(0, len(seq) - self.window_bp + 1, self.stride_bp))
            for start in starts:
                end = start + self.window_bp
                self.samples.append((seq_id, start, end, seq[start:end]))

            if not self.drop_last:
                tail_start = len(seq) - self.window_bp
                if starts and tail_start != starts[-1]:
                    self.samples.append((seq_id, tail_start, tail_start + self.window_bp, seq[tail_start:tail_start + self.window_bp]))

    def encode(self, seq: str) -> torch.Tensor:
        token_ids = [self.cls_id]
        for i in range(len(seq) - self.k + 1):
            kmer = seq[i : i + self.k]
            token_ids.append(self.vocab.get(kmer, self.unk_id) if all(c in "ATCG" for c in kmer) else self.unk_id)
        token_ids.append(self.sep_id)
        return torch.tensor(token_ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        seq_id, start, end, window_seq = self.samples[idx]
        return (
            self.encode(window_seq),
            torch.ones(len(window_seq) - self.k + 3, dtype=torch.long),
            compute_bio_feats(window_seq),
            torch.zeros(self.mge_dim, dtype=torch.float32),
            torch.tensor(0.0, dtype=torch.float32),
            seq_id,
            start,
            end,
            window_seq,
        )


def collate_with_meta(batch, pad_id: int, mge_dim: int):
    base = [(x[0], x[1], x[2], x[3], x[4]) for x in batch]
    input_ids, attn, bio, mge, y = collate_pad_with_feats(base, pad_id=pad_id, default_mge_dim=mge_dim)
    return input_ids, attn, bio, mge, y, [x[5] for x in batch], [x[6] for x in batch], [x[7] for x in batch], [x[8] for x in batch]


def build_model(cfg: Dict, ckpt: Dict, dataset: FastaWindowDataset, device: torch.device) -> GIPredictor:
    model_cfg = {**cfg["model"], **ckpt.get("model_cfg", {})}
    model = GIPredictor(
        vocab_size=len(dataset.vocab),
        bio_feature_dim=21,
        mge_feature_dim=dataset.mge_dim,
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        pad_id=dataset.pad_id,
        max_len=model_cfg.get("max_len", 5000),
        use_seq=model_cfg.get("use_seq", True),
        use_bio_feats=model_cfg.get("use_bio_feats", True),
        use_mge_feats=model_cfg.get("use_mge_feats", True),
        use_mge_branch=model_cfg.get("use_mge_branch", True),
        use_mge_gating=model_cfg.get("use_mge_gating", True),
        seq_pooling=model_cfg.get("seq_pooling", "mean"),
        bio_fusion=model_cfg.get("bio_fusion", "film"),
        bio_hidden_dim=model_cfg.get("bio_hidden_dim", 64),
        mge_hidden_dim=model_cfg.get("mge_hidden_dim", 64),
        use_bio_norm=model_cfg.get("use_bio_norm", True),
        use_mge_norm=model_cfg.get("use_mge_norm", True),
        bio_mean=ckpt.get("bio_mean"),
        bio_std=ckpt.get("bio_std"),
        mge_mean=ckpt.get("mge_mean"),
        mge_std=ckpt.get("mge_std"),
        film_scale=model_cfg.get("film_scale", 0.30),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def write_fasta_record(handle, header: str, seq: str) -> None:
    handle.write(f">{header}\n")
    for i in range(0, len(seq), 80):
        handle.write(seq[i : i + 80] + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model high-score FASTA windows with zero-filled MGE features.")
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--score_threshold", type=float, default=0.85)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    requested_device = args.device or cfg["training"].get("device", "cuda")
    device = torch.device(requested_device if str(requested_device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    mge_dim = int(ckpt.get("mge_feature_dim") or len(ckpt.get("mge_mean") or []) or 0)
    if mge_dim <= 0:
        raise ValueError("Could not infer mge_feature_dim from checkpoint.")

    data_cfg = cfg["data"]
    dataset = FastaWindowDataset(
        fasta=args.fasta,
        k=data_cfg.get("k", data_cfg.get("kmer_size", 4)),
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        mge_dim=mge_dim,
    )
    model = build_model(cfg, ckpt, dataset, device)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=partial(collate_with_meta, pad_id=dataset.pad_id, mge_dim=dataset.mge_dim),
    )

    os.makedirs(args.out_dir, exist_ok=True)
    all_tsv = os.path.join(args.out_dir, "all_window_scores.tsv")
    high_tsv = os.path.join(args.out_dir, "highscore_windows.tsv")
    high_fasta = os.path.join(args.out_dir, "highscore_windows.fa")
    metadata_json = os.path.join(args.out_dir, "highscore_export_metadata.json")

    all_rows = []
    high_rows = []
    with torch.inference_mode():
        for input_ids, attn, bio, mge, _y, seq_ids, starts, ends, seqs in loader:
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            bio = bio.to(device)
            mge = mge.to(device)
            probs = torch.sigmoid(model(input_ids, attn, bio, mge)).detach().cpu().numpy().reshape(-1)
            for seq_id, start, end, seq, prob in zip(seq_ids, starts, ends, seqs, probs):
                row = {
                    "seq_id": seq_id,
                    "start": int(start),
                    "end": int(end),
                    "raw_probability": float(prob),
                    "sequence": seq,
                }
                all_rows.append(row)
                if float(prob) >= args.score_threshold:
                    high_rows.append(row)

    with open(all_tsv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["seq_id", "start", "end", "raw_probability"])
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in ["seq_id", "start", "end", "raw_probability"]})

    with open(high_tsv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["seq_id", "start", "end", "raw_probability"])
        writer.writeheader()
        for row in high_rows:
            writer.writerow({k: row[k] for k in ["seq_id", "start", "end", "raw_probability"]})

    with open(high_fasta, "w", encoding="utf-8") as handle:
        for idx, row in enumerate(high_rows, start=1):
            header = f"rank{idx:06d}|prob={row['raw_probability']:.6f}|{row['seq_id']}|window={row['start']}-{row['end']}|mge=zero"
            write_fasta_record(handle, header, row["sequence"])

    import json

    with open(metadata_json, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "input_fasta": os.path.abspath(args.fasta),
                "config": os.path.abspath(args.config),
                "weights": os.path.abspath(args.weights),
                "score_threshold": args.score_threshold,
                "window_bp": data_cfg["window_bp"],
                "stride_bp": data_cfg["stride_bp"],
                "drop_last": data_cfg.get("drop_last", True),
                "mge_mode": "zero_filled",
                "mge_feature_dim": mge_dim,
                "total_windows": len(all_rows),
                "highscore_windows": len(high_rows),
                "device": str(device),
                "outputs": {
                    "all_window_scores": os.path.abspath(all_tsv),
                    "highscore_windows": os.path.abspath(high_tsv),
                    "highscore_fasta": os.path.abspath(high_fasta),
                },
            },
            handle,
            indent=2,
        )

    print(f"total_windows={len(all_rows)}")
    print(f"highscore_windows={len(high_rows)}")
    print(f"highscore_fasta={high_fasta}")


if __name__ == "__main__":
    main()
