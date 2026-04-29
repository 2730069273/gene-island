import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import os as _os
import sys
sys.path.append(_os.path.dirname(_os.path.dirname(__file__)))

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.evaluate import (
    build_dataset,
    build_model,
    load_checkpoint_flexibly,
    load_config,
    model_forward_by_flags,
    resolve_data_cfg,
    resolve_model_cfg,
    resolve_training_cfg,
)
from scripts.train import stratified_group_split_indices
from src.data.collate import collate_pad_with_feats
from src.data.dataset import compute_bio_feats
from src.utils.metrics import calculate_metrics
from src.utils.logger import setup_logger


logger = setup_logger()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_gaussian_noise(feats, std=0.02):
    noise = np.random.normal(loc=0.0, scale=std, size=feats.shape).astype(np.float32)
    return feats + noise


def mutate_sequence(seq, rate=0.01):
    bases = ["A", "T", "C", "G"]
    seq = list(seq.upper())
    for i, ch in enumerate(seq):
        if ch not in bases:
            continue
        if random.random() < rate:
            candidates = [b for b in bases if b != ch]
            seq[i] = random.choice(candidates)
    return "".join(seq)


def shuffle_sequence(seq):
    seq = list(seq.upper())
    random.shuffle(seq)
    return "".join(seq)


class RobustnessDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, mode="original", noise_std=0.02, mut_rate=0.01):
        self.base = base_dataset
        self.mode = mode
        self.noise_std = float(noise_std)
        self.mut_rate = float(mut_rate)

        real_base = base_dataset.dataset if hasattr(base_dataset, "dataset") else base_dataset
        self.real_base = real_base
        self.k = getattr(real_base, "k", 4)
        self.vocab = real_base.vocab
        self.pad_id = real_base.pad_id
        self.unk_id = real_base.unk_id
        self.cls_id = real_base.cls_id
        self.sep_id = real_base.sep_id

    def __len__(self):
        return len(self.base)

    def encode_with_base_vocab(self, seq):
        seq = seq.upper()
        token_ids = [self.cls_id]
        for i in range(len(seq) - self.k + 1):
            kmer = seq[i:i + self.k]
            if all(c in "ATCG" for c in kmer):
                token_ids.append(self.vocab.get(kmer, self.unk_id))
            else:
                token_ids.append(self.unk_id)
        token_ids.append(self.sep_id)
        return torch.tensor(token_ids, dtype=torch.long)

    def _get_original_sample_tuple(self, idx):
        if hasattr(self.base, "dataset") and hasattr(self.base, "indices"):
            real_idx = self.base.indices[idx]
            return self.base.dataset.samples[real_idx]
        return self.base.samples[idx]

    def __getitem__(self, idx):
        input_ids, attention_mask, bio_feats, mge_feats, label = self.base[idx]

        if self.mode == "original":
            return input_ids, attention_mask, bio_feats, mge_feats, label

        if self.mode == "feat_noise":
            bio_np = bio_feats.detach().cpu().numpy().astype(np.float32)
            bio_feats2 = torch.tensor(add_gaussian_noise(bio_np, std=self.noise_std), dtype=torch.float32)
            return input_ids, attention_mask, bio_feats2, mge_feats, label

        _, _, _, window_seq, _ = self._get_original_sample_tuple(idx)
        if self.mode == "seq_mutation":
            seq2 = mutate_sequence(window_seq, rate=self.mut_rate)
        elif self.mode == "seq_shuffle":
            seq2 = shuffle_sequence(window_seq)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        input_ids2 = self.encode_with_base_vocab(seq2)
        attention_mask2 = torch.ones_like(input_ids2, dtype=torch.long)
        bio_feats2 = compute_bio_feats(seq2)
        return input_ids2, attention_mask2, bio_feats2, mge_feats, label


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5, use_amp=False):
    model.eval()
    y_true = []
    y_prob = []

    for input_ids, attn, bio, mge, labels in loader:
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        bio = bio.to(device)
        mge = mge.to(device)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model_forward_by_flags(model, input_ids, attn, bio, mge)

        probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        labs = labels.detach().cpu().numpy().reshape(-1)
        y_prob.extend(probs.tolist())
        y_true.extend(labs.tolist())

    return calculate_metrics(np.array(y_true), np.array(y_prob), threshold=threshold)


def fmt_metric(x):
    if x is None:
        return "nan"
    try:
        x = float(x)
        if np.isnan(x):
            return "nan"
        return f"{x:.4f}"
    except Exception:
        return str(x)


def print_metrics(title, metrics):
    print(
        f"[{title}] "
        f"Acc={fmt_metric(metrics.get('accuracy'))} | "
        f"Precision={fmt_metric(metrics.get('precision'))} | "
        f"Recall={fmt_metric(metrics.get('recall'))} | "
        f"F1={fmt_metric(metrics.get('f1'))} | "
        f"ROC-AUC={fmt_metric(metrics.get('roc_auc'))} | "
        f"PR-AUC={fmt_metric(metrics.get('pr_auc'))} | "
        f"MCC={fmt_metric(metrics.get('mcc'))}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--noise_std", type=float, default=0.02)
    parser.add_argument("--mut_rate", type=float, default=0.01)
    parser.add_argument("--use_val_split", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device_str = cfg.get("training", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    state_dict, ckpt = load_checkpoint_flexibly(args.weights, device)
    data_cfg = resolve_data_cfg(cfg, ckpt)
    training_cfg = resolve_training_cfg(cfg, ckpt)
    model_cfg = resolve_model_cfg(cfg, ckpt)
    seed = int(training_cfg.get("seed", 42))
    set_seed(seed)

    dataset, _, _ = build_dataset(data_cfg)
    if args.use_val_split:
        _, val_idx, _, _ = stratified_group_split_indices(
            dataset.samples,
            train_ratio=float(training_cfg.get("train_ratio", 0.8)),
            seed=seed,
            group_by=training_cfg.get("split_group_by", "accession"),
        )
        eval_dataset = Subset(dataset, val_idx)
        logger.info(f"Evaluate on val split: n={len(val_idx)}")
    else:
        eval_dataset = dataset
        logger.info(f"Evaluate on full dataset: n={len(dataset)}")

    ds_original = RobustnessDataset(eval_dataset, mode="original", noise_std=args.noise_std, mut_rate=args.mut_rate)
    ds_feat_noise = RobustnessDataset(eval_dataset, mode="feat_noise", noise_std=args.noise_std, mut_rate=args.mut_rate)
    ds_seq_mut = RobustnessDataset(eval_dataset, mode="seq_mutation", noise_std=args.noise_std, mut_rate=args.mut_rate)
    ds_seq_shuffle = RobustnessDataset(eval_dataset, mode="seq_shuffle", noise_std=args.noise_std, mut_rate=args.mut_rate)

    batch_size = int(args.batch_size or training_cfg.get("batch_size", 64))
    num_workers = int(args.num_workers if args.num_workers is not None else training_cfg.get("num_workers", 0))
    collate_fn = lambda b: collate_pad_with_feats(b, pad_id=dataset.pad_id, default_mge_dim=dataset.mge_dim)
    loader_kwargs = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

    dl_original = DataLoader(ds_original, **loader_kwargs)
    dl_feat_noise = DataLoader(ds_feat_noise, **loader_kwargs)
    dl_seq_mut = DataLoader(ds_seq_mut, **loader_kwargs)
    dl_seq_shuffle = DataLoader(ds_seq_shuffle, **loader_kwargs)

    model = build_model(model_cfg, dataset, device)
    model.load_state_dict(state_dict)
    model.eval()

    threshold = float(args.threshold if args.threshold is not None else ckpt.get("window_threshold", training_cfg.get("threshold", 0.5)))
    use_amp = bool(training_cfg.get("use_amp", True)) and device.type == "cuda"

    print(">>> evaluating original")
    m0 = evaluate(model, dl_original, device, threshold=threshold, use_amp=use_amp)
    print(">>> evaluating feat_noise")
    m1 = evaluate(model, dl_feat_noise, device, threshold=threshold, use_amp=use_amp)
    print(">>> evaluating seq_mutation")
    m2 = evaluate(model, dl_seq_mut, device, threshold=threshold, use_amp=use_amp)
    print(">>> evaluating seq_shuffle")
    m3 = evaluate(model, dl_seq_shuffle, device, threshold=threshold, use_amp=use_amp)

    print_metrics("original", m0)
    print_metrics("feat_noise", m1)
    print_metrics("seq_mutation", m2)
    print_metrics("seq_shuffle", m3)

    print("\n=== delta vs original ===")
    for name, metrics in [("feat_noise", m1), ("seq_mutation", m2), ("seq_shuffle", m3)]:
        d_auc = float(metrics["roc_auc"]) - float(m0["roc_auc"]) if not np.isnan(metrics["roc_auc"]) and not np.isnan(m0["roc_auc"]) else None
        d_f1 = float(metrics["f1"]) - float(m0["f1"]) if not np.isnan(metrics["f1"]) and not np.isnan(m0["f1"]) else None
        print(f"{name}: ΔROC-AUC={fmt_metric(d_auc)} | ΔF1={fmt_metric(d_f1)}")


if __name__ == "__main__":
    main()
