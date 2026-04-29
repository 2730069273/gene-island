import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import sys
import argparse

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data.collate import collate_pad_with_feats
from src.data.dataset import WindowedGIDataset
from src.models.transformer import GIPredictor
from src.utils.metrics import calculate_metrics


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_checkpoint_flexibly(weights_path, device):
    ckpt = torch.load(weights_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], ckpt
    return ckpt, {}


def merge_cfg_dict(section_name, cfg, ckpt):
    merged = dict(cfg.get(section_name, {}))
    if isinstance(ckpt, dict):
        merged.update(ckpt.get(f"{section_name}_cfg", {}))
    return merged


def resolve_data_cfg(cfg, ckpt):
    return merge_cfg_dict("data", cfg, ckpt)


def resolve_training_cfg(cfg, ckpt):
    return merge_cfg_dict("training", cfg, ckpt)


def resolve_model_cfg(cfg, ckpt):
    return merge_cfg_dict("model", cfg, ckpt)


def resolve_threshold(args, training_cfg, ckpt):
    if args.threshold is not None:
        return float(args.threshold)
    if args.threshold_source == "config":
        return float(training_cfg.get("threshold", 0.5))
    if args.threshold_source == "ckpt":
        return float(ckpt.get("window_threshold", training_cfg.get("threshold", 0.5)))
    raise ValueError(f"Unsupported threshold_source={args.threshold_source}")


def build_dataset(data_cfg, pos_fasta=None, neg_fasta=None):
    pos_path = pos_fasta or data_cfg["pos_fasta"]
    neg_path = neg_fasta or data_cfg["neg_fasta"]
    dataset = WindowedGIDataset(
        pos_fasta=pos_path,
        neg_fasta=neg_path,
        k=int(data_cfg.get("k", data_cfg.get("kmer_size", 4))),
        window_bp=int(data_cfg["window_bp"]),
        stride_bp=int(data_cfg["stride_bp"]),
        drop_last=bool(data_cfg.get("drop_last", True)),
        strict_atcg=bool(data_cfg.get("strict_atcg", False)),
        mge_window_tsv=data_cfg.get("mge_window_tsv", None),
        mge_default_zero=bool(data_cfg.get("mge_default_zero", True)),
    )
    return dataset, pos_path, neg_path


def build_model(model_cfg, dataset, device):
    return GIPredictor(
        vocab_size=dataset.vocab_size,
        bio_feature_dim=21,
        mge_feature_dim=dataset.mge_dim,
        d_model=int(model_cfg["d_model"]),
        nhead=int(model_cfg["nhead"]),
        num_layers=int(model_cfg["num_layers"]),
        dim_feedforward=int(model_cfg["dim_feedforward"]),
        dropout=float(model_cfg["dropout"]),
        pad_id=dataset.pad_id,
        max_len=int(model_cfg.get("max_len", 5000)),
        use_seq=bool(model_cfg.get("use_seq", True)),
        use_bio_feats=bool(model_cfg.get("use_bio_feats", True)),
        use_mge_feats=bool(model_cfg.get("use_mge_feats", True)),
        use_mge_branch=bool(model_cfg.get("use_mge_branch", True)),
        use_mge_gating=bool(model_cfg.get("use_mge_gating", True)),
        bio_fusion=model_cfg.get("bio_fusion", "film"),
        bio_hidden_dim=int(model_cfg.get("bio_hidden_dim", 64)),
        mge_hidden_dim=int(model_cfg.get("mge_hidden_dim", 64)),
        use_bio_norm=bool(model_cfg.get("use_bio_norm", True)),
        bio_mean=model_cfg.get("bio_mean", None),
        bio_std=model_cfg.get("bio_std", None),
        use_mge_norm=bool(model_cfg.get("use_mge_norm", True)),
        mge_mean=model_cfg.get("mge_mean", None),
        mge_std=model_cfg.get("mge_std", None),
        film_scale=float(model_cfg.get("film_scale", 0.30)),
        branch_importance_gate=bool(model_cfg.get("branch_importance_gate", False)),
        branch_gate_hidden_dim=int(model_cfg.get("branch_gate_hidden_dim", 64)),
        cross_attention_fusion=bool(model_cfg.get("cross_attention_fusion", False)),
        cross_attention_heads=model_cfg.get("cross_attention_heads", None),
        cross_attention_dropout=float(model_cfg.get("cross_attention_dropout", 0.1)),
    ).to(device)


def model_forward_by_flags(model, input_ids, attn, bio, mge):
    kwargs = {}
    if getattr(model, "use_seq", True):
        kwargs["input_ids"] = input_ids
        kwargs["attention_mask"] = attn
    if getattr(model, "use_bio_feats", True):
        kwargs["bio_feats"] = bio
    if getattr(model, "use_mge_feats", True):
        kwargs["mge_feats"] = mge
    return model(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained GI Predictor.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    parser.add_argument("--model_weights", type=str, default="checkpoints/best_gi_model.pth")
    parser.add_argument("--test_pos", type=str, default=None)
    parser.add_argument("--test_neg", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default="results/predictions.csv")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold_source", choices=["config", "ckpt"], default="ckpt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device_str = cfg.get("training", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"[*] Using device: {device}")

    state_dict, ckpt = load_checkpoint_flexibly(args.model_weights, device)
    data_cfg = resolve_data_cfg(cfg, ckpt)
    training_cfg = resolve_training_cfg(cfg, ckpt)
    model_cfg = resolve_model_cfg(cfg, ckpt)

    dataset, pos_path, neg_path = build_dataset(data_cfg, pos_fasta=args.test_pos, neg_fasta=args.test_neg)
    print(f"[*] Loading dataset from:\n  Pos: {pos_path}\n  Neg: {neg_path}")
    batch_size = int(training_cfg.get("batch_size", 64))
    num_workers = int(training_cfg.get("num_workers", 4))

    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_pad_with_feats(
            b,
            pad_id=dataset.pad_id,
            default_mge_dim=dataset.mge_dim,
        ),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(model_cfg, dataset, device)
    model.load_state_dict(state_dict)
    model.eval()

    threshold = resolve_threshold(args, training_cfg, ckpt)
    print(f"[*] Using window threshold: {threshold:.3f} (source={args.threshold_source})")

    use_amp = bool(training_cfg.get("use_amp", True)) and device.type == "cuda"
    all_scores = []
    all_labels = []
    results_data = []

    with torch.no_grad():
        sample_idx = 0
        for input_ids, attn, bio, mge, y in test_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge)

            probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()
            labels = y.cpu().numpy().tolist()
            all_scores.extend(probs)
            all_labels.extend(labels)

            for i, prob in enumerate(probs):
                seq_id, start, end, _, label = dataset.samples[sample_idx]
                results_data.append(
                    {
                        "seq_id": seq_id,
                        "start": int(start),
                        "end": int(end),
                        "true_label": int(label),
                        "pred_prob": float(prob),
                        "pred_label": int(prob >= threshold),
                    }
                )
                sample_idx += 1

    metrics = calculate_metrics(all_labels, all_scores, threshold=threshold)

    print("\n" + "=" * 40)
    print("Evaluation Metrics:")
    print("=" * 40)
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"F1 Score:    {metrics['f1']:.4f}")
    print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:      {metrics['pr_auc']:.4f}")
    print(f"MCC:         {metrics['mcc']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(
        f"Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, "
        f"TN={metrics['tn']}, FN={metrics['fn']}"
    )
    print("=" * 40)

    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(results_data).to_csv(args.out_csv, index=False)
    print(f"\n[*] Detailed predictions saved to: {args.out_csv}")


if __name__ == "__main__":
    main()
