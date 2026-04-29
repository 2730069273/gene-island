# scripts/evaluate.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import sys
import argparse
import yaml
import torch
import pandas as pd
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import WindowedGIDataset
from src.data.collate import collate_pad_with_feats
from src.utils.metrics import calculate_metrics
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained GI Predictor.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to config file")
    parser.add_argument("--model_weights", type=str, default="checkpoints/best_gi_model.pth", help="Path to saved model weights")
    parser.add_argument("--test_pos", type=str, default=None, help="Path to positive fasta for testing (overrides config)")
    parser.add_argument("--test_neg", type=str, default=None, help="Path to negative fasta for testing (overrides config)")
    parser.add_argument("--out_csv", type=str, default="results/predictions.csv", help="Where to save the prediction results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    training_cfg = cfg["training"]

    device_type = training_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)
    print(f"[*] Using device: {device}")

    pos_fasta = args.test_pos if args.test_pos else data_cfg["pos_fasta"]
    neg_fasta = args.test_neg if args.test_neg else data_cfg["neg_fasta"]
    mge_window_tsv = data_cfg.get("mge_window_tsv", None)

    print(f"[*] Loading dataset from:\n  Pos: {pos_fasta}\n  Neg: {neg_fasta}")

    dataset = WindowedGIDataset(
        pos_fasta=pos_fasta,
        neg_fasta=neg_fasta,
        k=data_cfg["kmer_size"],
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        strict_atcg=False,
        mge_window_tsv=mge_window_tsv,
        mge_default_zero=data_cfg.get("mge_default_zero", True),
        use_comp_feats=data_cfg.get("use_comp_feats", True),
        rckmer_k=data_cfg.get("rckmer_k", 5),
        use_zcurve_feats=data_cfg.get("use_zcurve_feats", True),
        composition_features=data_cfg.get("composition_features", None),
    )

    batch_size = training_cfg.get("batch_size", 64)
    num_workers = training_cfg.get("num_workers", 4)

    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_pad_with_feats(b, pad_id=dataset.pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print("[*] Initializing model...")
    model = build_model_from_cfg(cfg, dataset=dataset).to(device)

    print(f"[*] Loading weights from: {args.model_weights}")
    model.load_state_dict(torch.load(args.model_weights, map_location=device))
    model.eval()

    all_scores = []
    all_labels = []
    results_data = []
    use_amp = training_cfg.get("use_amp", True) and torch.cuda.is_available()

    print("[*] Starting evaluation...")
    with torch.no_grad():
        sample_idx = 0
        for input_ids, attn, bio, mge, comp, y in test_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            comp = comp.to(device, non_blocking=True)

            with torch.autocast(device_type=device_type, enabled=use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)

            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            labels = y.cpu().numpy().tolist()

            all_scores.extend(probs)
            all_labels.extend(labels)

            for i in range(len(probs)):
                seq_id, start, end, _, label = dataset.samples[sample_idx]
                results_data.append({
                    "seq_id": seq_id,
                    "start": start,
                    "end": end,
                    "true_label": int(label),
                    "pred_prob": probs[i],
                    "pred_label": 1 if probs[i] >= training_cfg.get("threshold", 0.5) else 0,
                })
                sample_idx += 1

    threshold = training_cfg.get("threshold", 0.5)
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
    print(f"Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")
    print("=" * 40)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df = pd.DataFrame(results_data)
    df.to_csv(args.out_csv, index=False)
    print(f"\n[*] Detailed predictions saved to: {args.out_csv}")


if __name__ == "__main__":
    main()
