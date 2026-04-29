# scripts/evaluate_model.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from src.data.dataset import GIDataset
from src.data.collate import collate_pad_with_feats
from src.models.transformer import GIPredictor
from src.utils.metrics import calculate_metrics
from src.utils.logger import setup_logger


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pos", required=True)
    parser.add_argument("--neg", required=True)
    parser.add_argument("--weights", default="checkpoints/best_gi_model.pth")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger("eval_model.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    max_tokens_cap = data_cfg.get("max_tokens_cap", 512)

    dataset = GIDataset(
        pos_fasta=args.pos,
        neg_fasta=args.neg,
        k=data_cfg["kmer_size"],
        strict_atcg=False,
        max_tokens_cap=max_tokens_cap,
        crop_mode="head",  # 评估固定策略，避免随机抖动
        seed=cfg["training"].get("seed", 42),
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        collate_fn=lambda b: collate_pad_with_feats(b, pad_id=0),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model_cfg = cfg["model"]
    model = GIPredictor(
        vocab_size=dataset.vocab_size,
        bio_feature_dim=21,
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        pad_id=0,
        max_len=5000,
    ).to(device)

    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    logger.info(f"Loaded weights: {args.weights}")

    all_scores, all_labels = [], []
    with torch.no_grad():
        for input_ids, attn, bio, y in loader:
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            bio = bio.to(device)
            y = y.to(device).float()

            logits = model(input_ids, attn, bio)
            probs = torch.sigmoid(logits)

            all_scores.extend(probs.detach().cpu().numpy().tolist())
            all_labels.extend(y.detach().cpu().numpy().tolist())

    metrics = calculate_metrics(all_labels, all_scores, threshold=args.threshold)

    logger.info("========== Metrics ==========")
    logger.info(f"N={len(all_labels)}")
    logger.info(f"Acc={metrics['accuracy']:.4f} Prec={metrics['precision']:.4f} Rec={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    logger.info(f"Spec={metrics['specificity']:.4f} MCC={metrics['mcc']:.4f}")
    logger.info(f"ROC-AUC={metrics['roc_auc']:.4f}" if metrics["roc_auc"] == metrics["roc_auc"] else "ROC-AUC=nan")
    logger.info(f"PR-AUC={metrics['pr_auc']:.4f}" if metrics["pr_auc"] == metrics["pr_auc"] else "PR-AUC=nan")
    logger.info(f"TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")


if __name__ == "__main__":
    main()