import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from scripts.evaluate import (
    build_dataset,
    build_model,
    calculate_metrics,
    collate_pad_with_feats,
    load_checkpoint_flexibly,
    load_config,
    model_forward_by_flags,
    resolve_data_cfg,
    resolve_model_cfg,
    resolve_threshold,
    resolve_training_cfg,
)

import torch
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description="Backward-compatible evaluator aligned with current checkpoint format.")
    parser.add_argument("--pos", required=True)
    parser.add_argument("--neg", required=True)
    parser.add_argument("--weights", default="checkpoints/best_gi_model.pth")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold_source", choices=["config", "ckpt"], default="ckpt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device_str = cfg.get("training", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    state_dict, ckpt = load_checkpoint_flexibly(args.weights, device)
    data_cfg = resolve_data_cfg(cfg, ckpt)
    training_cfg = resolve_training_cfg(cfg, ckpt)
    model_cfg = resolve_model_cfg(cfg, ckpt)
    threshold = resolve_threshold(args, training_cfg, ckpt)

    dataset, _, _ = build_dataset(data_cfg, pos_fasta=args.pos, neg_fasta=args.neg)
    loader = DataLoader(
        dataset,
        batch_size=int(training_cfg.get("batch_size", 64)),
        shuffle=False,
        collate_fn=lambda b: collate_pad_with_feats(
            b,
            pad_id=dataset.pad_id,
            default_mge_dim=dataset.mge_dim,
        ),
        num_workers=int(training_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(model_cfg, dataset, device)
    model.load_state_dict(state_dict)
    model.eval()

    use_amp = bool(training_cfg.get("use_amp", True)) and device.type == "cuda"
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for input_ids, attn, bio, mge, y in loader:
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            bio = bio.to(device)
            mge = mge.to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge)

            all_scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            all_labels.extend(y.detach().cpu().numpy().tolist())

    metrics = calculate_metrics(all_labels, all_scores, threshold=threshold)
    print(f"Acc={metrics['accuracy']:.4f} Prec={metrics['precision']:.4f} Rec={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    print(f"Spec={metrics['specificity']:.4f} MCC={metrics['mcc']:.4f}")
    print(f"ROC-AUC={metrics['roc_auc']:.4f}" if metrics["roc_auc"] == metrics["roc_auc"] else "ROC-AUC=nan")
    print(f"PR-AUC={metrics['pr_auc']:.4f}" if metrics["pr_auc"] == metrics["pr_auc"] else "PR-AUC=nan")
    print(f"TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}")


if __name__ == "__main__":
    main()
