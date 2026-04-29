# scripts/evaluate.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import sys
import argparse
import yaml
import torch
import pandas as pd
from torch.utils.data import DataLoader

# 确保能找到 src 模块
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import WindowedGIDataset
from src.data.collate import collate_pad_with_feats
from src.models.transformer import GIPredictor
from src.utils.metrics import calculate_metrics

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_state_dict_with_warnings(model, state_dict):
    model_state = model.state_dict()
    filtered_state_dict = {}
    skipped_keys = []
    for key, value in state_dict.items():
        if key not in model_state:
            continue
        if model_state[key].shape != value.shape:
            skipped_keys.append(
                f"{key}: checkpoint{tuple(value.shape)} != model{tuple(model_state[key].shape)}"
            )
            continue
        filtered_state_dict[key] = value

    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
    if skipped_keys:
        print(f"[WARN] Skipped incompatible checkpoint keys ({len(skipped_keys)}): {skipped_keys}")
    if missing_keys:
        print(f"[WARN] Missing checkpoint keys ({len(missing_keys)}): {missing_keys}")
    if unexpected_keys:
        print(f"[WARN] Unexpected checkpoint keys ({len(unexpected_keys)}): {unexpected_keys}")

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
    model_cfg = cfg["model"]
    training_cfg = cfg["training"]

    device_type = training_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)
    print(f"[*] Using device: {device}")

    # 1. 准备数据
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
    )

    batch_size = training_cfg.get("batch_size", 64)
    num_workers = training_cfg.get("num_workers", 4)
    
    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # 评估时不需要 shuffle，保证输出顺序对应
        collate_fn=lambda b: collate_pad_with_feats(b, pad_id=dataset.pad_id, default_mge_dim=dataset.mge_dim),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # 2. 初始化模型并加载权重
    print("[*] Initializing model...")
    model = GIPredictor(
        vocab_size=dataset.vocab_size,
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
        seq_pooling=model_cfg.get("seq_pooling", "mean_max"),
        bio_fusion=model_cfg.get("bio_fusion", "film"),
        bio_hidden_dim=model_cfg.get("bio_hidden_dim", 64),
        mge_hidden_dim=model_cfg.get("mge_hidden_dim", 64),
        use_bio_norm=model_cfg.get("use_bio_norm", True),
        use_mge_norm=model_cfg.get("use_mge_norm", True),
        film_scale=model_cfg.get("film_scale", 0.30),
    ).to(device)

    print(f"[*] Loading weights from: {args.model_weights}")
    state_dict = torch.load(args.model_weights, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    load_state_dict_with_warnings(model, state_dict)
    model.eval()

    # 3. 评估循环
    all_scores = []
    all_labels = []
    results_data = []

    use_amp = training_cfg.get("use_amp", True) and torch.cuda.is_available()
    
    print("[*] Starting evaluation...")
    with torch.no_grad():
        # dataset.samples 保存了元数据: (seq_id, start, end, window_seq, label)
        sample_idx = 0
        for input_ids, attn, bio, mge, y in test_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            
            with torch.autocast(device_type=device_type, enabled=use_amp):
                logits = model(input_ids, attn, bio, mge)
                
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            labels = y.cpu().numpy().tolist()
            
            all_scores.extend(probs)
            all_labels.extend(labels)
            
            # 记录详细预测结果
            for i in range(len(probs)):
                # 获取原始元数据
                seq_id, start, end, _, label = dataset.samples[sample_idx]
                results_data.append({
                    "seq_id": seq_id,
                    "start": start,
                    "end": end,
                    "true_label": int(label),
                    "pred_prob": probs[i],
                    "pred_label": 1 if probs[i] >= training_cfg.get("threshold", 0.5) else 0
                })
                sample_idx += 1

    # 4. 计算最终指标
    threshold = training_cfg.get("threshold", 0.5)
    metrics = calculate_metrics(all_labels, all_scores, threshold=threshold)
    
    print("\n" + "="*40)
    print("🎯 Evaluation Metrics:")
    print("="*40)
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"F1 Score:    {metrics['f1']:.4f}")
    print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:      {metrics['pr_auc']:.4f}")
    print(f"MCC:         {metrics['mcc']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")
    print("="*40)

    # 5. 保存预测结果到文件
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df = pd.DataFrame(results_data)
    df.to_csv(args.out_csv, index=False)
    print(f"\n[*] Detailed predictions saved to: {args.out_csv}")

if __name__ == "__main__":
    main()
