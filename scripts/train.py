# scripts/train.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import os as _os
import sys
import math
import time
from functools import partial
sys.path.append(_os.path.dirname(_os.path.dirname(__file__)))

import argparse
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from src.data.dataset import WindowedGIDataset, compute_bio_feats
from src.data.benchmark_dataset import BenchmarkWindowDataset
from src.data.collate import collate_pad_with_feats
from src.models.transformer import GIPredictor
from src.utils.data_split import count_group_labels, stratified_group_split_indices
from src.utils.losses import BinaryFocalLoss
from src.utils.metrics import calculate_metrics
from src.utils.logger import setup_logger


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(project_root, path_value):
    if path_value is None:
        return None
    if os.path.isabs(path_value):
        return path_value
    return os.path.abspath(os.path.join(project_root, path_value))


def count_labels_from_indices(samples, indices):
    ys = np.asarray([int(samples[i][-1]) for i in indices], dtype=int)
    n_pos = int((ys == 1).sum())
    n_neg = int((ys == 0).sum())
    return n_pos, n_neg


def count_seq_labels(samples, seq_ids):
    seq_label = {}
    for s in samples:
        sid = s[0]
        lab = int(s[-1])
        if sid not in seq_label:
            seq_label[sid] = lab

    pos = sum(1 for sid in seq_ids if seq_label[sid] == 1)
    neg = sum(1 for sid in seq_ids if seq_label[sid] == 0)
    return pos, neg


def count_all_seq_labels(samples):
    seq_ids = {s[0] for s in samples}
    return count_seq_labels(samples, seq_ids)


def count_benchmark_labels(dataset):
    labels = np.asarray([int(m["label"]) for m in dataset.meta], dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    return n_pos, n_neg


def count_benchmark_parent_labels(dataset):
    parent_to_label = {}
    for meta in dataset.meta:
        parent_to_label[meta["parent_id"]] = int(meta["label"])

    n_pos = sum(1 for y in parent_to_label.values() if y == 1)
    n_neg = sum(1 for y in parent_to_label.values() if y == 0)
    return n_pos, n_neg


def build_pos_weight(samples, train_indices):
    ys = np.asarray([int(samples[i][-1]) for i in train_indices], dtype=int)
    n_pos = max(1, int((ys == 1).sum()))
    n_neg = max(1, int((ys == 0).sum()))
    return float(n_neg / n_pos), n_pos, n_neg


def compute_train_bio_stats(samples, train_indices, logger=None):
    """
    只用训练集窗口计算 21维 bio 特征的 mean/std
    samples: (seq_id, start, end, window_seq, label)
    """
    xs = []
    total = len(train_indices)
    log_every = max(1, total // 5) if total else 1

    for n_done, i in enumerate(train_indices, start=1):
        window_seq = samples[i][3]
        x = compute_bio_feats(window_seq).numpy()
        xs.append(x)

        if logger and (n_done == 1 or n_done % log_every == 0 or n_done == total):
            logger.info(
                f"bio stats progress {n_done}/{total} "
                f"({100.0 * n_done / max(1, total):.1f}%)"
            )

    xs = np.stack(xs, axis=0).astype(np.float32)
    mean = xs.mean(axis=0).astype(np.float32)
    std = xs.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def metric_value(best_by, metrics, val_loss):
    if best_by == "val_loss":
        return -val_loss
    elif best_by == "pr_auc":
        v = metrics["pr_auc"]
        return v if not math.isnan(v) else -float("inf")
    else:
        v = metrics["roc_auc"]
        return v if not math.isnan(v) else -float("inf")


def model_forward_by_flags(model, input_ids, attn, bio, mge, comp):
    kwargs = {}

    if getattr(model, "use_seq", True):
        kwargs["input_ids"] = input_ids
        kwargs["attention_mask"] = attn

    if getattr(model, "use_bio_feats", True):
        kwargs["bio_feats"] = bio

    if getattr(model, "use_mge_feats", True):
        kwargs["mge_feats"] = mge

    if getattr(model, "use_comp_feats", False):
        kwargs["comp_feats"] = comp

    return model(**kwargs)


def build_training_checkpoint(
    epoch,
    model,
    optimizer,
    scaler,
    best_score,
    best_epoch,
    patience_counter,
    config_path,
):
    return {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "patience_counter": int(patience_counter),
        "config_path": os.path.abspath(config_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to a training checkpoint created by this script.",
    )
    args = parser.parse_args()

    project_root = _os.path.dirname(_os.path.dirname(__file__))
    cfg = load_config(args.config)
    training_cfg = cfg["training"]

    training_cfg["log_file"] = resolve_project_path(project_root, training_cfg["log_file"])
    training_cfg["save_dir"] = resolve_project_path(project_root, training_cfg["save_dir"])
    logger = setup_logger(
        training_cfg["log_file"],
        file_mode=training_cfg.get("log_mode", "w"),
    )

    seed = cfg["training"].get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device_type = cfg["training"].get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)
    logger.info(f"device={device} seed={seed}")
    logger.info(f"log_file={training_cfg['log_file']}")
    logger.info(f"save_dir={training_cfg['save_dir']}")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    mge_window_tsv = resolve_project_path(project_root, data_cfg.get("mge_window_tsv", None))
    mge_default_zero = data_cfg.get("mge_default_zero", True)
    val_fasta = resolve_project_path(project_root, data_cfg.get("val_fasta", None))
    val_mge_tsv = resolve_project_path(project_root, data_cfg.get("val_mge_tsv", None))

    train_dataset = WindowedGIDataset(
        pos_fasta=data_cfg["pos_fasta"],
        neg_fasta=data_cfg["neg_fasta"],
        k=data_cfg.get("k", data_cfg.get("kmer_size", 4)),
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        strict_atcg=data_cfg.get("strict_atcg", False),
        mge_window_tsv=mge_window_tsv,
        mge_default_zero=mge_default_zero,

        use_comp_feats=data_cfg.get("use_comp_feats", True),
        rckmer_k=data_cfg.get("rckmer_k", 5),
        use_zcurve_feats=data_cfg.get("use_zcurve_feats", True),
        composition_features=data_cfg.get("composition_features", None),
    )

    if val_fasta:
        tr_idx = list(range(len(train_dataset.samples)))
        train_set = train_dataset
        val_set = BenchmarkWindowDataset(
            fasta_path=val_fasta,
            kmer_size=data_cfg.get("kmer_size", data_cfg.get("k", 4)),
            window_bp=data_cfg["window_bp"],
            stride_bp=data_cfg["stride_bp"],
            drop_last=data_cfg.get("drop_last", True),
            vocab=train_dataset.vocab,
            mge_feature_dim=train_dataset.mge_dim,
            mge_tsv=val_mge_tsv,
            mge_default_zero=data_cfg.get("val_mge_default_zero", mge_default_zero),
            use_comp_feats=data_cfg.get("use_comp_feats", True),
            rckmer_k=data_cfg.get("rckmer_k", 5),
            use_zcurve_feats=data_cfg.get("use_zcurve_feats", True),
            composition_features=data_cfg.get("composition_features", None),
        )
        val_mode = "external_labeled_fasta"
    else:
        sample_group_ids = getattr(train_dataset, "sample_group_ids", None)
        tr_idx, va_idx, tr_group_ids, va_group_ids = stratified_group_split_indices(
            train_dataset.samples,
            group_keys=sample_group_ids,
            train_ratio=training_cfg.get("train_ratio", 0.8),
            seed=seed,
        )

        train_set = Subset(train_dataset, tr_idx)
        val_set = Subset(train_dataset, va_idx)
        val_mode = "internal_group_split"
        tr_seq_ids = {train_dataset.samples[i][0] for i in tr_idx}
        va_seq_ids = {train_dataset.samples[i][0] for i in va_idx}

    batch_size = training_cfg["batch_size"]
    num_workers = training_cfg.get("num_workers", 4)

    collate_func = partial(collate_pad_with_feats, pad_id=train_dataset.pad_id)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_func,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_func,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(f"validation_mode={val_mode}")
    if val_mode == "external_labeled_fasta":
        tr_win_pos, tr_win_neg = count_labels_from_indices(train_dataset.samples, tr_idx)
        tr_seq_pos, tr_seq_neg = count_all_seq_labels(train_dataset.samples)
        va_win_pos, va_win_neg = count_benchmark_labels(val_set)
        va_seq_pos, va_seq_neg = count_benchmark_parent_labels(val_set)
        logger.info(
            f"train windows: n={len(train_set)} (pos={tr_win_pos}, neg={tr_win_neg}) batch={batch_size}"
        )
        logger.info(
            f"train seqs: n={len({s[0] for s in train_dataset.samples})} "
            f"(pos={tr_seq_pos}, neg={tr_seq_neg})"
        )
        logger.info(
            f"external val fasta={val_fasta} "
            f"windows={len(val_set)} (pos={va_win_pos}, neg={va_win_neg})"
        )
        logger.info(
            f"external val regions={len({m['parent_id'] for m in val_set.meta})} "
            f"(pos={va_seq_pos}, neg={va_seq_neg})"
        )
        logger.info(
            f"train_mge_window_tsv={mge_window_tsv} val_mge_tsv={val_mge_tsv} "
            f"mge_dim={train_dataset.mge_dim} comp_dim={getattr(train_dataset, 'comp_dim', 0)}"
        )
    else:
        tr_win_pos, tr_win_neg = count_labels_from_indices(train_dataset.samples, tr_idx)
        tr_group_pos, tr_group_neg = count_group_labels(
            train_dataset.samples,
            getattr(train_dataset, "sample_group_ids", None),
            tr_group_ids,
        )
        va_group_pos, va_group_neg = count_group_labels(
            train_dataset.samples,
            getattr(train_dataset, "sample_group_ids", None),
            va_group_ids,
        )
        tr_seq_pos, tr_seq_neg = count_seq_labels(train_dataset.samples, tr_seq_ids)
        va_win_pos, va_win_neg = count_labels_from_indices(train_dataset.samples, va_idx)
        va_seq_pos, va_seq_neg = count_seq_labels(train_dataset.samples, va_seq_ids)
        logger.info(
            f"split groups: train={len(tr_group_ids)} (pos={tr_group_pos}, neg={tr_group_neg}) "
            f"val={len(va_group_ids)} (pos={va_group_pos}, neg={va_group_neg})"
        )
        logger.info(
            f"split windows: train={len(train_set)} (pos={tr_win_pos}, neg={tr_win_neg}) "
            f"val={len(val_set)} (pos={va_win_pos}, neg={va_win_neg}) batch={batch_size}"
        )
        logger.info(
            f"split seq_ids: train={len(tr_seq_ids)} (pos={tr_seq_pos}, neg={tr_seq_neg}) "
            f"val={len(va_seq_ids)} (pos={va_seq_pos}, neg={va_seq_neg})"
        )
        logger.info(
            f"mge_window_tsv={mge_window_tsv} "
            f"mge_dim={train_dataset.mge_dim} comp_dim={getattr(train_dataset, 'comp_dim', 0)}"
        )

    use_seq = model_cfg.get("use_seq", True)
    use_bio_feats = model_cfg.get("use_bio_feats", True)
    use_mge_feats = model_cfg.get("use_mge_feats", True)
    use_comp_feats = model_cfg.get("use_comp_feats", False)

    use_mge_branch = model_cfg.get("use_mge_branch", True)
    use_mge_gating = model_cfg.get("use_mge_gating", True)

    bio_fusion = model_cfg.get("bio_fusion", "film")
    comp_fusion = model_cfg.get("comp_fusion", "concat")
    use_comp_feature_branches = model_cfg.get("use_comp_feature_branches", False)
    use_bio_norm = model_cfg.get("use_bio_norm", True)
    bio_hidden_dim = model_cfg.get("bio_hidden_dim", 64)
    mge_hidden_dim = model_cfg.get("mge_hidden_dim", 64)
    comp_hidden_dim = model_cfg.get("comp_hidden_dim", 128)
    film_scale = model_cfg.get("film_scale", 0.30)

    logger.info(
        f"model flags | use_seq={use_seq} "
        f"use_bio_feats={use_bio_feats} "
        f"use_mge_feats={use_mge_feats} "
        f"use_comp_feats={use_comp_feats} "
        f"use_mge_branch={use_mge_branch} "
        f"use_mge_gating={use_mge_gating} "
        f"bio_fusion={bio_fusion} "
        f"comp_fusion={comp_fusion} "
        f"use_comp_feature_branches={use_comp_feature_branches} "
        f"use_bio_norm={use_bio_norm}"
    )
    if use_comp_feature_branches:
        logger.info(f"comp_feature_groups={getattr(train_dataset, 'comp_feature_groups', [])}")
        logger.info(f"comp_feature_branches={model_cfg.get('comp_feature_branches', {})}")

    bio_mean = None
    bio_std = None
    if use_bio_feats and use_bio_norm:
        logger.info("Computing train-set bio feature mean/std ...")
        bio_mean, bio_std = compute_train_bio_stats(train_dataset.samples, tr_idx, logger=logger)
        logger.info(
            f"bio stats ready | mean[:5]={np.round(bio_mean[:5], 4).tolist()} "
            f"std[:5]={np.round(bio_std[:5], 4).tolist()}"
        )

    model = GIPredictor(
        vocab_size=train_dataset.vocab_size,
        bio_feature_dim=21,
        mge_feature_dim=8,
        comp_feature_dim=getattr(train_dataset, "comp_dim", 0),
        comp_feature_groups=(
            getattr(train_dataset, "comp_feature_groups", None)
            if use_comp_feature_branches else None
        ),
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        pad_id=train_dataset.pad_id,
        max_len=model_cfg.get("max_len", 5000),

        use_seq=use_seq,
        use_bio_feats=use_bio_feats,
        use_mge_feats=use_mge_feats,
        use_comp_feats=use_comp_feats,

        use_mge_branch=use_mge_branch,
        use_mge_gating=use_mge_gating,

        bio_fusion=bio_fusion,
        comp_fusion=comp_fusion,
        bio_hidden_dim=bio_hidden_dim,
        mge_hidden_dim=mge_hidden_dim,
        comp_hidden_dim=comp_hidden_dim,
        comp_feature_branch_cfg=model_cfg.get("comp_feature_branches", None),
        use_bio_norm=use_bio_norm,
        bio_mean=bio_mean,
        bio_std=bio_std,
        film_scale=film_scale,
    ).to(device)

    loss_name = str(training_cfg.get("loss_name", "bce")).lower()
    focal_gamma = float(training_cfg.get("focal_gamma", 2.0))
    focal_alpha = training_cfg.get("focal_alpha", None)
    if focal_alpha is not None:
        focal_alpha = float(focal_alpha)

    use_pos_weight = training_cfg.get("use_pos_weight", True)
    pos_weight = None
    if use_pos_weight:
        pos_weight_value, n_pos, n_neg = build_pos_weight(train_dataset.samples, tr_idx)
        pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        logger.info(f"use_pos_weight=True pos_weight={pos_weight_value:.4f} (neg={n_neg}, pos={n_pos})")
    else:
        logger.info("use_pos_weight=False")

    if loss_name == "bce":
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        logger.info("loss_name=bce")
    elif loss_name == "focal":
        criterion = BinaryFocalLoss(
            gamma=focal_gamma,
            alpha=focal_alpha,
            pos_weight=pos_weight,
            reduction="mean",
        )
        logger.info(
            f"loss_name=focal focal_gamma={focal_gamma:.4f} "
            f"focal_alpha={'none' if focal_alpha is None else f'{focal_alpha:.4f}'}"
        )
    else:
        raise ValueError(f"Unsupported loss_name: {loss_name}")

    weight_decay = training_cfg.get("weight_decay", 1e-4)
    no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            'weight_decay': weight_decay
        },
        {
            'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0
        }
    ]

    optimizer = optim.AdamW(
        optimizer_grouped_parameters,
        lr=training_cfg["learning_rate"],
    )

    use_amp = training_cfg.get("use_amp", True) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler(device_type) if use_amp else None
    logger.info(f"use_amp={use_amp}")

    save_dir = training_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "best_gi_model.pth")
    best_resume_path = os.path.join(save_dir, "best_training_state.pt")
    last_resume_path = os.path.join(save_dir, "last_training_state.pt")
    logger.info(
        f"checkpoint files | best_weights={save_path} "
        f"| best_resume={best_resume_path} "
        f"| last_resume={last_resume_path}"
    )

    best_by = training_cfg.get("best_by", "pr_auc")
    threshold = training_cfg.get("threshold", 0.5)
    grad_clip = training_cfg.get("grad_clip", 1.0)
    epochs = training_cfg["epochs"]
    early_stop_patience = training_cfg.get("early_stop_patience", 15)
    log_train_batches = training_cfg.get("log_train_batches", True)
    log_every_batches = training_cfg.get("log_every_batches")
    if log_train_batches:
        if log_every_batches is None:
            log_every_batches = max(1, len(train_loader) // 5)
        else:
            log_every_batches = max(1, int(log_every_batches))

        logger.info(
            f"epoch logging | train_batches={len(train_loader)} "
            f"val_batches={len(val_loader)} "
            f"log_train_batches={log_train_batches} "
            f"log_every_batches={log_every_batches}"
        )
    else:
        logger.info(
            f"epoch logging | train_batches={len(train_loader)} "
            f"val_batches={len(val_loader)} "
            f"log_train_batches={log_train_batches}"
        )

    best_score = -float("inf")
    best_epoch = 0
    patience_counter = 0
    start_epoch = 1

    if args.resume:
        resume_path = resolve_project_path(project_root, args.resume)
        logger.info(f"resume checkpoint requested: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location=device)

        if isinstance(resume_ckpt, dict) and "model_state_dict" in resume_ckpt:
            model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)

            if "optimizer_state_dict" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if scaler is not None and resume_ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])

            best_score = float(resume_ckpt.get("best_score", best_score))
            best_epoch = int(resume_ckpt.get("best_epoch", best_epoch))
            patience_counter = int(resume_ckpt.get("patience_counter", patience_counter))
            start_epoch = int(resume_ckpt.get("epoch", 0)) + 1

            logger.info(
                f"Resumed full training state from epoch {start_epoch - 1} "
                f"(best_epoch={best_epoch}, patience={patience_counter})"
            )
        else:
            model.load_state_dict(resume_ckpt, strict=True)
            logger.info(
                "Loaded model weights from resume path, but no optimizer/scaler state was found. "
                "Training will continue from epoch 1 with a fresh optimizer."
            )

    if start_epoch > epochs:
        logger.info(
            f"Resume checkpoint is already at epoch {start_epoch - 1}, "
            f"which is beyond configured epochs={epochs}. Nothing to do."
        )
        return

    for ep in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        model.train()
        tr_loss = 0.0
        logger.info(f"Start Epoch {ep}/{epochs}")

        for batch_idx, (input_ids, attn, bio, mge, comp, y) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            comp = comp.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device_type, enabled=use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
                loss = criterion(logits, y)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            tr_loss += loss.item()

            if log_train_batches and (
                batch_idx == 1
                or batch_idx % log_every_batches == 0
                or batch_idx == len(train_loader)
            ):
                logger.info(
                    f"   train {batch_idx}/{len(train_loader)} "
                    f"({100.0 * batch_idx / max(1, len(train_loader)):.1f}%) "
                    f"| avg_loss {tr_loss / batch_idx:.4f} "
                    f"| elapsed {(time.time() - epoch_start) / 60.0:.1f}m"
                )

        tr_loss /= max(1, len(train_loader))
        logger.info(
            f"Epoch {ep}/{epochs} train phase done | avg_loss {tr_loss:.4f} "
            f"| elapsed {(time.time() - epoch_start) / 60.0:.1f}m | starting validation"
        )

        model.eval()
        va_loss = 0.0
        all_scores = []
        all_labels = []

        with torch.no_grad():
            for input_ids, attn, bio, mge, comp, y in val_loader:
                input_ids = input_ids.to(device, non_blocking=True)
                attn = attn.to(device, non_blocking=True)
                bio = bio.to(device, non_blocking=True)
                mge = mge.to(device, non_blocking=True)
                comp = comp.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).float()

                with torch.autocast(device_type=device_type, enabled=use_amp):
                    logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
                    loss = criterion(logits, y)

                va_loss += loss.item()
                probs = torch.sigmoid(logits)
                all_scores.extend(probs.detach().cpu().numpy().tolist())
                all_labels.extend(y.detach().cpu().numpy().tolist())

        va_loss /= max(1, len(val_loader))
        metrics = calculate_metrics(all_labels, all_scores, threshold=threshold)

        roc_auc = metrics["roc_auc"]
        pr_auc = metrics["pr_auc"]
        cur_score = metric_value(best_by, metrics, va_loss)

        logger.info(
            f"Epoch {ep}/{epochs} | TrainLoss {tr_loss:.4f} | ValLoss {va_loss:.4f} "
            f"| Acc {metrics['accuracy']:.4f} "
            f"| Prec {metrics['precision']:.4f} "
            f"| Recall {metrics['recall']:.4f} "
            f"| F1 {metrics['f1']:.4f} "
            f"| MCC {metrics['mcc']:.4f} "
            f"| ROC-AUC {'nan' if math.isnan(roc_auc) else f'{roc_auc:.4f}'} "
            f"| PR-AUC {'nan' if math.isnan(pr_auc) else f'{pr_auc:.4f}'} "
            f"| epoch_time {(time.time() - epoch_start) / 60.0:.1f}m"
        )

        logger.info(
            f"   Spec {metrics['specificity']:.4f} "
            f"| TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']}"
        )

        improved = cur_score > best_score

        if improved:
            best_score = cur_score
            best_epoch = ep
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            torch.save(
                build_training_checkpoint(
                    ep,
                    model,
                    optimizer,
                    scaler,
                    best_score,
                    best_epoch,
                    patience_counter,
                    args.config,
                ),
                best_resume_path,
            )
            logger.info(f"--> Saved best model to {save_path} (best_by={best_by}, epoch={ep})")
        else:
            patience_counter += 1
            logger.info(
                f"   no improvement | best_epoch={best_epoch} "
                f"| patience={patience_counter}/{early_stop_patience}"
            )

        torch.save(
            build_training_checkpoint(
                ep,
                model,
                optimizer,
                scaler,
                best_score,
                best_epoch,
                patience_counter,
                args.config,
            ),
            last_resume_path,
        )

        if patience_counter >= early_stop_patience:
            logger.info(
                f"Early stopping triggered at epoch {ep}. "
                f"Best epoch={best_epoch}, best_by={best_by}"
            )
            break

    logger.info("Training done.")


if __name__ == "__main__":
    main()
