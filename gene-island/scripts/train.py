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
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from src.data.dataset import WindowedGIDataset, compute_bio_feats
from src.data.collate import collate_pad_with_feats
from src.models.transformer import GIPredictor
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


def stratified_group_split_indices(samples, train_ratio=0.8, seed=42):
    rng = np.random.default_rng(seed)
    seq_to_indices = {}
    seq_to_label = {}
    for i, s in enumerate(samples):
        seq_id = s[0]
        label = int(s[-1])
        seq_to_indices.setdefault(seq_id, []).append(i)
        seq_to_label[seq_id] = label
    pos_seq_ids = [sid for sid, lab in seq_to_label.items() if lab == 1]
    neg_seq_ids = [sid for sid, lab in seq_to_label.items() if lab == 0]
    rng.shuffle(pos_seq_ids)
    rng.shuffle(neg_seq_ids)
    pos_tr = int(len(pos_seq_ids) * train_ratio)
    neg_tr = int(len(neg_seq_ids) * train_ratio)
    train_seq_ids = set(pos_seq_ids[:pos_tr] + neg_seq_ids[:neg_tr])
    val_seq_ids = set(pos_seq_ids[pos_tr:] + neg_seq_ids[neg_tr:])
    train_idx, val_idx = [], []
    for sid, idxs in seq_to_indices.items():
        if sid in train_seq_ids:
            train_idx.extend(idxs)
        elif sid in val_seq_ids:
            val_idx.extend(idxs)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx, train_seq_ids, val_seq_ids


def count_labels_from_indices(samples, indices):
    ys = np.asarray([int(samples[i][-1]) for i in indices], dtype=int)
    return int((ys == 1).sum()), int((ys == 0).sum())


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
    return int((labels == 1).sum()), int((labels == 0).sum())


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
    xs = []
    total = len(train_indices)
    log_every = max(1, total // 5) if total else 1
    for n_done, i in enumerate(train_indices, start=1):
        window_seq = samples[i][3]
        x = compute_bio_feats(window_seq).numpy()
        xs.append(x)
        if logger and (n_done == 1 or n_done % log_every == 0 or n_done == total):
            logger.info(f"bio stats progress {n_done}/{total} ({100.0*n_done/total:.1f}%)")
    xs = np.stack(xs, axis=0).astype(np.float32)
    mean = xs.mean(axis=0).astype(np.float32)
    std = xs.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def compute_train_mge_stats(samples, train_indices, dataset, logger=None):
    xs = []
    total = len(train_indices)
    log_every = max(1, total // 5) if total else 1
    for n_done, i in enumerate(train_indices, start=1):
        seq_id, start, end, _, _ = samples[i]
        key = f"{seq_id}:{start}-{end}"
        feats = dataset.mge_feature_dict.get(key)
        if feats is None:
            feats = np.zeros(dataset.mge_dim, dtype=np.float32)
        xs.append(feats)
        if logger and (n_done == 1 or n_done % log_every == 0 or n_done == total):
            logger.info(f"mge stats progress {n_done}/{total} ({100.0*n_done/total:.1f}%)")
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


def focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, pos_weight=None):
    prob = torch.sigmoid(logits)
    ce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction='none', pos_weight=pos_weight
    )
    p_t = prob * targets + (1 - prob) * (1 - targets)
    focal_weight = (1 - p_t) ** gamma
    loss = focal_weight * ce_loss
    if pos_weight is None and alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.mean()


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """
    Cosine learning rate scheduler with linear warmup.
    """
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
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

    pos_fasta = resolve_project_path(project_root, data_cfg["pos_fasta"])
    neg_fasta = resolve_project_path(project_root, data_cfg["neg_fasta"])
    mge_window_tsv = resolve_project_path(project_root, data_cfg.get("mge_window_tsv", None))
    mge_default_zero = data_cfg.get("mge_default_zero", True)
    val_fasta = resolve_project_path(project_root, data_cfg.get("val_fasta", None))
    val_mge_tsv = resolve_project_path(project_root, data_cfg.get("val_mge_tsv", None))
    aug_revcomp = data_cfg.get("aug_revcomp", False)

    train_dataset = WindowedGIDataset(
        pos_fasta=pos_fasta,
        neg_fasta=neg_fasta,
        k=data_cfg.get("k", data_cfg.get("kmer_size", 4)),
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        strict_atcg=data_cfg.get("strict_atcg", False),
        mge_window_tsv=mge_window_tsv,
        mge_default_zero=mge_default_zero,
        aug_revcomp=aug_revcomp,
        cache_bio_feats=True,
    )

    # External validation set
    if val_fasta:
        try:
            from src.data.benchmark_dataset import BenchmarkWindowDataset
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "val_fasta is set, but src.data.benchmark_dataset is unavailable."
            ) from exc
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
        )
        val_mode = "external_labeled_fasta"
    else:
        tr_idx, va_idx, tr_seq_ids, va_seq_ids = stratified_group_split_indices(
            train_dataset.samples,
            train_ratio=training_cfg.get("train_ratio", 0.8),
            seed=seed,
        )
        train_set = Subset(train_dataset, tr_idx)
        val_set = Subset(train_dataset, va_idx)
        val_mode = "internal_group_split"

    batch_size = training_cfg["batch_size"]
    num_workers = training_cfg.get("num_workers", 4)

    collate_func = partial(
        collate_pad_with_feats,
        pad_id=train_dataset.pad_id,
        default_mge_dim=getattr(train_dataset, "mge_dim", 0),
    )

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
        logger.info(f"train windows: n={len(train_set)} (pos={tr_win_pos}, neg={tr_win_neg}) batch={batch_size}")
        logger.info(f"train seqs: n={len({s[0] for s in train_dataset.samples})} (pos={tr_seq_pos}, neg={tr_seq_neg})")
        logger.info(f"external val fasta={val_fasta} windows={len(val_set)} (pos={va_win_pos}, neg={va_win_neg})")
    else:
        tr_win_pos, tr_win_neg = count_labels_from_indices(train_dataset.samples, tr_idx)
        tr_seq_pos, tr_seq_neg = count_seq_labels(train_dataset.samples, tr_seq_ids)
        va_win_pos, va_win_neg = count_labels_from_indices(train_dataset.samples, va_idx)
        va_seq_pos, va_seq_neg = count_seq_labels(train_dataset.samples, va_seq_ids)
        logger.info(f"split windows: train={len(train_set)} (pos={tr_win_pos}, neg={tr_win_neg}) val={len(val_set)} (pos={va_win_pos}, neg={va_win_neg}) batch={batch_size}")
        logger.info(f"split seqs: train={len(tr_seq_ids)} (pos={tr_seq_pos}, neg={tr_seq_neg}) val={len(va_seq_ids)} (pos={va_seq_pos}, neg={va_seq_neg})")
        logger.info(f"mge_window_tsv={mge_window_tsv} mge_dim={train_dataset.mge_dim}")

    use_seq = model_cfg.get("use_seq", True)
    use_bio_feats = model_cfg.get("use_bio_feats", True)
    use_mge_feats = model_cfg.get("use_mge_feats", True)
    mge_feature_dim = int(getattr(train_dataset, "mge_dim", 0))
    if use_mge_feats and mge_feature_dim <= 0:
        logger.warning("use_mge_feats=True but no MGE feature columns; disabling MGE branch.")
        use_mge_feats = False

    use_mge_branch = model_cfg.get("use_mge_branch", True)
    use_mge_gating = model_cfg.get("use_mge_gating", True)
    bio_fusion = model_cfg.get("bio_fusion", "film")
    use_bio_norm = model_cfg.get("use_bio_norm", True)
    bio_hidden_dim = model_cfg.get("bio_hidden_dim", 64)
    mge_hidden_dim = model_cfg.get("mge_hidden_dim", 64)
    film_scale = model_cfg.get("film_scale", 0.30)
    use_mge_norm = model_cfg.get("use_mge_norm", False)
    seq_pooling = model_cfg.get("seq_pooling", "mean")
    use_cross_attn = model_cfg.get("use_cross_attn", False)
    cross_attn_context_dim = model_cfg.get("cross_attn_context_dim", 128)

    logger.info(f"model flags | use_seq={use_seq} use_bio_feats={use_bio_feats} use_mge_feats={use_mge_feats} use_mge_branch={use_mge_branch} use_mge_gating={use_mge_gating} bio_fusion={bio_fusion} use_bio_norm={use_bio_norm} use_mge_norm={use_mge_norm} seq_pooling={seq_pooling}")
    logger.info(f"use_cross_attn={use_cross_attn} cross_attn_context_dim={cross_attn_context_dim} aug_revcomp={aug_revcomp}")

    # Compute bio stats
    bio_mean = None
    bio_std = None
    if use_bio_feats and use_bio_norm:
        logger.info("Computing train-set bio feature mean/std ...")
        bio_mean, bio_std = compute_train_bio_stats(train_dataset.samples, tr_idx, logger=logger)
        logger.info(f"bio stats ready | mean[:5]={np.round(bio_mean[:5], 4).tolist()} std[:5]={np.round(bio_std[:5], 4).tolist()}")

    # Compute MGE stats
    mge_mean = None
    mge_std = None
    if use_mge_feats and use_mge_norm:
        logger.info("Computing train-set MGE feature mean/std ...")
        mge_mean, mge_std = compute_train_mge_stats(train_dataset.samples, tr_idx, train_dataset, logger=logger)
        logger.info(f"mge stats ready | mean[:3]={np.round(mge_mean[:3], 4).tolist()} std[:3]={np.round(mge_std[:3], 4).tolist()}")

    model = GIPredictor(
        vocab_size=train_dataset.vocab_size,
        bio_feature_dim=21,
        mge_feature_dim=mge_feature_dim,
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
        use_mge_branch=use_mge_branch,
        use_mge_gating=use_mge_gating,
        bio_fusion=bio_fusion,
        bio_hidden_dim=bio_hidden_dim,
        mge_hidden_dim=mge_hidden_dim,
        use_bio_norm=use_bio_norm,
        use_mge_norm=use_mge_norm,
        bio_mean=bio_mean,
        bio_std=bio_std,
        mge_mean=mge_mean,
        mge_std=mge_std,
        film_scale=film_scale,
        seq_pooling=seq_pooling,
        use_cross_attn=use_cross_attn,
        cross_attn_context_dim=cross_attn_context_dim,
    ).to(device)

    use_pos_weight = training_cfg.get("use_pos_weight", True)
    use_focal_loss = training_cfg.get("use_focal_loss", False)
    focal_gamma = training_cfg.get("focal_gamma", 2.0)
    focal_alpha = training_cfg.get("focal_alpha", 0.25)

    if use_pos_weight:
        pos_weight_value, n_pos, n_neg = build_pos_weight(train_dataset.samples, tr_idx)
        pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        logger.info(f"use_pos_weight=True pos_weight={pos_weight_value:.4f} (neg={n_neg}, pos={n_pos})")
    else:
        pos_weight = None

    if use_focal_loss:
        if use_pos_weight:
            logger.info(f"Using Focal Loss with pos_weight (gamma={focal_gamma})")
            def criterion(logits, targets):
                return focal_loss_with_logits(logits, targets, gamma=focal_gamma, pos_weight=pos_weight)
        else:
            logger.info(f"Using Focal Loss with alpha={focal_alpha}, gamma={focal_gamma}")
            def criterion(logits, targets):
                return focal_loss_with_logits(logits, targets, alpha=focal_alpha, gamma=focal_gamma)
    else:
        if use_pos_weight:
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            logger.info("Using BCEWithLogitsLoss with pos_weight")
        else:
            criterion = nn.BCEWithLogitsLoss()
            logger.info("Using BCEWithLogitsLoss without pos_weight")

    weight_decay = training_cfg.get("weight_decay", 1e-4)
    no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = optim.AdamW(optimizer_grouped_parameters, lr=training_cfg["learning_rate"])

    # Cosine schedule with warmup
    epochs = training_cfg["epochs"]
    warmup_epochs = training_cfg.get("warmup_epochs", 5)
    total_steps = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    logger.info(f"scheduler=cosine_warmup warmup_epochs={warmup_epochs} total_epochs={epochs}")

    use_amp = training_cfg.get("use_amp", True) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler(device_type) if use_amp else None
    logger.info(f"use_amp={use_amp}")

    save_dir = training_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "best_gi_model.pth")

    best_by = training_cfg.get("best_by", "pr_auc")
    threshold = training_cfg.get("threshold", 0.5)
    grad_clip = training_cfg.get("grad_clip", 1.0)
    early_stop_patience = training_cfg.get("early_stop_patience", 15)
    log_train_batches = training_cfg.get("log_train_batches", True)
    log_every_batches = training_cfg.get("log_every_batches")
    if log_train_batches:
        if log_every_batches is None:
            log_every_batches = max(1, len(train_loader) // 5)
        else:
            log_every_batches = max(1, int(log_every_batches))
        logger.info(f"epoch logging | train_batches={len(train_loader)} val_batches={len(val_loader)} log_train_batches={log_train_batches} log_every_batches={log_every_batches}")
    else:
        logger.info(f"epoch logging | train_batches={len(train_loader)} val_batches={len(val_loader)} log_train_batches={log_train_batches}")

    best_score = -float("inf")
    best_epoch = 0
    patience_counter = 0

    for ep in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        tr_loss = 0.0
        logger.info(f"Start Epoch {ep}/{epochs} (lr={optimizer.param_groups[0]['lr']:.6f})")

        for batch_idx, (input_ids, attn, bio, mge, y) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device_type, enabled=use_amp):
                logits = model_forward_by_flags(model, input_ids, attn, bio, mge)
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

            scheduler.step()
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
                    f"| lr {optimizer.param_groups[0]['lr']:.6f} "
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
            for input_ids, attn, bio, mge, y in val_loader:
                input_ids = input_ids.to(device, non_blocking=True)
                attn = attn.to(device, non_blocking=True)
                bio = bio.to(device, non_blocking=True)
                mge = mge.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).float()

                with torch.autocast(device_type=device_type, enabled=use_amp):
                    logits = model_forward_by_flags(model, input_ids, attn, bio, mge)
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
            logger.info(f"--> Saved best model to {save_path} (best_by={best_by}, epoch={ep})")
        else:
            patience_counter += 1
            logger.info(f"   no improvement | best_epoch={best_epoch} | patience={patience_counter}/{early_stop_patience}")

        if patience_counter >= early_stop_patience:
            logger.info(f"Early stopping triggered at epoch {ep}. Best epoch={best_epoch}, best_by={best_by}")
            break

    logger.info("Training done.")


if __name__ == "__main__":
    main()