import inspect
from typing import Any, Dict, Optional

import torch

from src.models.transformer import GIPredictor


def _has_param(callable_obj, name: str) -> bool:
    try:
        return name in inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False


def build_model_from_cfg(
    cfg: Dict[str, Any],
    dataset=None,
    vocab_size: Optional[int] = None,
    pad_id: Optional[int] = None,
):
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    if dataset is not None:
        vocab_size = getattr(dataset, "vocab_size", vocab_size)
        pad_id = getattr(dataset, "pad_id", pad_id)

    if vocab_size is None:
        raise ValueError("vocab_size is required to build the model.")
    if pad_id is None:
        pad_id = 0

    mge_feature_dim = int(
        model_cfg.get(
            "mge_feature_dim",
            data_cfg.get("mge_feature_dim", getattr(dataset, "mge_dim", 0)),
        )
    )

    kwargs = {
        "vocab_size": int(vocab_size),
        "bio_feature_dim": int(model_cfg.get("bio_feature_dim", 21)),
        "mge_feature_dim": mge_feature_dim,
        "d_model": int(model_cfg["d_model"]),
        "nhead": int(model_cfg["nhead"]),
        "num_layers": int(model_cfg["num_layers"]),
        "dim_feedforward": int(model_cfg["dim_feedforward"]),
        "dropout": float(model_cfg["dropout"]),
        "pad_id": int(pad_id),
        "max_len": int(model_cfg.get("max_len", 5000)),
        "use_seq": bool(model_cfg.get("use_seq", True)),
        "use_bio_feats": bool(model_cfg.get("use_bio_feats", True)),
        "use_mge_feats": bool(model_cfg.get("use_mge_feats", True)),
        "use_mge_branch": bool(model_cfg.get("use_mge_branch", True)),
        "use_mge_gating": bool(model_cfg.get("use_mge_gating", True)),
        "bio_fusion": model_cfg.get("bio_fusion", "film"),
        "bio_hidden_dim": int(model_cfg.get("bio_hidden_dim", 64)),
        "mge_hidden_dim": int(model_cfg.get("mge_hidden_dim", 64)),
        "use_bio_norm": bool(model_cfg.get("use_bio_norm", True)),
        "film_scale": float(model_cfg.get("film_scale", 0.30)),
    }

    if dataset is not None and getattr(dataset, "_bio_feat_cache", None) is not None:
        pass

    ctor_params = inspect.signature(GIPredictor.__init__).parameters
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in ctor_params}
    return GIPredictor(**filtered_kwargs)


def model_forward_by_flags(model, input_ids, attn, bio, mge, comp=None):
    kwargs = {}

    if getattr(model, "use_seq", True):
        kwargs["input_ids"] = input_ids
        kwargs["attention_mask"] = attn

    if getattr(model, "use_bio_feats", True):
        kwargs["bio_feats"] = bio

    if getattr(model, "use_mge_feats", True):
        kwargs["mge_feats"] = mge

    if comp is not None and getattr(model, "use_comp_feats", False) and _has_param(model.forward, "comp_feats"):
        kwargs["comp_feats"] = comp

    return model(**kwargs)


def maybe_attach_bio_norm_stats(model, bio_mean=None, bio_std=None):
    if bio_mean is not None and hasattr(model, "bio_mean"):
        model.bio_mean.copy_(torch.as_tensor(bio_mean, dtype=model.bio_mean.dtype, device=model.bio_mean.device))
    if bio_std is not None and hasattr(model, "bio_std"):
        model.bio_std.copy_(torch.as_tensor(bio_std, dtype=model.bio_std.dtype, device=model.bio_std.device))
    return model
