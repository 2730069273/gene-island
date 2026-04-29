import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import os as _os
import sys
import csv
import json
import argparse
from typing import Dict, List, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.append(_os.path.dirname(_os.path.dirname(__file__)))

try:
    from captum.attr import IntegratedGradients
except ImportError as exc:
    raise ImportError(
        "Captum is required for Integrated Gradients. Install it with `pip install captum`."
    ) from exc

from src.data.dataset import WindowedGIDataset
from src.data.composition import composition_feature_names_from_plan
from src.data.collate import collate_pad_with_feats
from src.utils.data_split import stratified_group_split_indices
from src.utils.modeling import build_model_from_cfg, model_forward_by_flags


BIO_FEATURE_NAMES = [
    "gc_content",
    "gc_skew",
    "at_skew",
    "entropy",
    "end_repeat_score",
    "dinuc_AA",
    "dinuc_AT",
    "dinuc_AC",
    "dinuc_AG",
    "dinuc_TA",
    "dinuc_TT",
    "dinuc_TC",
    "dinuc_TG",
    "dinuc_CA",
    "dinuc_CT",
    "dinuc_CC",
    "dinuc_CG",
    "dinuc_GA",
    "dinuc_GT",
    "dinuc_GC",
    "dinuc_GG",
]

MGE_FEATURE_NAMES = [
    "ratio_transposase",
    "ratio_integrase",
    "ratio_relaxase",
    "ratio_conjugation",
    "has_transposase",
    "has_integrase",
    "has_relaxase",
    "has_conjugation",
]

ZCURVE_FEATURE_NAMES = [
    "zcurve_global_x",
    "zcurve_global_y",
    "zcurve_global_z",
    "zcurve_frame1_x",
    "zcurve_frame1_y",
    "zcurve_frame1_z",
    "zcurve_frame2_x",
    "zcurve_frame2_y",
    "zcurve_frame2_z",
    "zcurve_frame3_x",
    "zcurve_frame3_y",
    "zcurve_frame3_z",
]


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(project_root: str, path_value):
    if path_value is None:
        return None
    if os.path.isabs(path_value):
        return path_value
    return os.path.abspath(os.path.join(project_root, path_value))


def load_dataset_from_cfg(cfg: Dict, project_root: str) -> WindowedGIDataset:
    data_cfg = cfg["data"]
    pos_fasta = resolve_project_path(project_root, data_cfg["pos_fasta"])
    neg_fasta = resolve_project_path(project_root, data_cfg["neg_fasta"])
    mge_window_tsv = resolve_project_path(project_root, data_cfg.get("mge_window_tsv"))

    return WindowedGIDataset(
        pos_fasta=pos_fasta,
        neg_fasta=neg_fasta,
        k=data_cfg.get("k", data_cfg.get("kmer_size", 4)),
        window_bp=data_cfg["window_bp"],
        stride_bp=data_cfg["stride_bp"],
        drop_last=data_cfg.get("drop_last", True),
        strict_atcg=data_cfg.get("strict_atcg", False),
        mge_window_tsv=mge_window_tsv,
        mge_default_zero=data_cfg.get("mge_default_zero", True),
        use_comp_feats=data_cfg.get("use_comp_feats", True),
        rckmer_k=data_cfg.get("rckmer_k", 5),
        use_zcurve_feats=data_cfg.get("use_zcurve_feats", True),
        composition_features=data_cfg.get("composition_features", None),
    )


def load_weights_flexibly(model, weights_path: str, device: torch.device):
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model


def get_candidate_indices(dataset, cfg: Dict, use_val_split: bool) -> List[int]:
    all_indices = list(range(len(dataset)))
    if not use_val_split:
        return all_indices

    training_cfg = cfg["training"]
    _, val_idx, _, _ = stratified_group_split_indices(
        dataset.samples,
        group_keys=getattr(dataset, "sample_group_ids", None),
        train_ratio=training_cfg.get("train_ratio", 0.8),
        seed=training_cfg.get("seed", 42),
    )
    return val_idx


def filter_candidate_indices_by_selection(dataset, candidate_indices, selection: str) -> List[int]:
    if selection != "highest_positive":
        return candidate_indices
    return [idx for idx in candidate_indices if int(dataset.samples[idx][-1]) == 1]


def maybe_limit_candidate_indices(candidate_indices: List[int], max_candidates):
    if max_candidates is None:
        return candidate_indices
    return candidate_indices[:max(0, int(max_candidates))]


def score_samples(model, dataset, candidate_indices, batch_size, num_workers, device):
    subset = Subset(dataset, candidate_indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_pad_with_feats(batch, pad_id=dataset.pad_id),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    records = []
    offset = 0
    model.eval()

    with torch.no_grad():
        for input_ids, attn, bio, mge, comp, y in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            bio = bio.to(device, non_blocking=True)
            mge = mge.to(device, non_blocking=True)
            comp = comp.to(device, non_blocking=True)

            logits = model_forward_by_flags(model, input_ids, attn, bio, mge, comp)
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            labels = y.detach().cpu().numpy().reshape(-1)

            for i, (prob, label) in enumerate(zip(probs, labels)):
                base_idx = candidate_indices[offset + i]
                seq_id, start, end, _, sample_label = dataset.samples[base_idx]
                records.append({
                    "base_idx": int(base_idx),
                    "seq_id": seq_id,
                    "start": int(start),
                    "end": int(end),
                    "label": int(sample_label),
                    "pred_prob": float(prob),
                    "pred_label": int(prob >= 0.5),
                })
            offset += len(probs)

    return records


def select_top_records(records, top_k, selection, threshold):
    if selection == "highest_positive":
        filtered = [r for r in records if r["label"] == 1]
    elif selection == "highest_predicted_positive":
        filtered = [r for r in records if r["pred_prob"] >= threshold]
    elif selection == "highest_all":
        filtered = list(records)
    else:
        raise ValueError(f"Unsupported selection mode: {selection}")

    filtered.sort(key=lambda x: x["pred_prob"], reverse=True)
    return filtered[:top_k]


def load_selected_records_from_tsv(path: str, selected_group: str, sort_by: str, ascending: bool, top_k: int) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if selected_group:
        rows = [row for row in rows if row.get("whitebox_group") == selected_group]

    def sort_value(row: Dict[str, str]) -> float:
        try:
            return float(row.get(sort_by, "0") or 0.0)
        except ValueError:
            return 0.0

    rows.sort(key=sort_value, reverse=not ascending)
    if top_k > 0:
        rows = rows[:top_k]

    records = []
    for row in rows:
        prob = float(row.get("pred_prob", "0") or 0.0)
        records.append({
            "base_idx": int(float(row["base_idx"])),
            "seq_id": row.get("seq_id", ""),
            "start": int(float(row.get("window_start", row.get("start", 0)) or 0)),
            "end": int(float(row.get("window_end", row.get("end", 0)) or 0)),
            "label": int(float(row.get("label", 0) or 0)),
            "pred_prob": prob,
            "pred_label": int(float(row.get("pred_label", 1 if prob >= 0.5 else 0) or 0)),
        })
    return records


def unpack_item(item, comp_dim):
    if len(item) == 6:
        return item
    if len(item) == 5:
        input_ids, attn, bio, mge, label = item
        comp = torch.zeros(comp_dim, dtype=torch.float32)
        return input_ids, attn, bio, mge, comp, label
    raise ValueError(f"Unexpected dataset item length: {len(item)}")


def get_comp_feature_names(dataset) -> List[str]:
    if not getattr(dataset, "use_comp_feats", False):
        return []
    return composition_feature_names_from_plan(getattr(dataset, "comp_feature_plan", []))


def make_forward_fn(model, input_ids, attn, branch_names):
    def forward_fn(*branch_inputs):
        branch_map = {}
        for name, tensor in zip(branch_names, branch_inputs):
            branch_map[name] = tensor

        return model_forward_by_flags(
            model,
            input_ids,
            attn,
            branch_map.get("bio"),
            branch_map.get("mge"),
            branch_map.get("comp"),
        )

    return forward_fn


def normalize_captum_outputs(attributions):
    if isinstance(attributions, torch.Tensor):
        return (attributions,)
    return tuple(attributions)


def compute_integrated_gradients(model, dataset, record, device, n_steps, internal_batch_size):
    item = dataset[record["base_idx"]]
    input_ids, attn, bio, mge, comp, label = unpack_item(item, getattr(dataset, "comp_dim", 0))

    input_ids = input_ids.unsqueeze(0).to(device)
    attn = attn.unsqueeze(0).to(device)

    branches = []
    branch_names = []
    baselines = []

    if getattr(model, "use_bio_feats", True):
        branches.append(bio.unsqueeze(0).to(device))
        baselines.append(torch.zeros_like(branches[-1]))
        branch_names.append("bio")
    if getattr(model, "use_mge_feats", True):
        branches.append(mge.unsqueeze(0).to(device))
        baselines.append(torch.zeros_like(branches[-1]))
        branch_names.append("mge")
    if getattr(model, "use_comp_feats", False):
        branches.append(comp.unsqueeze(0).to(device))
        baselines.append(torch.zeros_like(branches[-1]))
        branch_names.append("comp")

    if not branch_names:
        raise ValueError("No continuous branches enabled for IG interpretation.")

    ig = IntegratedGradients(make_forward_fn(model, input_ids, attn, branch_names))
    model.zero_grad(set_to_none=True)

    ig_inputs = tuple(branches) if len(branches) > 1 else branches[0]
    ig_baselines = tuple(baselines) if len(baselines) > 1 else baselines[0]
    attributions, delta = ig.attribute(
        inputs=ig_inputs,
        baselines=ig_baselines,
        n_steps=n_steps,
        internal_batch_size=internal_batch_size,
        return_convergence_delta=True,
    )
    attributions = normalize_captum_outputs(attributions)

    branch_result = {}
    for name, attr in zip(branch_names, attributions):
        values = attr.detach().cpu().squeeze(0).numpy().astype(np.float64)
        branch_result[name] = {
            "values": values,
            "signed_sum": float(values.sum()),
            "abs_sum": float(np.abs(values).sum()),
            "abs_mean": float(np.abs(values).mean()) if values.size > 0 else 0.0,
        }

    return branch_result, float(delta.detach().cpu().item())


def write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict]):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_feature_attributions(feature_names, values_list):
    arr = np.stack(values_list, axis=0)
    rows = []
    for i, name in enumerate(feature_names):
        col = arr[:, i]
        rows.append({
            "feature_idx": i,
            "feature_name": name,
            "mean_attr": float(col.mean()),
            "mean_abs_attr": float(np.abs(col).mean()),
            "std_attr": float(col.std()),
            "max_abs_attr": float(np.abs(col).max()),
        })
    rows.sort(key=lambda x: x["mean_abs_attr"], reverse=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Integrated Gradients analysis for bio/mge/comp branches.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--weights", required=True, help="Path to model weights")
    parser.add_argument("--out_dir", required=True, help="Directory for CSV/JSON outputs")
    parser.add_argument("--top_k", type=int, default=50, help="Number of top samples to interpret")
    parser.add_argument(
        "--selection",
        choices=["highest_positive", "highest_predicted_positive", "highest_all"],
        default="highest_positive",
        help="How to select top samples before running IG",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold for predicted positive selection")
    parser.add_argument("--n_steps", type=int, default=64, help="Integrated Gradients steps")
    parser.add_argument("--internal_batch_size", type=int, default=None, help="Captum internal batch size")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for sample scoring")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers for sample scoring")
    parser.add_argument("--use_val_split", action="store_true", help="Use training-style grouped validation split")
    parser.add_argument("--max_candidates", type=int, default=None, help="Optional cap on candidate windows before scoring")
    parser.add_argument("--selected_windows_tsv", default="", help="Optional all_window_scores_with_groups.tsv to avoid rescoring.")
    parser.add_argument("--selected_group", default="", help="Optional whitebox_group to select from --selected_windows_tsv.")
    parser.add_argument("--selected_sort_by", default="logit", help="Numeric column for selected TSV ordering.")
    parser.add_argument("--selected_ascending", action="store_true", help="Sort selected TSV ascending instead of descending.")
    args = parser.parse_args()

    project_root = _os.path.dirname(_os.path.dirname(__file__))
    cfg = load_config(args.config)
    training_cfg = cfg["training"]
    threshold = training_cfg.get("threshold", 0.5) if args.threshold is None else args.threshold

    device_type = training_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    device = torch.device(device_type)

    dataset = load_dataset_from_cfg(cfg, project_root)
    candidate_indices = get_candidate_indices(dataset, cfg, use_val_split=args.use_val_split)
    candidate_indices = filter_candidate_indices_by_selection(dataset, candidate_indices, args.selection)
    candidate_indices = maybe_limit_candidate_indices(candidate_indices, args.max_candidates)

    model = build_model_from_cfg(cfg, dataset=dataset).to(device)
    model = load_weights_flexibly(model, args.weights, device)
    model.eval()

    if args.selected_windows_tsv:
        selected = load_selected_records_from_tsv(
            path=args.selected_windows_tsv,
            selected_group=args.selected_group,
            sort_by=args.selected_sort_by,
            ascending=args.selected_ascending,
            top_k=args.top_k,
        )
        records = selected
    else:
        records = score_samples(
            model=model,
            dataset=dataset,
            candidate_indices=candidate_indices,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        selected = select_top_records(
            records,
            top_k=args.top_k,
            selection=args.selection,
            threshold=threshold,
        )

    if not selected:
        raise ValueError("No samples matched the current selection criteria.")

    os.makedirs(args.out_dir, exist_ok=True)

    feature_names_map = {
        "bio": BIO_FEATURE_NAMES,
        "mge": MGE_FEATURE_NAMES,
        "comp": get_comp_feature_names(dataset),
    }
    aggregated = {"bio": [], "mge": [], "comp": []}
    sample_rows = []

    for rank, record in enumerate(selected, start=1):
        branch_result, delta = compute_integrated_gradients(
            model=model,
            dataset=dataset,
            record=record,
            device=device,
            n_steps=args.n_steps,
            internal_batch_size=args.internal_batch_size,
        )

        total_abs = sum(info["abs_sum"] for info in branch_result.values())
        row = {
            "rank": rank,
            "base_idx": record["base_idx"],
            "seq_id": record["seq_id"],
            "start": record["start"],
            "end": record["end"],
            "label": record["label"],
            "pred_prob": record["pred_prob"],
            "pred_label": int(record["pred_prob"] >= threshold),
            "ig_delta": delta,
        }

        for branch_name, info in branch_result.items():
            aggregated[branch_name].append(info["values"])
            row[f"{branch_name}_signed_sum"] = info["signed_sum"]
            row[f"{branch_name}_abs_sum"] = info["abs_sum"]
            row[f"{branch_name}_abs_mean"] = info["abs_mean"]
            row[f"{branch_name}_abs_frac"] = (
                info["abs_sum"] / total_abs if total_abs > 0 else 0.0
            )

        sample_rows.append(row)

    sample_fieldnames = [
        "rank",
        "base_idx",
        "seq_id",
        "start",
        "end",
        "label",
        "pred_prob",
        "pred_label",
        "ig_delta",
        "bio_signed_sum",
        "bio_abs_sum",
        "bio_abs_mean",
        "bio_abs_frac",
        "mge_signed_sum",
        "mge_abs_sum",
        "mge_abs_mean",
        "mge_abs_frac",
        "comp_signed_sum",
        "comp_abs_sum",
        "comp_abs_mean",
        "comp_abs_frac",
    ]
    write_csv(os.path.join(args.out_dir, "ig_sample_summary.csv"), sample_fieldnames, sample_rows)

    feature_outputs = {}
    for branch_name, values_list in aggregated.items():
        if not values_list:
            continue
        feature_names = feature_names_map[branch_name]
        if feature_names and len(feature_names) != len(values_list[0]):
            feature_names = [f"{branch_name}_{i}" for i in range(len(values_list[0]))]
        if not feature_names:
            feature_names = [f"{branch_name}_{i}" for i in range(len(values_list[0]))]

        rows = summarize_feature_attributions(feature_names, values_list)
        out_path = os.path.join(args.out_dir, f"ig_{branch_name}_feature_summary.csv")
        write_csv(
            out_path,
            ["feature_idx", "feature_name", "mean_attr", "mean_abs_attr", "std_attr", "max_abs_attr"],
            rows,
        )
        feature_outputs[branch_name] = out_path

    metadata = {
        "config": os.path.abspath(args.config),
        "weights": os.path.abspath(args.weights),
        "out_dir": os.path.abspath(args.out_dir),
        "device": str(device),
        "num_candidates": len(candidate_indices),
        "num_scored": len(records),
        "num_selected": len(selected),
        "selection": args.selection,
        "top_k": args.top_k,
        "threshold": threshold,
        "n_steps": args.n_steps,
        "use_val_split": args.use_val_split,
        "max_candidates": args.max_candidates,
        "feature_outputs": feature_outputs,
    }
    with open(os.path.join(args.out_dir, "ig_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Selected {len(selected)} samples from {len(records)} scored windows.")
    print(f"Outputs written to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
