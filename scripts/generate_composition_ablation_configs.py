import argparse
import copy
import csv
import os
from typing import Dict, List

import yaml


DEFAULT_FEATURES = [
    "rckmer",
    "zcurve12",
    "zcurve48",
    "pseeiip",
    "pcpsetnc",
    "cksnap",
    "mismatch",
    "subsequence",
]


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_config(path: str, cfg: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)


def composition_feature_cfg(cfg: Dict) -> Dict:
    data_cfg = cfg.setdefault("data", {})
    features = data_cfg.setdefault("composition_features", {})
    if isinstance(features, dict) and "features" in features:
        features = features["features"]
    if not isinstance(features, dict):
        raise TypeError("This generator expects data.composition_features to be a mapping.")
    return features


def branch_feature_cfg(cfg: Dict) -> Dict:
    model_cfg = cfg.setdefault("model", {})
    model_cfg["use_comp_feature_branches"] = True
    return model_cfg.setdefault("comp_feature_branches", {})


def active_features(cfg: Dict, requested: List[str]) -> List[str]:
    features = composition_feature_cfg(cfg)
    out = []
    for feature in requested:
        feature_cfg = features.get(feature, {})
        if feature_cfg is False:
            continue
        if isinstance(feature_cfg, dict) and feature_cfg.get("enabled", True) is False:
            continue
        out.append(feature)
    return out


def set_feature_enabled(cfg: Dict, feature: str, enabled: bool):
    features = composition_feature_cfg(cfg)
    if feature not in features:
        features[feature] = {}
    if isinstance(features[feature], bool):
        features[feature] = {"enabled": enabled}
    elif features[feature] is None:
        features[feature] = {"enabled": enabled}
    else:
        features[feature]["enabled"] = enabled

    branches = branch_feature_cfg(cfg)
    branch_cfg = branches.setdefault(feature, {})
    branch_cfg["enabled"] = enabled


def set_branch_fusion(cfg: Dict, feature: str, fusion: str):
    branches = branch_feature_cfg(cfg)
    branch_cfg = branches.setdefault(feature, {})
    branch_cfg["enabled"] = True
    branch_cfg["fusion"] = fusion


def stamp_run_paths(cfg: Dict, run_name: str, save_dir_root: str, log_dir: str):
    training_cfg = cfg.setdefault("training", {})
    training_cfg["save_dir"] = os.path.join(save_dir_root, run_name)
    training_cfg["log_file"] = os.path.join(log_dir, f"{run_name}.log")


def make_run(base_cfg: Dict, run_name: str, save_dir_root: str, log_dir: str) -> Dict:
    cfg = copy.deepcopy(base_cfg)
    stamp_run_paths(cfg, run_name, save_dir_root, log_dir)
    return cfg


def add_manifest_row(rows: List[Dict], run_name: str, path: str, ablation_type: str, details: str):
    rows.append({
        "run_name": run_name,
        "config_path": path,
        "ablation_type": ablation_type,
        "details": details,
    })


def main():
    parser = argparse.ArgumentParser(description="Generate composition feature-family ablation configs.")
    parser.add_argument("--base_config", default="configs/k7_plus.yaml")
    parser.add_argument("--out_dir", default="configs/ablations/k7_plus")
    parser.add_argument("--save_dir_root", default="checkpoints/k7_plus_ablation")
    parser.add_argument("--log_dir", default="logs/k7_plus_ablation")
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--fusion_modes", nargs="+", default=["film", "concat"])
    parser.add_argument("--include_only_one", action="store_true", default=True)
    parser.add_argument("--no_only_one", action="store_false", dest="include_only_one")
    args = parser.parse_args()

    base_cfg = load_config(args.base_config)
    features = active_features(base_cfg, args.features)
    if not features:
        raise ValueError("No active composition features found in the base config.")

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_rows = []

    run_name = "full"
    cfg = make_run(base_cfg, run_name, args.save_dir_root, args.log_dir)
    path = os.path.join(args.out_dir, f"{run_name}.yaml")
    write_config(path, cfg)
    add_manifest_row(manifest_rows, run_name, path, "baseline", "all configured composition features enabled")

    for feature in features:
        run_name = f"drop_{feature}"
        cfg = make_run(base_cfg, run_name, args.save_dir_root, args.log_dir)
        set_feature_enabled(cfg, feature, False)
        path = os.path.join(args.out_dir, f"{run_name}.yaml")
        write_config(path, cfg)
        add_manifest_row(manifest_rows, run_name, path, "drop_one", f"{feature}=disabled")

    if args.include_only_one:
        for keep_feature in features:
            run_name = f"only_{keep_feature}"
            cfg = make_run(base_cfg, run_name, args.save_dir_root, args.log_dir)
            for feature in features:
                set_feature_enabled(cfg, feature, feature == keep_feature)
            path = os.path.join(args.out_dir, f"{run_name}.yaml")
            write_config(path, cfg)
            add_manifest_row(manifest_rows, run_name, path, "only_one", f"only {keep_feature}=enabled")

    for fusion in args.fusion_modes:
        run_name = f"all_{fusion}"
        cfg = make_run(base_cfg, run_name, args.save_dir_root, args.log_dir)
        for feature in features:
            set_branch_fusion(cfg, feature, fusion)
        path = os.path.join(args.out_dir, f"{run_name}.yaml")
        write_config(path, cfg)
        add_manifest_row(manifest_rows, run_name, path, "fusion_all", f"all branches fusion={fusion}")

    manifest_path = os.path.join(args.out_dir, "manifest.tsv")
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["run_name", "config_path", "ablation_type", "details"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Wrote {len(manifest_rows)} configs to {os.path.abspath(args.out_dir)}")
    print(f"Manifest: {os.path.abspath(manifest_path)}")


if __name__ == "__main__":
    main()
