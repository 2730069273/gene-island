#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# nohup python tools/tune_postprocess_params_resume.py   --fasta 1655.fasta   --weights checkpoints/seq_bio_film/best_gi_model.pth   --config configs/seq_bio_film.yaml   --mge_tsv 414.tsv   --predict_script scripts/predict_fasta_best_v2.py   --workdir results/tune_mg1655_resume   > results/tune_mg1655_resume/run.log 2>&1 &
# 这个脚本是为了找到最好的参数执行predict_fasta
from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import pandas as pd


EXPERIMENTAL_GIS = [
    {"name": "CP4-6",  "start": 262391,  "end": 271153},
    {"name": "DLP12",  "start": 564057,  "end": 585330},
    {"name": "e14",    "start": 1141311, "end": 1155754},
    {"name": "CP4-44", "start": 2064484, "end": 2077883},
    {"name": "Rac",    "start": 1416569, "end": 1440301},
    {"name": "Qin",    "start": 1630233, "end": 1650443},
    {"name": "CP4-57", "start": 2753889, "end": 2776001},
    {"name": "CPS-53", "start": 2464528, "end": 2475340},
]

ISLANDVIEWER_GIS = [
    {"name": "IV_1",  "start": 149715,  "end": 156201},
    {"name": "IV_2",  "start": 234027,  "end": 239378},
    {"name": "IV_3",  "start": 244327,  "end": 320001},
    {"name": "IV_4",  "start": 262905,  "end": 297212},
    {"name": "IV_5",  "start": 263150,  "end": 275117},
    {"name": "IV_6",  "start": 279931,  "end": 289162},
    {"name": "IV_7",  "start": 290429,  "end": 297791},
    {"name": "IV_8",  "start": 309358,  "end": 321081},
    {"name": "IV_9",  "start": 536586,  "end": 586908},
    {"name": "IV_10", "start": 564758,  "end": 586059},
    {"name": "IV_11", "start": 1087839, "end": 1095846},
    {"name": "IV_12", "start": 1194298, "end": 1222988},
    {"name": "IV_13", "start": 1196867, "end": 1203224},
    {"name": "IV_14", "start": 1211680, "end": 1222248},
    {"name": "IV_15", "start": 1413237, "end": 1428726},
    {"name": "IV_16", "start": 1423400, "end": 1428726},
    {"name": "IV_17", "start": 1579633, "end": 1583959},
    {"name": "IV_18", "start": 1635840, "end": 1652708},
    {"name": "IV_19", "start": 1637047, "end": 1649985},
    {"name": "IV_20", "start": 2056858, "end": 2064467},
    {"name": "IV_21", "start": 2061016, "end": 2080591},
    {"name": "IV_22", "start": 2098447, "end": 2111976},
    {"name": "IV_23", "start": 2101895, "end": 2113061},
    {"name": "IV_24", "start": 2186960, "end": 2192796},
    {"name": "IV_25", "start": 2282940, "end": 2295380},
    {"name": "IV_26", "start": 2382713, "end": 2389964},
    {"name": "IV_27", "start": 2464252, "end": 2477629},
    {"name": "IV_28", "start": 2466373, "end": 2476587},
    {"name": "IV_29", "start": 2466545, "end": 2472122},
    {"name": "IV_30", "start": 2480638, "end": 2490186},
    {"name": "IV_31", "start": 2558699, "end": 2565483},
    {"name": "IV_32", "start": 2558858, "end": 2565332},
    {"name": "IV_33", "start": 2747962, "end": 2796786},
    {"name": "IV_34", "start": 2756159, "end": 2767355},
    {"name": "IV_35", "start": 2773318, "end": 2777782},
    {"name": "IV_36", "start": 2783065, "end": 2788649},
    {"name": "IV_37", "start": 2878569, "end": 2887219},
    {"name": "IV_38", "start": 2983288, "end": 2997600},
    {"name": "IV_39", "start": 3110481, "end": 3129112},
    {"name": "IV_40", "start": 3186061, "end": 3192837},
    {"name": "IV_41", "start": 3361176, "end": 3367642},
    {"name": "IV_42", "start": 3648528, "end": 3656740},
    {"name": "IV_43", "start": 3796948, "end": 3808098},
    {"name": "IV_44", "start": 4358697, "end": 4369140},
    {"name": "IV_45", "start": 4400288, "end": 4413025},
    {"name": "IV_46", "start": 4472399, "end": 4477251},
    {"name": "IV_47", "start": 4495190, "end": 4516677},
    {"name": "IV_48", "start": 4504058, "end": 4511457},
    {"name": "IV_49", "start": 4512396, "end": 4518472},
    {"name": "IV_50", "start": 4519240, "end": 4526241},
    {"name": "IV_51", "start": 4533796, "end": 4548788},
    {"name": "IV_52", "start": 4534430, "end": 4545029},
    {"name": "IV_53", "start": 4576912, "end": 4581462},
]


STOP_REQUESTED = False


def handle_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"\n[INFO] 收到停止信号 signum={signum}，将在当前参数运行完成后安全退出。", flush=True)


signal.signal(signal.SIGINT, handle_stop)
signal.signal(signal.SIGTERM, handle_stop)


@dataclass(frozen=True)
class Params:
    upper_threshold: float
    lower_threshold: float
    smooth_k: int
    gap_tolerance_bp: int
    max_bridge_neg_windows: int
    min_island_bp: int


def normalize_intervals(intervals: List[Dict]) -> List[Dict]:
    out = []
    for x in intervals:
        s = int(x["start"])
        e = int(x["end"])
        if e < s:
            s, e = e, s
        out.append({"name": x.get("name", ""), "start": s, "end": e})
    return out


def interval_len(x: Dict) -> int:
    return max(0, x["end"] - x["start"] + 1)


def overlap_len(a: Dict, b: Dict) -> int:
    s = max(a["start"], b["start"])
    e = min(a["end"], b["end"])
    return max(0, e - s + 1)


def iou(a: Dict, b: Dict) -> float:
    ov = overlap_len(a, b)
    if ov <= 0:
        return 0.0
    union = interval_len(a) + interval_len(b) - ov
    return ov / union if union > 0 else 0.0


def coverage(truth: Dict, pred: Dict) -> float:
    ov = overlap_len(truth, pred)
    denom = interval_len(truth)
    return ov / denom if denom > 0 else 0.0


def best_match(truth: Dict, preds: List[Dict]) -> Tuple[float, float]:
    best_iou = 0.0
    best_cov = 0.0
    for p in preds:
        cur_iou = iou(truth, p)
        cur_cov = coverage(truth, p)
        if (cur_iou > best_iou) or (math.isclose(cur_iou, best_iou) and cur_cov > best_cov):
            best_iou = cur_iou
            best_cov = cur_cov
    return best_iou, best_cov


def count_score_and_penalty(n_pred: int, low: int = 55, high: int = 100) -> Tuple[float, float]:
    if low <= n_pred <= high:
        center = (low + high) / 2.0
        half = (high - low) / 2.0
        score = 1.0 - abs(n_pred - center) / half if half > 0 else 1.0
        return max(0.6, score), 0.0
    if n_pred < low:
        diff = low - n_pred
        return 0.0, min(2.0, diff / low)
    diff = n_pred - high
    return 0.0, min(2.0, diff / high)


def read_pred_intervals(path: Path, seq_id: Optional[str] = None) -> List[Dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path, sep="\t")
    if seq_id is not None and "seq_id" in df.columns:
        df = df[df["seq_id"].astype(str) == str(seq_id)].copy()
    if "gi_start" not in df.columns or "gi_end" not in df.columns:
        raise ValueError(f"文件缺少 gi_start/gi_end: {path}")
    out = []
    for _, row in df.iterrows():
        out.append({"start": int(row["gi_start"]), "end": int(row["gi_end"])})
    return normalize_intervals(out)


def score_prediction(preds: List[Dict]) -> Dict:
    preds = normalize_intervals(preds)
    exp_truth = normalize_intervals(EXPERIMENTAL_GIS)
    iv_truth = normalize_intervals(ISLANDVIEWER_GIS)

    exp_ious = []
    exp_covs = []
    exp_hits = 0
    for t in exp_truth:
        biou, bcov = best_match(t, preds)
        exp_ious.append(biou)
        exp_covs.append(bcov)
        if bcov >= 0.4 or biou >= 0.2:
            exp_hits += 1

    exp_recall = exp_hits / len(exp_truth)
    exp_mean_iou = sum(exp_ious) / len(exp_ious)
    exp_mean_cov = sum(exp_covs) / len(exp_covs)
    exp_score = 0.50 * exp_recall + 0.30 * exp_mean_iou + 0.20 * exp_mean_cov

    iv_ious = []
    iv_covs = []
    for t in iv_truth:
        biou, bcov = best_match(t, preds)
        iv_ious.append(biou)
        iv_covs.append(bcov)

    iv_mean_iou = sum(iv_ious) / len(iv_ious)
    iv_mean_cov = sum(iv_covs) / len(iv_covs)
    iv_score = 0.65 * iv_mean_iou + 0.35 * iv_mean_cov

    n_pred = len(preds)
    cnt_score, cnt_penalty = count_score_and_penalty(n_pred, 55, 100)

    total = 0.45 * exp_score + 0.35 * iv_score + 0.20 * cnt_score - 0.35 * cnt_penalty

    return {
        "total_score": total,
        "experimental_score": exp_score,
        "experimental_recall": exp_recall,
        "experimental_mean_iou": exp_mean_iou,
        "experimental_mean_cov": exp_mean_cov,
        "n_exp_hit": exp_hits,
        "islandviewer_score": iv_score,
        "islandviewer_mean_iou": iv_mean_iou,
        "islandviewer_mean_cov": iv_mean_cov,
        "count_score": cnt_score,
        "count_penalty": cnt_penalty,
        "n_pred": n_pred,
        "count_ok": int(55 <= n_pred <= 100),
    }


def run_predict(
    python_exe: str,
    predict_script: str,
    fasta: str,
    weights: str,
    config: str,
    mge_tsv: str,
    out_prefix: str,
    params: Params,
    extra_args: List[str],
    timeout_sec: int = 3600,
) -> Tuple[int, str, str]:
    cmd = [
        python_exe, predict_script,
        "--fasta", fasta,
        "--weights", weights,
        "--config", config,
        "--mge_tsv", mge_tsv,
        "--out_prefix", out_prefix,
        "--upper_threshold", str(params.upper_threshold),
        "--lower_threshold", str(params.lower_threshold),
        "--smooth_k", str(params.smooth_k),
        "--gap_tolerance_bp", str(params.gap_tolerance_bp),
        "--max_bridge_neg_windows", str(params.max_bridge_neg_windows),
        "--min_island_bp", str(params.min_island_bp),
    ] + extra_args

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return proc.returncode, proc.stdout, proc.stderr


def dedup_params(params_list: List[Params]) -> List[Params]:
    seen = set()
    out = []
    for p in params_list:
        if p.lower_threshold > p.upper_threshold:
            continue
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def build_grid() -> List[Params]:
    uppers = [0.85, 0.88, 0.90, 0.93, 0.95, 0.97, 0.99]
    lowers = [0.70, 0.72, 0.75, 0.78, 0.80, 0.83, 0.85]
    smooth_ks = [2, 4, 6, 8, 10, 12, 14, 16]
    gaps = [0, 500, 1000, 1500, 2000]
    bridges = [0, 1, 2, 3]
    mins = [3000]

    grid = []
    for vals in itertools.product(uppers, lowers, smooth_ks, gaps, bridges, mins):
        p = Params(*vals)
        if p.lower_threshold <= p.upper_threshold:
            grid.append(p)
    return dedup_params(grid)


def param_key_from_params(p: Params) -> str:
    return f"{p.upper_threshold:.3f}|{p.lower_threshold:.3f}|{p.smooth_k}|{p.gap_tolerance_bp}|{p.max_bridge_neg_windows}|{p.min_island_bp}"


def param_key_from_row(row: Dict) -> str:
    return (
        f"{float(row['upper_threshold']):.3f}|"
        f"{float(row['lower_threshold']):.3f}|"
        f"{int(row['smooth_k'])}|"
        f"{int(row['gap_tolerance_bp'])}|"
        f"{int(row['max_bridge_neg_windows'])}|"
        f"{int(row['min_island_bp'])}"
    )


def load_done_keys(results_csv: Path) -> Set[str]:
    if not results_csv.exists():
        return set()
    df = pd.read_csv(results_csv)
    done = set()
    for _, row in df.iterrows():
        done.add(param_key_from_row(row))
    return done


def load_best(best_json: Path) -> Optional[Dict]:
    if not best_json.exists():
        return None
    return json.loads(best_json.read_text(encoding="utf-8"))


def append_jsonl(path: Path, row: Dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_csv(rows: List[Dict], path: Path) -> None:
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(
            by=["total_score", "experimental_recall", "islandviewer_mean_iou"],
            ascending=False
        )
    df.to_csv(path, index=False)


def copy_prediction_files(prefix: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suf in ["_gi_intervals.tsv", "_window_probs.tsv", "_seq_summary.tsv"]:
        src = Path(str(prefix) + suf)
        if src.exists():
            shutil.copy2(src, out_dir / src.name)


def save_status(status_path: Path, status: Dict) -> None:
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mge_tsv", required=True)
    parser.add_argument("--predict_script", default="scripts/predict_fasta_best_v2.py")
    parser.add_argument("--python_exe", default=sys.executable)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--seq_id", default=None)
    parser.add_argument("--max_runs", type=int, default=0, help="0=全跑")
    parser.add_argument("--resume", action="store_true", help="从已有 results.csv 续跑")
    parser.add_argument("--extra_predict_arg", action="append", default=[])
    args = parser.parse_args()

    workdir = Path(args.workdir)
    pred_dir = workdir / "predictions"
    log_dir = workdir / "logs"
    best_dir = workdir / "best_prediction"

    workdir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    results_csv = workdir / "results.csv"
    results_jsonl = workdir / "results.jsonl"
    best_json = workdir / "best_so_far.json"
    status_json = workdir / "status.json"

    grid = build_grid()
    if args.max_runs > 0:
        grid = grid[:args.max_runs]

    rows: List[Dict] = []
    done_keys: Set[str] = set()

    if args.resume and results_csv.exists():
        old = pd.read_csv(results_csv)
        rows = old.to_dict(orient="records")
        done_keys = load_done_keys(results_csv)

    best_row = load_best(best_json)
    best_score = best_row["total_score"] if best_row else -1e18

    start_time = time.time()
    total_n = len(grid)
    finished_n = len(done_keys)

    print(f"[INFO] 参数总数: {total_n}", flush=True)
    print(f"[INFO] 已完成: {finished_n}", flush=True)
    print(f"[INFO] 剩余待跑: {total_n - finished_n}", flush=True)

    for idx, params in enumerate(grid, start=1):
        key = param_key_from_params(params)
        if key in done_keys:
            continue

        run_name = (
            f"u{params.upper_threshold:.3f}"
            f"_l{params.lower_threshold:.3f}"
            f"_s{params.smooth_k}"
            f"_g{params.gap_tolerance_bp}"
            f"_b{params.max_bridge_neg_windows}"
            f"_m{params.min_island_bp}"
        )
        out_prefix = pred_dir / run_name

        code, stdout, stderr = run_predict(
            python_exe=args.python_exe,
            predict_script=args.predict_script,
            fasta=args.fasta,
            weights=args.weights,
            config=args.config,
            mge_tsv=args.mge_tsv,
            out_prefix=str(out_prefix),
            params=params,
            extra_args=args.extra_predict_arg,
        )

        (log_dir / f"{run_name}.stdout.log").write_text(stdout, encoding="utf-8")
        (log_dir / f"{run_name}.stderr.log").write_text(stderr, encoding="utf-8")

        gi_path = Path(str(out_prefix) + "_gi_intervals.tsv")

        if code != 0 or not gi_path.exists():
            row = {
                **asdict(params),
                "status": "failed",
                "total_score": -9999.0,
                "experimental_score": 0.0,
                "experimental_recall": 0.0,
                "experimental_mean_iou": 0.0,
                "experimental_mean_cov": 0.0,
                "n_exp_hit": 0,
                "islandviewer_score": 0.0,
                "islandviewer_mean_iou": 0.0,
                "islandviewer_mean_cov": 0.0,
                "count_score": 0.0,
                "count_penalty": 2.0,
                "n_pred": 0,
                "count_ok": 0,
                "out_prefix": str(out_prefix),
                "param_key": key,
            }
        else:
            preds = read_pred_intervals(gi_path, seq_id=args.seq_id)
            sc = score_prediction(preds)
            row = {
                **asdict(params),
                "status": "ok",
                **sc,
                "out_prefix": str(out_prefix),
                "param_key": key,
            }

        rows.append(row)
        done_keys.add(key)

        append_jsonl(results_jsonl, row)
        save_csv(rows, results_csv)

        if row["status"] == "ok" and row["total_score"] > best_score:
            best_score = row["total_score"]
            best_row = row
            copy_prediction_files(Path(row["out_prefix"]), best_dir)
            best_json.write_text(json.dumps(best_row, ensure_ascii=False, indent=2), encoding="utf-8")

        elapsed = time.time() - start_time
        finished_now = len(done_keys)
        status = {
            "finished": finished_now,
            "total": total_n,
            "remaining": total_n - finished_now,
            "elapsed_sec": elapsed,
            "last_param": asdict(params),
            "last_score": row["total_score"],
            "best_score": best_score,
            "best_param": best_row,
        }
        save_status(status_json, status)

        if row["status"] == "ok":
            print(
                f"[{finished_now}/{total_n}] "
                f"score={row['total_score']:.4f} "
                f"exp_hit={row['n_exp_hit']}/8 "
                f"exp_iou={row['experimental_mean_iou']:.3f} "
                f"iv_iou={row['islandviewer_mean_iou']:.3f} "
                f"n_pred={row['n_pred']} "
                f"params={key}",
                flush=True,
            )
        else:
            print(f"[{finished_now}/{total_n}] failed params={key}", flush=True)

        if STOP_REQUESTED:
            print("[INFO] 已安全停止，可稍后用 --resume 继续执行。", flush=True)
            break

    print("[INFO] 运行结束。", flush=True)
    if best_row is not None:
        print(json.dumps(best_row, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()