import argparse
import csv
import math
import os
import statistics
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import contingency, fisher_exact, mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression


FEATURE_SPECS = [
    ("tRNA_gene_count", "tRNA genes"),
    ("integrase_recombinase_gene_count", "integrase/recombinase genes"),
    ("transposase_is_gene_count", "transposase/IS genes"),
    ("phage_module_gene_count", "phage module genes"),
    ("virulence_t3ss_gene_count", "virulence/T3SS genes"),
    ("accessory_cargo_gene_count", "accessory-cargo genes"),
    ("has_any_phage_related_window", "phage-related windows"),
]

CONTINUOUS_SPECS = [
    ("length_bp", "GI length (bp)"),
    ("gc_fraction", "GI GC fraction"),
    ("overlapping_window_count", "Overlapping windows"),
    ("core_family_hit_count", "Core family hit count"),
    ("core_family_density_per_kb", "Core family density per kb"),
    ("core_boundary_fraction", "Core boundary fraction"),
    ("core_interior_fraction", "Core interior fraction"),
    ("core_nearest_boundary_distance_median_bp", "Median boundary distance (bp)"),
    ("mean_ratio_phage_related_windows", "Mean phage-related window ratio"),
]

OUTCOME_SPECS = [
    ("is_high_core_count_gi", "High-count subtype"),
    ("is_high_core_density_gi", "High-density subtype"),
]


def read_csv(path: str, delimiter: str = ",") -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_int(value: str, default: int = 0) -> int:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def parse_float(value: str, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def load_single_fasta_sequence(path: str) -> str:
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith(">"):
                continue
            chunks.append(line.upper())
    return "".join(chunks)


def add_gc_fraction(rows: List[Dict[str, str]], fasta_path: str) -> None:
    genome = load_single_fasta_sequence(fasta_path)
    for row in rows:
        start = parse_int(row["refined_gi_start"])
        end = parse_int(row["refined_gi_end"])
        seq = genome[start:end]
        gc = 0.0
        if seq:
            gc = (seq.count("G") + seq.count("C")) / len(seq)
        row["gc_fraction"] = f"{gc:.6f}"


def bh_fdr(pvalues: Sequence[float]) -> List[float]:
    n = len(pvalues)
    order = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [1.0] * n
    running = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        i = n - rank + 1
        value = min(running, pvalues[idx] * n / i)
        running = value
        adjusted[idx] = min(1.0, value)
    return adjusted


def finite_text(value: float) -> str:
    if value is None or math.isnan(value):
        return ""
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.6g}"


def exact_or_ci(table: List[List[int]]) -> Tuple[float, float, float]:
    result = contingency.odds_ratio(table, kind="conditional")
    ci = result.confidence_interval()
    return float(result.statistic), float(ci.low), float(ci.high)


def binary_feature_rows(rows: Sequence[Dict[str, str]], outcome_column: str, feature_column: str) -> Tuple[np.ndarray, np.ndarray]:
    y = np.array([parse_int(row[outcome_column]) for row in rows], dtype=int)
    x = np.array([1 if parse_int(row[feature_column]) > 0 else 0 for row in rows], dtype=int)
    return y, x


def build_binary_stats(rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for outcome_column, outcome_label in OUTCOME_SPECS:
        pvalues: List[float] = []
        local_rows: List[Dict[str, object]] = []
        for feature_column, feature_label in FEATURE_SPECS:
            y, x = binary_feature_rows(rows, outcome_column, feature_column)
            a = int(np.sum((y == 1) & (x == 1)))
            b = int(np.sum((y == 1) & (x == 0)))
            c = int(np.sum((y == 0) & (x == 1)))
            d = int(np.sum((y == 0) & (x == 0)))
            table = [[a, b], [c, d]]

            fisher = fisher_exact(table, alternative="two-sided")
            odds_ratio, ci_low, ci_high = exact_or_ci(table)

            row = {
                "outcome_column": outcome_column,
                "outcome_label": outcome_label,
                "feature_column": feature_column,
                "feature_label": feature_label,
                "group_with_feature": a,
                "group_without_feature": b,
                "other_with_feature": c,
                "other_without_feature": d,
                "group_fraction": round(a / (a + b), 6) if (a + b) else 0.0,
                "other_fraction": round(c / (c + d), 6) if (c + d) else 0.0,
                "odds_ratio": odds_ratio,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "fisher_pvalue": float(fisher.pvalue),
            }
            local_rows.append(row)
            pvalues.append(float(fisher.pvalue))

        adjusted = bh_fdr(pvalues)
        for row, fdr in zip(local_rows, adjusted):
            row["fdr_bh"] = fdr
            output.append(row)
    return output


def design_matrix(rows: Sequence[Dict[str, str]], feature_column: str, outcome_column: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[float, float]]]:
    y = np.array([parse_int(row[outcome_column]) for row in rows], dtype=float)
    feature = np.array([1.0 if parse_int(row[feature_column]) > 0 else 0.0 for row in rows], dtype=float)
    length = np.log(np.array([parse_float(row["length_bp"]) for row in rows], dtype=float))
    gc = np.array([parse_float(row["gc_fraction"]) for row in rows], dtype=float)
    windows = np.log1p(np.array([parse_float(row["overlapping_window_count"]) for row in rows], dtype=float))
    cont = np.column_stack([length, gc, windows])
    means = cont.mean(axis=0)
    stds = cont.std(axis=0, ddof=0)
    stds[stds == 0] = 1.0
    cont_z = (cont - means) / stds
    X = np.column_stack([np.ones(len(rows)), feature, cont_z])
    meta = {
        "length": (float(means[0]), float(stds[0])),
        "gc": (float(means[1]), float(stds[1])),
        "windows": (float(means[2]), float(stds[2])),
    }
    return X, y, meta


def fit_logistic_mle(X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    def nll(beta: np.ndarray) -> float:
        z = X @ beta
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(beta: np.ndarray) -> np.ndarray:
        z = X @ beta
        p = 1.0 / (1.0 + np.exp(-z))
        return X.T @ (p - y)

    result = minimize(nll, np.zeros(X.shape[1], dtype=float), jac=grad, method="BFGS")
    if not result.success:
        return {"success": False, "reason": result.message}

    beta = result.x
    z = X @ beta
    p = 1.0 / (1.0 + np.exp(-z))
    w = p * (1.0 - p)
    hessian = (X.T * w) @ X
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        return {"success": False, "reason": "singular_hessian"}

    se = np.sqrt(np.diag(cov))
    if not np.isfinite(se[1]) or abs(beta[1]) > 12:
        return {"success": False, "reason": "separation_or_unstable_beta", "beta": beta[1]}

    z_score = beta[1] / se[1]
    pvalue = 2.0 * (1.0 - norm.cdf(abs(z_score)))
    return {
        "success": True,
        "method": "mle_wald",
        "beta": float(beta[1]),
        "or": float(math.exp(beta[1])),
        "ci_low": float(math.exp(beta[1] - 1.96 * se[1])),
        "ci_high": float(math.exp(beta[1] + 1.96 * se[1])),
        "pvalue": float(pvalue),
        "se": float(se[1]),
    }


def fit_logistic_ridge_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    random_seed: int,
    c_value: float,
) -> Dict[str, object]:
    model = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=5000,
        fit_intercept=False,
    )
    model.fit(X, y.astype(int))
    beta = float(model.coef_[0][1])

    rng = np.random.default_rng(random_seed)
    boot: List[float] = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_boot = y[idx]
        if len(np.unique(y_boot)) < 2:
            continue
        X_boot = X[idx]
        try:
            boot_model = LogisticRegression(
                C=c_value,
                solver="lbfgs",
                max_iter=5000,
                fit_intercept=False,
            )
            boot_model.fit(X_boot, y_boot.astype(int))
            boot.append(float(boot_model.coef_[0][1]))
        except Exception:
            continue

    if not boot:
        return {
            "success": False,
            "method": "ridge_bootstrap_failed",
            "reason": "no_successful_bootstrap_fit",
        }

    boot_arr = np.array(boot, dtype=float)
    ci_low = float(np.exp(np.quantile(boot_arr, 0.025)))
    ci_high = float(np.exp(np.quantile(boot_arr, 0.975)))
    p_boot = float(2.0 * min(np.mean(boot_arr >= 0), np.mean(boot_arr <= 0)))
    return {
        "success": True,
        "method": "ridge_bootstrap",
        "beta": beta,
        "or": float(np.exp(beta)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "pvalue": p_boot,
        "n_boot_success": int(len(boot)),
    }


def build_adjusted_rows(
    rows: Sequence[Dict[str, str]],
    n_boot: int,
    random_seed: int,
    ridge_c: float,
) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for outcome_column, outcome_label in OUTCOME_SPECS:
        local_rows: List[Dict[str, object]] = []
        pvalues: List[float] = []
        for feature_column, feature_label in FEATURE_SPECS:
            X, y, _ = design_matrix(rows, feature_column, outcome_column)
            fit = fit_logistic_mle(X, y)
            note = ""
            if fit.get("success"):
                row = dict(fit)
            else:
                note = str(fit.get("reason", "mle_failed"))
                row = fit_logistic_ridge_bootstrap(
                    X,
                    y,
                    n_boot=n_boot,
                    random_seed=random_seed,
                    c_value=ridge_c,
                )
                if note:
                    note = f"fallback_from_{note}"

            local_rows.append(
                {
                    "outcome_column": outcome_column,
                    "outcome_label": outcome_label,
                    "feature_column": feature_column,
                    "feature_label": feature_label,
                    "adjusted_method": row.get("method", ""),
                    "adjusted_odds_ratio": row.get("or", ""),
                    "adjusted_ci_low": row.get("ci_low", ""),
                    "adjusted_ci_high": row.get("ci_high", ""),
                    "adjusted_pvalue": row.get("pvalue", ""),
                    "model_note": note,
                    "n_boot_success": row.get("n_boot_success", ""),
                }
            )
            pvalues.append(parse_float(str(row.get("pvalue", "")), default=1.0))

        adjusted = bh_fdr(pvalues)
        for row, fdr in zip(local_rows, adjusted):
            row["adjusted_fdr_bh"] = fdr
            output.append(row)
    return output


def build_continuous_rows(rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for outcome_column, outcome_label in OUTCOME_SPECS:
        pvalues: List[float] = []
        local_rows: List[Dict[str, object]] = []
        group_rows = [row for row in rows if parse_int(row[outcome_column]) == 1]
        other_rows = [row for row in rows if parse_int(row[outcome_column]) == 0]
        for column, label in CONTINUOUS_SPECS:
            group_vals = [parse_float(row[column]) for row in group_rows if str(row.get(column, "")).strip()]
            other_vals = [parse_float(row[column]) for row in other_rows if str(row.get(column, "")).strip()]
            if not group_vals or not other_vals:
                pvalue = 1.0
                stat = 0.0
            else:
                stat, pvalue = mannwhitneyu(group_vals, other_vals, alternative="two-sided")
            row = {
                "outcome_column": outcome_column,
                "outcome_label": outcome_label,
                "feature_column": column,
                "feature_label": label,
                "group_median": statistics.median(group_vals) if group_vals else "",
                "other_median": statistics.median(other_vals) if other_vals else "",
                "group_mean": round(sum(group_vals) / len(group_vals), 6) if group_vals else "",
                "other_mean": round(sum(other_vals) / len(other_vals), 6) if other_vals else "",
                "median_difference": (
                    round(statistics.median(group_vals) - statistics.median(other_vals), 6)
                    if group_vals and other_vals
                    else ""
                ),
                "mannwhitney_u": float(stat),
                "pvalue": float(pvalue),
            }
            local_rows.append(row)
            pvalues.append(float(pvalue))

        adjusted = bh_fdr(pvalues)
        for row, fdr in zip(local_rows, adjusted):
            row["fdr_bh"] = fdr
            output.append(row)
    return output


def build_covariate_summary(rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for outcome_column, outcome_label in OUTCOME_SPECS:
        for group_value, group_name in [(1, "group"), (0, "other")]:
            subset = [row for row in rows if parse_int(row[outcome_column]) == group_value]
            output.append(
                {
                    "outcome_column": outcome_column,
                    "outcome_label": outcome_label,
                    "group_name": group_name,
                    "n": len(subset),
                    "median_length_bp": statistics.median(parse_float(row["length_bp"]) for row in subset),
                    "median_gc_fraction": statistics.median(parse_float(row["gc_fraction"]) for row in subset),
                    "median_overlapping_window_count": statistics.median(
                        parse_float(row["overlapping_window_count"]) for row in subset
                    ),
                    "median_core_boundary_fraction": statistics.median(
                        parse_float(row["core_boundary_fraction"]) for row in subset if str(row["core_boundary_fraction"]).strip()
                    ),
                    "median_core_nearest_boundary_distance_bp": statistics.median(
                        parse_float(row["core_nearest_boundary_distance_median_bp"])
                        for row in subset
                        if str(row["core_nearest_boundary_distance_median_bp"]).strip()
                    ),
                }
            )
    return output


def write_markdown(
    path: str,
    binary_rows: Sequence[Dict[str, object]],
    adjusted_rows: Sequence[Dict[str, object]],
    continuous_rows: Sequence[Dict[str, object]],
) -> None:
    binary_index = defaultdict(list)
    adjusted_index = defaultdict(list)
    continuous_index = defaultdict(list)
    for row in binary_rows:
        binary_index[row["outcome_column"]].append(row)
    for row in adjusted_rows:
        adjusted_index[row["outcome_column"]].append(row)
    for row in continuous_rows:
        continuous_index[row["outcome_column"]].append(row)

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# GAGGAW Subtype Statistical Tests\n\n")
        for outcome_column, outcome_label in OUTCOME_SPECS:
            handle.write(f"## {outcome_label}\n\n")

            sig_binary = [
                row
                for row in binary_index[outcome_column]
                if parse_float(row["fdr_bh"]) < 0.1
            ]
            sig_cont = [
                row
                for row in continuous_index[outcome_column]
                if parse_float(row["fdr_bh"]) < 0.1
            ]

            if sig_binary:
                handle.write("- FDR-supported binary enrichments:\n")
                for row in sorted(sig_binary, key=lambda item: parse_float(item["fdr_bh"])):
                    handle.write(
                        f"  - `{row['feature_label']}`: OR=`{finite_text(parse_float(row['odds_ratio']))}`, "
                        f"95% CI=`[{finite_text(parse_float(row['ci_low']))}, {finite_text(parse_float(row['ci_high']))}]`, "
                        f"Fisher p=`{finite_text(parse_float(row['fisher_pvalue']))}`, FDR=`{finite_text(parse_float(row['fdr_bh']))}`\n"
                    )
            else:
                handle.write("- No binary feature survives FDR < 0.1 in the unadjusted Fisher screen.\n")

            if sig_cont:
                handle.write("- FDR-supported continuous contrasts:\n")
                for row in sorted(sig_cont, key=lambda item: parse_float(item["fdr_bh"])):
                    handle.write(
                        f"  - `{row['feature_label']}`: group median=`{finite_text(parse_float(row['group_median']))}`, "
                        f"other median=`{finite_text(parse_float(row['other_median']))}`, "
                        f"p=`{finite_text(parse_float(row['pvalue']))}`, FDR=`{finite_text(parse_float(row['fdr_bh']))}`\n"
                    )
            else:
                handle.write("- No continuous feature survives FDR < 0.1 in the Mann-Whitney screen.\n")

            handle.write("- Adjusted logistic models controlling for log-length, GC, and log-window count:\n")
            for row in adjusted_index[outcome_column]:
                handle.write(
                    f"  - `{row['feature_label']}`: adjusted OR=`{finite_text(parse_float(str(row['adjusted_odds_ratio']), default=float('nan')) if str(row['adjusted_odds_ratio'])!='' else float('nan'))}`, "
                    f"95% CI=`[{finite_text(parse_float(str(row['adjusted_ci_low']), default=float('nan')) if str(row['adjusted_ci_low'])!='' else float('nan'))}, "
                    f"{finite_text(parse_float(str(row['adjusted_ci_high']), default=float('nan')) if str(row['adjusted_ci_high'])!='' else float('nan'))}]`, "
                    f"p=`{finite_text(parse_float(str(row['adjusted_pvalue']), default=float('nan')) if str(row['adjusted_pvalue'])!='' else float('nan'))}`, "
                    f"FDR=`{finite_text(parse_float(str(row['adjusted_fdr_bh']), default=float('nan')) if str(row.get('adjusted_fdr_bh', ''))!='' else float('nan'))}`, "
                    f"method=`{row['adjusted_method']}`"
                    + (f", note=`{row['model_note']}`" if row.get("model_note") else "")
                    + "\n"
                )
            handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fisher/FDR and adjusted logistic models for GAGGAW GI subtypes.")
    parser.add_argument("--interval_summary_csv", required=True)
    parser.add_argument("--genome_fasta", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--bootstrap_reps", type=int, default=1000)
    parser.add_argument("--ridge_c", type=float, default=10.0)
    parser.add_argument("--random_seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = read_csv(args.interval_summary_csv)
    add_gc_fraction(rows, args.genome_fasta)

    binary_rows = build_binary_stats(rows)
    adjusted_rows = build_adjusted_rows(
        rows,
        n_boot=args.bootstrap_reps,
        random_seed=args.random_seed,
        ridge_c=args.ridge_c,
    )
    continuous_rows = build_continuous_rows(rows)
    covariate_rows = build_covariate_summary(rows)

    write_csv(
        os.path.join(args.out_dir, "gaggaw_subtype_binary_stats.csv"),
        [
            "outcome_column",
            "outcome_label",
            "feature_column",
            "feature_label",
            "group_with_feature",
            "group_without_feature",
            "other_with_feature",
            "other_without_feature",
            "group_fraction",
            "other_fraction",
            "odds_ratio",
            "ci_low",
            "ci_high",
            "fisher_pvalue",
            "fdr_bh",
        ],
        binary_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_subtype_adjusted_logistic.csv"),
        [
            "outcome_column",
            "outcome_label",
            "feature_column",
            "feature_label",
            "adjusted_method",
            "adjusted_odds_ratio",
            "adjusted_ci_low",
            "adjusted_ci_high",
            "adjusted_pvalue",
            "adjusted_fdr_bh",
            "model_note",
            "n_boot_success",
        ],
        adjusted_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_subtype_continuous_stats.csv"),
        [
            "outcome_column",
            "outcome_label",
            "feature_column",
            "feature_label",
            "group_median",
            "other_median",
            "group_mean",
            "other_mean",
            "median_difference",
            "mannwhitney_u",
            "pvalue",
            "fdr_bh",
        ],
        continuous_rows,
    )

    write_csv(
        os.path.join(args.out_dir, "gaggaw_subtype_covariate_summary.csv"),
        [
            "outcome_column",
            "outcome_label",
            "group_name",
            "n",
            "median_length_bp",
            "median_gc_fraction",
            "median_overlapping_window_count",
            "median_core_boundary_fraction",
            "median_core_nearest_boundary_distance_bp",
        ],
        covariate_rows,
    )

    write_markdown(
        os.path.join(args.out_dir, "gaggaw_subtype_stats.md"),
        binary_rows=binary_rows,
        adjusted_rows=adjusted_rows,
        continuous_rows=continuous_rows,
    )

    print(f"Wrote subtype stats to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
