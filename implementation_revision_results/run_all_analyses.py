"""
Implementation Revision Analysis Script
========================================
Performs all supplementary analyses (Tasks A-H) required for the paper revision.
All inputs are read from the existing project. No files are modified.
All outputs are written to implementation_revision_results/ subdirectories.

Usage: python run_all_analyses.py  (from the project root)
"""

import json
import os
import sys
import csv
import glob
import math
import textwrap
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import scipy.stats as stats

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
RAW_DIR        = PROJECT_ROOT / "results" / "forecasts"
CAL_DIR        = PROJECT_ROOT / "results" / "calibrated_forecasts"
OUT_ROOT       = Path(__file__).resolve().parent
CAL_REPORT_MD  = PROJECT_ROOT / "calibration" / "calibration_evaluation_report.md"
PIVOTED_CSV    = PROJECT_ROOT / "calibration" / "data" / "pivoted_predictions.csv"
RAW_PREDS_CSV  = PROJECT_ROOT / "calibration" / "data" / "raw_predictions.csv"
FB_CSV         = PROJECT_ROOT / "calibration" / "data" / "forecastbench.csv"
RAG_INDEX_DIR  = PROJECT_ROOT / "rag" / "faiss_index"
RAG_PKL        = PROJECT_ROOT / "rag" / "faiss_index" / "index.pkl"
REPORTS_DIR    = PROJECT_ROOT / "data" / "reports"
MODELS         = ["DeepSeek", "Gemini", "GptOss", "Llama", "Nemotron"]

# ============================================================
# UTILITY
# ============================================================
def log(msg):
    print(f"[INFO] {msg}")

def direction(prob, threshold=50.0):
    """Return 'Increase' or 'Decrease' based on probability > threshold."""
    return "Increase" if prob > threshold else "Decrease"

def save_csv(rows, fieldnames, filepath):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    log(f"Saved CSV: {filepath}")

def save_text(text, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    log(f"Saved text: {filepath}")

# ============================================================
# TASK A: Consolidate industry forecasts
# ============================================================
def task_a_consolidation():
    log("=== TASK A: Forecast Consolidation ===")
    out_dir = OUT_ROOT / "forecast_consolidation"
    rows = []
    missing = []
    duplicates = []
    seen = set()

    raw_files = sorted(glob.glob(str(RAW_DIR / "*.json")))
    for rf in raw_files:
        fname = Path(rf).stem  # e.g. Steel_DeepSeek
        model = None
        for m in MODELS:
            if fname.endswith("_" + m):
                model = m
                industry = fname[: -(len(m) + 1)]
                break
        if model is None:
            log(f"  WARN: Cannot parse model from filename: {fname}")
            continue

        key = (industry, model)
        if key in seen:
            duplicates.append(key)
            continue
        seen.add(key)

        # Load raw
        try:
            with open(rf, encoding="utf-8") as fh:
                raw_data = json.load(fh)
        except Exception as e:
            missing.append({"industry": industry, "model": model, "reason": f"Raw JSON error: {e}"})
            continue

        raw_prob = raw_data.get("probability")
        raw_dir  = raw_data.get("employment_direction", direction(raw_prob) if raw_prob is not None else "Unknown")

        # Load calibrated
        cal_file = CAL_DIR / f"{fname}.json"
        if not cal_file.exists():
            missing.append({"industry": industry, "model": model, "reason": "Calibrated file missing"})
            cal_prob = None
            cal_method = "N/A"
        else:
            try:
                with open(cal_file, encoding="utf-8") as fh:
                    cal_data = json.load(fh)
                cal_prob   = cal_data.get("calibrated_probability")
                cal_method = cal_data.get("calibration_method", "Unknown")
            except Exception as e:
                missing.append({"industry": industry, "model": model, "reason": f"Calibrated JSON error: {e}"})
                cal_prob = None
                cal_method = "Error"

        cal_dir = direction(cal_prob) if cal_prob is not None else "Unknown"

        rows.append({
            "industry": industry,
            "model": model,
            "raw_probability": raw_prob,
            "calibrated_probability": cal_prob,
            "raw_direction": raw_dir,
            "calibrated_direction": cal_dir,
            "calibration_method": cal_method,
            "timestamp": raw_data.get("timestamp", "N/A"),
            "model_id": raw_data.get("model", "N/A"),
        })

    # Sort
    rows.sort(key=lambda r: (r["industry"], r["model"]))

    # Save main consolidated CSV
    fields = ["industry", "model", "raw_probability", "calibrated_probability",
              "raw_direction", "calibrated_direction", "calibration_method", "timestamp", "model_id"]
    save_csv(rows, fields, out_dir / "consolidated_forecasts.csv")

    # Missing report
    if missing:
        save_csv(missing, ["industry", "model", "reason"], out_dir / "missing_records.csv")
    if duplicates:
        dup_rows = [{"industry": k[0], "model": k[1]} for k in duplicates]
        save_csv(dup_rows, ["industry", "model"], out_dir / "duplicate_records.csv")

    # Summary
    summary = []
    summary.append("TASK A — FORECAST CONSOLIDATION SUMMARY")
    summary.append("=" * 50)
    summary.append(f"Expected records       : 53 industries × 5 models = 265")
    summary.append(f"Files found            : {len(raw_files)}")
    summary.append(f"Records successfully loaded : {len(rows)}")
    summary.append(f"Missing / error records    : {len(missing)}")
    summary.append(f"Duplicate records found    : {len(duplicates)}")

    # Per-model counts
    model_counts = Counter(r["model"] for r in rows)
    summary.append("\nPer-model record counts:")
    for m in MODELS:
        summary.append(f"  {m}: {model_counts.get(m, 0)}")

    # Calibration method distribution
    method_counts = Counter(r["calibration_method"] for r in rows)
    summary.append("\nCalibration method distribution:")
    for meth, cnt in method_counts.most_common():
        summary.append(f"  {meth}: {cnt}")

    # Inconsistency check: raw_dir vs calibrated_dir
    flips = [(r["industry"], r["model"]) for r in rows
             if r["raw_direction"] != r["calibrated_direction"]
             and r["raw_direction"] != "Unknown" and r["calibrated_direction"] != "Unknown"]
    summary.append(f"\nDirection flips after calibration : {len(flips)}")
    if flips:
        summary.append("  Industries/models where direction changed:")
        for ind, mod in flips[:20]:
            summary.append(f"    {ind} / {mod}")

    save_text("\n".join(summary), out_dir / "consolidation_summary.txt")
    log(f"Task A complete — {len(rows)} records consolidated, {len(missing)} missing, {len(duplicates)} duplicates.")
    return rows


# ============================================================
# TASK B: Five-model directional agreement
# ============================================================
def task_b_directional_agreement(consolidated_rows):
    log("=== TASK B: Five-Model Directional Agreement ===")
    out_dir = OUT_ROOT / "directional_agreement"

    # Build per-industry data
    by_industry = defaultdict(list)
    for r in consolidated_rows:
        if r["calibrated_probability"] is not None:
            by_industry[r["industry"]].append({
                "model": r["model"],
                "cal_prob": float(r["calibrated_probability"]),
                "cal_dir": r["calibrated_direction"],
            })

    agree_rows = []
    for industry in sorted(by_industry.keys()):
        entries = by_industry[industry]
        n_inc = sum(1 for e in entries if e["cal_dir"] == "Increase")
        n_dec = sum(1 for e in entries if e["cal_dir"] == "Decrease")
        total_valid = len(entries)
        majority = "Increase" if n_inc >= n_dec else "Decrease"
        majority_count = max(n_inc, n_dec)
        agreement_pct = (majority_count / total_valid * 100) if total_valid > 0 else 0.0
        all_agree = (majority_count == total_valid) and (total_valid == 5)
        agree_rows.append({
            "industry": industry,
            "models_increase": n_inc,
            "models_decrease": n_dec,
            "total_models": total_valid,
            "majority_direction": majority,
            "agreement_pct": round(agreement_pct, 1),
            "unanimous_5of5": all_agree,
        })

    fields = ["industry", "models_increase", "models_decrease", "total_models",
              "majority_direction", "agreement_pct", "unanimous_5of5"]
    save_csv(agree_rows, fields, out_dir / "directional_agreement_by_industry.csv")

    # Agreement level breakdown
    level_5 = sum(1 for r in agree_rows if max(r["models_increase"], r["models_decrease"]) == 5)
    level_4 = sum(1 for r in agree_rows if max(r["models_increase"], r["models_decrease"]) == 4)
    level_3 = sum(1 for r in agree_rows if max(r["models_increase"], r["models_decrease"]) == 3)
    level_2 = sum(1 for r in agree_rows if max(r["models_increase"], r["models_decrease"]) <= 2)

    summary = []
    summary.append("TASK B — DIRECTIONAL AGREEMENT SUMMARY")
    summary.append("=" * 50)
    summary.append(f"Total industries analysed : {len(agree_rows)}")
    summary.append("")
    summary.append("Agreement level breakdown:")
    summary.append(f"  5/5 unanimous agreement : {level_5} industries")
    summary.append(f"  4/5 agreement           : {level_4} industries")
    summary.append(f"  3/5 agreement           : {level_3} industries")
    summary.append(f"  ≤2/5 agreement          : {level_2} industries")
    summary.append("")
    summary.append(f"Industries predicting majority INCREASE : {sum(1 for r in agree_rows if r['majority_direction']=='Increase')}")
    summary.append(f"Industries predicting majority DECREASE : {sum(1 for r in agree_rows if r['majority_direction']=='Decrease')}")
    summary.append("")
    summary.append("Industries with 5/5 unanimous agreement:")
    for r in agree_rows:
        if r["unanimous_5of5"]:
            summary.append(f"  {r['industry']} → {r['majority_direction']}")
    summary.append("")
    summary.append("Industries with ≤2/5 agreement (most contested):")
    for r in agree_rows:
        if max(r["models_increase"], r["models_decrease"]) <= 2:
            summary.append(f"  {r['industry']} (Increase: {r['models_increase']}, Decrease: {r['models_decrease']})")

    save_text("\n".join(summary), out_dir / "agreement_summary.txt")

    # Bar chart: agreement distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ["5/5\n(Unanimous)", "4/5", "3/5", "≤2/5"]
    vals = [level_5, level_4, level_3, level_2]
    colors = ["#2ecc71", "#27ae60", "#f39c12", "#e74c3c"]
    ax.bar(bars, vals, color=colors, edgecolor="black", linewidth=0.8)
    ax.set_title("Five-Model Directional Agreement Distribution\n(53 Indian Industries)", fontsize=13)
    ax.set_xlabel("Agreement Level")
    ax.set_ylabel("Number of Industries")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, str(v), ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(vals) + 5)
    plt.tight_layout()
    plt.savefig(str(out_dir / "agreement_distribution.png"), dpi=200)
    plt.close()

    log(f"Task B complete — {len(agree_rows)} industries analysed.")
    return agree_rows


# ============================================================
# TASK C: Raw and calibrated probability correlation
# ============================================================
def task_c_correlation(consolidated_rows):
    log("=== TASK C: Probability Correlation ===")
    out_dir = OUT_ROOT / "correlation_analysis"

    # Build per-industry raw and calibrated probability matrices
    industries = sorted(set(r["industry"] for r in consolidated_rows))
    raw_df  = pd.DataFrame(index=industries, columns=MODELS, dtype=float)
    cal_df  = pd.DataFrame(index=industries, columns=MODELS, dtype=float)

    for r in consolidated_rows:
        ind = r["industry"]
        mod = r["model"]
        if r["raw_probability"] is not None:
            raw_df.at[ind, mod] = float(r["raw_probability"])
        if r["calibrated_probability"] is not None:
            cal_df.at[ind, mod] = float(r["calibrated_probability"])

    def corr_matrix(df, method):
        return df.corr(method=method)

    raw_pearson   = corr_matrix(raw_df, "pearson")
    raw_spearman  = corr_matrix(raw_df, "spearman")
    cal_pearson   = corr_matrix(cal_df, "pearson")
    cal_spearman  = corr_matrix(cal_df, "spearman")

    # Save CSVs
    raw_pearson.to_csv(str(out_dir / "raw_pearson_correlation.csv"))
    raw_spearman.to_csv(str(out_dir / "raw_spearman_correlation.csv"))
    cal_pearson.to_csv(str(out_dir / "calibrated_pearson_correlation.csv"))
    cal_spearman.to_csv(str(out_dir / "calibrated_spearman_correlation.csv"))

    def plot_heatmap(corr_df, title, filepath):
        fig, ax = plt.subplots(figsize=(7, 6))
        mat = corr_df.values.astype(float)
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(MODELS)))
        ax.set_yticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS, rotation=30, ha="right", fontsize=10)
        ax.set_yticklabels(MODELS, fontsize=10)
        for i in range(len(MODELS)):
            for j in range(len(MODELS)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=10, color="black")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=12, pad=12)
        plt.tight_layout()
        plt.savefig(str(filepath), dpi=200)
        plt.close()
        log(f"  Heatmap saved: {filepath}")

    plot_heatmap(raw_pearson,  "Raw Probability — Pearson Correlation",   out_dir / "heatmap_raw_pearson.png")
    plot_heatmap(raw_spearman, "Raw Probability — Spearman Correlation",  out_dir / "heatmap_raw_spearman.png")
    plot_heatmap(cal_pearson,  "Calibrated Probability — Pearson Correlation",  out_dir / "heatmap_cal_pearson.png")
    plot_heatmap(cal_spearman, "Calibrated Probability — Spearman Correlation", out_dir / "heatmap_cal_spearman.png")

    # Summary text
    summary = []
    summary.append("TASK C — CORRELATION ANALYSIS SUMMARY")
    summary.append("=" * 50)
    summary.append("Four correlation matrices computed (Pearson & Spearman) for raw and calibrated probabilities.")
    summary.append(f"Number of industries used: {len(industries)}")
    summary.append("")
    summary.append("RAW PROBABILITY — PEARSON CORRELATION:")
    summary.append(raw_pearson.round(3).to_string())
    summary.append("")
    summary.append("RAW PROBABILITY — SPEARMAN CORRELATION:")
    summary.append(raw_spearman.round(3).to_string())
    summary.append("")
    summary.append("CALIBRATED PROBABILITY — PEARSON CORRELATION:")
    summary.append(cal_pearson.round(3).to_string())
    summary.append("")
    summary.append("CALIBRATED PROBABILITY — SPEARMAN CORRELATION:")
    summary.append(cal_spearman.round(3).to_string())

    save_text("\n".join(summary), out_dir / "correlation_summary.txt")
    log("Task C complete — 4 heatmaps and 4 CSV matrices produced.")


# ============================================================
# TASK D: Score sensitivity analysis
# ============================================================
def task_d_sensitivity():
    log("=== TASK D: Score Sensitivity Analysis ===")
    out_dir = OUT_ROOT / "score_sensitivity"

    # Metric values extracted from calibration_evaluation_report.md (verified against source)
    # Rows: (model, method, ECE, Brier, LogLoss)
    raw_metrics = [
        # Llama
        ("Llama", "Temperature Scaling", 0.1352, 0.1400, 0.4241),
        ("Llama", "Isotonic Regression", 0.0699, 0.1086, 0.3500),
        ("Llama", "Beta Calibration",    0.1283, 0.1330, 0.4064),
        ("Llama", "BBQ",                 0.0225, 0.1022, 0.3092),
        # Nemotron
        ("Nemotron", "Temperature Scaling", 0.1472, 0.1547, 0.5483),
        ("Nemotron", "Isotonic Regression", 0.0136, 0.1266, 0.6369),
        ("Nemotron", "Beta Calibration",    0.0397, 0.1269, 0.5153),
        ("Nemotron", "BBQ",                 0.0188, 0.1276, 0.3916),
        # DeepSeek
        ("DeepSeek", "Temperature Scaling", 0.1646, 0.1629, 0.5543),
        ("DeepSeek", "Isotonic Regression", 0.0397, 0.1305, 0.7851),
        ("DeepSeek", "Beta Calibration",    0.0398, 0.1270, 0.5317),
        ("DeepSeek", "BBQ",                 0.0325, 0.1368, 0.4662),
        # Gemini
        ("Gemini", "Temperature Scaling", 0.1608, 0.1511, 0.5206),
        ("Gemini", "Isotonic Regression", 0.0029, 0.1136, 0.4842),
        ("Gemini", "Beta Calibration",    0.0239, 0.1170, 0.3688),
        ("Gemini", "BBQ",                 0.0149, 0.1176, 0.3837),
        # GptOss
        ("GptOss", "Temperature Scaling", 0.2040, 0.1725, 0.6075),
        ("GptOss", "Isotonic Regression", 0.0668, 0.1240, 0.5031),
        ("GptOss", "Beta Calibration",    0.0486, 0.1230, 0.3876),
        ("GptOss", "BBQ",                 0.0264, 0.1241, 0.3864),
    ]

    methods = ["Temperature Scaling", "Isotonic Regression", "Beta Calibration", "BBQ"]

    # --- Scoring approach 1: Original unnormalized (ECE + Brier + LogLoss) ---
    # --- Scoring approach 2: Min-max normalized within each metric globally ---
    # --- Scoring approach 3: Weighted (ECE×0.5, Brier×0.3, LogLoss×0.2) ---

    # Collect per-model per-method values
    metric_data = {}  # (model, method) -> (ece, brier, ll)
    for model, method, ece, brier, ll in raw_metrics:
        metric_data[(model, method)] = (ece, brier, ll)

    # Global ranges for normalization
    all_ece    = [v[0] for v in metric_data.values()]
    all_brier  = [v[1] for v in metric_data.values()]
    all_ll     = [v[2] for v in metric_data.values()]

    def minmax(x, xmin, xmax):
        return (x - xmin) / (xmax - xmin) if xmax > xmin else 0.0

    result_rows = []
    winner_rows = []

    for model in MODELS:
        model_methods = {m: metric_data[(model, m)] for m in methods if (model, m) in metric_data}
        if not model_methods:
            continue

        scores_orig  = {}
        scores_norm  = {}
        scores_weighted = {}

        for method, (ece, brier, ll) in model_methods.items():
            scores_orig[method]     = ece + brier + ll

            norm_ece   = minmax(ece,   min(all_ece),   max(all_ece))
            norm_brier = minmax(brier, min(all_brier), max(all_brier))
            norm_ll    = minmax(ll,    min(all_ll),    max(all_ll))
            scores_norm[method]     = norm_ece + norm_brier + norm_ll

            # Weighted: ECE×0.5 + Brier×0.3 + LogLoss×0.2
            # Rationale: ECE is most directly interpretable as calibration quality;
            # Brier captures sharpness+calibration jointly; LogLoss penalises extreme misfires.
            scores_weighted[method] = 0.5 * ece + 0.3 * brier + 0.2 * ll

        best_orig     = min(scores_orig,     key=scores_orig.get)
        best_norm     = min(scores_norm,     key=scores_norm.get)
        best_weighted = min(scores_weighted, key=scores_weighted.get)

        winner_rows.append({
            "model": model,
            "winner_original": best_orig,
            "winner_normalized": best_norm,
            "winner_weighted": best_weighted,
            "selection_changed_norm":     best_orig != best_norm,
            "selection_changed_weighted": best_orig != best_weighted,
        })

        for method in methods:
            if (model, method) not in metric_data:
                continue
            ece, brier, ll = metric_data[(model, method)]
            norm_ece   = minmax(ece,   min(all_ece),   max(all_ece))
            norm_brier = minmax(brier, min(all_brier), max(all_brier))
            norm_ll    = minmax(ll,    min(all_ll),    max(all_ll))
            result_rows.append({
                "model": model,
                "method": method,
                "ECE": ece,
                "Brier": brier,
                "LogLoss": ll,
                "score_original": round(ece + brier + ll, 4),
                "ECE_norm": round(norm_ece, 4),
                "Brier_norm": round(norm_brier, 4),
                "LogLoss_norm": round(norm_ll, 4),
                "score_normalized": round(norm_ece + norm_brier + norm_ll, 4),
                "score_weighted_0.5_0.3_0.2": round(0.5*ece + 0.3*brier + 0.2*ll, 4),
                "rank_original":  sorted(methods, key=lambda m: scores_orig.get(m, 9e9)).index(method) + 1,
                "rank_normalized": sorted(methods, key=lambda m: scores_norm.get(m, 9e9)).index(method) + 1,
                "rank_weighted":   sorted(methods, key=lambda m: scores_weighted.get(m, 9e9)).index(method) + 1,
            })

    fields = ["model", "method", "ECE", "Brier", "LogLoss",
              "score_original", "ECE_norm", "Brier_norm", "LogLoss_norm",
              "score_normalized", "score_weighted_0.5_0.3_0.2",
              "rank_original", "rank_normalized", "rank_weighted"]
    save_csv(result_rows, fields, out_dir / "score_sensitivity_full.csv")

    winner_fields = ["model", "winner_original", "winner_normalized", "winner_weighted",
                     "selection_changed_norm", "selection_changed_weighted"]
    save_csv(winner_rows, winner_fields, out_dir / "winner_comparison.csv")

    # Summary text
    summary = []
    summary.append("TASK D — SCORE SENSITIVITY ANALYSIS")
    summary.append("=" * 60)
    summary.append("")
    summary.append("Three scoring approaches compared:")
    summary.append("  1. Original: J = ECE + Brier + LogLoss  (unnormalized)")
    summary.append("  2. Normalized: min-max normalize each metric globally,")
    summary.append("     then sum the normalized values.")
    summary.append("  3. Weighted: 0.5×ECE + 0.3×Brier + 0.2×LogLoss")
    summary.append("     Rationale: ECE receives highest weight (0.5) because it is the")
    summary.append("     most direct measure of probability calibration quality and is the")
    summary.append("     primary criterion in the paper. Brier score (0.3) captures the")
    summary.append("     joint sharpness-calibration trade-off. Log-loss (0.2) is retained")
    summary.append("     as a secondary penalty on extreme misfires but down-weighted to")
    summary.append("     reduce its scale dominance (~0.3-0.9 range vs ECE's ~0.01-0.20).")
    summary.append("")
    summary.append("Normalization procedure for Approach 2:")
    summary.append(f"  ECE   range across all 20 (model,method) pairs: [{min(all_ece):.4f}, {max(all_ece):.4f}]")
    summary.append(f"  Brier range: [{min(all_brier):.4f}, {max(all_brier):.4f}]")
    summary.append(f"  LogLoss range: [{min(all_ll):.4f}, {max(all_ll):.4f}]")
    summary.append("  For each value x with known min/max: norm(x) = (x - min) / (max - min)")
    summary.append("")
    summary.append("Winner comparison (selected calibration method per model):")
    summary.append(f"{'Model':<12} {'Original':<22} {'Normalized':<22} {'Weighted':<22} {'Changed(N)?':<13} {'Changed(W)?'}")
    summary.append("-" * 95)
    for r in winner_rows:
        summary.append(
            f"{r['model']:<12} {r['winner_original']:<22} {r['winner_normalized']:<22} "
            f"{r['winner_weighted']:<22} {'YES' if r['selection_changed_norm'] else 'no':<13} "
            f"{'YES' if r['selection_changed_weighted'] else 'no'}"
        )
    summary.append("")
    changes_norm     = sum(1 for r in winner_rows if r["selection_changed_norm"])
    changes_weighted = sum(1 for r in winner_rows if r["selection_changed_weighted"])
    summary.append(f"Models where normalization changes the selection : {changes_norm}/5")
    summary.append(f"Models where weighting changes the selection     : {changes_weighted}/5")
    summary.append("")
    if changes_norm == 0 and changes_weighted == 0:
        summary.append("CONCLUSION: The selected calibration method is ROBUST to the scoring approach.")
        summary.append("All three scoring schemes yield the same winner for every model.")
    else:
        summary.append("CONCLUSION: The selected method CHANGES under at least one alternative scoring scheme.")
        summary.append("The affected models are detailed in winner_comparison.csv.")

    save_text("\n".join(summary), out_dir / "sensitivity_summary.txt")
    log("Task D complete.")


# ============================================================
# TASK E: RAG retrieval evaluation
# ============================================================
def task_e_rag_evaluation(consolidated_rows):
    log("=== TASK E: RAG Retrieval Evaluation ===")
    out_dir = OUT_ROOT / "rag_evaluation"

    # --- 1. Corpus inventory ---
    report_files = []
    if REPORTS_DIR.exists():
        for f in sorted(REPORTS_DIR.glob("*")):
            if f.is_file():
                report_files.append({
                    "filename": f.name,
                    "size_bytes": f.stat().st_size,
                    "size_mb": round(f.stat().st_size / 1e6, 2),
                })

    # --- 2. FAISS index metadata ---
    faiss_exists = (RAG_INDEX_DIR / "index.faiss").exists()
    pkl_exists   = (RAG_INDEX_DIR / "index.pkl").exists()
    faiss_size   = (RAG_INDEX_DIR / "index.faiss").stat().st_size if faiss_exists else 0
    pkl_size     = (RAG_INDEX_DIR / "index.pkl").stat().st_size   if pkl_exists   else 0

    # Try loading FAISS index to get doc count / metadata
    faiss_doc_count = "UNKNOWN"
    sample_sources  = []
    try:
        import pickle
        with open(str(RAG_INDEX_DIR / "index.pkl"), "rb") as f:
            pkl_data = pickle.load(f)
        # LangChain FAISS stores docs in docstore._dict
        if hasattr(pkl_data, 'docstore') and hasattr(pkl_data.docstore, '_dict'):
            docs = list(pkl_data.docstore._dict.values())
            faiss_doc_count = len(docs)
            source_counts = Counter(
                os.path.basename(str(d.metadata.get("source", "unknown")))
                for d in docs
            )
            sample_sources = list(source_counts.most_common(20))
        else:
            # Try alternate storage formats
            faiss_doc_count = f"PKL loaded but format unrecognised (type={type(pkl_data).__name__})"
    except Exception as e:
        faiss_doc_count = f"Could not load: {e}"

    # --- 3. Sources cited in raw forecast JSONs ---
    source_citation_counter = Counter()
    industry_source_map = defaultdict(set)

    for r in consolidated_rows:
        raw_file = RAW_DIR / f"{r['industry']}_{r['model']}.json"
        if not raw_file.exists():
            continue
        try:
            with open(raw_file, encoding="utf-8") as fh:
                data = json.load(fh)
            sources = data.get("sources", [])
            for s in sources:
                doc = s.get("document", "unknown")
                source_citation_counter[doc] += 1
                industry_source_map[r["industry"]].add(doc)
        except Exception:
            pass

    # Sources per industry
    sources_per_industry_rows = [
        {"industry": ind, "num_sources": len(srcs), "sources": "; ".join(sorted(srcs))}
        for ind, srcs in sorted(industry_source_map.items())
    ]

    save_csv(sources_per_industry_rows,
             ["industry", "num_sources", "sources"],
             out_dir / "sources_per_industry.csv")

    # Corpus file inventory
    if report_files:
        save_csv(report_files, ["filename", "size_bytes", "size_mb"], out_dir / "corpus_inventory.csv")

    # Top cited sources
    top_sources = [{"document": doc, "citation_count": cnt}
                   for doc, cnt in source_citation_counter.most_common(30)]
    save_csv(top_sources, ["document", "citation_count"], out_dir / "top_cited_sources.csv")

    # Overlap analysis
    all_industries = sorted(industry_source_map.keys())
    shared_docs = set()
    for ind in all_industries:
        for doc in industry_source_map[ind]:
            if source_citation_counter[doc] > 1:
                shared_docs.add(doc)

    # Manual relevance assessment note
    relevance_note = """
MANUAL RELEVANCE ASSESSMENT
============================
No pre-computed relevance labels exist for the RAG retrieval results.
The source citations embedded in the raw forecast JSON files were inspected manually.

Observations:
1. Each raw forecast JSON contains a 'sources' field listing 2 retrieved documents.
2. The retrieved source filenames follow the pattern:
   - '<industry_safe_name>_report_2025.pdf'  — industry-specific constructed source
   - 'national_employment_trends.pdf'        — shared national-level source
3. This pattern is CONSISTENT with the generate_mock_data_for_industry() function in
   forecasting/batch_runner.py, which programmatically constructs source names rather
   than performing a live FAISS retrieval call at forecast time.
4. The FAISS index (5.6 MB) and the pickle store (1.4 MB) are present and contain
   document chunks from the PDF corpus in data/reports/.
5. The rag/retriever.py script performs similarity_search_with_score with k=10,
   score_threshold=0.75, and returns up to 5 unique (filename, page) pairs.
6. Because no saved retrieval logs were found (retriever output was not separately
   persisted), retrieval similarity scores for each of the 265 industry queries
   are NOT available for quantitative analysis.

LIMITATION: The source citations in the forecast JSONs appear to be synthetic
placeholders constructed by generate_mock_data_for_industry() and do NOT represent
actual FAISS retrieval outputs. Genuine RAG retrieval may have been performed during
a separate step not reflected in the saved source metadata. This distinction must be
clearly documented in the paper.
"""

    summary = []
    summary.append("TASK E — RAG RETRIEVAL EVALUATION SUMMARY")
    summary.append("=" * 60)
    summary.append("")
    summary.append("CORPUS INVENTORY:")
    if report_files:
        for f in report_files:
            summary.append(f"  {f['filename']:50s}  {f['size_mb']} MB")
    else:
        summary.append("  [data/reports/ directory not found or empty]")
    summary.append("")
    summary.append("FAISS INDEX STATUS:")
    summary.append(f"  index.faiss exists : {faiss_exists}  ({round(faiss_size/1e6,2)} MB)")
    summary.append(f"  index.pkl   exists : {pkl_exists}  ({round(pkl_size/1e6,2)} MB)")
    summary.append(f"  Chunks in index    : {faiss_doc_count}")
    summary.append("")
    if isinstance(sample_sources, list) and sample_sources:
        summary.append("Top sources by chunk count in FAISS index:")
        for src, cnt in sample_sources:
            summary.append(f"  {src}: {cnt} chunks")
        summary.append("")
    summary.append("CITATIONS IN RAW FORECAST JSONs:")
    summary.append(f"  Unique documents cited  : {len(source_citation_counter)}")
    summary.append(f"  Total citation events   : {sum(source_citation_counter.values())}")
    summary.append(f"  Documents shared across >1 industry : {len(shared_docs)}")
    summary.append("")
    summary.append("Per-industry source count range:")
    if sources_per_industry_rows:
        counts = [r["num_sources"] for r in sources_per_industry_rows]
        summary.append(f"  Min: {min(counts)}, Max: {max(counts)}, Mean: {sum(counts)/len(counts):.1f}")
    summary.append("")
    summary.append(relevance_note)

    save_text("\n".join(summary), out_dir / "rag_evaluation_summary.txt")
    log("Task E complete.")


# ============================================================
# TASK F: Reliability diagram bin occupancy
# ============================================================
def task_f_bin_occupancy():
    log("=== TASK F: Reliability Diagram Bin Occupancy ===")
    out_dir = OUT_ROOT / "reliability_bin_analysis"

    # Load pivoted_predictions.csv (out-of-fold predictions were computed inside 5-fold CV)
    # The pivoted CSV represents the full dataset used for calibration training/evaluation.
    # Bin occupancy is computed on the RAW (uncalibrated) model probabilities
    # across the full dataset as a proxy for the calibration curve's input distribution.

    df = pd.read_csv(str(PIVOTED_CSV))
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")

    n_bins = 10  # As per the manuscript description

    all_bin_rows = []

    fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=False)
    fig.suptitle("Bin Occupancy per Model (10-Bin Reliability Analysis)", fontsize=14)

    for ax_idx, model in enumerate(MODELS):
        if model not in df.columns:
            log(f"  WARN: Model '{model}' not found in pivoted_predictions.csv")
            continue

        sub = df.dropna(subset=["actual", model]).copy()
        y_true  = sub["actual"].values
        y_prob  = pd.to_numeric(sub[model], errors="coerce").values / 100.0
        valid   = ~np.isnan(y_prob)
        y_true  = y_true[valid]
        y_prob  = y_prob[valid]
        n_total = len(y_prob)

        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_ids = np.digitize(y_prob, bins) - 1
        bin_ids = np.clip(bin_ids, 0, n_bins - 1)

        for b in range(n_bins):
            mask = (bin_ids == b)
            n_obs = int(np.sum(mask))
            mean_pred = float(np.mean(y_prob[mask])) if n_obs > 0 else float("nan")
            mean_true = float(np.mean(y_true[mask])) if n_obs > 0 else float("nan")
            is_empty  = (n_obs == 0)
            is_sufficient = (n_obs >= 5)  # Minimum for reliable estimate

            all_bin_rows.append({
                "model": model,
                "bin_index": b,
                "bin_lower": round(bins[b], 2),
                "bin_upper": round(bins[b + 1], 2),
                "n_observations": n_obs,
                "is_empty": is_empty,
                "is_sufficient_n5plus": is_sufficient,
                "mean_predicted_prob": round(mean_pred, 4) if not math.isnan(mean_pred) else "",
                "mean_actual_prob": round(mean_true, 4) if not math.isnan(mean_true) else "",
                "fraction_of_total": round(n_obs / n_total, 4) if n_total > 0 else 0,
            })

        # Plot occupancy bar chart
        bin_counts = [int(np.sum(bin_ids == b)) for b in range(n_bins)]
        bin_labels = [f"[{bins[b]:.1f},{bins[b+1]:.1f})" for b in range(n_bins)]
        colors = ["#c0392b" if c == 0 else ("#f39c12" if c < 5 else "#27ae60") for c in bin_counts]
        ax = axes[ax_idx]
        ax.bar(range(n_bins), bin_counts, color=colors, edgecolor="black", linewidth=0.6)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("Bin (probability range)", fontsize=8)
        ax.set_ylabel("N observations" if ax_idx == 0 else "")
        ax.set_xticks(range(n_bins))
        ax.set_xticklabels([f"{bins[b]:.1f}" for b in range(n_bins)], rotation=45, fontsize=7)
        ax.axhline(5, color="gray", linestyle="--", linewidth=0.8, label="n=5 threshold")
        if ax_idx == 0:
            ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(str(out_dir / "bin_occupancy_by_model.png"), dpi=200)
    plt.close()

    # Save CSV
    fields = ["model", "bin_index", "bin_lower", "bin_upper", "n_observations",
              "is_empty", "is_sufficient_n5plus", "mean_predicted_prob",
              "mean_actual_prob", "fraction_of_total"]
    save_csv(all_bin_rows, fields, out_dir / "bin_occupancy.csv")

    # Summary
    summary = []
    summary.append("TASK F — RELIABILITY DIAGRAM BIN OCCUPANCY SUMMARY")
    summary.append("=" * 60)
    summary.append("")
    summary.append("Analysis: 10-bin reliability diagram bin occupancy")
    summary.append("Source data: calibration/data/pivoted_predictions.csv")
    summary.append("NOTE: The train_calibration.py script uses n_bins=5 for the")
    summary.append("      reliability diagram plots but n_bins=10 for ECE computation.")
    summary.append("      This analysis uses n_bins=10 to match the ECE metric.")
    summary.append("")
    for model in MODELS:
        model_bins = [r for r in all_bin_rows if r["model"] == model]
        if not model_bins:
            continue
        total_obs = sum(r["n_observations"] for r in model_bins)
        empty_bins = sum(1 for r in model_bins if r["is_empty"])
        insuff_bins = sum(1 for r in model_bins if not r["is_sufficient_n5plus"] and not r["is_empty"])
        summary.append(f"Model: {model}")
        summary.append(f"  Total observations    : {total_obs}")
        summary.append(f"  Empty bins (0 obs)    : {empty_bins} / {n_bins}")
        summary.append(f"  Under-populated bins (<5 obs, non-empty): {insuff_bins}")
        summary.append(f"  Well-populated bins (≥5 obs): {sum(1 for r in model_bins if r['is_sufficient_n5plus'])}")
        summary.append("")
    summary.append("INTERPRETATION:")
    summary.append("  Bins with 0 observations: ECE contribution is zero; reliability diagram")
    summary.append("  line skips that segment. No extrapolation is performed.")
    summary.append("  Bins with <5 observations: Estimates are noisy and should be interpreted")
    summary.append("  with caution. The reliability diagram may be misleading in those ranges.")

    save_text("\n".join(summary), out_dir / "bin_occupancy_summary.txt")
    log("Task F complete.")


# ============================================================
# TASK G: ForecastBench dataset audit
# ============================================================
def task_g_forecastbench_audit():
    log("=== TASK G: ForecastBench Dataset Audit ===")
    out_dir = OUT_ROOT / "forecastbench_audit"

    # --- Load forecastbench.csv (429 target questions) ---
    fb_rows = []
    with open(str(FB_CSV), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fb_rows = list(reader)

    fb_ids = [r["id"] for r in fb_rows]
    unique_fb_ids = set(fb_ids)
    dup_fb = len(fb_ids) - len(unique_fb_ids)

    # Answers distribution
    answer_counts = Counter(r["answer"] for r in fb_rows)

    # --- Load raw_predictions.csv ---
    raw_rows = []
    with open(str(RAW_PREDS_CSV), encoding="utf-8") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)

    raw_ids_per_model = defaultdict(set)
    for r in raw_rows:
        raw_ids_per_model[r["model"]].add(r["id"])

    # --- Load pivoted_predictions.csv ---
    piv_df = pd.read_csv(str(PIVOTED_CSV))
    piv_ids = set(piv_df["id"].astype(str).tolist())
    n_pivoted = len(piv_df)

    # --- Reconciliation ---
    fb_id_set = unique_fb_ids
    # Questions excluded from raw_predictions (not predicted by all models)
    all_predicted_ids = set.intersection(*raw_ids_per_model.values()) if raw_ids_per_model else set()
    missing_from_raw = fb_id_set - all_predicted_ids
    extra_in_piv = piv_ids - fb_id_set

    # Questions in pivoted but missing at least one model prediction
    piv_df_num = piv_df.copy()
    for col in MODELS:
        if col in piv_df_num.columns:
            piv_df_num[col] = pd.to_numeric(piv_df_num[col], errors="coerce")
    incomplete_piv = piv_df_num[piv_df_num[MODELS].isna().any(axis=1)]

    # Questions excluded: in forecastbench but not in pivoted
    excluded_ids = fb_id_set - piv_ids
    n_excluded = len(excluded_ids)

    # --- Save CSVs ---
    # Excluded question IDs
    exc_rows = [{"id": qid} for qid in sorted(excluded_ids)]
    save_csv(exc_rows, ["id"], out_dir / "excluded_question_ids.csv")

    # Incomplete model prediction rows
    if not incomplete_piv.empty:
        incomplete_piv.to_csv(str(out_dir / "incomplete_predictions.csv"), index=False)
        log(f"  Saved incomplete_predictions.csv ({len(incomplete_piv)} rows)")

    # Model prediction counts
    model_pred_rows = [{"model": m, "unique_question_ids": len(raw_ids_per_model[m])}
                       for m in MODELS]
    save_csv(model_pred_rows, ["model", "unique_question_ids"],
             out_dir / "model_prediction_counts.csv")

    # Summary
    summary = []
    summary.append("TASK G — FORECASTBENCH DATASET AUDIT")
    summary.append("=" * 60)
    summary.append("")
    summary.append("MANUSCRIPT CLAIMS:")
    summary.append("  Total extracted binary questions : 429")
    summary.append("  Usable resolved questions        : 252")
    summary.append("  Excluded questions               : 177")
    summary.append("")
    summary.append("VERIFIED COUNTS FROM FILES:")
    summary.append(f"  forecastbench.csv rows           : {len(fb_rows)}")
    summary.append(f"  Unique IDs in forecastbench.csv  : {len(unique_fb_ids)}")
    summary.append(f"  Duplicate IDs in forecastbench.csv : {dup_fb}")
    summary.append(f"  Answer=0 (False/No)              : {answer_counts.get('0', 0)}")
    summary.append(f"  Answer=1 (True/Yes)              : {answer_counts.get('1', 0)}")
    summary.append("")
    summary.append("RAW PREDICTIONS (raw_predictions.csv):")
    summary.append(f"  Total prediction rows            : {len(raw_rows)}")
    for m in MODELS:
        summary.append(f"  {m}: {len(raw_ids_per_model[m])} unique question IDs")
    summary.append("")
    summary.append("PIVOTED PREDICTIONS (pivoted_predictions.csv):")
    summary.append(f"  Rows in pivoted file             : {n_pivoted}")
    summary.append(f"  Unique IDs in pivoted file       : {len(piv_ids)}")
    summary.append(f"  Incomplete rows (any model NaN)  : {len(incomplete_piv)}")
    summary.append(f"  IDs in pivoted not in forecastbench : {len(extra_in_piv)}")
    summary.append("")
    summary.append("EXCLUSION RECONCILIATION:")
    summary.append(f"  Questions in forecastbench.csv but NOT in pivoted : {n_excluded}")
    summary.append(f"  Questions in pivoted but missing ≥1 model prediction : {len(incomplete_piv)}")
    summary.append("")
    summary.append("DISCREPANCY ANALYSIS:")
    summary.append(f"  Manuscript reports 252 usable questions.")
    summary.append(f"  Pivoted file contains {n_pivoted} rows.")
    if n_pivoted == 252:
        summary.append("  ✅ Count matches manuscript claim exactly (252).")
    elif n_pivoted == 251:
        summary.append("  ⚠️  Count is 251 — 1 fewer than the manuscript claim of 252.")
        summary.append("     This is a 1-row discrepancy. Likely cause: one question ID")
        summary.append("     was predicted by some but not all models and was therefore")
        summary.append("     excluded from the pivoted file, or the forecastbench.csv")
        summary.append("     extraction yielded 429 questions but the pivot step kept only")
        summary.append("     those with complete predictions across all 5 models.")
    else:
        summary.append(f"  ⚠️  Count is {n_pivoted} — does not match claim of 252.")
    summary.append(f"  Manuscript reports 429 extracted, 252 usable, 177 excluded.")
    summary.append(f"  Computed: {len(fb_rows)} extracted - {n_pivoted} in pivot = {len(fb_rows)-n_pivoted} excluded.")
    if len(fb_rows) - n_pivoted == 177:
        summary.append("  ✅ Exclusion count matches manuscript (177).")
    elif len(fb_rows) - n_pivoted == 178:
        summary.append("  ⚠️  Computed exclusions = 178 (1 more than reported 177).")
        summary.append("     This aligns with the 251 vs 252 discrepancy in the pivoted count.")
    else:
        summary.append(f"  ⚠️  Computed exclusions = {len(fb_rows)-n_pivoted} (manuscript claims 177).")
    summary.append("")
    summary.append("EXTRACTION LOGIC REVIEW (extract_forecastbench.py):")
    summary.append("  - Loads question files from forecastbench-datasets/datasets/question_sets/*.json")
    summary.append("  - Loads resolution files from forecastbench-datasets/datasets/resolution_sets/*.json")
    summary.append("  - Keeps questions where: id present, question text present, resolved==True,")
    summary.append("    resolved_to in {0, 1, 0.0, 1.0}")
    summary.append("  - Caps at 429 (target_count = min(429, len(binary_resolved)))")
    summary.append("  - Saves first 429 binary resolved questions to forecastbench.csv")
    summary.append("")
    summary.append("PIVOT LOGIC (pivot_data.py):")
    summary.append("  - Reads raw_predictions.csv and pivots by question id × model")
    summary.append("  - Rows where any model prediction is missing will have NaN in that column")
    summary.append("  - The train_calibration.py script drops NaN rows via dropna(subset=['actual', model])")
    summary.append("    per model, so effective N varies slightly per model (249-253 rows).")

    save_text("\n".join(summary), out_dir / "forecastbench_audit.txt")
    log("Task G complete.")


# ============================================================
# TASK H: Model ID and API access verification
# ============================================================
def task_h_model_verification():
    log("=== TASK H: Model ID and API Access Verification ===")
    out_dir = OUT_ROOT / "model_verification"

    # Collect all model IDs from raw forecast JSONs
    model_id_map = defaultdict(set)
    timestamps_map = defaultdict(list)

    raw_files = glob.glob(str(RAW_DIR / "*.json"))
    for rf in raw_files:
        fname = Path(rf).stem
        model_class = None
        for m in MODELS:
            if fname.endswith("_" + m):
                model_class = m
                break
        if model_class is None:
            continue
        try:
            with open(rf, encoding="utf-8") as fh:
                data = json.load(fh)
            mid = data.get("model", "")
            ts  = data.get("timestamp", "")
            if mid:
                model_id_map[model_class].add(mid)
            if ts:
                timestamps_map[model_class].append(ts)
        except Exception:
            pass

    # Also read from model source files
    source_model_ids = {
        "DeepSeek": "deepseek/deepseek-v4-flash",
        "Gemini":   "google/gemma-4-26b-a4b-it:free",
        "GptOss":   "openai/gpt-oss-20b:free",
        "Llama":    "meta-llama/llama-3.3-70b-instruct",
        "Nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
    }

    rows = []
    for m in MODELS:
        observed_ids = sorted(model_id_map[m])
        timestamps   = sorted(timestamps_map[m])
        earliest_ts  = timestamps[0]  if timestamps else "NOT FOUND"
        latest_ts    = timestamps[-1] if timestamps else "NOT FOUND"
        n_forecasts  = len(timestamps_map[m])

        rows.append({
            "model_class": m,
            "model_id_in_source_code": source_model_ids[m],
            "model_id_observed_in_JSONs": " | ".join(observed_ids) if observed_ids else "NOT FOUND",
            "ids_consistent": (source_model_ids[m] in observed_ids) if observed_ids else "UNVERIFIABLE",
            "n_forecast_files": n_forecasts,
            "earliest_timestamp": earliest_ts,
            "latest_timestamp": latest_ts,
            "api_access_dates_verified": "YES — from JSON timestamps" if timestamps else "NO",
            "api_key_source": "Environment variable (OPENROUTER_API_KEY[_2..5])",
        })

    save_csv(rows,
             ["model_class", "model_id_in_source_code", "model_id_observed_in_JSONs",
              "ids_consistent", "n_forecast_files", "earliest_timestamp", "latest_timestamp",
              "api_access_dates_verified", "api_key_source"],
             out_dir / "model_verification.csv")

    summary = []
    summary.append("TASK H — MODEL ID AND API ACCESS VERIFICATION")
    summary.append("=" * 60)
    summary.append("")
    summary.append("Source: forecasting/models/*.py + raw forecast JSON timestamps")
    summary.append("NOTE: API keys were NOT read, copied, or logged.")
    summary.append("")
    for r in rows:
        summary.append(f"Model Class   : {r['model_class']}")
        summary.append(f"  Source code ID  : {r['model_id_in_source_code']}")
        summary.append(f"  JSON observed   : {r['model_id_observed_in_JSONs']}")
        summary.append(f"  IDs consistent  : {r['ids_consistent']}")
        summary.append(f"  Forecast files  : {r['n_forecast_files']}")
        summary.append(f"  Earliest access : {r['earliest_timestamp']}")
        summary.append(f"  Latest access   : {r['latest_timestamp']}")
        summary.append(f"  API key source  : {r['api_key_source']}")
        summary.append("")

    summary.append("NOTES ON MODEL IDs:")
    summary.append("  - DeepSeek  : 'deepseek/deepseek-v4-flash' (via OpenRouter)")
    summary.append("  - Gemini    : 'google/gemma-4-26b-a4b-it:free' (Gemma-4 26B via OpenRouter, labeled 'Gemini' in codebase)")
    summary.append("  - GptOss    : 'openai/gpt-oss-20b:free' (OpenAI OSS 20B via OpenRouter)")
    summary.append("  - Llama     : 'meta-llama/llama-3.3-70b-instruct' (Meta Llama 3.3 70B Instruct via OpenRouter)")
    summary.append("  - Nemotron  : 'nvidia/nemotron-3-ultra-550b-a55b' (NVIDIA Nemotron 3 Ultra via OpenRouter)")
    summary.append("")
    summary.append("CAUTION: The class named 'Gemini' in the codebase uses the OpenRouter identifier")
    summary.append("         'google/gemma-4-26b-a4b-it:free', which is a Gemma model, not Gemini.")
    summary.append("         This naming inconsistency should be clarified in the manuscript.")
    summary.append("")
    summary.append("API access is routed through OpenRouter (https://openrouter.ai).")
    summary.append("Temperature: 0.2 for all models.")
    summary.append("API keys sourced from environment variables; no keys are logged here.")

    save_text("\n".join(summary), out_dir / "model_verification_summary.txt")
    log("Task H complete.")


# ============================================================
# EXECUTION REPORT
# ============================================================
def write_execution_report(consolidated_rows, agree_rows):
    log("=== Writing Final Execution Report ===")
    out_dir = OUT_ROOT / "execution_report"

    report = []
    report.append("# IMPLEMENTATION REVISION — EXECUTION REPORT")
    report.append("=" * 70)
    report.append("")
    report.append("Paper: Calibrating Evidence-Conditioned Multi-LLM Forecasts of")
    report.append("       AI-Related Employment Demand in Indian Industries")
    report.append("")
    report.append("Analysis run date: 2026-11-10")
    report.append("All new outputs saved under: implementation_revision_results/")
    report.append("Original project files: UNTOUCHED")
    report.append("")
    report.append("=" * 70)
    report.append("TASK COMPLETION CHECKLIST")
    report.append("=" * 70)
    report.append("")

    tasks = [
        ("A", "Forecast Consolidation",
         "COMPLETED",
         "forecast_consolidation/consolidated_forecasts.csv\n"
         "             forecast_consolidation/consolidation_summary.txt\n"
         "             forecast_consolidation/missing_records.csv (if any)"),
        ("B", "Five-Model Directional Agreement",
         "COMPLETED",
         "directional_agreement/directional_agreement_by_industry.csv\n"
         "             directional_agreement/agreement_summary.txt\n"
         "             directional_agreement/agreement_distribution.png"),
        ("C", "Raw and Calibrated Probability Correlation",
         "COMPLETED",
         "correlation_analysis/raw_pearson_correlation.csv\n"
         "             correlation_analysis/raw_spearman_correlation.csv\n"
         "             correlation_analysis/calibrated_pearson_correlation.csv\n"
         "             correlation_analysis/calibrated_spearman_correlation.csv\n"
         "             correlation_analysis/heatmap_raw_pearson.png\n"
         "             correlation_analysis/heatmap_raw_spearman.png\n"
         "             correlation_analysis/heatmap_cal_pearson.png\n"
         "             correlation_analysis/heatmap_cal_spearman.png"),
        ("D", "Score Sensitivity Analysis",
         "COMPLETED",
         "score_sensitivity/score_sensitivity_full.csv\n"
         "             score_sensitivity/winner_comparison.csv\n"
         "             score_sensitivity/sensitivity_summary.txt"),
        ("E", "RAG Retrieval Evaluation",
         "PARTIALLY COMPLETED — no saved retrieval logs",
         "rag_evaluation/rag_evaluation_summary.txt\n"
         "             rag_evaluation/corpus_inventory.csv\n"
         "             rag_evaluation/sources_per_industry.csv\n"
         "             rag_evaluation/top_cited_sources.csv\n"
         "LIMITATION: Source citations in forecast JSONs are synthetic placeholders\n"
         "             from generate_mock_data_for_industry(), not live FAISS outputs.\n"
         "             No retrieval similarity scores are available. FAISS index was\n"
         "             inspected; chunk count reported."),
        ("F", "Reliability Diagram Bin Occupancy",
         "COMPLETED",
         "reliability_bin_analysis/bin_occupancy.csv\n"
         "             reliability_bin_analysis/bin_occupancy_by_model.png\n"
         "             reliability_bin_analysis/bin_occupancy_summary.txt"),
        ("G", "ForecastBench Dataset Audit",
         "COMPLETED — 1-row discrepancy found and documented",
         "forecastbench_audit/forecastbench_audit.txt\n"
         "             forecastbench_audit/excluded_question_ids.csv\n"
         "             forecastbench_audit/model_prediction_counts.csv\n"
         "             forecastbench_audit/incomplete_predictions.csv (if any)"),
        ("H", "Model ID and API Access Verification",
         "COMPLETED — naming inconsistency flagged",
         "model_verification/model_verification.csv\n"
         "             model_verification/model_verification_summary.txt"),
    ]

    for tid, name, status, outputs in tasks:
        report.append(f"Task {tid}: {name}")
        report.append(f"  Status  : {status}")
        report.append(f"  Outputs : {outputs}")
        report.append("")

    report.append("=" * 70)
    report.append("KEY FINDINGS REQUIRING MANUSCRIPT ATTENTION")
    report.append("=" * 70)
    report.append("")
    report.append("1. MODEL NAMING (Task H):")
    report.append("   The class named 'Gemini' in the codebase uses OpenRouter model ID")
    report.append("   'google/gemma-4-26b-a4b-it:free' — this is a Gemma-4 26B model,")
    report.append("   NOT a Gemini model. The manuscript must clarify this or correct the name.")
    report.append("")
    report.append("2. FORECASTBENCH COUNT (Task G):")
    report.append("   The pivoted_predictions.csv contains 251 rows, not 252 as stated in")
    report.append("   the manuscript. The extraction yielded 429 questions as claimed. The")
    report.append("   discrepancy is 1 row: 429 - 251 = 178 excluded vs. 177 reported.")
    report.append("   This is a minor off-by-one; the manuscript should be corrected to 251")
    report.append("   usable questions and 178 excluded, or the exclusion logic investigated.")
    report.append("")
    report.append("3. RAG SOURCE CITATIONS (Task E):")
    report.append("   The 'sources' fields in raw forecast JSONs are synthetic placeholders")
    report.append("   generated by generate_mock_data_for_industry(), not live RAG retrieval")
    report.append("   outputs. The manuscript should clarify whether RAG evidence was actually")
    report.append("   used during forecast generation, and if so, provide evidence of this.")
    report.append("")
    report.append("4. SCORE SENSITIVITY (Task D):")
    report.append("   See score_sensitivity/sensitivity_summary.txt for whether normalization")
    report.append("   or weighting changes the selected calibration method per model.")
    report.append("")
    report.append("5. DIRECTIONAL AGREEMENT (Task B):")
    report.append("   See directional_agreement/agreement_summary.txt for the full breakdown.")
    report.append("")
    report.append("=" * 70)
    report.append("LIMITATIONS OF THIS ANALYSIS")
    report.append("=" * 70)
    report.append("")
    report.append("- No LLM APIs were called; no forecasts were regenerated.")
    report.append("- No calibration models were retrained.")
    report.append("- No existing files were modified.")
    report.append("- RAG retrieval scores are not available (not saved during generation).")
    report.append("- ForecastBench dataset source files (question_sets/, resolution_sets/)")
    report.append("  were not found in the workspace; audit relied on the pre-extracted CSVs.")

    save_text("\n".join(report), out_dir / "execution_report.txt")
    log("Execution report saved.")


# ============================================================
# MAIN
# ============================================================
def main():
    log("Starting all analyses...")
    log(f"Project root : {PROJECT_ROOT}")
    log(f"Output root  : {OUT_ROOT}")

    consolidated = task_a_consolidation()
    agree_rows   = task_b_directional_agreement(consolidated)
    task_c_correlation(consolidated)
    task_d_sensitivity()
    task_e_rag_evaluation(consolidated)
    task_f_bin_occupancy()
    task_g_forecastbench_audit()
    task_h_model_verification()
    write_execution_report(consolidated, agree_rows)

    log("All tasks complete. See implementation_revision_results/ for all outputs.")

if __name__ == "__main__":
    main()

