# -*- coding: utf-8 -*-
"""
compare_models.py
=================
Summarises and compares all trained traffic-prediction models.

Reads the per-site summary CSVs and training-history CSVs produced by each
model notebook and outputs:
  • Console tables  – global comparison + per-metric rankings
  • Plots           – training curves, bar-chart comparison, box-plot distribution
  • CSV             – consolidated report saved to reports/model_comparison.csv

Usage
-----
  python compare_models.py

Run from the project root (same folder that contains artifacts_cnn_lstm/, etc.).
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

# ── colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "CNN-LSTM":      "#4C72B0",
    "GRU":           "#DD8452",
    "LSTM":          "#55A868",
    "LSTM-GRU":      "#C44E52",
}

# ── model registry ────────────────────────────────────────────────────────────
MODELS = [
    {
        "name":         "CNN-LSTM",
        "artifact_dir": "artifacts_cnn_lstm",
        "summary_csv":  "cnn_lstm_global_per_site_summary.csv",
        "history_csv":  "tbrgs_cnn_lstm_global_history.csv",
    },
    {
        "name":         "GRU",
        "artifact_dir": "artifacts_gru",
        "summary_csv":  "gru_global_per_site_summary.csv",
        "history_csv":  "tbrgs_gru_global_history.csv",
    },
    {
        "name":         "LSTM",
        "artifact_dir": "artifacts_lstm",
        "summary_csv":  "lstm_global_per_site_summary.csv",
        "history_csv":  "tbrgs_lstm_global_history.csv",
    },
    {
        "name":         "LSTM-GRU",
        "artifact_dir": "artifacts_lstm_gru",
        "summary_csv":  "lstm_gru_global_per_site_summary.csv",
        "history_csv":  "tbrgs_lstm_gru_global_history.csv",
    },
]

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────

def _load_csv(path: str) -> pd.DataFrame | None:
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as exc:
            print(f"  [WARN] could not read {path}: {exc}")
    return None


def _sep(char: str = "-", width: int = 72) -> str:
    return char * width


def _fmt(val, fmt: str = ".4f"):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return format(val, fmt)


# ── load data ────────────────────────────────────────────────────────────────

print(_sep("="))
print("  MODEL COMPARISON  -  Traffic Flow Prediction")
print(_sep("="))

per_site_frames = {}   # model_name -> DataFrame
history_frames  = {}   # model_name -> DataFrame
global_rows     = []   # list of dicts for the summary table

for cfg in MODELS:
    name = cfg["name"]
    print(f"\n[{name}]")

    # per-site summary
    ps_path = os.path.join(cfg["artifact_dir"], cfg["summary_csv"])
    ps_df   = _load_csv(ps_path)
    if ps_df is not None:
        per_site_frames[name] = ps_df
        n_sites = len(ps_df)
        row = {
            "Model":          name,
            "Sites evaluated": n_sites,
            "RMSE (mean)":    ps_df["RMSE"].mean(),
            "RMSE (median)":  ps_df["RMSE"].median(),
            "MAE (mean)":     ps_df["MAE"].mean(),
            "MAE (median)":   ps_df["MAE"].median(),
            "R2 (mean)":      ps_df["R2"].mean(),
            "R2 (median)":    ps_df["R2"].median(),
        }
        if "MAPE (%)" in ps_df.columns:
            row["MAPE % (mean)"]   = ps_df["MAPE (%)"].mean()
            row["MAPE % (median)"] = ps_df["MAPE (%)"].median()
        global_rows.append(row)
        print(f"  Per-site CSV  : {ps_path}  ({n_sites} sites)")
    else:
        print(f"  Per-site CSV  : NOT FOUND  ({ps_path})")

    # training history
    hist_path = os.path.join(cfg["artifact_dir"], cfg["history_csv"])
    hist_df   = _load_csv(hist_path)
    if hist_df is not None:
        history_frames[name] = hist_df
        epochs = len(hist_df)
        best_val = hist_df["val_loss"].min() if "val_loss" in hist_df.columns else None
        print(f"  History CSV   : {hist_path}  ({epochs} epoch(s)"
              + (f", best val_loss={best_val:.6f})" if best_val is not None else ")"))
    else:
        print(f"  History CSV   : NOT FOUND  ({hist_path})")

# ── global comparison table ───────────────────────────────────────────────────

print(f"\n\n{_sep('=')}")
print("  GLOBAL SUMMARY  (aggregated across all evaluated sites)")
print(_sep("="))

if not global_rows:
    print("  No per-site summary CSVs found – run the model notebooks first.")
    sys.exit(0)

summary_df = pd.DataFrame(global_rows).set_index("Model")

# pretty print
col_widths = {c: max(len(c), 10) for c in summary_df.columns}
header = f"  {'Model':<14}" + "".join(f"  {c:>{col_widths[c]}}" for c in summary_df.columns)
print(header)
print("  " + _sep("-", len(header) - 2))
for model, row in summary_df.iterrows():
    line = f"  {model:<14}"
    for c in summary_df.columns:
        v = row[c]
        if c == "Sites evaluated":
            line += f"  {int(v):>{col_widths[c]}}"
        elif "R2" in c:
            line += f"  {_fmt(v, '.4f'):>{col_widths[c]}}"
        elif "MAPE" in c:
            line += f"  {_fmt(v, '.2f'):>{col_widths[c]}}"
        else:
            line += f"  {_fmt(v, '.3f'):>{col_widths[c]}}"
    print(line)

# rankings
print(f"\n{_sep()}")
print("  RANKINGS  (lower/higher = better per direction shown)")
print(_sep())
metrics_ranked = [
    ("RMSE (mean)",  "lower"),
    ("MAE (mean)",   "lower"),
    ("R2 (mean)",    "higher"),
]
if "MAPE % (mean)" in summary_df.columns:
    metrics_ranked.append(("MAPE % (mean)", "lower"))

for metric, direction in metrics_ranked:
    if metric not in summary_df.columns:
        continue
    ascending = (direction == "lower")
    ranked    = summary_df[metric].dropna().sort_values(ascending=ascending)
    places    = [f"Rank {i+1}" for i in range(len(ranked))]
    print(f"\n  {metric}  ({direction} is better):")
    for place, (model, val) in zip(places, ranked.items()):
        print(f"    {place:<7}  {model:<14}  {_fmt(val)}")

# ── save CSV report ───────────────────────────────────────────────────────────

report_path = os.path.join(REPORT_DIR, "model_comparison.csv")
summary_df.reset_index().to_csv(report_path, index=False)
print(f"\n\n  Report saved -> {report_path}")

# ── plots ─────────────────────────────────────────────────────────────────────

print(f"\n{_sep()}")
print("  Generating plots ...")

# ── 1. Training curves (loss) ─────────────────────────────────────────────────

models_with_history = [m for m in PALETTE if m in history_frames]

if models_with_history:
    n_cols = min(len(models_with_history), 2)
    n_rows = (len(models_with_history) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(7 * n_cols, 4 * n_rows),
                             squeeze=False)
    axes = axes.flatten()

    for idx, name in enumerate(models_with_history):
        ax   = axes[idx]
        hist = history_frames[name]
        col  = PALETTE[name]

        if "loss" in hist.columns:
            ax.plot(hist["loss"], color=col, label="Train loss", linewidth=1.5)
        if "val_loss" in hist.columns:
            ax.plot(hist["val_loss"], color=col, linestyle="--",
                    label="Val loss", linewidth=1.5, alpha=0.8)
            best_ep = hist["val_loss"].idxmin()
            ax.axvline(best_ep, color="red", linestyle=":", linewidth=1.2,
                       label=f"Best (ep {best_ep + 1})")

        ax.set_title(f"{name} – Training Curve", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    # hide unused subplots
    for j in range(len(models_with_history), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    curve_path = os.path.join(REPORT_DIR, "training_curves.png")
    plt.savefig(curve_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Training curves -> {curve_path}")
else:
    print("  No history CSVs found – skipping training curve plot.")

# ── 2. Bar-chart comparison (mean RMSE / MAE / R²) ───────────────────────────

models_with_summary = [m for m in PALETTE if m in per_site_frames]

if models_with_summary:
    metrics_to_plot = [
        ("RMSE (mean)", "Mean RMSE (vehicles, real scale)", "lower is better"),
        ("MAE (mean)",  "Mean MAE  (vehicles, real scale)", "lower is better"),
        ("R2 (mean)",   "Mean R2",                          "higher is better"),
    ]
    if "MAPE % (mean)" in summary_df.columns:
        metrics_to_plot.append(
            ("MAPE % (mean)", "Mean MAPE (%)", "lower is better")
        )

    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    for ax, (col, ylabel, note) in zip(axes, metrics_to_plot):
        vals   = [summary_df.loc[m, col] if m in summary_df.index else np.nan
                  for m in models_with_summary]
        colors = [PALETTE[m] for m in models_with_summary]
        bars   = ax.bar(models_with_summary, vals, color=colors, edgecolor="white",
                        linewidth=0.8, alpha=0.88)

        # annotate bars
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(vals) * 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=9)

        ax.set_title(ylabel, fontsize=11, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel.split("(")[0].strip())
        ax.set_xticks(range(len(models_with_summary)))
        ax.set_xticklabels(models_with_summary, rotation=15, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
        note_color = "#2ca02c" if "higher" in note else "#d62728"
        ax.annotate(note, xy=(0.5, -0.22), xycoords="axes fraction",
                    ha="center", fontsize=8, color=note_color)

    fig.suptitle("Model Performance Comparison (per-site aggregated metrics)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    bar_path = os.path.join(REPORT_DIR, "model_comparison_bar.png")
    plt.savefig(bar_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Bar chart       -> {bar_path}")

    # ── 3. Box-plot: RMSE distribution across sites ───────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # RMSE
    rmse_data  = [per_site_frames[m]["RMSE"].dropna().values for m in models_with_summary]
    bp = axes[0].boxplot(rmse_data, patch_artist=True, notch=False,
                         medianprops=dict(color="black", linewidth=2))
    for patch, name in zip(bp["boxes"], models_with_summary):
        patch.set_facecolor(PALETTE[name])
        patch.set_alpha(0.75)
    axes[0].set_xticklabels(models_with_summary, rotation=15, ha="right", fontsize=9)
    axes[0].set_title("RMSE Distribution Across Sites", fontsize=11)
    axes[0].set_ylabel("RMSE (vehicles)")
    axes[0].grid(axis="y", alpha=0.35)

    # R2
    r2_data = [per_site_frames[m]["R2"].dropna().values for m in models_with_summary]
    bp2 = axes[1].boxplot(r2_data, patch_artist=True, notch=False,
                          medianprops=dict(color="black", linewidth=2))
    for patch, name in zip(bp2["boxes"], models_with_summary):
        patch.set_facecolor(PALETTE[name])
        patch.set_alpha(0.75)
    axes[1].set_xticklabels(models_with_summary, rotation=15, ha="right", fontsize=9)
    axes[1].set_title("R2 Distribution Across Sites", fontsize=11)
    axes[1].set_ylabel("R2")
    axes[1].grid(axis="y", alpha=0.35)

    plt.suptitle("Per-Site Metric Distributions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    box_path = os.path.join(REPORT_DIR, "model_comparison_boxplot.png")
    plt.savefig(box_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Box plot        -> {box_path}")

else:
    print("  No per-site summary CSVs found – skipping comparison plots.")

# ── done ──────────────────────────────────────────────────────────────────────

print(f"\n{_sep('=')}")
print("  Done. All outputs written to:", os.path.abspath(REPORT_DIR))
print(_sep("="))
