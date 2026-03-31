# -*- coding: utf-8 -*-
"""
generate_per_site_summaries.py
==============================
Generates per-site performance summary CSVs for every model that has a trained
checkpoint but is missing its per-site summary file.

Works entirely from already-trained .keras files – no retraining needed.

Metrics are produced in two modes:
  - SCALED space (always available, unitless [0,1])
  - REAL space    (only when site_<ID>_volume_scaler.pkl files are present)

Outputs
-------
  artifacts_gru/     gru_global_per_site_summary.csv
  artifacts_lstm/    lstm_global_per_site_summary.csv
  artifacts_lstm_gru/lstm_gru_global_per_site_summary.csv

Usage
-----
  python generate_per_site_summaries.py

Run from the project root.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── configuration ─────────────────────────────────────────────────────────────

ARTIFACT_DIR = "processed_data"
COMBINED_NPZ = os.path.join(ARTIFACT_DIR, "all_sites_train_test_sequences.npz")

MODELS = [
    {
        "name":         "GRU",
        "artifact_dir": "artifacts_gru",
        "best_model":   "tbrgs_gru_global_best.keras",
        "summary_csv":  "gru_global_per_site_summary.csv",
    },
    {
        "name":         "LSTM",
        "artifact_dir": "artifacts_lstm",
        "best_model":   "tbrgs_lstm_global_best.keras",
        "summary_csv":  "lstm_global_per_site_summary.csv",
    },
    {
        "name":         "LSTM-GRU",
        "artifact_dir": "artifacts_lstm_gru",
        "best_model":   "tbrgs_lstm_gru_global_best.keras",
        "summary_csv":  "lstm_gru_global_per_site_summary.csv",
    },
]

BATCH_SIZE = 512   # inference batch size – increase if RAM allows

# ── load shared test data ─────────────────────────────────────────────────────

print("=" * 68)
print("  Generating per-site summary CSVs for trained models")
print("=" * 68)

if not os.path.exists(COMBINED_NPZ):
    print(f"\nERROR: {COMBINED_NPZ} not found.")
    print("Run data_processing_for_training.ipynb first.")
    sys.exit(1)

print(f"\nLoading test data from: {COMBINED_NPZ}")
data          = np.load(COMBINED_NPZ, allow_pickle=True)
X_test        = data["X_test"]
y_test        = data["y_test"]
test_site_ids = data["test_site_ids"]
print(f"  X_test shape : {X_test.shape}")
print(f"  Unique sites : {len(np.unique(test_site_ids))}")

# Check for vol_scaler PKL files
import glob
scaler_files = glob.glob(os.path.join(ARTIFACT_DIR, "site_*_volume_scaler.pkl"))
HAS_SCALERS  = len(scaler_files) > 0

if HAS_SCALERS:
    import joblib
    print(f"  Vol scalers  : {len(scaler_files)} PKL files found (real-unit metrics available)")
else:
    print("  Vol scalers  : not found (metrics will be in scaled [0,1] space only)")

unique_sites = np.unique(test_site_ids)

# ── helper: per-site metrics ───────────────────────────────────────────────────

def _mse(a, b):
    return float(np.mean((a - b) ** 2))

def _mae(a, b):
    return float(np.mean(np.abs(a - b)))

def _r2(a, b):
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

def _mape(a, b):
    nonzero = a != 0
    if not nonzero.any():
        return float("nan")
    return float(np.mean(np.abs((a[nonzero] - b[nonzero]) / a[nonzero]))) * 100


def build_per_site_df(y_pred_scaled):
    """Compute per-site metrics; inverse-transform if scalers available."""
    rows = []
    for site_id in unique_sites:
        mask   = test_site_ids == site_id
        y_t_s  = y_test[mask]        # scaled ground truth
        y_p_s  = y_pred_scaled[mask]  # scaled prediction

        # ── scaled metrics (always) ────────────────────────────────────────
        rmse_s = float(np.sqrt(_mse(y_t_s, y_p_s)))
        mae_s  = _mae(y_t_s, y_p_s)
        r2_s   = _r2(y_t_s, y_p_s)
        mape_s = _mape(y_t_s, y_p_s)

        row = {
            "Site":            site_id,
            "Samples":         int(mask.sum()),
            "RMSE":            round(rmse_s, 6),
            "MAE":             round(mae_s,  6),
            "MAPE (%)":        round(mape_s, 4) if not np.isnan(mape_s) else np.nan,
            "R2":              round(r2_s,   6),
        }

        # ── real-unit metrics (when PKL available) ─────────────────────────
        if HAS_SCALERS:
            scaler_path = os.path.join(ARTIFACT_DIR, f"site_{site_id}_volume_scaler.pkl")
            if os.path.exists(scaler_path):
                scaler      = joblib.load(scaler_path)
                y_t_r       = scaler.inverse_transform(y_t_s.reshape(-1, 1)).flatten()
                y_p_r       = scaler.inverse_transform(y_p_s.reshape(-1, 1)).flatten()
                row["RMSE_real"]   = round(float(np.sqrt(_mse(y_t_r, y_p_r))), 3)
                row["MAE_real"]    = round(_mae(y_t_r, y_p_r), 3)
                row["MAPE_real (%)"]=round(_mape(y_t_r, y_p_r), 2) if not np.isnan(_mape(y_t_r, y_p_r)) else np.nan
                row["R2_real"]     = round(_r2(y_t_r, y_p_r), 4)

        rows.append(row)

    return pd.DataFrame(rows).sort_values("RMSE")


# ── process each model ────────────────────────────────────────────────────────

# Lazy-import TensorFlow only when needed
tf = None

generated = []

for cfg in MODELS:
    name         = cfg["name"]
    artifact_dir = cfg["artifact_dir"]
    model_path   = os.path.join(artifact_dir, cfg["best_model"])
    summary_path = os.path.join(artifact_dir, cfg["summary_csv"])

    print(f"\n{'=' * 68}")
    print(f"  [{name}]")
    print(f"{'=' * 68}")

    # ── skip if already exists ────────────────────────────────────────────────
    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        print(f"  Summary CSV already exists ({len(existing)} sites) -> SKIP")
        print(f"  Path: {summary_path}")
        continue

    # ── check for trained model ───────────────────────────────────────────────
    if not os.path.exists(model_path):
        print(f"  Trained model NOT FOUND: {model_path}")
        print("  -> Train the model notebook first, then re-run this script.")
        continue

    # ── lazy load TensorFlow ──────────────────────────────────────────────────
    if tf is None:
        print("\n  Loading TensorFlow (first model) ...")
        try:
            import tensorflow as _tf
            tf = _tf
            tf.get_logger().setLevel("ERROR")
            print(f"  TensorFlow {tf.__version__} ready.")
        except ImportError:
            print("  ERROR: TensorFlow not installed. Run: pip install tensorflow")
            sys.exit(1)

    # ── load model & run inference ────────────────────────────────────────────
    print(f"  Loading model : {model_path}")
    model = tf.keras.models.load_model(model_path)

    print(f"  Running inference on {len(X_test):,} test samples ...")
    y_pred_scaled = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).flatten()

    # ── per-site metrics ──────────────────────────────────────────────────────
    print("  Computing per-site metrics ...")
    summary_df = build_per_site_df(y_pred_scaled)

    # ── save ──────────────────────────────────────────────────────────────────
    os.makedirs(artifact_dir, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    print(f"  Saved {len(summary_df)} site rows -> {summary_path}")

    # ── quick stats ───────────────────────────────────────────────────────────
    print(f"\n  RMSE  (scaled) : mean={summary_df['RMSE'].mean():.6f}  "
          f"median={summary_df['RMSE'].median():.6f}")
    print(f"  MAE   (scaled) : mean={summary_df['MAE'].mean():.6f}  "
          f"median={summary_df['MAE'].median():.6f}")
    print(f"  R2    (scaled) : mean={summary_df['R2'].mean():.4f}    "
          f"median={summary_df['R2'].median():.4f}")
    if "RMSE_real" in summary_df.columns:
        print(f"  RMSE  (real)   : mean={summary_df['RMSE_real'].mean():.3f}  "
              f"median={summary_df['RMSE_real'].median():.3f}")
        print(f"  R2    (real)   : mean={summary_df['R2_real'].mean():.4f}    "
              f"median={summary_df['R2_real'].median():.4f}")

    generated.append(name)

    # free GPU memory between models
    del model
    if tf is not None:
        tf.keras.backend.clear_session()

# ── summary ───────────────────────────────────────────────────────────────────

print(f"\n{'=' * 68}")
if generated:
    print(f"  Done.  Generated summaries for: {', '.join(generated)}")
    print("  Now re-run compare_models.py to include these results.")
else:
    print("  No new summaries generated (all already existed or models missing).")
print("=" * 68)
