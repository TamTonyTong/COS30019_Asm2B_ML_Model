# Traffic Flow Prediction using Deep Learning (ASM2B)

## Current Setup
This repository predicts traffic volume from 15-minute interval SCATS data using multiple deep learning notebooks.

The active preprocessing pipeline is based on the CSV dataset:
- `Dataset/VSDATA_202603_Summed.csv`

Expected source columns in that file:
- `NB_SCATS_SITE`
- `QT_INTERVAL_COUNT`
- `V00` to `V95`

The preprocessing notebook supports this schema directly and produces both per-site and all-site training artifacts.

For explicit installation and training steps (local + Docker), see:
- `INSTALL_AND_TRAIN.md`

For Google Cloud scalable training, see:
- `VERTEX_AI_GUIDE.md`

## Project Files
- `data_processing_for_training.ipynb`
  - Reads the raw CSV and standardizes data into model-ready sequences.
  - Aggregates detector-level records by site and date when needed.
  - Exports:
    - Per-site files: `processed_data/site_<ID>_timeseries.csv`, `site_<ID>_train_test_sequences.npz`, scaler files.
    - Global files: `processed_data/all_sites_train_test_sequences.npz` and `processed_data/all_sites_index.json`.

- `model_training_cnn_lstm.ipynb`
  - Trains one global CNN-LSTM model from `processed_data/all_sites_train_test_sequences.npz`.
  - Performs overall and per-site evaluation from the global test arrays.
  - Saves outputs to `artifacts_cnn_lstm/`.

- `model_training_lstm.ipynb`
- `model_training_gru.ipynb`
- `model_training_lstm_gru_hybrid.ipynb`
  - Train global LSTM, GRU, and LSTM-GRU Hybrid models respectively, using the same
    global NPZ produced by the preprocessing notebook.
  - Each notebook saves its best checkpoint, training history, and a per-site
    performance summary CSV to its own `artifacts_<model>/` directory.

- `generate_per_site_summaries.py`
  - Standalone script that generates missing per-site summary CSVs by loading each
    saved `.keras` checkpoint and running inference — **no retraining required**.
  - Run after any model notebook completes: `python generate_per_site_summaries.py`

- `compare_models.py`
  - Reads all per-site summary CSVs and training history CSVs, prints a ranked
    comparison table to the console, saves `reports/model_comparison.csv`, and
    produces three plots in `reports/`.
  - Run: `python compare_models.py`

- `artifacts_cnn_lstm/`, `artifacts_gru/`, `artifacts_lstm/`, `artifacts_lstm_gru/`
  - Per-model output directories containing `.keras` model files, training history
    CSVs, per-site summary CSVs, and plot images.

- `reports/`
  - Consolidated comparison outputs: `model_comparison.csv`, `training_curves.png`,
    `model_comparison_bar.png`, `model_comparison_boxplot.png`.

---

## Model Evaluation & Comparison

### How Per-Site Summaries Are Generated

Each model is trained on a single combined dataset containing sequences from all
4,423 SCATS sites. After training, the saved best-checkpoint model runs inference
over the entire test set in one pass:

```
X_test shape : (2,157,425 samples × 12 timesteps × 6 features)
y_pred shape : (2,157,425,)   ← predicted volume, scaled [0, 1]
```

A parallel `test_site_ids` array records which site every sample belongs to. For
each unique site the corresponding rows are masked out and four regression metrics
are computed independently on that subset. One row per site is written to a CSV,
sorted by RMSE. This gives a distribution of per-site performance rather than a
single aggregate number, making it possible to identify which intersections each
model handles well or poorly.

> **Scale note:** All metrics are computed in **scaled [0, 1] space** (MinMax
> normalised per-site volume). This is consistent across all models, so rankings
> remain valid even without inverse-transforming back to raw vehicle counts.

---

### Statistics Compared Between Models

Four standard regression metrics are used. Each is computed per site and then
aggregated (mean and median) across all 4,423 sites to produce the model-level
comparison.

#### RMSE — Root Mean Squared Error

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2}$$

Measures the typical prediction error. Because errors are squared before averaging,
RMSE penalises large individual mistakes more than small ones. It is expressed in
the same units as the target variable (scaled volume here). **Lower is better.**

#### MAE — Mean Absolute Error

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i - y_i|$$

Measures the average absolute prediction error. All errors contribute equally
regardless of size, making MAE more robust to occasional large spikes than RMSE.
Also in the same units as the target. **Lower is better.**

#### MAPE — Mean Absolute Percentage Error

$$\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{\hat{y}_i - y_i}{y_i}\right|$$

Expresses the average error as a percentage of the true value, which makes it
scale-independent and easier to interpret across sites with very different traffic
volumes. Zero-valued ground-truth steps are excluded to avoid division by zero.
**Lower is better.**

#### R² — Coefficient of Determination

$$R^2 = 1 - \frac{\sum(\hat{y}_i - y_i)^2}{\sum(\bar{y} - y_i)^2}$$

Measures the proportion of variance in the target that the model explains.
- `R² = 1.0` — perfect prediction  
- `R² = 0.0` — no better than predicting the mean  
- `R² < 0.0` — worse than predicting the mean  

**Higher is better.**

---

### Mean vs Median Aggregation

Both the **mean** and **median** of each metric are reported across all sites:

| Aggregation | Characteristic |
|---|---|
| **Mean** | Sensitive to outlier sites; reflects the overall average model performance |
| **Median** | Robust to outlier sites; reflects what a "typical" site experiences |

Using both together gives a more complete picture — a large gap between mean and
median indicates the model performs very differently across different intersections.

---

### Comparison Workflow

```
data_processing_for_training.ipynb
          │
          ▼
  all_sites_train_test_sequences.npz
          │
     ┌────┴──────────────────────────────────────────────────┐
     │                                                        │
     ▼                                                        ▼
model_training_*.ipynb              (or)  generate_per_site_summaries.py
  trains model, saves .keras                loads saved .keras,
  runs evaluation, saves CSV               runs inference, saves CSV
          │                                                   │
          └────────────────────┬──────────────────────────────┘
                               ▼
                        compare_models.py
                    prints ranked table + plots
                      reports/model_comparison.csv
```

---

## Environment Setup
### Requirements
- Python 3.11+ (recommended)
- Jupyter Notebook or JupyterLab
- Docker Desktop (optional, for containerised training)

### Install dependencies
```bash
pip install -r requirements.txt
```

### Docker quick start
```bash
docker compose build
docker compose up
```

Then open `http://localhost:8888/lab` in your browser.

## How To Run
1. **Preprocess data:**
   - Open `data_processing_for_training.ipynb` and run all cells.
   - Confirm `processed_data/all_sites_train_test_sequences.npz` is created.

2. **Train models** (run any or all):
   - `model_training_cnn_lstm.ipynb`
   - `model_training_lstm.ipynb`
   - `model_training_gru.ipynb`
   - `model_training_lstm_gru_hybrid.ipynb`

3. **(Optional) Generate missing per-site summaries** from already-trained checkpoints:
   ```bash
   python generate_per_site_summaries.py
   ```

4. **Compare all models:**
   ```bash
   python compare_models.py
   ```
   Results are saved to `reports/`.

## Key Output Files
| Model | Best checkpoint | Per-site summary |
|---|---|---|
| CNN-LSTM | `artifacts_cnn_lstm/tbrgs_cnn_lstm_global_best.keras` | `artifacts_cnn_lstm/cnn_lstm_global_per_site_summary.csv` |
| GRU | `artifacts_gru/tbrgs_gru_global_best.keras` | `artifacts_gru/gru_global_per_site_summary.csv` |
| LSTM | `artifacts_lstm/tbrgs_lstm_global_best.keras` | `artifacts_lstm/lstm_global_per_site_summary.csv` |
| LSTM-GRU | `artifacts_lstm_gru/tbrgs_lstm_gru_global_best.keras` | `artifacts_lstm_gru/lstm_gru_global_per_site_summary.csv` |

## Notes
- `all_sites_index.json` is optional for global evaluation logic in the training notebooks.
- If TensorFlow is missing, install it in the active environment before running training notebooks.
- MAPE can be inflated for sites with very low traffic volumes (near-zero intervals). Check both RMSE and R² for a balanced view of model quality.
