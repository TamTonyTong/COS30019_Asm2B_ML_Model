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
  - Alternative model experiments using the processed outputs.

- `artifacts/`, `artifacts_lstm/`, `artifacts_gru/`, `artifacts_cnn_lstm/`
  - Trained model files (`.keras`), histories (`.csv`), and evaluation outputs.

## Environment Setup
### Requirements
- Python 3.10+
- Jupyter Notebook or JupyterLab

### Install dependencies
```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn joblib jupyter
```

## How To Run
1. Run preprocessing first:
   - Open `data_processing_for_training.ipynb`
   - Run all cells
   - Confirm `processed_data/all_sites_train_test_sequences.npz` is created

2. Train the global CNN-LSTM model:
   - Open `model_training_cnn_lstm.ipynb`
   - Run all cells
   - Output files are saved under `artifacts_cnn_lstm/`

3. Run other model notebooks (optional):
   - `model_training_lstm.ipynb`
   - `model_training_gru.ipynb`
   - `model_training_lstm_gru_hybrid.ipynb`

## Key Output Files (Global CNN-LSTM)
- `artifacts_cnn_lstm/tbrgs_cnn_lstm_global.keras`
- `artifacts_cnn_lstm/tbrgs_cnn_lstm_global_best.keras`
- `artifacts_cnn_lstm/tbrgs_cnn_lstm_global_history.csv`
- `artifacts_cnn_lstm/cnn_lstm_global_per_site_summary.csv`
- `artifacts_cnn_lstm/tbrgs_cnn_lstm_global_training_curve.png`

## Notes
- `all_sites_index.json` is optional for global evaluation logic in the current CNN-LSTM notebook.
- If TensorFlow is missing, install it in the active environment before running training notebooks.
