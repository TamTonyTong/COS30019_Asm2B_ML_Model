# Installation and Training Guide (ASM2B)

This guide shows two supported ways to run the project:
1. Local Python environment
2. Docker container environment

The model training workflow is notebook-based.

## 1. Prerequisites

- Python 3.11 (recommended for local setup)
- Docker Desktop 4.x or newer (only needed for Docker setup)
- At least 8 GB RAM available to Docker for TensorFlow CPU training

## 2. Option A: Local Installation

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Option B: Docker Installation

Build the image:

```bash
docker compose build
```

Start JupyterLab inside the container:

```bash
docker compose up
```

Open JupyterLab in your browser:

```text
http://localhost:8888/lab
```

Stop the container when finished:

```bash
docker compose down
```

## 4. Training Workflow (Both Local and Docker)

Run notebooks in this order from JupyterLab:

1. data_processing_for_training.ipynb
2. model_training_cnn_lstm.ipynb
3. model_training_lstm.ipynb
4. model_training_gru.ipynb
5. model_training_lstm_gru_hybrid.ipynb

What each stage does:

- data_processing_for_training.ipynb
  - Reads Dataset/VSDATA_202603_Summed.csv
  - Generates processed_data/all_sites_train_test_sequences.npz and site scaler files
- model_training_*.ipynb
  - Trains one global model per notebook
  - Saves best checkpoint, final model, training history, and per-site summary CSV

## 5. Post-Training Reports

After at least one model has been trained, run:

### Local

```bash
python generate_per_site_summaries.py
python compare_models.py
```

### Docker (from another terminal)

```bash
docker compose exec trainer python generate_per_site_summaries.py
docker compose exec trainer python compare_models.py
```

If trainer is not running, use:

```bash
docker compose run --rm trainer python generate_per_site_summaries.py
docker compose run --rm trainer python compare_models.py
```

## 6. Expected Outputs

- Processed data:
  - processed_data/all_sites_train_test_sequences.npz
  - processed_data/all_sites_index.json
- Trained model artifacts:
  - artifacts_cnn_lstm/
  - artifacts_gru/
  - artifacts_lstm/
  - artifacts_lstm_gru/
- Comparison reports:
  - reports/model_comparison.csv
  - reports/training_curves.png
  - reports/model_comparison_bar.png
  - reports/model_comparison_boxplot.png

## 7. Troubleshooting

- TensorFlow install issues locally:
  - Ensure you are using Python 3.11 and rerun pip install -r requirements.txt.
- Jupyter does not open on port 8888:
  - Stop processes using port 8888 or change the mapping in docker-compose.yml.
- No per-site results generated:
  - Confirm preprocessing has created scaler files in processed_data/.
- Slow training in Docker:
  - Increase Docker memory allocation and keep only one training notebook running at a time.
