# Traffic Flow Prediction using Deep Learning (ASM2B)

## Project Overview
This project focuses on predicting traffic flow using deep learning models based on SCATS (Sydney Coordinated Adaptive Traffic System) data. The dataset contains traffic volume counts collected by VicRoads for 40 signalised intersections in the Boroondara Council area (Melbourne) during October 2006.

The project implements and compares four different neural network architectures for time-series forecasting:
1. **LSTM (Long Short-Term Memory)**: Captures long-term temporal dependencies in traffic flow.
2. **GRU (Gated Recurrent Unit)**: A lighter recurrent unit for efficient training.
3. **LSTM-GRU Hybrid**: Combines both recurrent architectures for robust modeling.
4. **CNN-LSTM Pipeline**: Uses 1D Convolutional layers to extract local temporal patterns (e.g., rush-hour peaks) followed by an LSTM layer to model long-range dependencies.

## Directory Structure
- `Dataset/`: Contains the raw SCATS data (`Scats Data October 2006.xls`) and associated documentation.
- `data_processing_for_training.ipynb`: The primary notebook for data preprocessing. It cleans the raw data, reshapes it into a time-series format, handles missing values/outliers, and exports structured `.npz` sequence files for model training.
- `model_training_lstm.ipynb`: Notebook for training and evaluating the standalone LSTM model.
- `model_training_gru.ipynb`: Notebook for training and evaluating the standalone GRU model.
- `model_training_lstm_gru_hybrid.ipynb`: Notebook for training the hybrid LSTM-GRU model.
- `model_training_cnn_lstm.ipynb`: Notebook for training the hybrid CNN-LSTM model.
- `artifacts/`, `artifacts_lstm/`, `artifacts_gru/`: Directories containing the serialized trained models (`.keras`), training history, and performance metrics (`.csv`).
- `processed_data/`: Directory where the preprocessed datasets and sequences are saved.

## Setup Instructions

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- Core numerical and deep learning libraries: `numpy`, `pandas`, `scikit-learn`, `tensorflow` (or `keras`), `matplotlib`, `seaborn`

You can install the required packages using pip:
```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn jupyter
```

*(Note: If you have an NVIDIA GPU, you may want to configure `tensorflow` to utilize CUDA for faster training.)*

### Running the Project

1. **Data Processing**:
   You must run the data processing step first. Open `data_processing_for_training.ipynb` and run all cells.
   - This script reads the raw Excel file from `Dataset/Scats Data October 2006.xls`.
   - It performs exploratory data analysis (EDA), feature engineering, scaling, and processes the 15-minute traffic intervals into structured sequences.
   - Preprocessed arrays will be saved as `.npz` files for the downstream model training notebooks.

2. **Model Training & Evaluation**:
   After the data is preprocessed, you can run any of the model training notebooks independently to analyze specific architectures:
   - For an LSTM approach, open `model_training_lstm.ipynb` and run the cells.
   - For the CNN-LSTM approach, open `model_training_cnn_lstm.ipynb` and run the cells.
   - Similar steps apply for the GRU and LSTM-GRU hybrid notebooks.
   
   *Tip: Each training notebook automatically loads the `.npz` artifacts generated from the data processing step. The compiled models and their training history/performance metrics are iteratively saved into the corresponding `artifacts` directories.*

3. **Comparing Results**:
   Once training is complete, investigate the `.csv` performance metrics (e.g., MAE, RMSE, R²) within the `artifacts*/` folders. You can compare these files to determine the most effective deep learning architecture for the SCATS traffic dataset.
