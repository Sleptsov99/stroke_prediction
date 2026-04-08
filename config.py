import os

# Путь к датасету (скачать с Kaggle: fedesoriano/stroke-prediction-dataset)
DATA_PATH = os.environ.get("DATA_PATH", "data/healthcare-dataset-stroke-data.csv")

# Артефакты
MODEL_PATH     = "best_model.pkl"
RESULTS_DIR    = "results"

# Препроцессинг
VAL_SIZE       = 0.2
RANDOM_STATE   = 42

# Optuna
N_TRIALS       = 50

# MLflow
MLFLOW_EXPERIMENT = "stroke-prediction"
