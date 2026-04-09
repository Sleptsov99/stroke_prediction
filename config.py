import os

DATA_PATH = os.environ.get("DATA_PATH", "data/healthcare-dataset-stroke-data.csv")

MODEL_PATH     = "best_model.pkl"
RESULTS_DIR    = "results"

VAL_SIZE       = 0.2
RANDOM_STATE   = 42

N_TRIALS       = 100

MLFLOW_EXPERIMENT = "stroke-prediction"
