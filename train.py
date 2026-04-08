import pickle
import mlflow
import mlflow.sklearn
import optuna
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import lightgbm as lgb

import config
from preprocess import load_and_preprocess

optuna.logging.set_verbosity(optuna.logging.WARNING)


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred  = model.predict(X)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "f1":      f1_score(y, pred),
    }


def compare_baselines(X_train, X_test, y_train, y_test):
    """Сравниваем базовые модели и логируем в MLflow."""
    baselines = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
        "RandomForest":       RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
        "LightGBM":           lgb.LGBMClassifier(random_state=config.RANDOM_STATE, verbose=-1),
    }

    results = {}
    for name, model in baselines.items():
        with mlflow.start_run(run_name=name, nested=True):
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)
            print(f"{name:25s}  ROC-AUC: {metrics['roc_auc']:.4f}  F1: {metrics['f1']:.4f}")
            results[name] = metrics["roc_auc"]

    best_name = max(results, key=results.get)
    print(f"\nЛучшая базовая модель: {best_name} (ROC-AUC: {results[best_name]:.4f})")
    return best_name


def tune_lgbm(X_train, X_test, y_train, y_test):
    """Подбираем гиперпараметры LightGBM через Optuna."""

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "random_state":      config.RANDOM_STATE,
            "verbose":           -1,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        return roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=config.N_TRIALS, show_progress_bar=True)

    print(f"\nLightGBM после Optuna — ROC-AUC: {study.best_value:.4f}")
    print(f"Лучшие параметры: {study.best_params}")
    return study.best_params, study.best_value


def train():
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess()

    with mlflow.start_run(run_name="pipeline"):
        mlflow.log_params({
            "val_size":     config.VAL_SIZE,
            "random_state": config.RANDOM_STATE,
            "n_trials":     config.N_TRIALS,
            "smote":        True,
        })

        print("\n=== Базовые модели ===")
        compare_baselines(X_train, X_test, y_train, y_test)

        print("\n=== Optuna: подбор гиперпараметров LightGBM ===")
        best_params, _ = tune_lgbm(X_train, X_test, y_train, y_test)

        # Финальная модель с лучшими параметрами
        final_model = lgb.LGBMClassifier(**best_params, random_state=config.RANDOM_STATE, verbose=-1)
        final_model.fit(X_train, y_train)

        metrics = evaluate(final_model, X_test, y_test)
        print(f"\n=== Финальная модель ===")
        print(classification_report(y_test, final_model.predict(X_test), target_names=["no stroke", "stroke"]))

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({"final_roc_auc": metrics["roc_auc"], "final_f1": metrics["f1"]})
        mlflow.sklearn.log_model(final_model, artifact_path="model")

        with open(config.MODEL_PATH, "wb") as f:
            pickle.dump({"model": final_model, "feature_names": feature_names}, f)
        mlflow.log_artifact(config.MODEL_PATH)

        print(f"\nROC-AUC: {metrics['roc_auc']:.4f}  F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    train()
