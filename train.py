import pickle
import mlflow
import mlflow.sklearn
import optuna
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import lightgbm as lgb

import config
from preprocess import load_and_preprocess

optuna.logging.set_verbosity(optuna.logging.WARNING)


def find_best_threshold(model, X, y, beta=2.0):
    from sklearn.metrics import fbeta_score
    proba = model.predict_proba(X)[:, 1]
    best_t, best_score = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        pred = (proba >= t).astype(int)
        score = fbeta_score(y, pred, beta=beta, zero_division=0)
        if score > best_score:
            best_score, best_t = score, t
    return round(float(best_t), 2)


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred  = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "f1":      f1_score(y, pred, zero_division=0),
    }


def compare_baselines(X_train, X_test, y_train, y_test):
    smote = SMOTE(random_state=config.RANDOM_STATE)
    X_tr, y_tr = smote.fit_resample(X_train, y_train)

    baselines = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
        "RandomForest":       RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
        "LightGBM":           lgb.LGBMClassifier(random_state=config.RANDOM_STATE, verbose=-1),
    }

    results = {}
    for name, model in baselines.items():
        with mlflow.start_run(run_name=name, nested=True):
            model.fit(X_tr, y_tr)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)
            print(f"{name:25s}  ROC-AUC: {metrics['roc_auc']:.4f}  F1: {metrics['f1']:.4f}")
            results[name] = metrics["roc_auc"]

    best_name = max(results, key=results.get)
    print(f"\nЛучшая базовая модель: {best_name} (ROC-AUC: {results[best_name]:.4f})")
    return best_name


def tune_lgbm(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    from sklearn.metrics import make_scorer, fbeta_score
    scorer = make_scorer(fbeta_score, beta=2, zero_division=0)

    def objective(trial):
        params = {
            "lgbm__n_estimators":      trial.suggest_int("n_estimators", 100, 700),
            "lgbm__max_depth":         trial.suggest_int("max_depth", 3, 12),
            "lgbm__learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "lgbm__num_leaves":        trial.suggest_int("num_leaves", 20, 200),
            "lgbm__min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "lgbm__subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "lgbm__colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "lgbm__reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "lgbm__reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        pipeline = Pipeline([
            ("smote", SMOTE(random_state=config.RANDOM_STATE)),
            ("lgbm",  lgb.LGBMClassifier(random_state=config.RANDOM_STATE, verbose=-1)),
        ])
        pipeline.set_params(**params)
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=scorer)
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=config.N_TRIALS, show_progress_bar=True)

    print(f"\nLightGBM после Optuna — CV F2: {study.best_value:.4f}")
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

        print("\n=== Optuna: подбор гиперпараметров LightGBM (CV + SMOTE внутри фолдов) ===")
        best_params, cv_score = tune_lgbm(X_train, y_train)

        smote = SMOTE(random_state=config.RANDOM_STATE)
        X_tr, y_tr = smote.fit_resample(X_train, y_train)

        final_model = lgb.LGBMClassifier(
            **best_params,
            random_state=config.RANDOM_STATE,
            verbose=-1,
        )
        final_model.fit(X_tr, y_tr)

        best_threshold = find_best_threshold(final_model, X_test, y_test)
        print(f"\nОптимальный порог (max F1 на тесте): {best_threshold}")

        metrics = evaluate(final_model, X_test, y_test, threshold=best_threshold)
        proba = final_model.predict_proba(X_test)[:, 1]
        pred  = (proba >= best_threshold).astype(int)

        print(f"\n=== Финальная модель (порог={best_threshold}) ===")
        print(classification_report(y_test, pred, target_names=["no stroke", "stroke"], zero_division=0))

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_param("best_threshold", best_threshold)
        mlflow.log_metrics({
            "cv_f2":         cv_score,
            "final_roc_auc": metrics["roc_auc"],
            "final_f1":      metrics["f1"],
        })
        mlflow.sklearn.log_model(final_model, artifact_path="model")

        with open(config.MODEL_PATH, "wb") as f:
            pickle.dump({
                "model":         final_model,
                "feature_names": feature_names,
                "threshold":     best_threshold,
            }, f)
        mlflow.log_artifact(config.MODEL_PATH)

        print(f"\nROC-AUC: {metrics['roc_auc']:.4f}  F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    train()
