import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc,
    confusion_matrix, ConfusionMatrixDisplay,
)

import config
from preprocess import load_and_preprocess


def plot_roc_curve(model, X_test, y_test, threshold):
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Stroke Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "roc_curve.png"), dpi=150)
    plt.show()
    print(f"ROC-AUC: {roc_auc:.4f}")


def plot_confusion_matrix(model, X_test, y_test, threshold):
    proba = model.predict_proba(X_test)[:, 1]
    pred  = (proba >= threshold).astype(int)
    cm   = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["no stroke", "stroke"])

    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    plt.title(f"Confusion Matrix (threshold={threshold})")
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.show()


def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha="right")
    plt.title("Feature Importance (LightGBM)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, "feature_importance.png"), dpi=150)
    plt.show()


def evaluate():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    with open(config.MODEL_PATH, "rb") as f:
        checkpoint = pickle.load(f)

    model         = checkpoint["model"]
    feature_names = checkpoint["feature_names"]
    threshold     = checkpoint.get("threshold", 0.5)

    _, X_test, _, y_test, _ = load_and_preprocess()

    print(f"Используемый порог: {threshold}")
    plot_roc_curve(model, X_test, y_test, threshold)
    plot_confusion_matrix(model, X_test, y_test, threshold)
    plot_feature_importance(model, feature_names)

    print(f"\nГрафики сохранены в ./{config.RESULTS_DIR}/")


if __name__ == "__main__":
    evaluate()
