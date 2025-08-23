"""
evaluate.py
Evaluate trained text classification models and save reports/plots.
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
from part2_text_classification.dataset_loader import load_dataset, split_dataset

# Paths
DATASET_PATH = "part2_text_classification/data/dataset.csv"
RAW_DATASET_PATH = "part2_text_classification/data/SMSSpamCollection"
MODEL_DIR = "part2_text_classification/models"
RESULTS_DIR = "part2_text_classification/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_model(model_name, pipeline, X_test, y_test):
    """Evaluate a single pipeline model and save metrics + plots."""
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    prec = precision_score(y_test, preds, average="weighted")
    rec = recall_score(y_test, preds, average="weighted")

    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=sorted(y_test.unique()), yticklabels=sorted(y_test.unique()))
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name}.png"))
    plt.close()

    # Classification Report
    report = classification_report(y_test, preds)
    with open(os.path.join(RESULTS_DIR, f"classification_report_{model_name}.txt"), "w") as f:
        f.write(report)

    print(f"\n=== {model_name} ===")
    print(report)

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1
    }
    return metrics


def run_evaluation(dataset_path, text_col, label_col):
    # Auto-detect dataset
    if not os.path.exists(dataset_path) and os.path.exists(RAW_DATASET_PATH):
        dataset_path = RAW_DATASET_PATH

    df = load_dataset(dataset_path, text_col, label_col)
    X_train, X_test, y_train, y_test = split_dataset(df, text_col, label_col)

    results = {}

    # Only evaluate pipeline models
    for file in os.listdir(MODEL_DIR):
        if not file.endswith(".joblib"):
            continue
        if "pipeline" not in file and "tuned" not in file and "best_model" not in file:
            continue

        model_name = file.replace(".joblib", "")
        model_path = os.path.join(MODEL_DIR, file)

        try:
            pipeline = joblib.load(model_path)
            print(f"\nEvaluating {model_name}...")
            metrics = evaluate_model(model_name, pipeline, X_test, y_test)
            results[model_name] = metrics
        except Exception as e:
            print(f"⚠️ Skipping {model_name}: {e}")

    # Save summary
    results_path = os.path.join(RESULTS_DIR, "evaluation_results.csv")
    pd.DataFrame(results).T.to_csv(results_path)
    print(f"\n✅ Evaluation summary saved to {results_path}")


if __name__ == "__main__":
    TEXT_COL = "text"
    LABEL_COL = "label"
    run_evaluation(DATASET_PATH, TEXT_COL, LABEL_COL)
