"""
train.py
Train candidate text classification models using preprocessing pipeline.
"""

import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

from part2_text_classification.dataset_loader import load_dataset, split_dataset
from part2_text_classification.preprocessing import build_tfidf_pipeline
from part2_text_classification.models import get_models

# Paths
RAW_DATASET_PATH = "part2_text_classification/data/SMSSpamCollection"
CLEAN_DATASET_PATH = "part2_text_classification/data/dataset.csv"
MODEL_DIR = "part2_text_classification/models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train_and_save_models(dataset_path: str, text_col: str, label_col: str):
    """
    Train all candidate models and save them as pipelines (vectorizer + classifier).
    """
    # Load dataset
    df = load_dataset(dataset_path, text_col, label_col)
    X_train, X_test, y_train, y_test = split_dataset(df, text_col, label_col)

    # Label encoder (for XGBoost only)
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.joblib"))

    # Build TF-IDF pipeline
    tfidf_pipeline = build_tfidf_pipeline()
    X_train_tfidf = tfidf_pipeline.fit_transform(X_train)
    X_test_tfidf = tfidf_pipeline.transform(X_test)

    results = {}

    # Train each model
    models = get_models()
    for name, model in models.items():
        print(f"\nTraining {name}...")

        if name == "XGBoost":
            model.fit(X_train_tfidf, y_train_enc)
            preds = model.predict(X_test_tfidf)
            preds = label_encoder.inverse_transform(preds)
        else:
            model.fit(X_train_tfidf, y_train)
            preds = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        results[name] = {"accuracy": acc, "f1": f1}

        # ✅ Save as pipeline
        pipeline = Pipeline([("vectorizer", tfidf_pipeline), ("classifier", model)])
        joblib.dump(pipeline, os.path.join(MODEL_DIR, f"{name}_pipeline.joblib"))

        print(f"{name} saved to {MODEL_DIR}/{name}_pipeline.joblib")
        print(f"{name} - Accuracy: {acc:.4f}, F1: {f1:.4f}")

    # Save summary
    results_path = os.path.join(MODEL_DIR, "training_results.csv")
    pd.DataFrame(results).T.to_csv(results_path)
    print(f"\nTraining summary saved to {results_path}")

    # ✅ Save best model
    best_model_name = max(results, key=lambda k: results[k]["f1"])
    best_model_path = os.path.join(MODEL_DIR, f"{best_model_name}_pipeline.joblib")
    joblib.dump(joblib.load(best_model_path), os.path.join(MODEL_DIR, "best_model.joblib"))
    print(f"✅ Best model is {best_model_name}, saved as best_model.joblib")


if __name__ == "__main__":
    TEXT_COL = "text"
    LABEL_COL = "label"

    # Auto-detect dataset
    if os.path.exists(CLEAN_DATASET_PATH):
        dataset_path = CLEAN_DATASET_PATH
    elif os.path.exists(RAW_DATASET_PATH):
        dataset_path = RAW_DATASET_PATH
    else:
        raise FileNotFoundError("No dataset found in data/ folder.")

    train_and_save_models(dataset_path, TEXT_COL, LABEL_COL)
