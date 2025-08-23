"""
tune.py
Hyperparameter tuning for text classification models.
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
import xgboost as xgb

from part2_text_classification.dataset_loader import load_dataset, split_dataset
from part2_text_classification.preprocessing import build_tfidf_pipeline

# Paths
DATASET_PATH = "part2_text_classification/data/dataset.csv"
RAW_DATASET_PATH = "part2_text_classification/data/SMSSpamCollection"
MODEL_DIR = "part2_text_classification/models"
os.makedirs(MODEL_DIR, exist_ok=True)


def tune_logistic_regression(X_train, y_train):
    params = {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["liblinear", "lbfgs"]
    }
    model = LogisticRegression(max_iter=2000)
    grid = GridSearchCV(model, params, cv=3, scoring="f1_weighted", n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid


def tune_svm(X_train, y_train):
    params = {
        "C": [0.01, 0.1, 1, 10],
        "max_iter": [1000, 2000, 5000]
    }
    model = LinearSVC()
    grid = GridSearchCV(model, params, cv=3, scoring="f1_weighted", n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid


def tune_xgboost(X_train, y_train_enc):
    params = {
        "n_estimators": [100, 200],
        "learning_rate": [0.01, 0.1, 0.3],
        "max_depth": [4, 6],
        "subsample": [0.8, 1.0]
    }
    model = xgb.XGBClassifier(eval_metric="logloss", random_state=42)
    grid = RandomizedSearchCV(model, params, cv=3, scoring="f1_weighted",
                              n_iter=5, n_jobs=-1, random_state=42)
    grid.fit(X_train, y_train_enc)
    return grid


def run_tuning(dataset_path, text_col, label_col):
    # Auto-detect dataset
    if not os.path.exists(dataset_path) and os.path.exists(RAW_DATASET_PATH):
        dataset_path = RAW_DATASET_PATH

    df = load_dataset(dataset_path, text_col, label_col)
    X_train, X_test, y_train, y_test = split_dataset(df, text_col, label_col)

    # Encode labels for XGBoost
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.joblib"))

    # Build preprocessing pipeline
    tfidf_pipeline = build_tfidf_pipeline()
    X_train_tfidf = tfidf_pipeline.fit_transform(X_train)
    X_test_tfidf = tfidf_pipeline.transform(X_test)

    results = {}

    # Logistic Regression
    print("\nTuning Logistic Regression...")
    log_grid = tune_logistic_regression(X_train_tfidf, y_train)
    best_log = log_grid.best_estimator_
    pipeline = Pipeline([("vectorizer", tfidf_pipeline), ("classifier", best_log)])
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "LogisticRegression_tuned.joblib"))
    preds = pipeline.predict(X_test)
    results["LogisticRegression_tuned"] = {
        "best_params": log_grid.best_params_,
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds, average="weighted")
    }

    # SVM
    print("\nTuning SVM...")
    svm_grid = tune_svm(X_train_tfidf, y_train)
    best_svm = svm_grid.best_estimator_
    pipeline = Pipeline([("vectorizer", tfidf_pipeline), ("classifier", best_svm)])
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "SVM_tuned.joblib"))
    preds = pipeline.predict(X_test)
    results["SVM_tuned"] = {
        "best_params": svm_grid.best_params_,
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds, average="weighted")
    }

    # XGBoost
    print("\nTuning XGBoost...")
    xgb_grid = tune_xgboost(X_train_tfidf, y_train_enc)
    best_xgb = xgb_grid.best_estimator_
    pipeline = Pipeline([("vectorizer", tfidf_pipeline), ("classifier", best_xgb)])
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "XGBoost_tuned.joblib"))

    # Predict numeric → decode back
    preds = pipeline.predict(X_test)
    preds = label_encoder.inverse_transform(preds)

    results["XGBoost_tuned"] = {
        "best_params": xgb_grid.best_params_,
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds, average="weighted")
    }

    # Save results
    results_path = os.path.join(MODEL_DIR, "tuning_results.csv")
    pd.DataFrame(results).T.to_csv(results_path)
    print(f"\n✅ Tuning results saved to {results_path}")


if __name__ == "__main__":
    TEXT_COL = "text"
    LABEL_COL = "label"
    run_tuning(DATASET_PATH, TEXT_COL, LABEL_COL)
