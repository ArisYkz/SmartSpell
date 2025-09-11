"""
models.py
Defines candidate machine learning models for text classification.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

def get_models():
    """
    Return dictionary of candidate models.
    Class weights set to 'balanced' to address dataset imbalance.
    """

    return {
        "NaiveBayes": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM": SVC(class_weight="balanced", probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42),
        "XGBoost": xgb.XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            scale_pos_weight=3   # ✅ handles imbalance (spam minority)
        )
    }
