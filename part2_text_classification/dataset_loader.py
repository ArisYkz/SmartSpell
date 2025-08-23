"""
dataset_loader.py
Load dataset for text classification, handle missing values, and split into train/test.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple


def load_dataset(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """
    Load dataset from CSV or tab-separated text file.
    - If .csv: assumes columns include 'text' and 'label'
    - If no header (like SMSSpamCollection): auto-assign columns [label, text]
    """
    _, ext = os.path.splitext(path)

    if ext.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        # assume tab-separated raw file
        df = pd.read_csv(path, sep="\t", header=None, names=[label_col, text_col])

    # Keep only relevant cols
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Dataset must contain '{text_col}' and '{label_col}' columns")

    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(str)

    return df


def split_dataset(df: pd.DataFrame, text_col: str, label_col: str,
                  test_size: float = 0.2, random_state: int = 42) -> Tuple:
    """
    Split dataset into train/test.
    If stratify fails (dataset too small), fall back to simple split.
    """
    X = df[text_col]
    y = df[label_col]
    try:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    except ValueError:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)


if __name__ == "__main__":
    # Example usage
    raw_path = "part2_text_classification/data/SMSSpamCollection"   # raw UCI file
    clean_path = "part2_text_classification/data/dataset.csv"       # cleaned CSV

    # Try raw file
    if os.path.exists(raw_path):
        df = load_dataset(raw_path, text_col="text", label_col="label")
        print("Loaded raw SMSSpamCollection:", df.shape)

    # Try cleaned CSV
    if os.path.exists(clean_path):
        df = load_dataset(clean_path, text_col="text", label_col="label")
        print("Loaded dataset.csv:", df.shape)

    # Show head
    print(df.head())
