"""
eda.py
Exploratory Data Analysis for text classification dataset.
Generates plots and saves them in results/eda_plots.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from typing import Optional


RESULTS_DIR = "part2_text_classification/results/eda_plots"


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def plot_class_distribution(df: pd.DataFrame, label_col: str, save: bool = True):
    """Plot class distribution"""
    plt.figure(figsize=(6, 4))
    sns.countplot(x=label_col, data=df)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    if save:
        ensure_dir(RESULTS_DIR)
        plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"))
    plt.close()


def plot_text_length_distribution(df: pd.DataFrame, text_col: str, save: bool = True):
    """Plot distribution of text lengths"""
    lengths = df[text_col].astype(str).apply(len)
    plt.figure(figsize=(6, 4))
    sns.histplot(lengths, bins=50, kde=False)
    plt.title("Text Length Distribution")
    plt.xlabel("Text length (characters)")
    plt.ylabel("Frequency")
    if save:
        ensure_dir(RESULTS_DIR)
        plt.savefig(os.path.join(RESULTS_DIR, "text_length_distribution.png"))
    plt.close()


def plot_wordcloud(df: pd.DataFrame, text_col: str, label_col: Optional[str] = None, save: bool = True):
    """Generate wordcloud (per class if label_col provided)"""
    ensure_dir(RESULTS_DIR)
    if label_col:
        for label in df[label_col].unique():
            text = " ".join(df[df[label_col] == label][text_col].astype(str))
            wc = WordCloud(width=800, height=400, background_color="white").generate(text)
            plt.figure(figsize=(8, 5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"WordCloud for class {label}")
            if save:
                plt.savefig(os.path.join(RESULTS_DIR, f"wordcloud_class_{label}.png"))
            plt.close()
    else:
        text = " ".join(df[text_col].astype(str))
        wc = WordCloud(width=800, height=400, background_color="white").generate(text)
        plt.figure(figsize=(8, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title("WordCloud (All Text)")
        if save:
            plt.savefig(os.path.join(RESULTS_DIR, "wordcloud_all.png"))
        plt.close()


if __name__ == "__main__":
    # Example usage
    dataset_path = "part2_text_classification/data/dataset.csv"
    text_column = "text"     # update with actual column name
    label_column = "label"   # update with actual column name

    df = pd.read_csv(dataset_path)

    print("Running EDA... saving plots to", RESULTS_DIR)
    plot_class_distribution(df, label_column)
    plot_text_length_distribution(df, text_column)
    plot_wordcloud(df, text_column, label_col=label_column)
    print("EDA complete ✅")
