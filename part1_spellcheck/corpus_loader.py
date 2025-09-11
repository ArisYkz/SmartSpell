"""
corpus_loader.py
Loads and preprocesses a science-domain text corpus for spell checking.
"""

import re
import pickle
from collections import Counter
from typing import List, Dict


def load_corpus(path: str) -> List[str]:
    """
    Load and clean a corpus from text file.
    :param path: Path to .txt file
    :return: list of words
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().lower()

    # remove non-alphabetic characters (keep spaces)
    text = re.sub(r"[^a-z\s]", " ", text)

    # tokenize
    words = text.split()
    return words


def get_word_frequencies(words: List[str]) -> Dict[str, int]:
    """
    Build word frequency dictionary
    """
    return Counter(words)


def save_dictionary(dictionary: Dict[str, int], filename: str) -> None:
    """Save dictionary to disk using pickle"""
    with open(filename, "wb") as f:
        pickle.dump(dictionary, f)


def load_dictionary(filename: str) -> Dict[str, int]:
    """Load dictionary from disk"""
    with open(filename, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    # Use forward slashes to avoid Windows escape issues
    corpus_path = "D:/Assignments/NLP_Project/data/corpus.txt"
    words = load_corpus(corpus_path)
    freq_dict = get_word_frequencies(words)

    print(f"Loaded {len(words)} words, {len(freq_dict)} unique words.")
    print("Top 10 words:", freq_dict.most_common(10))

    save_dictionary(freq_dict, "D:/Assignments/NLP_Project/data/dictionary.pkl")
