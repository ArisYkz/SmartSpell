"""
preprocessing.py
Text preprocessing and feature extraction for text classification.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure NLTK resources are available
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

class TextCleaner:
    """
    Custom text cleaner for preprocessing text.
    - Lowercasing
    - Removing non-alphabetic chars
    - Stopword removal
    - Lemmatization
    """

    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        # Lowercase
        text = text.lower()

        # Keep only letters
        text = re.sub(r"[^a-z\s]", "", text)

        # Tokenize
        tokens = text.split()

        # Remove stopwords + lemmatize
        tokens = [self.lemmatizer.lemmatize(tok) for tok in tokens if tok not in self.stop_words]

        return " ".join(tokens)


def build_tfidf_pipeline():
    """
    Build a TF-IDF vectorizer with unigrams + bigrams.
    """
    return TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),     # ✅ unigrams + bigrams
        stop_words="english"    # ✅ remove stopwords automatically
    )
