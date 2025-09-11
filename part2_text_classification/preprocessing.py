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


class TextPreprocessor:
    """
    Sklearn-compatible text preprocessor using TF-IDF vectorization.
    """
    
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
    
    def fit(self, X, y=None):
        """Fit the TF-IDF vectorizer."""
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            stop_words="english"
        )
        self.vectorizer.fit(X)
        return self
    
    def transform(self, X):
        """Transform text to TF-IDF features."""
        if self.vectorizer is None:
            raise ValueError("TextPreprocessor must be fitted before transform.")
        return self.vectorizer.transform(X)
    
    def fit_transform(self, X, y=None):
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self, input_features=None):
        """Get feature names for output features."""
        if self.vectorizer is None:
            raise ValueError("TextPreprocessor must be fitted before getting feature names.")
        return self.vectorizer.get_feature_names_out(input_features)
