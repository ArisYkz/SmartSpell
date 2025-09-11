"""
ngram_model.py
Implements a bigram language model for spell checking.
"""

from collections import Counter
from typing import List, Tuple


class BigramModel:
    def __init__(self, tokens: List[str]):
        """
        Initialize Bigram model with tokens.
        """
        self.unigram_counts = Counter(tokens)
        self.bigram_counts = Counter(zip(tokens[:-1], tokens[1:]))
        self.vocab_size = len(self.unigram_counts)

    def get_unigram_count(self, word: str) -> int:
        return self.unigram_counts.get(word, 0)

    def get_bigram_count(self, w1: str, w2: str) -> int:
        return self.bigram_counts.get((w1, w2), 0)

    def get_probability(self, w1: str, w2: str) -> float:
        """
        Returns smoothed probability P(w2|w1)
        Using Laplace smoothing
        """
        bigram_count = self.get_bigram_count(w1, w2)
        unigram_count = self.get_unigram_count(w1)
        return (bigram_count + 1) / (unigram_count + self.vocab_size)

    def suggest_with_bigram(self, candidates: List[str], prev_word: str) -> List[Tuple[str, float]]:
        """
        Rank candidate words based on bigram probability given previous word.
        """
        ranked = [(cand, self.get_probability(prev_word, cand)) for cand in candidates]
        return sorted(ranked, key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    tokens = "this is a simple test corpus for testing bigram model".split()
    model = BigramModel(tokens)

    print("P('is' | 'this') =", model.get_probability("this", "is"))
    print("P('corpus' | 'test') =", model.get_probability("test", "corpus"))

    candidates = ["model", "data", "test"]
    ranked = model.suggest_with_bigram(candidates, "bigram")
    print("Ranked suggestions for 'bigram':", ranked)
