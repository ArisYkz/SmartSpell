"""
strategies.py
Spell correction strategies (Strategy Pattern).
"""

from typing import List, Tuple, Optional
from part1_spellcheck.edit_distance import min_edit_distance
from part1_spellcheck.ngram_model import BigramModel


class BaseStrategy:
    def __init__(self, dictionary, bigram_model=None):
        self.dictionary = dictionary
        self.bigram_model = bigram_model

    def suggest(self, word: str, prev_word: Optional[str] = None, top_k: int = 5) -> List[Tuple[str, float]]:
        raise NotImplementedError


class EditDistanceStrategy(BaseStrategy):
    def suggest(self, word: str, prev_word=None, top_k: int = 5) -> List[Tuple[str, float]]:
        candidates = []
        for dict_word in self.dictionary.keys():
            distance = min_edit_distance(word, dict_word, method="levenshtein")
            if distance <= 2:
                candidates.append((dict_word, -distance))  # negative for sorting
        return sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]


class BigramStrategy(BaseStrategy):
    def suggest(self, word: str, prev_word=None, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self.bigram_model or not prev_word:
            return []
        ranked = []
        for dict_word in self.dictionary.keys():
            prob = self.bigram_model.get_probability(prev_word, dict_word)
            ranked.append((dict_word, prob))
        return sorted(ranked, key=lambda x: x[1], reverse=True)[:top_k]


class HybridStrategy(BaseStrategy):
    def suggest(self, word: str, prev_word=None, top_k: int = 5) -> List[Tuple[str, float]]:
        candidates = []
        for dict_word in self.dictionary.keys():
            distance = min_edit_distance(word, dict_word, method="levenshtein")
            if distance <= 2:
                freq_score = self.dictionary.get(dict_word, 1)
                bigram_score = (
                    self.bigram_model.get_probability(prev_word, dict_word)
                    if self.bigram_model and prev_word else 1.0
                )
                score = freq_score * bigram_score / (1 + distance)
                candidates.append((dict_word, score))
        return sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]


# Factory
STRATEGIES = {
    "Edit Distance": EditDistanceStrategy,
    "Bigram": BigramStrategy,
    "Hybrid": HybridStrategy,
}
