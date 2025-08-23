"""
candidate_generator.py
Generates spelling correction candidates using edit distance and bigram model.
"""

from typing import List, Dict, Tuple, Optional
from part1_spellcheck.edit_distance import min_edit_distance
from part1_spellcheck.ngram_model import BigramModel


class CandidateGenerator:
    def __init__(self, dictionary: Dict[str, int], bigram_model: Optional[BigramModel] = None):
        self.dictionary = dictionary
        self.bigram_model = bigram_model

    def generate_candidates(self, word: str, max_distance: int = 2, method: str = "levenshtein") -> List[str]:
        candidates = []
        for dict_word in self.dictionary.keys():
            distance = min_edit_distance(word, dict_word, method=method)
            if distance <= max_distance:
                candidates.append(dict_word)
        return candidates

    def rank_candidates(self, candidates: List[str], prev_word: Optional[str] = None) -> List[Tuple[str, float]]:
        scored_candidates = []
        for cand in candidates:
            freq_score = self.dictionary.get(cand, 1)
            bigram_score = self.bigram_model.get_probability(prev_word, cand) if (self.bigram_model and prev_word) else 1.0
            score = freq_score * bigram_score
            scored_candidates.append((cand, score))
        return sorted(scored_candidates, key=lambda x: x[1], reverse=True)
