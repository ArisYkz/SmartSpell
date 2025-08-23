"""
spell_checker.py
Core pipeline for spelling correction system.
"""

from typing import List, Dict, Tuple, Optional
from part1_spellcheck.candidate_generator import CandidateGenerator
from part1_spellcheck.ngram_model import BigramModel
from part1_spellcheck.corpus_loader import load_dictionary, load_corpus


class SpellChecker:
    def __init__(self, dictionary: Dict[str, int], bigram_model: Optional[BigramModel] = None):
        self.dictionary = dictionary
        self.bigram_model = bigram_model
        self.candidate_generator = CandidateGenerator(dictionary, bigram_model)

    def is_word_in_dict(self, word: str) -> bool:
        return word in self.dictionary

    def check_text(self, text: str) -> List[Tuple[str, bool]]:
        words = text.lower().split()
        return [(word, self.is_word_in_dict(word)) for word in words]

    def suggest(self, word: str, prev_word: Optional[str] = None, top_k: int = 5) -> List[Tuple[str, float]]:
        candidates = self.candidate_generator.generate_candidates(word, max_distance=2)
        ranked = self.candidate_generator.rank_candidates(candidates, prev_word)
        return ranked[:top_k]


if __name__ == "__main__":
    # ✅ load real dictionary & bigram
    freq_dict = load_dictionary("data/dictionary.pkl")
    tokens = load_corpus("data/corpus.txt")
    bigram = BigramModel(tokens)

    spellchecker = SpellChecker(freq_dict, bigram)

    text = "the crt jumpd ovr the dog"
    results = spellchecker.check_text(text)

    print("Spell Check Results:")
    for i, (word, correct) in enumerate(results):
        if not correct:
            prev_word = results[i - 1][0] if i > 0 else None
            suggestions = spellchecker.suggest(word, prev_word)
            print(f" - '{word}' is misspelled. Suggestions: {[s[0] for s in suggestions]}")
        else:
            print(f" - '{word}' is correct.")
