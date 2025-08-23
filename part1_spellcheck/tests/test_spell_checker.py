import unittest
from collections import Counter
from part1_spellcheck.spell_checker import SpellChecker
from part1_spellcheck.ngram_model import BigramModel


class TestSpellChecker(unittest.TestCase):
    def setUp(self):
        # ✅ Include "the" so common stopwords are marked as correct
        dictionary = Counter({"the": 15, "cat": 10, "bat": 5, "dog": 7})
        tokens = "the cat sat with a bat and a dog".split()
        bigram = BigramModel(tokens)
        self.spellchecker = SpellChecker(dictionary, bigram)

    def test_check_text(self):
        text = "the crt jumpd"
        results = self.spellchecker.check_text(text)
        words, flags = zip(*results)

        # "the" should be marked as correct now
        self.assertIn(("the", True), results)
        # "crt" and "jumpd" are misspelled
        self.assertIn(("crt", False), results)
        self.assertIn(("jumpd", False), results)

    def test_suggest(self):
        suggestions = self.spellchecker.suggest("crt", prev_word="the", top_k=3)
        self.assertTrue(any("cat" in s for s in [x[0] for x in suggestions]))


if __name__ == "__main__":
    unittest.main()
