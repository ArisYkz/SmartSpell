import unittest
from part1_spellcheck.ngram_model import BigramModel


class TestBigramModel(unittest.TestCase):
    def setUp(self):
        tokens = "the cat sat on the mat".split()
        self.model = BigramModel(tokens)

    def test_bigram_probability(self):
        prob = self.model.get_probability("the", "cat")
        self.assertGreater(prob, 0)

    def test_suggest_with_bigram(self):
        candidates = ["dog", "cat"]
        ranked = self.model.suggest_with_bigram(candidates, "the")
        self.assertEqual(ranked[0][0], "cat")  # "the cat" seen in corpus


if __name__ == "__main__":
    unittest.main()
