import unittest
from collections import Counter
from part1_spellcheck.candidate_generator import CandidateGenerator
from part1_spellcheck.ngram_model import BigramModel


class TestCandidateGenerator(unittest.TestCase):
    def setUp(self):
        self.dictionary = Counter({"cat": 10, "bat": 5, "rat": 2})
        tokens = "the cat sat on the mat with a bat".split()
        self.bigram = BigramModel(tokens)
        self.generator = CandidateGenerator(self.dictionary, self.bigram)

    def test_generate_candidates(self):
        candidates = self.generator.generate_candidates("crt", max_distance=2)
        self.assertIn("cat", candidates)

    def test_rank_candidates(self):
        candidates = ["cat", "bat"]
        ranked = self.generator.rank_candidates(candidates, prev_word="the")
        self.assertEqual(ranked[0][0], "cat")  # "the cat" is more likely


if __name__ == "__main__":
    unittest.main()
