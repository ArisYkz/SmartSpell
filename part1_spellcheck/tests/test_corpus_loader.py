import unittest
import os
from collections import Counter
from part1_spellcheck import corpus_loader


class TestCorpusLoader(unittest.TestCase):
    def setUp(self):
        self.sample_text = "Cat dog dog.\nBat cat!"
        self.temp_file = "temp_corpus.txt"
        with open(self.temp_file, "w", encoding="utf-8") as f:
            f.write(self.sample_text)

    def tearDown(self):
        if os.path.exists(self.temp_file):
            os.remove(self.temp_file)

    def test_load_corpus(self):
        words = corpus_loader.load_corpus(self.temp_file)
        self.assertIn("cat", words)
        self.assertEqual(words.count("dog"), 2)

    def test_word_frequencies(self):
        words = ["cat", "dog", "dog", "bat"]
        freq = corpus_loader.get_word_frequencies(words)
        self.assertEqual(freq["dog"], 2)
        self.assertEqual(freq["cat"], 1)


if __name__ == "__main__":
    unittest.main()
