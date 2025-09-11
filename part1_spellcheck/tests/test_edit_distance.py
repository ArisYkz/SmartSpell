import unittest
from part1_spellcheck import edit_distance


class TestEditDistance(unittest.TestCase):
    def test_levenshtein(self):
        dist = edit_distance.min_edit_distance("kitten", "sitting")
        self.assertEqual(dist, 3)

    def test_damerau(self):
        dist = edit_distance.min_edit_distance("ca", "abc", method="damerau")
        self.assertEqual(dist, 2)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            edit_distance.min_edit_distance("cat", "bat", method="invalid")


if __name__ == "__main__":
    unittest.main()
