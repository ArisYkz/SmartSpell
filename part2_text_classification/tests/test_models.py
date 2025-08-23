import unittest
from part2_text_classification.models import get_models

class TestModels(unittest.TestCase):
    def test_get_models(self):
        models = get_models()
        self.assertTrue("NaiveBayes" in models)
        self.assertTrue("SVM" in models)
        self.assertGreaterEqual(len(models), 3)

if __name__ == "__main__":
    unittest.main()
