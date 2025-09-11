import unittest
import pandas as pd
from part2_text_classification.dataset_loader import load_dataset, split_dataset

class TestDatasetLoader(unittest.TestCase):
    def test_load_dataset(self):
        df = load_dataset("part2_text_classification/data/dataset.csv", "text", "label")
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)

    def test_split_dataset(self):
        df = load_dataset("part2_text_classification/data/dataset.csv", "text", "label")
        X_train, X_test, y_train, y_test = split_dataset(df, "text", "label")
        self.assertEqual(len(X_train) + len(X_test), len(df))

if __name__ == "__main__":
    unittest.main()
