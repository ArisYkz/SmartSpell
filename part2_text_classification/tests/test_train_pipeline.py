import unittest
import os
import joblib
from part2_text_classification.train import train_and_save_models

class TestTrainPipeline(unittest.TestCase):
    def test_training_creates_models(self):
        # Run training with dataset.csv
        train_and_save_models("part2_text_classification/data/dataset.csv", "text", "label")
        # Check if at least one model was saved
        model_path = "part2_text_classification/models/NaiveBayes.joblib"
        self.assertTrue(os.path.exists(model_path))
        model = joblib.load(model_path)
        self.assertIsNotNone(model)

if __name__ == "__main__":
    unittest.main()
