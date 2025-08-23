import unittest
import os
import joblib
from part2_text_classification.deploy import model, vectorizer

class TestDeploy(unittest.TestCase):
    def test_model_and_vectorizer_loaded(self):
        self.assertIsNotNone(model)
        self.assertIsNotNone(vectorizer)

    def test_prediction_output(self):
        text = ["Free entry in a weekly competition"]
        X_vec = vectorizer.transform(text)
        pred = model.predict(X_vec)[0]
        self.assertIn(pred, ["spam", "ham"])  # matches dataset labels

if __name__ == "__main__":
    unittest.main()
