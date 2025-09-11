import unittest
from part2_text_classification.preprocessing import build_tfidf_pipeline

class TestPreprocessing(unittest.TestCase):
    def test_pipeline_transform(self):
        pipeline = build_tfidf_pipeline()
        X = ["Cats are cute", "Dogs are loyal"]
        features = pipeline.fit_transform(X)
        self.assertEqual(features.shape[0], len(X))

if __name__ == "__main__":
    unittest.main()
