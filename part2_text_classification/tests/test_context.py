"""
test_context.py
Unit tests for the ClassificationContext.
"""

import unittest
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch

from part2_text_classification.context import ClassificationContext
from part2_text_classification.strategies import LogisticRegressionStrategy, SVMStrategy


class TestClassificationContext(unittest.TestCase):
    """Test the ClassificationContext class."""
    
    def setUp(self):
        """Set up test data and context."""
        self.context = ClassificationContext()
        self.X_text = [
            "This is spam buy now",
            "Normal message how are you",
            "Free money click here",
            "Meeting at 3pm today",
            "Congratulations you won"
        ] * 5  # Repeat to have enough samples
        self.y = ["spam", "ham", "spam", "ham", "spam"] * 5
    
    def test_initial_state(self):
        """Test initial context state."""
        self.assertIsNone(self.context.strategy)
        self.assertEqual(len(self.context.get_trained_strategies()), 0)
        self.assertGreater(len(self.context.get_available_strategies()), 0)
    
    def test_set_strategy(self):
        """Test setting strategy."""
        strategy = LogisticRegressionStrategy()
        self.context.set_strategy(strategy)
        
        self.assertEqual(self.context.strategy, strategy)
        self.assertEqual(self.context.strategy.name, "LogisticRegression")
    
    def test_set_strategy_by_name(self):
        """Test setting strategy by name."""
        self.context.set_strategy_by_name("LogisticRegression")
        
        self.assertIsNotNone(self.context.strategy)
        self.assertEqual(self.context.strategy.name, "LogisticRegression")
    
    def test_set_invalid_strategy_by_name(self):
        """Test setting invalid strategy by name."""
        with self.assertRaises(ValueError):
            self.context.set_strategy_by_name("InvalidStrategy")
    
    def test_train_strategy(self):
        """Test training a strategy."""
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        self.assertIsNotNone(self.context.strategy)
        self.assertTrue(self.context.strategy.is_trained)
        self.assertIn("LogisticRegression", self.context.get_trained_strategies())
    
    def test_train_all_strategies(self):
        """Test training all available strategies."""
        trained_strategies = self.context.train_all_strategies(self.X_text, self.y)
        
        self.assertGreater(len(trained_strategies), 0)
        
        for name, strategy in trained_strategies.items():
            self.assertTrue(strategy.is_trained)
            self.assertIn(name, self.context.get_trained_strategies())
    
    def test_predict_without_strategy(self):
        """Test prediction without setting strategy."""
        with self.assertRaises(ValueError):
            self.context.predict(["test message"])
    
    def test_predict_with_untrained_strategy(self):
        """Test prediction with untrained strategy."""
        self.context.set_strategy_by_name("LogisticRegression")
        
        with self.assertRaises(ValueError):
            self.context.predict(["test message"])
    
    def test_predict_after_training(self):
        """Test prediction after training."""
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        predictions = self.context.predict(["test message"])
        self.assertEqual(len(predictions), 1)
        self.assertIn(predictions[0], ["spam", "ham"])
    
    def test_predict_with_specific_strategy(self):
        """Test prediction with specific strategy name."""
        # Train multiple strategies\n        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        self.context.train_strategy(self.X_text, self.y, "NaiveBayes")
        
        # Predict with specific strategy
        predictions = self.context.predict(["test message"], "LogisticRegression")
        self.assertEqual(len(predictions), 1)
        
        predictions = self.context.predict(["test message"], "NaiveBayes")
        self.assertEqual(len(predictions), 1)
    
    def test_predict_proba(self):
        """Test probability prediction."""
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        probabilities = self.context.predict_proba(["test message"])
        self.assertEqual(probabilities.shape[0], 1)
        self.assertEqual(probabilities.shape[1], 2)
        self.assertAlmostEqual(np.sum(probabilities[0]), 1.0, places=5)
    
    def test_predict_with_confidence(self):
        """Test prediction with confidence scores."""
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        predictions, confidence = self.context.predict_with_confidence(["test message"])
        
        self.assertEqual(len(predictions), 1)
        self.assertIsNotNone(confidence)
        self.assertEqual(len(confidence), 1)
        self.assertGreaterEqual(confidence[0], 0.5)  # Should be >= 0.5 for binary classification
        self.assertLessEqual(confidence[0], 1.0)
    
    def test_predict_with_confidence_no_proba(self):
        """Test prediction with confidence for strategy without probabilities."""
        # Mock a strategy that doesn't support predict_proba
        mock_strategy = Mock()
        mock_strategy.name = "MockStrategy"
        mock_strategy.is_trained = True
        mock_strategy.predict.return_value = np.array(["spam"])
        mock_strategy.predict_proba.side_effect = AttributeError("No predict_proba")
        
        self.context._trained_strategies["MockStrategy"] = mock_strategy
        
        predictions, confidence = self.context.predict_with_confidence(["test"], "MockStrategy")
        
        self.assertEqual(len(predictions), 1)
        self.assertIsNone(confidence)
    
    def test_is_strategy_trained(self):
        """Test checking if strategy is trained."""
        self.assertFalse(self.context.is_strategy_trained("LogisticRegression"))
        
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        self.assertTrue(self.context.is_strategy_trained("LogisticRegression"))
        self.assertFalse(self.context.is_strategy_trained("SVM"))
    
    def test_get_strategy_info(self):
        """Test getting strategy information."""
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        info = self.context.get_strategy_info()
        
        self.assertEqual(info['name'], "LogisticRegression")
        self.assertTrue(info['is_trained'])
        self.assertIn('supports_probability', info)
        self.assertIn('pipeline_steps', info)
    
    def test_compare_strategies(self):
        """Test comparing multiple strategies."""
        # Train multiple strategies
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        self.context.train_strategy(self.X_text, self.y, "NaiveBayes")
        
        test_texts = ["test message 1", "test message 2"]
        true_labels = ["spam", "ham"]
        
        results = self.context.compare_strategies(test_texts, true_labels)
        
        self.assertIn("LogisticRegression", results)
        self.assertIn("NaiveBayes", results)
        
        for strategy_name, result in results.items():
            self.assertIn('predictions', result)
            self.assertIn('supports_probability', result)
            self.assertIn('accuracy', result)
            self.assertEqual(len(result['predictions']), 2)
    
    def test_get_best_strategy(self):
        """Test finding the best strategy."""
        # Train multiple strategies
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        self.context.train_strategy(self.X_text, self.y, "NaiveBayes")
        
        # Create test data
        test_texts = self.X_text[:10]
        test_labels = self.y[:10]
        
        best_name, best_score = self.context.get_best_strategy(test_texts, test_labels)
        
        self.assertIsInstance(best_name, str)
        self.assertIn(best_name, ["LogisticRegression", "NaiveBayes"])
        self.assertGreaterEqual(best_score, 0.0)
        self.assertLessEqual(best_score, 1.0)
    
    def test_get_best_strategy_no_trained_strategies(self):
        """Test getting best strategy when none are trained."""
        with self.assertRaises(ValueError):
            self.context.get_best_strategy(["test"], ["label"])
    
    def test_save_and_load_strategy(self):
        """Test saving and loading strategies."""
        self.context.train_strategy(self.X_text, self.y, "LogisticRegression")
        
        with tempfile.NamedTemporaryFile(suffix='.joblib') as tmp:
            # Save strategy
            self.context.save_strategy("LogisticRegression", tmp.name)
            
            # Create new context and load strategy
            new_context = ClassificationContext()
            new_context.load_strategy("LogisticRegression", tmp.name)
            
            self.assertTrue(new_context.is_strategy_trained("LogisticRegression"))
            
            # Test prediction with loaded strategy
            predictions = new_context.predict(["test"], "LogisticRegression")
            self.assertEqual(len(predictions), 1)
    
    def test_save_untrained_strategy(self):
        """Test saving untrained strategy should fail."""
        self.context.set_strategy_by_name("LogisticRegression")
        
        with self.assertRaises(ValueError):
            with tempfile.NamedTemporaryFile(suffix='.joblib') as tmp:
                self.context.save_strategy("LogisticRegression", tmp.name)
    
    def test_load_nonexistent_strategy(self):
        """Test loading non-existent strategy file."""
        with self.assertRaises(FileNotFoundError):
            self.context.load_strategy("LogisticRegression", "nonexistent.joblib")


class TestContextIntegration(unittest.TestCase):
    """Integration tests for ClassificationContext."""
    
    def setUp(self):
        """Set up test data."""
        self.context = ClassificationContext()
        self.X_text = [
            "This is spam buy now",
            "Normal message how are you",
            "Free money click here",
            "Meeting at 3pm today"
        ] * 10
        self.y = ["spam", "ham", "spam", "ham"] * 10
    
    def test_full_workflow(self):
        """Test complete workflow from training to prediction."""
        # Train multiple strategies
        trained_strategies = self.context.train_all_strategies(self.X_text, self.y)
        
        # Verify all strategies are trained
        self.assertGreater(len(trained_strategies), 2)
        
        # Test predictions with each strategy
        test_message = ["Free discount offer"]
        
        for strategy_name in trained_strategies.keys():
            predictions = self.context.predict(test_message, strategy_name)
            self.assertEqual(len(predictions), 1)
            self.assertIn(predictions[0], ["spam", "ham"])
        
        # Compare strategies
        results = self.context.compare_strategies(test_message * 2)
        self.assertEqual(len(results), len(trained_strategies))
        
        # Find best strategy
        test_data = self.X_text[:20]
        test_labels = self.y[:20]
        best_name, best_score = self.context.get_best_strategy(test_data, test_labels)
        
        self.assertIn(best_name, trained_strategies.keys())
        self.assertGreater(best_score, 0.0)


if __name__ == '__main__':
    unittest.main()