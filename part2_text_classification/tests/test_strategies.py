"""
test_strategies.py
Unit tests for the strategy pattern implementation.
"""

import unittest
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from part2_text_classification.strategies import (
    LogisticRegressionStrategy,
    SVMStrategy,
    NaiveBayesStrategy,
    RandomForestStrategy,
    XGBoostStrategy,
    StrategyFactory
)


class TestClassificationStrategies(unittest.TestCase):
    """Test individual classification strategies."""
    
    def setUp(self):
        """Set up test data."""
        # Create sample text data
        self.X_text = [
            "This is a spam message",
            "This is a normal message",
            "Buy now for discount",
            "How are you doing today",
            "Free money click here"
        ]
        self.y = ["spam", "ham", "spam", "ham", "spam"]
        
        # Create numerical test data for mock testing
        X_num, y_num = make_classification(n_samples=100, n_features=20, n_classes=2, random_state=42)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_num, y_num, test_size=0.2, random_state=42
        )
    
    def test_logistic_regression_strategy(self):
        """Test LogisticRegression strategy."""
        strategy = LogisticRegressionStrategy()
        self.assertEqual(strategy.name, "LogisticRegression")
        self.assertFalse(strategy.is_trained)
        
        # Test pipeline creation
        pipeline = strategy.create_pipeline()
        self.assertIsNotNone(pipeline)
        self.assertIn('preprocessor', pipeline.named_steps)
        self.assertIn('classifier', pipeline.named_steps)
        
        # Test hyperparameters
        hyperparams = strategy.get_hyperparameters()
        self.assertIn('classifier__C', hyperparams)
        self.assertIsInstance(hyperparams['classifier__C'], list)
    
    def test_svm_strategy(self):
        """Test SVM strategy."""
        strategy = SVMStrategy()
        self.assertEqual(strategy.name, "SVM")
        
        pipeline = strategy.create_pipeline()
        self.assertIsNotNone(pipeline)
        
        hyperparams = strategy.get_hyperparameters()
        self.assertIn('classifier__C', hyperparams)
    
    def test_naive_bayes_strategy(self):
        """Test NaiveBayes strategy."""
        strategy = NaiveBayesStrategy()
        self.assertEqual(strategy.name, "NaiveBayes")
        
        pipeline = strategy.create_pipeline()
        self.assertIsNotNone(pipeline)
        
        hyperparams = strategy.get_hyperparameters()
        self.assertIn('classifier__alpha', hyperparams)
    
    def test_random_forest_strategy(self):
        """Test RandomForest strategy."""
        strategy = RandomForestStrategy()
        self.assertEqual(strategy.name, "RandomForest")
        
        pipeline = strategy.create_pipeline()
        self.assertIsNotNone(pipeline)
        
        hyperparams = strategy.get_hyperparameters()
        self.assertIn('classifier__n_estimators', hyperparams)
    
    def test_xgboost_strategy(self):
        """Test XGBoost strategy."""
        strategy = XGBoostStrategy()
        self.assertEqual(strategy.name, "XGBoost")
        
        pipeline = strategy.create_pipeline()
        self.assertIsNotNone(pipeline)
        
        hyperparams = strategy.get_hyperparameters()
        self.assertIn('classifier__n_estimators', hyperparams)
    
    def test_strategy_training(self):
        """Test strategy training workflow."""
        strategy = LogisticRegressionStrategy()
        
        # Training should work with text data
        strategy.train(self.X_text, self.y)
        self.assertTrue(strategy.is_trained)
        self.assertIsNotNone(strategy.pipeline)
        
        # Prediction should work
        predictions = strategy.predict(["This is a test message"])
        self.assertEqual(len(predictions), 1)
        self.assertIn(predictions[0], ["spam", "ham"])
    
    def test_strategy_prediction_without_training(self):
        """Test that prediction fails without training."""
        strategy = LogisticRegressionStrategy()
        
        with self.assertRaises(ValueError):
            strategy.predict(["test"])
        
        with self.assertRaises(ValueError):
            strategy.predict_proba(["test"])
    
    def test_strategy_save_load(self):
        """Test saving and loading strategies."""
        strategy = LogisticRegressionStrategy()
        strategy.train(self.X_text, self.y)
        
        # Test save without training should fail for uninitialized strategy
        untrained_strategy = LogisticRegressionStrategy()
        with self.assertRaises(ValueError):
            with tempfile.NamedTemporaryFile(suffix='.joblib') as tmp:
                untrained_strategy.save_model(tmp.name)
        
        # Test successful save
        with tempfile.NamedTemporaryFile(suffix='.joblib') as tmp:
            strategy.save_model(tmp.name)
            
            # Test load
            new_strategy = LogisticRegressionStrategy()
            new_strategy.load_model(tmp.name)
            self.assertTrue(new_strategy.is_trained)
            
            # Test prediction with loaded model
            predictions = new_strategy.predict(["test message"])
            self.assertEqual(len(predictions), 1)
    
    def test_strategy_probability_predictions(self):
        """Test probability predictions."""
        strategy = LogisticRegressionStrategy()
        strategy.train(self.X_text, self.y)
        
        # LogisticRegression should support probabilities
        probabilities = strategy.predict_proba(["This is a test message"])
        self.assertEqual(probabilities.shape[0], 1)
        self.assertEqual(probabilities.shape[1], 2)  # Binary classification
        self.assertAlmostEqual(np.sum(probabilities[0]), 1.0, places=5)


class TestStrategyFactory(unittest.TestCase):
    """Test the StrategyFactory."""
    
    def test_get_strategy_valid_names(self):
        """Test getting strategies with valid names."""
        valid_names = ['LogisticRegression', 'SVM', 'NaiveBayes', 'RandomForest', 'XGBoost']
        
        for name in valid_names:
            strategy = StrategyFactory.get_strategy(name)
            self.assertEqual(strategy.name, name)
            self.assertFalse(strategy.is_trained)
    
    def test_get_strategy_invalid_name(self):
        """Test getting strategy with invalid name."""
        with self.assertRaises(ValueError):
            StrategyFactory.get_strategy("InvalidStrategy")
    
    def test_get_all_strategies(self):
        """Test getting all available strategies."""
        all_strategies = StrategyFactory.get_all_strategies()
        
        expected_names = ['LogisticRegression', 'SVM', 'NaiveBayes', 'RandomForest', 'XGBoost']
        self.assertEqual(set(all_strategies.keys()), set(expected_names))
        
        for name, strategy in all_strategies.items():
            self.assertEqual(strategy.name, name)
            self.assertFalse(strategy.is_trained)


class TestStrategyIntegration(unittest.TestCase):
    """Integration tests for strategies."""
    
    def setUp(self):
        """Set up test data."""
        self.X_text = [
            "This is spam buy now",
            "Normal message how are you",
            "Free money click here",
            "Meeting at 3pm today",
            "Congratulations you won"
        ] * 5  # Repeat to have enough samples
        self.y = ["spam", "ham", "spam", "ham", "spam"] * 5
    
    def test_all_strategies_can_train(self):
        """Test that all strategies can train successfully."""
        all_strategies = StrategyFactory.get_all_strategies()
        
        for name, strategy in all_strategies.items():
            with self.subTest(strategy=name):
                try:
                    strategy.train(self.X_text, self.y)
                    self.assertTrue(strategy.is_trained)
                    
                    # Test prediction
                    predictions = strategy.predict(["test message"])
                    self.assertEqual(len(predictions), 1)
                    self.assertIn(predictions[0], ["spam", "ham"])
                    
                except Exception as e:
                    self.fail(f"Strategy {name} failed to train: {e}")
    
    def test_strategies_consistency(self):
        """Test that strategies produce consistent results."""
        strategy = LogisticRegressionStrategy()
        strategy.train(self.X_text, self.y)
        
        test_messages = ["buy now", "normal message"]
        
        # Multiple predictions should be consistent
        pred1 = strategy.predict(test_messages)
        pred2 = strategy.predict(test_messages)
        
        np.testing.assert_array_equal(pred1, pred2)


if __name__ == '__main__':
    unittest.main()