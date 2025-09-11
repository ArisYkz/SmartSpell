"""
test_repository.py
Unit tests for the ModelRepository class.
"""

import unittest
import tempfile
import shutil
import os
import json
import pandas as pd
from unittest.mock import Mock, patch

from part2_text_classification.repository import ModelRepository
from part2_text_classification.strategies import LogisticRegressionStrategy


class TestModelRepository(unittest.TestCase):
    """Test the ModelRepository class."""
    
    def setUp(self):
        """Set up test repository and data."""
        self.temp_dir = tempfile.mkdtemp()
        self.repo = ModelRepository(self.temp_dir)
        
        # Sample training data
        self.X_text = [
            "This is spam buy now",
            "Normal message how are you",
            "Free money click here",
            "Meeting at 3pm today"
        ] * 5
        self.y = ["spam", "ham", "spam", "ham"] * 5
        
        # Create and train a sample strategy
        self.strategy = LogisticRegressionStrategy()
        self.strategy.train(self.X_text, self.y)
    
    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)
    
    def test_repository_initialization(self):
        """Test repository initialization."""
        self.assertTrue(os.path.exists(self.temp_dir))
        self.assertIsInstance(self.repo.metadata, dict)
        self.assertEqual(len(self.repo.metadata), 0)
    
    def test_save_model(self):
        """Test saving a trained model."""
        performance_metrics = {
            'accuracy': 0.85,
            'f1_score': 0.83,
            'precision': 0.86,
            'recall': 0.81
        }
        
        filepath = self.repo.save_model(
            self.strategy,
            model_type="pipeline",
            performance_metrics=performance_metrics
        )
        
        # Check file was created
        self.assertTrue(os.path.exists(filepath))
        
        # Check metadata was updated
        model_id = "LogisticRegression_pipeline"
        self.assertIn(model_id, self.repo.metadata)
        
        metadata = self.repo.metadata[model_id]
        self.assertEqual(metadata['strategy_name'], "LogisticRegression")
        self.assertEqual(metadata['model_type'], "pipeline")
        self.assertEqual(metadata['performance_metrics'], performance_metrics)
        self.assertIn('created_at', metadata)
        self.assertIn('supports_probability', metadata)
    
    def test_save_untrained_model(self):
        """Test saving untrained model should fail."""
        untrained_strategy = LogisticRegressionStrategy()
        
        with self.assertRaises(ValueError):
            self.repo.save_model(untrained_strategy)
    
    def test_load_model(self):
        """Test loading a saved model."""
        # Save model first
        self.repo.save_model(self.strategy, "pipeline")
        
        # Load model
        loaded_strategy = self.repo.load_model("LogisticRegression", "pipeline")
        
        self.assertEqual(loaded_strategy.name, "LogisticRegression")
        self.assertTrue(loaded_strategy.is_trained)
        
        # Test prediction works
        predictions = loaded_strategy.predict(["test message"])
        self.assertEqual(len(predictions), 1)
    
    def test_load_nonexistent_model(self):
        """Test loading non-existent model."""
        with self.assertRaises(ValueError):
            self.repo.load_model("NonExistent", "pipeline")
    
    def test_load_missing_file(self):
        """Test loading model with missing file."""
        # Manually add metadata without file
        model_id = "Test_pipeline"
        self.repo.metadata[model_id] = {
            'strategy_name': 'Test',
            'model_type': 'pipeline',
            'filepath': os.path.join(self.temp_dir, 'missing.joblib')
        }
        
        with self.assertRaises(FileNotFoundError):
            self.repo.load_model("Test", "pipeline")
    
    def test_list_models(self):
        """Test listing saved models."""
        # Initially empty
        models = self.repo.list_models()
        self.assertEqual(len(models), 0)
        
        # Save some models
        self.repo.save_model(self.strategy, "pipeline", {'accuracy': 0.85})
        self.repo.save_model(self.strategy, "tuned", {'accuracy': 0.87})
        
        models = self.repo.list_models()
        self.assertEqual(len(models), 2)
        
        # Check model information
        model_ids = [model['model_id'] for model in models]
        self.assertIn("LogisticRegression_pipeline", model_ids)
        self.assertIn("LogisticRegression_tuned", model_ids)
        
        for model in models:
            self.assertIn('strategy_name', model)
            self.assertIn('model_type', model)
            self.assertIn('created_at', model)
            self.assertIn('file_exists', model)
            self.assertTrue(model['file_exists'])
    
    def test_get_model_info(self):
        """Test getting model information."""
        performance_metrics = {'accuracy': 0.85, 'f1_score': 0.83}
        self.repo.save_model(self.strategy, "pipeline", performance_metrics)
        
        info = self.repo.get_model_info("LogisticRegression", "pipeline")
        
        self.assertEqual(info['strategy_name'], "LogisticRegression")
        self.assertEqual(info['model_type'], "pipeline")
        self.assertEqual(info['performance_metrics'], performance_metrics)
        self.assertIn('created_at', info)
    
    def test_get_model_info_nonexistent(self):
        """Test getting info for non-existent model."""
        with self.assertRaises(ValueError):
            self.repo.get_model_info("NonExistent", "pipeline")
    
    def test_delete_model(self):
        """Test deleting a model."""
        # Save model first
        self.repo.save_model(self.strategy, "pipeline")
        
        # Verify it exists
        self.assertIn("LogisticRegression_pipeline", self.repo.metadata)
        
        # Delete model
        self.repo.delete_model("LogisticRegression", "pipeline")
        
        # Verify it's gone
        self.assertNotIn("LogisticRegression_pipeline", self.repo.metadata)
    
    def test_delete_nonexistent_model(self):
        """Test deleting non-existent model."""
        with self.assertRaises(ValueError):
            self.repo.delete_model("NonExistent", "pipeline")
    
    def test_get_best_model(self):
        """Test getting the best model."""
        # Save models with different performance
        self.repo.save_model(self.strategy, "pipeline", {'f1_score': 0.80})
        
        strategy2 = LogisticRegressionStrategy()
        strategy2.train(self.X_text, self.y)
        self.repo.save_model(strategy2, "tuned", {'f1_score': 0.85})
        
        # Get best model
        model_id, strategy = self.repo.get_best_model('f1_score')
        
        self.assertEqual(model_id, "LogisticRegression_tuned")
        self.assertEqual(strategy.name, "LogisticRegression")
        self.assertTrue(strategy.is_trained)
    
    def test_get_best_model_empty_repo(self):
        """Test getting best model from empty repository."""
        with self.assertRaises(ValueError):
            self.repo.get_best_model()
    
    def test_save_training_results(self):
        """Test saving training results."""
        results = [
            {'strategy': 'LogisticRegression', 'accuracy': 0.85, 'f1_score': 0.83},
            {'strategy': 'SVM', 'accuracy': 0.82, 'f1_score': 0.80}
        ]
        
        self.repo.save_training_results(results)
        
        # Check file was created
        self.assertTrue(self.repo.training_results_file.exists())
        
        # Load and verify content
        df = pd.read_csv(self.repo.training_results_file)
        self.assertEqual(len(df), 2)
        self.assertIn('strategy', df.columns)
        self.assertIn('accuracy', df.columns)
    
    def test_load_training_results(self):
        """Test loading training results."""
        # No file initially
        results = self.repo.load_training_results()
        self.assertIsNone(results)
        
        # Save and load
        test_results = [{'strategy': 'Test', 'accuracy': 0.90}]
        self.repo.save_training_results(test_results)
        
        results = self.repo.load_training_results()
        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(len(results), 1)
        self.assertEqual(results.iloc[0]['strategy'], 'Test')
    
    def test_get_performance_summary(self):
        """Test getting performance summary."""
        # Empty repository
        summary = self.repo.get_performance_summary()
        self.assertTrue(summary.empty)
        
        # With models
        self.repo.save_model(self.strategy, "pipeline", {
            'accuracy': 0.85,
            'f1_score': 0.83,
            'precision': 0.86
        })
        
        summary = self.repo.get_performance_summary()
        self.assertFalse(summary.empty)
        self.assertEqual(len(summary), 1)
        self.assertIn('model_id', summary.columns)
        self.assertIn('strategy_name', summary.columns)
    
    def test_export_best_model(self):
        """Test exporting best model."""
        # Save model
        self.repo.save_model(self.strategy, "pipeline", {'f1_score': 0.85})
        
        # Export best model
        export_path = self.repo.export_best_model('f1_score')
        
        self.assertIsNotNone(export_path)
        self.assertTrue(os.path.exists(export_path))
        self.assertTrue(export_path.endswith('best_model.joblib'))
    
    def test_export_best_model_empty_repo(self):
        """Test exporting best model from empty repository."""
        export_path = self.repo.export_best_model()
        self.assertIsNone(export_path)
    
    def test_cleanup_orphaned_files(self):
        """Test cleaning up orphaned files."""
        # Create orphaned file
        orphaned_file = self.repo.base_dir / "orphaned_model.joblib"
        orphaned_file.touch()
        
        # Save legitimate model
        self.repo.save_model(self.strategy, "pipeline")
        
        # Cleanup
        self.repo.cleanup_orphaned_files()
        
        # Orphaned file should be removed, legitimate file should remain
        self.assertFalse(orphaned_file.exists())
        
        legitimate_file = self.repo.base_dir / "LogisticRegression_pipeline.joblib"
        self.assertTrue(legitimate_file.exists())
    
    def test_metadata_persistence(self):
        """Test that metadata persists across repository instances."""
        # Save model in first repository instance
        self.repo.save_model(self.strategy, "pipeline", {'accuracy': 0.85})
        
        # Create new repository instance with same directory
        new_repo = ModelRepository(self.temp_dir)
        
        # Metadata should be loaded
        self.assertIn("LogisticRegression_pipeline", new_repo.metadata)
        self.assertEqual(
            new_repo.metadata["LogisticRegression_pipeline"]['performance_metrics']['accuracy'],
            0.85
        )
    
    def test_metadata_corruption_handling(self):
        """Test handling of corrupted metadata file."""
        # Create corrupted metadata file
        with open(self.repo.metadata_file, 'w') as f:
            f.write("invalid json content")
        
        # Create new repository - should handle corruption gracefully
        new_repo = ModelRepository(self.temp_dir)
        self.assertEqual(len(new_repo.metadata), 0)


if __name__ == '__main__':
    unittest.main()