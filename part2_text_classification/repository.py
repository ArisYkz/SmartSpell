"""
repository.py
Repository pattern implementation for model management.
Handles saving, loading, and managing multiple trained classification models.
"""

import os
import json
import joblib
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from part2_text_classification.strategies import StrategyFactory, ClassificationStrategy


class ModelRepository:
    """Repository for managing trained classification models."""
    
    def __init__(self, base_dir: str = "part2_text_classification/models"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.metadata_file = self.base_dir / "model_metadata.json"
        self.training_results_file = self.base_dir / "training_results.csv"
        self.tuning_results_file = self.base_dir / "tuning_results.csv"
        
        # Load existing metadata
        self.metadata = self._load_metadata()
    
    def save_model(self, strategy: ClassificationStrategy, 
                   model_type: str = "pipeline", 
                   performance_metrics: Optional[Dict[str, float]] = None,
                   hyperparameters: Optional[Dict[str, Any]] = None) -> str:
        """
        Save a trained model with metadata.
        
        Args:
            strategy: Trained classification strategy
            model_type: Type of model ("pipeline", "tuned", etc.)
            performance_metrics: Model performance metrics
            hyperparameters: Hyperparameters used for training
            
        Returns:
            filepath: Path where model was saved
        """
        if not strategy.is_trained:
            raise ValueError(f"Strategy {strategy.name} is not trained yet.")
        
        # Generate filename
        filename = f"{strategy.name}_{model_type}.joblib"
        filepath = self.base_dir / filename
        
        # Save the model
        strategy.save_model(str(filepath))
        
        # Update metadata
        model_id = f"{strategy.name}_{model_type}"
        self.metadata[model_id] = {
            "strategy_name": strategy.name,
            "model_type": model_type,
            "filename": filename,
            "filepath": str(filepath),
            "created_at": datetime.now().isoformat(),
            "performance_metrics": performance_metrics or {},
            "hyperparameters": hyperparameters or {},
            "supports_probability": self._check_probability_support(strategy)
        }
        
        # Save metadata
        self._save_metadata()
        
        return str(filepath)
    
    def load_model(self, strategy_name: str, model_type: str = "pipeline") -> ClassificationStrategy:
        """
        Load a saved model.
        
        Args:
            strategy_name: Name of the strategy
            model_type: Type of model to load
            
        Returns:
            Loaded classification strategy
        """
        model_id = f"{strategy_name}_{model_type}"
        
        if model_id not in self.metadata:
            raise ValueError(f"Model {model_id} not found in repository.")
        
        filepath = self.metadata[model_id]["filepath"]
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Create strategy and load model
        strategy = StrategyFactory.get_strategy(strategy_name)
        strategy.load_model(filepath)
        
        return strategy
    
    def get_best_model(self, metric: str = "f1_score") -> Tuple[str, ClassificationStrategy]:
        """
        Load the best performing model based on specified metric.
        
        Args:
            metric: Metric to use for selection (f1_score, accuracy, etc.)
            
        Returns:
            Tuple of (model_id, strategy)
        """
        if not self.metadata:
            raise ValueError("No models found in repository.")
        
        best_score = -1
        best_model_id = None
        
        for model_id, info in self.metadata.items():
            metrics = info.get("performance_metrics", {})
            score = metrics.get(metric, 0)
            
            if score > best_score:
                best_score = score
                best_model_id = model_id
        
        if best_model_id is None:
            # Fallback to first available model
            best_model_id = list(self.metadata.keys())[0]
        
        # Extract strategy name and model type
        parts = best_model_id.split("_")
        strategy_name = parts[0]
        model_type = "_".join(parts[1:])
        
        strategy = self.load_model(strategy_name, model_type)
        
        return best_model_id, strategy
    
    def list_models(self) -> List[Dict[str, Any]]:
        """Get list of all saved models with their metadata."""
        models = []
        for model_id, info in self.metadata.items():
            model_info = {
                "model_id": model_id,
                "strategy_name": info["strategy_name"],
                "model_type": info["model_type"],
                "created_at": info["created_at"],
                "file_exists": os.path.exists(info["filepath"]),
                "supports_probability": info.get("supports_probability", False)
            }
            
            # Add performance metrics
            metrics = info.get("performance_metrics", {})
            model_info.update(metrics)
            
            models.append(model_info)
        
        return models
    
    def get_model_info(self, strategy_name: str, model_type: str = "pipeline") -> Dict[str, Any]:
        """Get detailed information about a specific model."""
        model_id = f"{strategy_name}_{model_type}"
        
        if model_id not in self.metadata:
            raise ValueError(f"Model {model_id} not found in repository.")
        
        return self.metadata[model_id].copy()
    
    def delete_model(self, strategy_name: str, model_type: str = "pipeline"):
        """Delete a model from the repository."""
        model_id = f"{strategy_name}_{model_type}"
        
        if model_id not in self.metadata:
            raise ValueError(f"Model {model_id} not found in repository.")
        
        # Delete file if it exists
        filepath = self.metadata[model_id]["filepath"]
        if os.path.exists(filepath):
            os.remove(filepath)
        
        # Remove from metadata
        del self.metadata[model_id]
        self._save_metadata()
    
    def save_training_results(self, results: List[Dict[str, Any]]):
        """Save training results to CSV file."""
        df = pd.DataFrame(results)
        df.to_csv(self.training_results_file, index=False)
    
    def save_tuning_results(self, results: List[Dict[str, Any]]):
        """Save hyperparameter tuning results to CSV file."""
        df = pd.DataFrame(results)
        df.to_csv(self.tuning_results_file, index=False)
    
    def load_training_results(self) -> Optional[pd.DataFrame]:
        """Load training results from CSV file."""
        if self.training_results_file.exists():
            return pd.read_csv(self.training_results_file)
        return None
    
    def load_tuning_results(self) -> Optional[pd.DataFrame]:
        """Load tuning results from CSV file."""
        if self.tuning_results_file.exists():
            return pd.read_csv(self.tuning_results_file)
        return None
    
    def get_performance_summary(self) -> pd.DataFrame:
        """Get performance summary of all models."""
        models = self.list_models()
        if not models:
            return pd.DataFrame()
        
        df = pd.DataFrame(models)
        
        # Select relevant columns for summary
        summary_cols = ['model_id', 'strategy_name', 'model_type', 'created_at', 'file_exists']
        
        # Add metric columns if they exist
        metric_cols = []
        for col in df.columns:
            if col in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
                metric_cols.append(col)
        
        summary_cols.extend(metric_cols)
        
        # Filter to only available columns
        available_cols = [col for col in summary_cols if col in df.columns]
        
        if available_cols:
            return df[available_cols]
        else:
            return df
    
    def cleanup_orphaned_files(self):
        """Remove model files that are not in metadata."""
        if not self.base_dir.exists():
            return
        
        # Get all .joblib files in the directory
        model_files = list(self.base_dir.glob("*.joblib"))
        
        # Get files referenced in metadata
        referenced_files = set()
        for info in self.metadata.values():
            referenced_files.add(Path(info["filepath"]))
        
        # Remove orphaned files (except specific ones we want to keep)
        protected_files = {"best_model.joblib", "label_encoder.joblib"}
        
        for file_path in model_files:
            if (file_path not in referenced_files and 
                file_path.name not in protected_files):
                print(f"Removing orphaned file: {file_path}")
                file_path.unlink()
    
    def export_best_model(self, metric: str = "f1_score"):
        """Export the best model as 'best_model.joblib'."""
        try:
            model_id, strategy = self.get_best_model(metric)
            best_model_path = self.base_dir / "best_model.joblib"
            strategy.save_model(str(best_model_path))
            
            print(f"Exported best model ({model_id}) to {best_model_path}")
            return str(best_model_path)
            
        except Exception as e:
            print(f"Error exporting best model: {e}")
            return None
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load metadata from JSON file."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                return {}
        return {}
    
    def _save_metadata(self):
        """Save metadata to JSON file."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def _check_probability_support(self, strategy: ClassificationStrategy) -> bool:
        """Check if strategy supports probability predictions."""
        try:
            if strategy.pipeline:
                classifier = strategy.pipeline.named_steps.get('classifier')
                return hasattr(classifier, 'predict_proba')
            return False
        except:
            return False