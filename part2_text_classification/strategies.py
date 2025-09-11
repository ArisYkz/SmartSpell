"""
strategies.py
Strategy pattern implementation for text classification.
Supports LogisticRegression and SVM classifiers only.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from part2_text_classification.preprocessing import TextPreprocessor


class ClassificationStrategy(ABC):
    """Abstract base class for classification strategies."""
    
    def __init__(self, name: str):
        self.name = name
        self.pipeline: Optional[Pipeline] = None
        self.is_trained = False
    
    @abstractmethod
    def create_pipeline(self) -> Pipeline:
        """Create and return the ML pipeline for this strategy."""
        pass
    
    @abstractmethod
    def get_hyperparameters(self) -> Dict[str, Any]:
        """Return hyperparameter grid for tuning."""
        pass
    
    def train(self, X_train, y_train):
        """Train the pipeline."""
        if self.pipeline is None:
            self.pipeline = self.create_pipeline()
        
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True
        return self
    
    def predict(self, texts):
        """Make predictions on new texts."""
        if not self.is_trained or self.pipeline is None:
            raise ValueError(f"Strategy {self.name} is not trained yet.")
        return self.pipeline.predict(texts)
    
    def predict_proba(self, texts):
        """Get prediction probabilities if supported."""
        if not self.is_trained or self.pipeline is None:
            raise ValueError(f"Strategy {self.name} is not trained yet.")
        
        classifier = self.pipeline.named_steps.get('classifier')
        if hasattr(classifier, 'predict_proba'):
            return self.pipeline.predict_proba(texts)
        else:
            raise AttributeError(f"Strategy {self.name} doesn't support probability predictions.")
    
    def save_model(self, filepath: str):
        """Save the trained pipeline."""
        if not self.is_trained or self.pipeline is None:
            raise ValueError(f"Strategy {self.name} is not trained yet.")
        joblib.dump(self.pipeline, filepath)
    
    def load_model(self, filepath: str):
        """Load a pre-trained pipeline."""
        if os.path.exists(filepath):
            self.pipeline = joblib.load(filepath)
            self.is_trained = True
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")


class LogisticRegressionStrategy(ClassificationStrategy):
    """Logistic Regression classification strategy."""
    
    def __init__(self):
        super().__init__("LogisticRegression")
    
    def create_pipeline(self) -> Pipeline:
        return Pipeline([
            ('preprocessor', TextPreprocessor()),
            ('classifier', LogisticRegression(
                max_iter=2000, 
                class_weight="balanced",
                random_state=42
            ))
        ])
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        return {
            'classifier__C': [0.1, 1.0, 10.0, 100.0],
            'classifier__solver': ['liblinear', 'lbfgs'],
            'preprocessor__max_features': [1000, 5000, 10000]
        }


class SVMStrategy(ClassificationStrategy):
    """Support Vector Machine classification strategy."""
    
    def __init__(self):
        super().__init__("SVM")
    
    def create_pipeline(self) -> Pipeline:
        return Pipeline([
            ('preprocessor', TextPreprocessor()),
            ('classifier', SVC(
                class_weight="balanced",
                probability=True,
                random_state=42
            ))
        ])
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        return {
            'classifier__C': [0.1, 1.0, 10.0],
            'classifier__kernel': ['linear', 'rbf'],
            'classifier__gamma': ['scale', 'auto'],
            'preprocessor__max_features': [1000, 5000, 10000]
        }


class StrategyFactory:
    """Factory class for creating classification strategies."""
    
    @staticmethod
    def get_strategy(strategy_name: str) -> ClassificationStrategy:
        """Get a strategy instance by name."""
        strategies = {
            'LogisticRegression': LogisticRegressionStrategy,
            'SVM': SVMStrategy
        }
        
        if strategy_name not in strategies:
            available = ', '.join(strategies.keys())
            raise ValueError(f"Unknown strategy: {strategy_name}. Available: {available}")
        
        return strategies[strategy_name]()
    
    @staticmethod
    def get_all_strategies():
        """Get all available strategy names."""
        return ['LogisticRegression', 'SVM']