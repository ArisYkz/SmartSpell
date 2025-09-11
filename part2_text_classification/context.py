"""
context.py
Context class for managing classification strategies.
Implements context switching between different classification algorithms.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from part2_text_classification.strategies import ClassificationStrategy, StrategyFactory


class ClassificationContext:
    """Context class that manages classification strategies."""
    
    def __init__(self, strategy: Optional[ClassificationStrategy] = None):
        self._strategy = strategy
        self._trained_strategies: Dict[str, ClassificationStrategy] = {}
    
    @property
    def strategy(self) -> Optional[ClassificationStrategy]:
        """Get current strategy."""
        return self._strategy
    
    def set_strategy(self, strategy: ClassificationStrategy):
        """Set the current classification strategy."""
        self._strategy = strategy
    
    def set_strategy_by_name(self, strategy_name: str):
        """Set strategy by name using the factory."""
        strategy = StrategyFactory.get_strategy(strategy_name)
        self.set_strategy(strategy)
    
    def train_strategy(self, X_train, y_train, strategy_name: Optional[str] = None):
        """Train current strategy or specified strategy."""
        if strategy_name:
            self.set_strategy_by_name(strategy_name)
        
        if self._strategy is None:
            raise ValueError("No strategy set for training.")
        
        self._strategy.train(X_train, y_train)
        self._trained_strategies[self._strategy.name] = self._strategy
        return self
    
    def train_all_strategies(self, X_train, y_train) -> Dict[str, ClassificationStrategy]:
        """Train all available strategies (LogisticRegression and SVM only)."""
        all_strategy_names = StrategyFactory.get_all_strategies()
        
        for strategy_name in all_strategy_names:
            print(f"Training {strategy_name}...")
            strategy = StrategyFactory.get_strategy(strategy_name)
            strategy.train(X_train, y_train)
            self._trained_strategies[strategy_name] = strategy
        
        return self._trained_strategies
    
    def predict(self, texts, strategy_name: Optional[str] = None):
        """Make predictions using current or specified strategy."""
        strategy = self._get_strategy_for_prediction(strategy_name)
        return strategy.predict(texts)
    
    def predict_proba(self, texts, strategy_name: Optional[str] = None):
        """Get prediction probabilities using current or specified strategy."""
        strategy = self._get_strategy_for_prediction(strategy_name)
        return strategy.predict_proba(texts)
    
    def predict_with_confidence(self, texts, strategy_name: Optional[str] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Get predictions with confidence scores if available."""
        strategy = self._get_strategy_for_prediction(strategy_name)
        predictions = strategy.predict(texts)
        
        try:
            probabilities = strategy.predict_proba(texts)
            confidence = np.max(probabilities, axis=1)
            return predictions, confidence
        except AttributeError:
            return predictions, None
    
    def get_available_strategies(self) -> List[str]:
        """Get list of available strategy names (LogisticRegression and SVM only)."""
        return StrategyFactory.get_all_strategies()
    
    def get_trained_strategies(self) -> List[str]:
        """Get list of trained strategy names."""
        return list(self._trained_strategies.keys())
    
    def is_strategy_trained(self, strategy_name: str) -> bool:
        """Check if a strategy is trained."""
        return strategy_name in self._trained_strategies
    
    def get_strategy_info(self, strategy_name: Optional[str] = None) -> Dict[str, Any]:
        """Get information about current or specified strategy."""
        strategy = self._get_strategy_for_prediction(strategy_name)
        
        info = {
            'name': strategy.name,
            'is_trained': strategy.is_trained,
            'supports_probability': self._supports_probability(strategy)
        }
        
        if strategy.pipeline:
            info['pipeline_steps'] = list(strategy.pipeline.named_steps.keys())
        
        return info
    
    def compare_strategies(self, texts, true_labels=None) -> Dict[str, Dict[str, Any]]:
        """Compare all trained strategies on given texts."""
        if not self._trained_strategies:
            raise ValueError("No trained strategies available for comparison.")
        
        results = {}
        
        for name, strategy in self._trained_strategies.items():
            try:
                predictions = strategy.predict(texts)
                result = {
                    'predictions': predictions,
                    'supports_probability': self._supports_probability(strategy)
                }
                
                # Add probability scores if available
                if result['supports_probability']:
                    probabilities = strategy.predict_proba(texts)
                    result['probabilities'] = probabilities
                    result['confidence'] = np.max(probabilities, axis=1)
                
                # Add accuracy if true labels provided
                if true_labels is not None:
                    accuracy = np.mean(predictions == true_labels)
                    result['accuracy'] = accuracy
                
                results[name] = result
                
            except Exception as e:
                results[name] = {'error': str(e)}
        
        return results
    
    def get_best_strategy(self, X_test, y_test, metric='accuracy') -> Tuple[str, float]:
        """Find the best performing strategy on test data."""
        if not self._trained_strategies:
            raise ValueError("No trained strategies available.")
        
        best_score = -np.inf
        best_strategy_name = None
        
        for name, strategy in self._trained_strategies.items():
            try:
                predictions = strategy.predict(X_test)
                
                if metric == 'accuracy':
                    score = np.mean(predictions == y_test)
                else:
                    # Add other metrics as needed
                    score = np.mean(predictions == y_test)
                
                if score > best_score:
                    best_score = score
                    best_strategy_name = name
                    
            except Exception as e:
                print(f"Error evaluating {name}: {e}")
                continue
        
        if best_strategy_name is None:
            raise ValueError("Could not determine best strategy.")
        
        return best_strategy_name, best_score
    
    def save_strategy(self, strategy_name: str, filepath: str):
        """Save a trained strategy to disk."""
        if strategy_name not in self._trained_strategies:
            raise ValueError(f"Strategy {strategy_name} is not trained.")
        
        self._trained_strategies[strategy_name].save_model(filepath)
    
    def load_strategy(self, strategy_name: str, filepath: str):
        """Load a pre-trained strategy from disk."""
        strategy = StrategyFactory.get_strategy(strategy_name)
        strategy.load_model(filepath)
        self._trained_strategies[strategy_name] = strategy
        
        # Set as current strategy if none is set
        if self._strategy is None:
            self._strategy = strategy
    
    def _get_strategy_for_prediction(self, strategy_name: Optional[str] = None) -> ClassificationStrategy:
        """Get strategy for prediction (current or specified)."""
        if strategy_name:
            if strategy_name not in self._trained_strategies:
                raise ValueError(f"Strategy {strategy_name} is not trained.")
            return self._trained_strategies[strategy_name]
        else:
            if self._strategy is None or not self._strategy.is_trained:
                raise ValueError("No trained strategy set for prediction.")
            return self._strategy
    
    def _supports_probability(self, strategy: ClassificationStrategy) -> bool:
        """Check if strategy supports probability predictions."""
        try:
            if strategy.pipeline:
                classifier = strategy.pipeline.named_steps.get('classifier')
                return hasattr(classifier, 'predict_proba')
            return False
        except:
            return False