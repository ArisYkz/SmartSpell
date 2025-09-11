"""
train.py
Simple training script for LogisticRegression and SVM models with probability support.
"""

import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from part2_text_classification.dataset_loader import load_dataset, split_dataset
from part2_text_classification.repository import ModelRepository
from part2_text_classification.strategies import StrategyFactory

# Configuration
DATASET_PATH = "part2_text_classification/data/dataset.csv"
# You can change these if your CSV has different column names
TEXT_COL = "text"  # Change this to your text column name (e.g., "message", "review", etc.)
LABEL_COL = "label"  # Change this to your label column name (e.g., "category", "sentiment", etc.)


def train_models():
    """
    Train LogisticRegression and SVM models with probability support.
    """
    print("🚀 Starting model training...")
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Dataset not found: {DATASET_PATH}")
        print("   Place your dataset file with 'text' and 'label' columns at the above location.")
        return
    
    try:
        # Initialize repository first
        repo = ModelRepository()
        
        # Clean up old models to avoid duplicates
        print("🧹 Cleaning up old models...")
        models_to_train = ['LogisticRegression', 'SVM']
        for model_name in models_to_train:
            try:
                # Remove both pipeline and tuned versions if they exist
                if f"{model_name}_pipeline" in repo.metadata:
                    repo.delete_model(model_name, "pipeline")
                    print(f"   Removed old {model_name}_pipeline")
                if f"{model_name}_tuned" in repo.metadata:
                    repo.delete_model(model_name, "tuned")
                    print(f"   Removed old {model_name}_tuned")
            except Exception as e:
                # Continue if deletion fails
                pass
        
        # Load dataset
        print(f"📖 Loading dataset from {DATASET_PATH}...")
        df = load_dataset(DATASET_PATH, TEXT_COL, LABEL_COL)
        X_train, X_test, y_train, y_test = split_dataset(df, TEXT_COL, LABEL_COL)
        
        print(f"✅ Dataset loaded:")
        print(f"   - Training samples: {len(X_train)}")
        print(f"   - Test samples: {len(X_test)}")
        print(f"   - Classes: {sorted(y_train.unique())}")
        
        # Train both models
        all_results = []
        
        for model_name in models_to_train:
            print(f"\n🔧 Training {model_name}...")
            
            try:
                # Create and train strategy
                strategy = StrategyFactory.get_strategy(model_name)
                strategy.train(X_train, y_train)
                
                # Make predictions
                y_pred = strategy.predict(X_test)
                
                # Calculate metrics
                metrics = {
                    'strategy_name': model_name,
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred, average='weighted'),
                    'recall': recall_score(y_test, y_pred, average='weighted'),
                    'f1_score': f1_score(y_test, y_pred, average='weighted')
                }
                
                # Add ROC AUC for binary classification
                if len(set(y_test)) == 2:
                    try:
                        y_prob = strategy.predict_proba(X_test)[:, 1]
                        metrics['roc_auc'] = roc_auc_score(y_test, y_prob)
                    except Exception as e:
                        print(f"   Could not compute ROC AUC: {e}")
                        metrics['roc_auc'] = None
                
                # Save model (only as "tuned" version)
                model_path = repo.save_model(strategy, "tuned", metrics)
                
                print(f"✅ {model_name} completed:")
                print(f"   - Accuracy: {metrics['accuracy']:.4f}")
                print(f"   - F1 Score: {metrics['f1_score']:.4f}")
                if metrics.get('roc_auc'):
                    print(f"   - ROC AUC: {metrics['roc_auc']:.4f}")
                print(f"   - Supports probabilities: Yes")
                print(f"   - Saved to: {model_path}")
                
                all_results.append(metrics)
                
            except Exception as e:
                print(f"❌ Failed to train {model_name}: {e}")
        
        if all_results:
            # Save results and export best model
            repo.save_training_results(all_results)
            best_model_path = repo.export_best_model('f1_score')
            
            # Show summary
            print(f"\n🎉 Training completed!")
            print("=" * 60)
            results_df = pd.DataFrame(all_results)
            display_cols = ['strategy_name', 'accuracy', 'f1_score']
            if 'roc_auc' in results_df.columns:
                display_cols.append('roc_auc')
            print(results_df[display_cols].to_string(index=False, float_format='%.4f'))
            
            if len(all_results) > 1:
                best_model = results_df.loc[results_df['f1_score'].idxmax()]
                print(f"\n⭐ Best model: {best_model['strategy_name']} (F1: {best_model['f1_score']:.4f})")
            
            print(f"\n📁 Best model exported to: {best_model_path}")
            print(f"\n🌐 Ready to use! Start the web app with:")
            print(f"   python part2_text_classification/app.py")
        else:
            print("❌ No models were successfully trained.")
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()








if __name__ == "__main__":
    train_models()
