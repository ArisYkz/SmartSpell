"""
register_models.py
Register existing trained models in the repository system.
"""

import os
import sys
import json
import pandas as pd
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath("."))

def register_existing_models():
    """Register all existing model files in the repository."""
    
    models_dir = Path("part2_text_classification/models")
    metadata_file = models_dir / "model_metadata.json"
    
    # Load evaluation results to get performance metrics
    evaluation_results = {}
    eval_file = Path("part2_text_classification/results/evaluation_results.csv")
    if eval_file.exists():
        df = pd.read_csv(eval_file, index_col=0)
        evaluation_results = df.to_dict('index')
    
    # Create metadata for existing models
    metadata = {}
    
    # Map of model files to their info - only tuned versions
    model_mappings = {
        "LogisticRegression_tuned.joblib": {
            "strategy_name": "LogisticRegression", 
            "model_type": "tuned",
            "supports_probability": True
        },
        "SVM_tuned.joblib": {
            "strategy_name": "SVM",
            "model_type": "tuned", 
            "supports_probability": False
        }
    }
    
    # Register each model
    for filename, info in model_mappings.items():
        filepath = models_dir / filename
        
        if filepath.exists():
            model_id = f"{info['strategy_name']}_{info['model_type']}"
            
            # Get performance metrics from evaluation results
            performance_metrics = {}
            eval_key = f"{info['strategy_name']}_{info['model_type']}"
            if eval_key in evaluation_results:
                performance_metrics = evaluation_results[eval_key]
            elif model_id in evaluation_results:
                performance_metrics = evaluation_results[model_id]
            
            metadata[model_id] = {
                "strategy_name": info["strategy_name"],
                "model_type": info["model_type"],
                "filename": filename,
                "filepath": str(filepath),
                "created_at": datetime.now().isoformat(),
                "performance_metrics": performance_metrics,
                "hyperparameters": {},
                "supports_probability": info["supports_probability"]
            }
            
            print(f"Registered: {model_id}")
    
    # Save metadata
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nRegistered {len(metadata)} models in {metadata_file}")
    print("\nAvailable models:")
    for model_id, info in metadata.items():
        metrics = info.get("performance_metrics", {})
        f1 = metrics.get("f1", "N/A")
        accuracy = metrics.get("accuracy", "N/A")
        print(f"  - {model_id}: F1={f1}, Accuracy={accuracy}")

if __name__ == "__main__":
    register_existing_models()