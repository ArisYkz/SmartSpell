"""
evaluate.py
Evaluate trained text classification models and save reports/plots.
Enhanced with strategy comparison utilities.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from typing import Dict, List, Tuple, Any
from part2_text_classification.dataset_loader import load_dataset, split_dataset
from part2_text_classification.repository import ModelRepository
from part2_text_classification.context import ClassificationContext

# Paths
DATASET_PATH = "part2_text_classification/data/dataset.csv"
RAW_DATASET_PATH = "part2_text_classification/data/SMSSpamCollection"
MODEL_DIR = "part2_text_classification/models"
RESULTS_DIR = "part2_text_classification/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_model(model_name, pipeline, X_test, y_test):
    """Evaluate a single pipeline model and save metrics + plots."""
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    prec = precision_score(y_test, preds, average="weighted")
    rec = recall_score(y_test, preds, average="weighted")
    
    # ROC AUC if binary classification and probabilities available
    roc_auc = None
    try:
        if hasattr(pipeline, 'predict_proba') and len(np.unique(y_test)) == 2:
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_proba)
    except Exception as e:
        print(f"Could not compute ROC AUC for {model_name}: {e}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=sorted(y_test.unique()), yticklabels=sorted(y_test.unique()))
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name}.png"))
    plt.close()

    # Classification Report
    report = classification_report(y_test, preds)
    with open(os.path.join(RESULTS_DIR, f"classification_report_{model_name}.txt"), "w") as f:
        f.write(report)

    print(f"\n=== {model_name} ===")
    print(report)
    if roc_auc:
        print(f"ROC AUC: {roc_auc:.4f}")

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1
    }
    
    if roc_auc:
        metrics["roc_auc"] = roc_auc
    
    return metrics


def compare_strategies(X_test, y_test, strategies_results: Dict[str, Any]) -> pd.DataFrame:
    """Compare multiple strategies and return comparison DataFrame."""
    comparison_data = []
    
    for strategy_name, result in strategies_results.items():
        if 'error' in result:
            continue
            
        row = {
            'strategy': strategy_name,
            'accuracy': result.get('accuracy', 0),
            'precision': result.get('precision', 0),
            'recall': result.get('recall', 0),
            'f1_score': result.get('f1_score', 0)
        }
        
        if 'roc_auc' in result:
            row['roc_auc'] = result['roc_auc']
        
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)


def plot_strategy_comparison(comparison_df: pd.DataFrame, save_path: str = None):
    """Create comparison plots for different strategies."""
    if comparison_df.empty:
        print("No data to plot.")
        return
    
    # Metrics to plot
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    if 'roc_auc' in comparison_df.columns:
        metrics.append('roc_auc')
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        if i < len(axes) and metric in comparison_df.columns:
            ax = axes[i]
            comparison_df.plot(x='strategy', y=metric, kind='bar', ax=ax, 
                             color='skyblue', legend=False)
            ax.set_title(f'{metric.replace("_", " ").title()} Comparison')
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.set_xlabel('Strategy')
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for j, v in enumerate(comparison_df[metric]):
                ax.text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # Overall comparison radar chart
    if len(metrics) >= 4:
        ax = axes[-1]
        
        # Normalize metrics for radar chart
        normalized_df = comparison_df[metrics].copy()
        for metric in metrics:
            max_val = normalized_df[metric].max()
            if max_val > 0:
                normalized_df[metric] = normalized_df[metric] / max_val
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        ax.clear()
        ax = plt.subplot(2, 3, 6, projection='polar')
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(comparison_df)))
        
        for idx, (_, row) in enumerate(normalized_df.iterrows()):
            values = row.tolist()
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=comparison_df.iloc[idx]['strategy'], color=colors[idx])
            ax.fill(angles, values, alpha=0.25, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.set_ylim(0, 1)
        ax.set_title('Normalized Performance Comparison')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    
    plt.show()


def generate_detailed_report(comparison_df: pd.DataFrame, save_path: str = None) -> str:
    """Generate a detailed comparison report."""
    if comparison_df.empty:
        return "No data available for report generation."
    
    report = []
    report.append("=" * 60)
    report.append("           STRATEGY COMPARISON REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Summary statistics
    report.append("SUMMARY STATISTICS:")
    report.append("-" * 30)
    for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
        if metric in comparison_df.columns:
            best_idx = comparison_df[metric].idxmax()
            best_strategy = comparison_df.loc[best_idx, 'strategy']
            best_score = comparison_df.loc[best_idx, metric]
            
            report.append(f"Best {metric.replace('_', ' ').title()}: {best_strategy} ({best_score:.4f})")
    
    report.append("")
    report.append("DETAILED METRICS:")
    report.append("-" * 30)
    
    for _, row in comparison_df.iterrows():
        report.append(f"\nStrategy: {row['strategy']}")
        for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
            if metric in row and pd.notna(row[metric]):
                report.append(f"  {metric.replace('_', ' ').title()}: {row[metric]:.4f}")
    
    report.append("")
    report.append("RECOMMENDATIONS:")
    report.append("-" * 30)
    
    # Find best overall strategy (by F1 score)
    if 'f1_score' in comparison_df.columns:
        best_f1_idx = comparison_df['f1_score'].idxmax()
        best_strategy = comparison_df.loc[best_f1_idx, 'strategy']
        report.append(f"• Recommended strategy: {best_strategy} (highest F1-score)")
    
    # Check for balanced performance
    if len(comparison_df) > 1:
        metric_stds = comparison_df[['accuracy', 'precision', 'recall', 'f1_score']].std()
        most_consistent = metric_stds.idxmin()
        report.append(f"• Most consistent metric across strategies: {most_consistent.replace('_', ' ').title()}")
    
    report.append("")
    report.append("=" * 60)
    
    report_text = "\n".join(report)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report_text)
        print(f"Detailed report saved to {save_path}")
    
    return report_text


def evaluate_with_context(dataset_path: str, text_col: str, label_col: str, 
                         strategy_names: List[str] = None) -> Dict[str, Any]:
    """Evaluate multiple strategies using ClassificationContext."""
    # Load data
    if not os.path.exists(dataset_path) and os.path.exists(RAW_DATASET_PATH):
        dataset_path = RAW_DATASET_PATH
    
    df = load_dataset(dataset_path, text_col, label_col)
    X_train, X_test, y_train, y_test = split_dataset(df, text_col, label_col)
    
    # Initialize context and repository
    context = ClassificationContext()
    repo = ModelRepository()
    
    results = {}
    
    # Use specific strategies or all available
    if strategy_names is None:
        strategy_names = context.get_available_strategies()
    
    # Try to load pre-trained models, or skip if not available
    for strategy_name in strategy_names:
        try:
            # Try loading tuned model first, then pipeline
            model_types = ['tuned', 'pipeline']
            loaded = False
            
            for model_type in model_types:
                try:
                    strategy = repo.load_model(strategy_name, model_type)
                    context.set_strategy(strategy)
                    
                    # Evaluate
                    preds = context.predict(X_test)
                    
                    metrics = {
                        'accuracy': accuracy_score(y_test, preds),
                        'precision': precision_score(y_test, preds, average='weighted'),
                        'recall': recall_score(y_test, preds, average='weighted'),
                        'f1_score': f1_score(y_test, preds, average='weighted')
                    }
                    
                    # Add ROC AUC if possible
                    try:
                        if len(np.unique(y_test)) == 2:
                            proba = context.predict_proba(X_test)
                            metrics['roc_auc'] = roc_auc_score(y_test, proba[:, 1])
                    except:
                        pass
                    
                    results[f"{strategy_name}_{model_type}"] = metrics
                    loaded = True
                    break
                    
                except Exception as e:
                    continue
            
            if not loaded:
                results[strategy_name] = {'error': 'Model not found or could not be loaded'}
                
        except Exception as e:
            results[strategy_name] = {'error': str(e)}
    
    return results


def run_evaluation(dataset_path, text_col, label_col):
    # Auto-detect dataset
    if not os.path.exists(dataset_path) and os.path.exists(RAW_DATASET_PATH):
        dataset_path = RAW_DATASET_PATH

    df = load_dataset(dataset_path, text_col, label_col)
    X_train, X_test, y_train, y_test = split_dataset(df, text_col, label_col)

    results = {}

    # Only evaluate pipeline models
    for file in os.listdir(MODEL_DIR):
        if not file.endswith(".joblib"):
            continue
        if "pipeline" not in file and "tuned" not in file and "best_model" not in file:
            continue

        model_name = file.replace(".joblib", "")
        model_path = os.path.join(MODEL_DIR, file)

        try:
            pipeline = joblib.load(model_path)
            print(f"\nEvaluating {model_name}...")
            metrics = evaluate_model(model_name, pipeline, X_test, y_test)
            results[model_name] = metrics
        except Exception as e:
            print(f"⚠️ Skipping {model_name}: {e}")

    # Save summary
    results_path = os.path.join(RESULTS_DIR, "evaluation_results.csv")
    pd.DataFrame(results).T.to_csv(results_path)
    print(f"\n✅ Evaluation summary saved to {results_path}")


if __name__ == "__main__":
    TEXT_COL = "text"
    LABEL_COL = "label"
    
    print("=== Standard Evaluation ===")
    run_evaluation(DATASET_PATH, TEXT_COL, LABEL_COL)
    
    print("\n=== Strategy Comparison ===")
    try:
        # Evaluate with context for strategy comparison
        strategy_results = evaluate_with_context(DATASET_PATH, TEXT_COL, LABEL_COL)
        
        if strategy_results:
            # Create comparison DataFrame
            comparison_df = compare_strategies(None, None, strategy_results)
            
            if not comparison_df.empty:
                print("\nStrategy Comparison Results:")
                print(comparison_df.to_string(index=False))
                
                # Save comparison plot
                plot_path = os.path.join(RESULTS_DIR, "strategy_comparison.png")
                plot_strategy_comparison(comparison_df, plot_path)
                
                # Generate detailed report
                report_path = os.path.join(RESULTS_DIR, "strategy_comparison_report.txt")
                report = generate_detailed_report(comparison_df, report_path)
                print("\n" + report)
                
                # Save comparison data
                comparison_path = os.path.join(RESULTS_DIR, "strategy_comparison.csv")
                comparison_df.to_csv(comparison_path, index=False)
                print(f"\n✅ Strategy comparison saved to {comparison_path}")
            else:
                print("No valid strategies to compare.")
        else:
            print("No strategy results available.")
            
    except Exception as e:
        print(f"Error in strategy comparison: {e}")
        print("Falling back to standard evaluation only.")
