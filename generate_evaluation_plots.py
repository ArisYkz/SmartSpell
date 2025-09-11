"""
generate_evaluation_plots.py
Generate quantitative evaluation plots for NLP text classification project.
Creates confusion matrices, ROC curves, and performance comparison tables.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve,
    ConfusionMatrixDisplay
)
import joblib
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath("."))

from part2_text_classification.dataset_loader import load_dataset, split_dataset
from part2_text_classification.repository import ModelRepository

# Configuration
DATASET_PATH = "part2_text_classification/data/dataset.csv"
TEXT_COL = "text"
LABEL_COL = "label"
PLOTS_DIR = "evaluation_plots"

def setup_plots_directory():
    """Create plots directory if it doesn't exist."""
    Path(PLOTS_DIR).mkdir(exist_ok=True)
    print(f"📁 Plots will be saved to: {PLOTS_DIR}/")

def load_test_data():
    """Load and split the dataset to get test data."""
    print("📖 Loading dataset for evaluation...")
    
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Dataset not found: {DATASET_PATH}")
        print("   Please ensure your dataset is available.")
        return None, None, None, None
    
    df = load_dataset(DATASET_PATH, TEXT_COL, LABEL_COL)
    X_train, X_test, y_train, y_test = split_dataset(df, TEXT_COL, LABEL_COL)
    
    print(f"✅ Test data loaded: {len(X_test)} samples")
    return X_train, X_test, y_train, y_test

def generate_confusion_matrices(X_test, y_test):
    """Generate confusion matrices for both models."""
    print("🔄 Generating confusion matrices...")
    
    repo = ModelRepository()
    models_to_evaluate = ['LogisticRegression', 'SVM']
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for idx, model_name in enumerate(models_to_evaluate):
        try:
            # Load model
            strategy = repo.load_model(model_name, "tuned")
            
            # Make predictions
            y_pred = strategy.predict(X_test)
            
            # Create confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Plot confusion matrix
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm, 
                display_labels=['Ham', 'Spam']
            )
            disp.plot(ax=axes[idx], cmap='Blues', values_format='d')
            axes[idx].set_title(f'{model_name} Confusion Matrix', fontsize=14, fontweight='bold')
            
            # Add performance metrics as text
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            
            metrics_text = f'Accuracy: {acc:.3f}\nF1-Score: {f1:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}'
            axes[idx].text(0.02, 0.98, metrics_text, transform=axes[idx].transAxes, 
                          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
        except Exception as e:
            print(f"❌ Error evaluating {model_name}: {e}")
            axes[idx].text(0.5, 0.5, f'Model {model_name}\nNot Available', 
                          ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].set_title(f'{model_name} - Not Available')
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Confusion matrices saved to {PLOTS_DIR}/confusion_matrices_comparison.png")

def generate_roc_curves(X_test, y_test):
    """Generate ROC curves for models that support probability predictions."""
    print("📈 Generating ROC curves...")
    
    repo = ModelRepository()
    models_to_evaluate = ['LogisticRegression', 'SVM']
    
    plt.figure(figsize=(10, 8))
    
    # Convert labels to binary (0 for ham, 1 for spam)
    y_test_binary = (y_test == 'spam').astype(int)
    
    colors = ['blue', 'red', 'green', 'orange']
    
    for idx, model_name in enumerate(models_to_evaluate):
        try:
            # Load model
            strategy = repo.load_model(model_name, "tuned")
            
            # Check if model supports probabilities
            if hasattr(strategy.pipeline.named_steps['classifier'], 'predict_proba'):
                # Get probability predictions
                y_proba = strategy.predict_proba(X_test)[:, 1]  # Probability of spam class
                
                # Calculate ROC curve
                fpr, tpr, _ = roc_curve(y_test_binary, y_proba)
                roc_auc = auc(fpr, tpr)
                
                # Plot ROC curve
                plt.plot(fpr, tpr, color=colors[idx], linewidth=2,
                        label=f'{model_name} (AUC = {roc_auc:.3f})')
                
                print(f"✅ {model_name} ROC AUC: {roc_auc:.3f}")
                
            else:
                print(f"⚠️ {model_name} doesn't support probability predictions")
                
        except Exception as e:
            print(f"❌ Error generating ROC for {model_name}: {e}")
    
    # Plot diagonal line (random classifier)
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random (AUC = 0.5)')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves Comparison - SMS Spam Detection', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/roc_curves_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ ROC curves saved to {PLOTS_DIR}/roc_curves_comparison.png")

def generate_precision_recall_curves(X_test, y_test):
    """Generate Precision-Recall curves."""
    print("📊 Generating Precision-Recall curves...")
    
    repo = ModelRepository()
    models_to_evaluate = ['LogisticRegression', 'SVM']
    
    plt.figure(figsize=(10, 8))
    
    # Convert labels to binary
    y_test_binary = (y_test == 'spam').astype(int)
    
    colors = ['blue', 'red', 'green', 'orange']
    
    for idx, model_name in enumerate(models_to_evaluate):
        try:
            # Load model
            strategy = repo.load_model(model_name, "tuned")
            
            # Check if model supports probabilities
            if hasattr(strategy.pipeline.named_steps['classifier'], 'predict_proba'):
                # Get probability predictions
                y_proba = strategy.predict_proba(X_test)[:, 1]
                
                # Calculate Precision-Recall curve
                precision, recall, _ = precision_recall_curve(y_test_binary, y_proba)
                pr_auc = auc(recall, precision)
                
                # Plot PR curve
                plt.plot(recall, precision, color=colors[idx], linewidth=2,
                        label=f'{model_name} (AUC = {pr_auc:.3f})')
                
                print(f"✅ {model_name} PR AUC: {pr_auc:.3f}")
                
        except Exception as e:
            print(f"❌ Error generating PR curve for {model_name}: {e}")
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - SMS Spam Detection', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/precision_recall_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ PR curves saved to {PLOTS_DIR}/precision_recall_curves.png")

def generate_performance_table():
    """Generate a comprehensive performance comparison table."""
    print("📋 Generating performance comparison table...")
    
    repo = ModelRepository()
    
    # Get performance summary
    performance_df = repo.get_performance_summary()
    
    if performance_df.empty:
        print("⚠️ No performance data available")
        return
    
    # Filter for tuned models only and relevant columns
    tuned_models = performance_df[performance_df['model_type'] == 'tuned'].copy()
    
    # Select and rename columns for better presentation
    display_cols = ['strategy_name', 'accuracy', 'precision', 'recall', 'f1_score']
    if 'roc_auc' in tuned_models.columns:
        display_cols.append('roc_auc')
    
    # Filter available columns
    available_cols = [col for col in display_cols if col in tuned_models.columns]
    table_df = tuned_models[available_cols].copy()
    
    # Rename columns for better presentation
    column_mapping = {
        'strategy_name': 'Model',
        'accuracy': 'Accuracy',
        'precision': 'Precision', 
        'recall': 'Recall',
        'f1_score': 'F1-Score',
        'roc_auc': 'ROC-AUC'
    }
    
    table_df = table_df.rename(columns=column_mapping)
    
    # Round numeric columns
    numeric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    for col in numeric_cols:
        if col in table_df.columns:
            table_df[col] = table_df[col].round(4)
    
    # Find best model (highest F1-Score)
    if 'F1-Score' in table_df.columns:
        best_idx = table_df['F1-Score'].idxmax()
        table_df.loc[best_idx, 'Model'] = table_df.loc[best_idx, 'Model'] + ' ⭐'
    
    print("\n" + "="*60)
    print("📊 MODEL PERFORMANCE COMPARISON")
    print("="*60)
    print(table_df.to_string(index=False))
    print("="*60)
    
    # Save as CSV
    table_df.to_csv(f'{PLOTS_DIR}/performance_comparison.csv', index=False)
    print(f"✅ Performance table saved to {PLOTS_DIR}/performance_comparison.csv")
    
    # Create a visual table plot
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table
    table = ax.table(cellText=table_df.values, colLabels=table_df.columns,
                    cellLoc='center', loc='center')
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2)
    
    # Highlight header
    for i in range(len(table_df.columns)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight best model row
    if 'F1-Score' in table_df.columns:
        best_row = table_df['F1-Score'].idxmax() + 1  # +1 because of header
        for i in range(len(table_df.columns)):
            table[(best_row, i)].set_facecolor('#FFF3E0')
    
    plt.title('Model Performance Comparison - SMS Spam Detection', 
              fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/performance_table_visual.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Visual performance table saved to {PLOTS_DIR}/performance_table_visual.png")

def main():
    """Main function to generate all evaluation plots."""
    print("🚀 Starting evaluation plot generation...")
    print("="*60)
    
    # Setup
    setup_plots_directory()
    
    # Load test data
    X_train, X_test, y_train, y_test = load_test_data()
    
    if X_test is None:
        print("❌ Cannot proceed without test data")
        return
    
    # Generate all plots
    try:
        generate_confusion_matrices(X_test, y_test)
        generate_roc_curves(X_test, y_test)
        generate_precision_recall_curves(X_test, y_test)
        generate_performance_table()
        
        print("\n" + "="*60)
        print("🎉 All evaluation plots generated successfully!")
        print(f"📁 Check the '{PLOTS_DIR}' directory for all plots")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Error during plot generation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()