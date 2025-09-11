"""
quick_evaluation_plots.py
Quick generation of essential evaluation plots for presentation.
Focuses on confusion matrices and performance comparison.
"""

import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score

# Add project root to path
sys.path.append(os.path.abspath("."))

from part2_text_classification.dataset_loader import load_dataset, split_dataset
from part2_text_classification.repository import ModelRepository

def quick_evaluation():
    """Generate essential plots quickly."""
    
    # Load data
    DATASET_PATH = "part2_text_classification/data/dataset.csv"
    if not os.path.exists(DATASET_PATH):
        print("❌ Dataset not found. Please ensure dataset.csv is in part2_text_classification/data/")
        return
    
    df = load_dataset(DATASET_PATH, "text", "label")
    X_train, X_test, y_train, y_test = split_dataset(df, "text", "label")
    
    repo = ModelRepository()
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    models = ['LogisticRegression', 'SVM']
    results = []
    
    for idx, model_name in enumerate(models):
        try:
            # Load model
            strategy = repo.load_model(model_name, "tuned")
            y_pred = strategy.predict(X_test)
            
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
            disp.plot(ax=axes[0, idx], cmap='Blues', values_format='d')
            axes[0, idx].set_title(f'{model_name} Confusion Matrix', fontweight='bold')
            
            # Calculate metrics
            metrics = {
                'Model': model_name,
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred, average='weighted'),
                'Recall': recall_score(y_test, y_pred, average='weighted'),
                'F1-Score': f1_score(y_test, y_pred, average='weighted')
            }
            results.append(metrics)
            
        except Exception as e:
            print(f"Error with {model_name}: {e}")
    
    # Performance comparison bar chart
    if results:
        df_results = pd.DataFrame(results)
        
        # Bar chart
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        x = range(len(metrics_to_plot))
        width = 0.35
        
        for i, model in enumerate(df_results['Model']):
            values = [df_results.iloc[i][metric] for metric in metrics_to_plot]
            axes[1, 0].bar([xi + i*width for xi in x], values, width, 
                          label=model, alpha=0.8)
        
        axes[1, 0].set_xlabel('Metrics')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_title('Performance Comparison', fontweight='bold')
        axes[1, 0].set_xticks([xi + width/2 for xi in x])
        axes[1, 0].set_xticklabels(metrics_to_plot)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Performance table
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        
        # Round values for display
        display_df = df_results.copy()
        for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
            display_df[col] = display_df[col].round(4)
        
        table = axes[1, 1].table(cellText=display_df.values, 
                                colLabels=display_df.columns,
                                cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 2)
        
        # Style header
        for i in range(len(display_df.columns)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        axes[1, 1].set_title('Performance Metrics Table', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('quick_evaluation_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Quick evaluation plots saved as 'quick_evaluation_results.png'")

if __name__ == "__main__":
    quick_evaluation()