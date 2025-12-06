# Enhanced evaluation script for cross-validation results analysis

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch
from enhanced_model import EnhancedFFGModel
from enhanced_dataset import EnhancedDementiaDataset, get_processors
import enhanced_config as config

def analyze_fold_results(results_path="../results/10fold_results.csv"):
    """Analyze and visualize 10-fold cross-validation results"""
    
    if not os.path.exists(results_path):
        print(f"Results file not found at {results_path}")
        return
    
    # Load results
    results_df = pd.read_csv(results_path)
    
    print("="*60)
    print("10-FOLD CROSS-VALIDATION ANALYSIS")
    print("="*60)
    
    # Summary statistics
    metrics = ['test_accuracy', 'test_f1', 'best_val_f1']
    
    print(f"{'Metric':<20} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-"*60)
    
    for metric in metrics:
        if metric in results_df.columns:
            mean_val = results_df[metric].mean()
            std_val = results_df[metric].std()
            min_val = results_df[metric].min()
            max_val = results_df[metric].max()
            
            print(f"{metric:<20} {mean_val:<10.4f} {std_val:<10.4f} {min_val:<10.4f} {max_val:<10.4f}")
    
    # Detailed per-fold results
    print(f"\\n{'Fold':<6} {'Test Acc':<10} {'Test F1':<10} {'Best Val F1':<12}")
    print("-"*40)
    
    for _, row in results_df.iterrows():
        print(f"{row['fold']:<6} {row['test_accuracy']:<10.4f} {row['test_f1']:<10.4f} {row['best_val_f1']:<12.4f}")
    
    # Statistical significance tests
    print(f"\\nStatistical Analysis:")
    print(f"Accuracy 95% CI: {np.mean(results_df['test_accuracy']) - 1.96 * np.std(results_df['test_accuracy']):.4f} - {np.mean(results_df['test_accuracy']) + 1.96 * np.std(results_df['test_accuracy']):.4f}")
    print(f"F1-Score 95% CI: {np.mean(results_df['test_f1']) - 1.96 * np.std(results_df['test_f1']):.4f} - {np.mean(results_df['test_f1']) + 1.96 * np.std(results_df['test_f1']):.4f}")
    
    # Create visualizations
    create_result_plots(results_df)
    
    return results_df

def create_result_plots(results_df, save_dir="../results/plots"):
    """Create visualization plots for cross-validation results"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('10-Fold Cross-Validation Results Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Accuracy and F1 scores per fold
    ax1 = axes[0, 0]
    folds = results_df['fold']
    ax1.plot(folds, results_df['test_accuracy'], 'bo-', label='Test Accuracy', linewidth=2, markersize=6)
    ax1.plot(folds, results_df['test_f1'], 'ro-', label='Test F1-Score', linewidth=2, markersize=6)
    ax1.plot(folds, results_df['best_val_f1'], 'go-', label='Best Val F1', linewidth=2, markersize=6)
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('Score')
    ax1.set_title('Performance Metrics per Fold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Plot 2: Distribution of test accuracies
    ax2 = axes[0, 1]
    ax2.hist(results_df['test_accuracy'], bins=8, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.axvline(results_df['test_accuracy'].mean(), color='red', linestyle='--', 
                label=f'Mean: {results_df["test_accuracy"].mean():.3f}')
    ax2.set_xlabel('Test Accuracy')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Test Accuracies')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Distribution of F1 scores  
    ax3 = axes[1, 0]
    ax3.hist(results_df['test_f1'], bins=8, alpha=0.7, color='lightcoral', edgecolor='black')
    ax3.axvline(results_df['test_f1'].mean(), color='blue', linestyle='--', 
                label=f'Mean: {results_df["test_f1"].mean():.3f}')
    ax3.set_xlabel('Test F1-Score')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of Test F1-Scores')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Box plot comparison
    ax4 = axes[1, 1]
    metrics_data = [results_df['test_accuracy'], results_df['test_f1'], results_df['best_val_f1']]
    labels = ['Test Accuracy', 'Test F1', 'Best Val F1']
    
    box_plot = ax4.boxplot(metrics_data, labels=labels, patch_artist=True)
    colors = ['lightblue', 'lightcoral', 'lightgreen']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    
    ax4.set_ylabel('Score')
    ax4.set_title('Performance Metrics Distribution')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'cross_validation_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\\nPlots saved to {save_dir}")

def load_best_model(fold_num=None):
    """Load the best performing model from cross-validation"""
    
    results_path = "../results/10fold_results.csv"
    if not os.path.exists(results_path):
        print("No results file found. Please run training first.")
        return None
    
    results_df = pd.read_csv(results_path)
    
    if fold_num is None:
        # Find the fold with best test F1 score
        best_fold = results_df.loc[results_df['test_f1'].idxmax(), 'fold']
        print(f"Loading best model from fold {best_fold}")
    else:
        best_fold = fold_num
        print(f"Loading model from fold {fold_num}")
    
    model_path = f"../models/fold_{best_fold}_best_model.pth"
    
    if os.path.exists(model_path):
        device = torch.device(config.DEVICE)
        model = EnhancedFFGModel().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"Model loaded from {model_path}")
        return model, best_fold
    else:
        print(f"Model file not found at {model_path}")
        return None, None

def generate_final_report():
    """Generate a comprehensive final report"""
    
    print("\\nGenerating final report...")
    
    # Analyze results
    results_df = analyze_fold_results()
    
    if results_df is not None:
        # Create summary report
        report = f\"\"\"
ENHANCED DEMENTIA DETECTION SYSTEM - FINAL REPORT
================================================

Dataset Information:
- Total samples processed: {len(EnhancedDementiaDataset(config.OUTPUT_CSV_PATH)) if os.path.exists(config.OUTPUT_CSV_PATH) else 'Unknown'}
- Cross-validation: 10-fold (8 train : 1 validation : 1 test)

Model Architecture:
- Base models: Wav2Vec2 + BERT
- Enhanced features: 
  * Prosodic (6 features): pitch, jitter, energy using librosa
  * Paralinguistic (4 features): speech rate, TTR, pauses using spaCy
- Co-attention layers: {config.NUM_ATTENTION_LAYERS}

Performance Results:
- Mean Test Accuracy: {results_df['test_accuracy'].mean():.4f} ± {results_df['test_accuracy'].std():.4f}
- Mean Test F1-Score: {results_df['test_f1'].mean():.4f} ± {results_df['test_f1'].std():.4f}
- Best Single Fold F1: {results_df['test_f1'].max():.4f} (Fold {results_df.loc[results_df['test_f1'].idxmax(), 'fold']})

Statistical Analysis:
- Accuracy 95% CI: [{results_df['test_accuracy'].mean() - 1.96 * results_df['test_accuracy'].std():.4f}, {results_df['test_accuracy'].mean() + 1.96 * results_df['test_accuracy'].std():.4f}]
- F1-Score 95% CI: [{results_df['test_f1'].mean() - 1.96 * results_df['test_f1'].std():.4f}, {results_df['test_f1'].mean() + 1.96 * results_df['test_f1'].std():.4f}]

Training Configuration:
- Batch size: {config.BATCH_SIZE}
- Learning rate: {config.LEARNING_RATE}
- Max epochs: {config.EPOCHS}
- Early stopping patience: {config.PATIENCE}
\"\"\"
        
        # Save report
        report_path = "../results/final_report.txt"
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"Final report saved to {report_path}")
        print(report)
    
    return results_df

if __name__ == "__main__":
    # Run comprehensive analysis
    generate_final_report()