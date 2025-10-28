"""
Complete MVTecAD Benchmark Script
Trains all categories and evaluates with comprehensive metrics
Usage: python benchmark_mvtec.py
"""
import os
import sys
import time
import json
import gc
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# MVTecAD categories
MVTEC_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]


class BenchmarkConfig:
    """Configuration for benchmark"""
    # Dataset
    DATASET_ROOT = r"D:\Nghia\Project\AnomalyDinoFullyShot\mvtec_anomaly_detection"
    CHECKPOINT_ROOT = r"D:\Nghia\Project\AnomalyDinoFullyShot\checkpoints"
    RESULTS_DIR = "benchmark_results"
    
    # Training
    INPUT_SIZE = 518
    BACKBONE = 'dinov2_vitl14'
    BATCH_SIZE = 8
    CORESET_RATIO = 0.1
    N_NEIGHBORS = 3
    
    # Evaluation
    DECISION_THRESHOLD = 0.5
    
    # Options
    SKIP_EXISTING_TRAINING = True
    CATEGORIES = None  # None = all categories


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict:
    """
    Compute comprehensive evaluation metrics
    
    Args:
        y_true: Ground truth labels (0=normal, 1=anomaly)
        y_pred: Predicted labels (0=normal, 1=anomaly)
        y_score: Anomaly scores (0-1)
    
    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, confusion_matrix
    )
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # ROC-AUC and PR-AUC
    try:
        auroc = roc_auc_score(y_true, y_score)
    except:
        auroc = 0.0
    
    try:
        auprc = average_precision_score(y_true, y_score)
    except:
        auprc = 0.0
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Specificity (True Negative Rate)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'auroc': float(auroc),
        'auprc': float(auprc),
        'specificity': float(specificity),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'total_samples': len(y_true),
        'anomaly_samples': int(np.sum(y_true)),
        'normal_samples': int(len(y_true) - np.sum(y_true))
    }


def train_category(category: str, config: BenchmarkConfig) -> Tuple[bool, float]:
    """
    Train a single category
    
    Returns:
        (success, training_time)
    """
    print("\n" + "=" * 100)
    print(f"TRAINING: {category.upper()}")
    print("=" * 100)
    
    start_time = time.time()
    
    try:
        import train
        
        # Create custom config
        class CustomConfig:
            INPUT_SIZE = config.INPUT_SIZE
            BACKBONE = config.BACKBONE
            LAYERS = ['patch_tokens']
            CORESET_SAMPLING_RATIO = config.CORESET_RATIO
            N_NEIGHBORS = config.N_NEIGHBORS
            PERCENTILE = 100.0
            THRESHOLD_MULTIPLIER = 1.15
            BATCH_SIZE = config.BATCH_SIZE
            NUM_WORKERS = 4
            CATEGORY = category
            DATASET_PATH = config.DATASET_ROOT
            CHECKPOINT_DIR = config.CHECKPOINT_ROOT
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            @property
            def train_path(self):
                return os.path.join(self.DATASET_PATH, self.CATEGORY, "train", "good")
            
            @property
            def test_path(self):
                return os.path.join(self.DATASET_PATH, self.CATEGORY, "test")
            
            @property
            def checkpoint_dir(self):
                return os.path.join(self.CHECKPOINT_DIR, self.CATEGORY)
        
        # Check if train path exists
        train_path = os.path.join(config.DATASET_ROOT, category, "train", "good")
        if not os.path.exists(train_path):
            print(f"⚠ WARNING: Training path not found: {train_path}")
            return False, 0.0
        
        # Backup and replace Config
        original_config = train.Config
        train.Config = CustomConfig
        
        # Train
        train.train()
        
        # Restore
        train.Config = original_config
        
        training_time = time.time() - start_time
        print(f"✓ {category} training completed in {training_time/60:.2f} minutes")
        
        return True, training_time
        
    except Exception as e:
        print(f"✗ ERROR training {category}: {e}")
        import traceback
        traceback.print_exc()
        return False, 0.0


def evaluate_category(category: str, config: BenchmarkConfig) -> Dict:
    """
    Evaluate a single category
    
    Returns:
        Dictionary with evaluation results
    """
    print("\n" + "=" * 100)
    print(f"EVALUATING: {category.upper()}")
    print("=" * 100)
    
    try:
        from inference import PatchCoreInference
        
        # Initialize inference
        checkpoint_dir = os.path.join(config.CHECKPOINT_ROOT, category)
        if not os.path.exists(checkpoint_dir):
            print(f"⚠ Checkpoint not found: {checkpoint_dir}")
            return {'status': 'SKIP', 'reason': 'no_checkpoint'}
        
        inference = PatchCoreInference(
            checkpoint_dir=checkpoint_dir,
            decision_threshold=config.DECISION_THRESHOLD
        )
        
        # Load test dataset
        test_dir = Path(config.DATASET_ROOT) / category / "test"
        if not test_dir.exists():
            print(f"⚠ Test directory not found: {test_dir}")
            return {'status': 'SKIP', 'reason': 'no_test_data'}
        
        # Collect all test images
        y_true = []
        y_pred = []
        y_score = []
        defect_types = {}
        
        print("\nCollecting test images...")
        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            
            defect_name = defect_dir.name
            is_anomaly = 1 if defect_name != "good" else 0
            
            # Find all images
            image_files = []
            for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                image_files.extend(list(defect_dir.glob(f"*{ext}")))
                image_files.extend(list(defect_dir.glob(f"*{ext.upper()}")))
            
            if len(image_files) == 0:
                continue
            
            print(f"  {defect_name}: {len(image_files)} images")
            
            # Evaluate each image
            defect_scores = []
            for img_path in tqdm(image_files, desc=f"  {defect_name}", leave=False):
                try:
                    result = inference.predict_from_path(str(img_path))
                    
                    y_true.append(is_anomaly)
                    y_pred.append(result.pred_label)
                    y_score.append(result.pred_score)
                    defect_scores.append(result.pred_score)
                    
                except Exception as e:
                    print(f"    Error on {img_path.name}: {e}")
            
            if len(defect_scores) > 0:
                defect_types[defect_name] = {
                    'count': len(defect_scores),
                    'mean_score': float(np.mean(defect_scores)),
                    'std_score': float(np.std(defect_scores)),
                    'min_score': float(np.min(defect_scores)),
                    'max_score': float(np.max(defect_scores))
                }
        
        if len(y_true) == 0:
            print("⚠ No test images found")
            return {'status': 'SKIP', 'reason': 'no_images'}
        
        # Compute metrics
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_score = np.array(y_score)
        
        metrics = compute_metrics(y_true, y_pred, y_score)
        
        # Print results
        print("\n" + "-" * 80)
        print("RESULTS:")
        print(f"  Accuracy:    {metrics['accuracy']:.4f}")
        print(f"  Precision:   {metrics['precision']:.4f}")
        print(f"  Recall:      {metrics['recall']:.4f}")
        print(f"  F1-Score:    {metrics['f1_score']:.4f}")
        print(f"  AUROC:       {metrics['auroc']:.4f}")
        print(f"  AUPRC:       {metrics['auprc']:.4f}")
        print(f"  Specificity: {metrics['specificity']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TP: {metrics['tp']:4d}  FP: {metrics['fp']:4d}")
        print(f"  FN: {metrics['fn']:4d}  TN: {metrics['tn']:4d}")
        print("-" * 80)
        
        return {
            'status': 'SUCCESS',
            'metrics': metrics,
            'defect_types': defect_types,
            'threshold': float(inference.detector.decision_threshold)
        }
        
    except Exception as e:
        print(f"✗ ERROR evaluating {category}: {e}")
        import traceback
        traceback.print_exc()
        return {'status': 'ERROR', 'reason': str(e)}


def save_benchmark_results(results: Dict, config: BenchmarkConfig):
    """Save benchmark results to JSON and generate summary"""
    
    # Create results directory
    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(exist_ok=True)
    
    # Save full results
    results_file = results_dir / "benchmark_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to: {results_file}")
    
    # Generate summary
    summary_file = results_dir / "benchmark_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("MVTecAD BENCHMARK SUMMARY\n")
        f.write("=" * 100 + "\n\n")
        
        # Configuration
        f.write("Configuration:\n")
        f.write(f"  Dataset: {config.DATASET_ROOT}\n")
        f.write(f"  Backbone: {config.BACKBONE}\n")
        f.write(f"  Input Size: {config.INPUT_SIZE}\n")
        f.write(f"  Coreset Ratio: {config.CORESET_RATIO}\n")
        f.write(f"  N Neighbors: {config.N_NEIGHBORS}\n")
        f.write(f"  Decision Threshold: {config.DECISION_THRESHOLD}\n\n")
        
        # Overall statistics
        f.write("Overall Statistics:\n")
        f.write(f"  Total Categories: {results['total_categories']}\n")
        f.write(f"  Successfully Trained: {results['trained_count']}\n")
        f.write(f"  Successfully Evaluated: {results['evaluated_count']}\n")
        f.write(f"  Failed: {results['failed_count']}\n")
        f.write(f"  Total Time: {results['total_time_minutes']:.2f} minutes ({results['total_time_hours']:.2f} hours)\n\n")
        
        # Per-category results
        f.write("=" * 100 + "\n")
        f.write("PER-CATEGORY RESULTS\n")
        f.write("=" * 100 + "\n\n")
        
        # Header
        f.write(f"{'Category':<15} {'Status':<10} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'AUROC':<8} {'AUPRC':<8}\n")
        f.write("-" * 100 + "\n")
        
        # Collect metrics for averaging
        all_metrics = []
        
        for category, data in sorted(results['categories'].items()):
            status = data.get('eval_status', 'N/A')
            
            if status == 'SUCCESS' and 'metrics' in data:
                m = data['metrics']
                all_metrics.append(m)
                
                f.write(f"{category:<15} {status:<10} "
                       f"{m['accuracy']:<8.4f} "
                       f"{m['precision']:<8.4f} "
                       f"{m['recall']:<8.4f} "
                       f"{m['f1_score']:<8.4f} "
                       f"{m['auroc']:<8.4f} "
                       f"{m['auprc']:<8.4f}\n")
            else:
                f.write(f"{category:<15} {status:<10} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8}\n")
        
        # Average metrics
        if all_metrics:
            f.write("-" * 100 + "\n")
            avg_acc = np.mean([m['accuracy'] for m in all_metrics])
            avg_prec = np.mean([m['precision'] for m in all_metrics])
            avg_rec = np.mean([m['recall'] for m in all_metrics])
            avg_f1 = np.mean([m['f1_score'] for m in all_metrics])
            avg_auroc = np.mean([m['auroc'] for m in all_metrics])
            avg_auprc = np.mean([m['auprc'] for m in all_metrics])
            
            f.write(f"{'AVERAGE':<15} {'':10} "
                   f"{avg_acc:<8.4f} "
                   f"{avg_prec:<8.4f} "
                   f"{avg_rec:<8.4f} "
                   f"{avg_f1:<8.4f} "
                   f"{avg_auroc:<8.4f} "
                   f"{avg_auprc:<8.4f}\n")
            
            # Store averages in results
            results['average_metrics'] = {
                'accuracy': float(avg_acc),
                'precision': float(avg_prec),
                'recall': float(avg_rec),
                'f1_score': float(avg_f1),
                'auroc': float(avg_auroc),
                'auprc': float(avg_auprc)
            }
        
        f.write("=" * 100 + "\n")
    
    print(f"Summary saved to: {summary_file}")
    
    # Re-save results with averages
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def plot_benchmark_results(results: Dict, config: BenchmarkConfig):
    """Generate visualization plots for benchmark results"""
    
    results_dir = Path(config.RESULTS_DIR)
    
    # Collect data
    categories = []
    auroc_scores = []
    f1_scores = []
    
    for category in sorted(results['categories'].keys()):
        data = results['categories'][category]
        if data.get('eval_status') == 'SUCCESS' and 'metrics' in data:
            categories.append(category)
            auroc_scores.append(data['metrics']['auroc'])
            f1_scores.append(data['metrics']['f1_score'])
    
    if len(categories) == 0:
        print("No data to plot")
        return
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: AUROC scores
    ax = axes[0]
    bars1 = ax.bar(range(len(categories)), auroc_scores, color='steelblue', alpha=0.8)
    ax.axhline(y=np.mean(auroc_scores), color='red', linestyle='--', 
               label=f'Average: {np.mean(auroc_scores):.4f}')
    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('AUROC', fontsize=12)
    ax.set_title('AUROC Scores by Category', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars1, auroc_scores)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 2: F1 scores
    ax = axes[1]
    bars2 = ax.bar(range(len(categories)), f1_scores, color='coral', alpha=0.8)
    ax.axhline(y=np.mean(f1_scores), color='red', linestyle='--',
               label=f'Average: {np.mean(f1_scores):.4f}')
    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('F1 Scores by Category', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars2, f1_scores)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    # Save figure
    plot_file = results_dir / "benchmark_plot.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to: {plot_file}")


def main():
    """Main benchmark function"""
    config = BenchmarkConfig()
    
    # Determine categories to process
    if config.CATEGORIES:
        categories = [c for c in config.CATEGORIES if c in MVTEC_CATEGORIES]
    else:
        categories = MVTEC_CATEGORIES
    
    print("=" * 100)
    print("MVTecAD BENCHMARK")
    print("=" * 100)
    print(f"Dataset: {config.DATASET_ROOT}")
    print(f"Checkpoints: {config.CHECKPOINT_ROOT}")
    print(f"Results: {config.RESULTS_DIR}")
    print(f"Categories: {len(categories)}")
    print(f"Backbone: {config.BACKBONE}")
    print("=" * 100)
    
    # Results container
    results = {
        'config': {
            'dataset_root': config.DATASET_ROOT,
            'backbone': config.BACKBONE,
            'input_size': config.INPUT_SIZE,
            'batch_size': config.BATCH_SIZE,
            'coreset_ratio': config.CORESET_RATIO,
            'n_neighbors': config.N_NEIGHBORS,
            'decision_threshold': config.DECISION_THRESHOLD
        },
        'categories': {},
        'total_categories': len(categories),
        'trained_count': 0,
        'evaluated_count': 0,
        'failed_count': 0
    }
    
    start_time = time.time()
    
    # Process each category
    for idx, category in enumerate(categories, 1):
        print(f"\n{'#'*100}")
        print(f"[{idx}/{len(categories)}] PROCESSING: {category.upper()}")
        print(f"{'#'*100}")
        
        category_results = {
            'train_status': 'SKIP',
            'eval_status': 'SKIP'
        }
        
        # Check if checkpoint exists
        checkpoint_path = os.path.join(config.CHECKPOINT_ROOT, category, "memory_bank.npz")
        needs_training = not os.path.exists(checkpoint_path)
        
        # Training phase
        if needs_training or not config.SKIP_EXISTING_TRAINING:
            success, train_time = train_category(category, config)
            category_results['train_status'] = 'SUCCESS' if success else 'FAILED'
            category_results['train_time'] = train_time
            
            if success:
                results['trained_count'] += 1
            else:
                results['failed_count'] += 1
                results['categories'][category] = category_results
                continue
        else:
            print(f"\n⊙ Checkpoint exists for {category}, skipping training...")
            category_results['train_status'] = 'SKIPPED'
        
        # Evaluation phase
        eval_results = evaluate_category(category, config)
        category_results['eval_status'] = eval_results['status']
        
        if eval_results['status'] == 'SUCCESS':
            category_results.update(eval_results)
            results['evaluated_count'] += 1
        else:
            results['failed_count'] += 1
        
        results['categories'][category] = category_results
        
        # Cleanup memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    # Calculate total time
    total_time = time.time() - start_time
    results['total_time_seconds'] = total_time
    results['total_time_minutes'] = total_time / 60
    results['total_time_hours'] = total_time / 3600
    
    # Print final summary
    print("\n" + "=" * 100)
    print("BENCHMARK COMPLETED!")
    print("=" * 100)
    print(f"Total Categories: {results['total_categories']}")
    print(f"  ✓ Trained: {results['trained_count']}")
    print(f"  ✓ Evaluated: {results['evaluated_count']}")
    print(f"  ✗ Failed: {results['failed_count']}")
    print(f"Total Time: {results['total_time_minutes']:.2f} minutes ({results['total_time_hours']:.2f} hours)")
    print("=" * 100)
    
    # Save results
    save_benchmark_results(results, config)
    
    # Generate plots
    try:
        plot_benchmark_results(results, config)
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")
    
    print("\nBenchmark complete! Check the results directory for details.")


if __name__ == "__main__":
    main()