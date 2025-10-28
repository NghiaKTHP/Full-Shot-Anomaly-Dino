"""
Script to train PatchCore model on all MVTecAD categories
"""
import os
import sys
import time
from pathlib import Path
import argparse

# MVTecAD categories
MVTEC_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]


def train_category(category: str, dataset_path: str, checkpoint_base: str,
                   input_size: int = 518, batch_size: int = 8,
                   coreset_ratio: float = 0.1, n_neighbors: int = 3,
                   backbone: str = 'dinov2_vitl14'):
    """
    Train a single category
    """
    print("\n" + "=" * 100)
    print(f"TRAINING CATEGORY: {category.upper()}")
    print("=" * 100)

    # Import train module
    from train import Config, train

    # Update config for this category
    config = Config()
    config.CATEGORY = category
    config.DATASET_PATH = dataset_path
    config.CHECKPOINT_DIR = checkpoint_base
    config.INPUT_SIZE = input_size
    config.BATCH_SIZE = batch_size
    config.CORESET_SAMPLING_RATIO = coreset_ratio
    config.N_NEIGHBORS = n_neighbors
    config.BACKBONE = backbone

    # Check if training data exists
    train_path = os.path.join(dataset_path, category, "train", "good")
    if not os.path.exists(train_path):
        print(f"WARNING: Training path not found: {train_path}")
        print(f"Skipping {category}...")
        return False

    # Start training
    start_time = time.time()
    try:
        # Temporarily replace Config class
        import train as train_module
        original_config = train_module.Config

        # Create a new Config class with updated values
        class CategoryConfig:
            INPUT_SIZE = input_size
            BACKBONE = backbone
            LAYERS = ['patch_tokens']
            CORESET_SAMPLING_RATIO = coreset_ratio
            N_NEIGHBORS = n_neighbors
            PERCENTILE = 100.0
            THRESHOLD_MULTIPLIER = 1.15
            BATCH_SIZE = batch_size
            NUM_WORKERS = 4
            CATEGORY = category
            DATASET_PATH = dataset_path
            CHECKPOINT_DIR = checkpoint_base
            DEVICE = config.DEVICE

            @property
            def train_path(self):
                return os.path.join(self.DATASET_PATH, self.CATEGORY, "train", "good")

            @property
            def test_path(self):
                return os.path.join(self.DATASET_PATH, self.CATEGORY, "test")

            @property
            def checkpoint_dir(self):
                return os.path.join(self.CHECKPOINT_DIR, self.CATEGORY)

        # Replace Config and run training
        train_module.Config = CategoryConfig
        train_module.train()
        train_module.Config = original_config

        elapsed_time = time.time() - start_time
        print(f"\n✓ {category} training completed in {elapsed_time/60:.2f} minutes")
        return True

    except Exception as e:
        print(f"\n✗ ERROR training {category}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='Train PatchCore on all MVTecAD categories')
    parser.add_argument('--dataset_path', type=str,
                       default=r'D:\Nghia\TrainDataset\mvtec_anomaly_detection',
                       help='Path to MVTecAD dataset root')
    parser.add_argument('--checkpoint_dir', type=str,
                       default='checkpoints',
                       help='Base directory for checkpoints')
    parser.add_argument('--categories', nargs='+',
                       default=None,
                       help='Specific categories to train (default: all)')
    parser.add_argument('--input_size', type=int, default=518,
                       help='Input image size (default: 518)')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size (default: 8)')
    parser.add_argument('--coreset_ratio', type=float, default=0.1,
                       help='Coreset sampling ratio (default: 0.1)')
    parser.add_argument('--n_neighbors', type=int, default=3,
                       help='Number of neighbors (default: 3)')
    parser.add_argument('--backbone', type=str, default='dinov2_vitl14',
                       choices=['dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14'],
                       help='DINOv2 backbone (default: dinov2_vitl14)')
    parser.add_argument('--skip_existing', action='store_true',
                       help='Skip categories with existing checkpoints')

    args = parser.parse_args()

    # Determine which categories to train
    if args.categories:
        categories = [c for c in args.categories if c in MVTEC_CATEGORIES]
        if len(categories) == 0:
            print(f"Error: No valid categories specified. Valid categories: {MVTEC_CATEGORIES}")
            return
    else:
        categories = MVTEC_CATEGORIES

    print("=" * 100)
    print("MVTecAD TRAINING - ALL CATEGORIES")
    print("=" * 100)
    print(f"Dataset path: {args.dataset_path}")
    print(f"Checkpoint dir: {args.checkpoint_dir}")
    print(f"Categories to train: {categories}")
    print(f"Backbone: {args.backbone}")
    print(f"Input size: {args.input_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Coreset ratio: {args.coreset_ratio}")
    print(f"N neighbors: {args.n_neighbors}")
    print("=" * 100)

    # Train each category
    results = {}
    total_start_time = time.time()

    for i, category in enumerate(categories, 1):
        print(f"\n[{i}/{len(categories)}] Processing: {category}")

        # Check if already exists
        checkpoint_path = os.path.join(args.checkpoint_dir, category, "memory_bank.npz")
        if args.skip_existing and os.path.exists(checkpoint_path):
            print(f"  ⊙ Checkpoint already exists, skipping...")
            results[category] = "SKIPPED"
            continue

        # Train
        success = train_category(
            category=category,
            dataset_path=args.dataset_path,
            checkpoint_base=args.checkpoint_dir,
            input_size=args.input_size,
            batch_size=args.batch_size,
            coreset_ratio=args.coreset_ratio,
            n_neighbors=args.n_neighbors,
            backbone=args.backbone
        )

        results[category] = "SUCCESS" if success else "FAILED"

        # Clean up
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    # Print summary
    total_time = time.time() - total_start_time

    print("\n" + "=" * 100)
    print("TRAINING SUMMARY")
    print("=" * 100)

    success_count = sum(1 for r in results.values() if r == "SUCCESS")
    failed_count = sum(1 for r in results.values() if r == "FAILED")
    skipped_count = sum(1 for r in results.values() if r == "SKIPPED")

    print(f"Total categories: {len(categories)}")
    print(f"  ✓ Success: {success_count}")
    print(f"  ✗ Failed: {failed_count}")
    print(f"  ⊙ Skipped: {skipped_count}")
    print(f"\nTotal time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")

    print("\nDetailed results:")
    for category, status in results.items():
        symbol = "✓" if status == "SUCCESS" else "✗" if status == "FAILED" else "⊙"
        print(f"  {symbol} {category:15s} - {status}")

    print("=" * 100)

    # Save results
    import json
    results_file = os.path.join(args.checkpoint_dir, "training_results.json")
    with open(results_file, 'w') as f:
        json.dump({
            'results': results,
            'config': {
                'dataset_path': args.dataset_path,
                'backbone': args.backbone,
                'input_size': args.input_size,
                'batch_size': args.batch_size,
                'coreset_ratio': args.coreset_ratio,
                'n_neighbors': args.n_neighbors,
            },
            'total_time_minutes': total_time / 60
        }, f, indent=2)
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()