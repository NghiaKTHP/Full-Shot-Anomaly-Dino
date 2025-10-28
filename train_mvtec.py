"""
Simple script to train all MVTecAD categories sequentially
Usage: python train_mvtec.py
"""
import os
import sys
import time
import gc
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# MVTecAD categories
CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]


def train_single_category(category_name: str, dataset_root: str, checkpoint_root: str):
    """Train a single category"""
    print("\n" + "=" * 100)
    print(f"TRAINING: {category_name.upper()}")
    print("=" * 100)

    try:
        # Import train module
        import train

        # Create custom config
        class CustomConfig:
            # Model Configuration
            INPUT_SIZE = 1078
            BACKBONE = 'dinov2_vitg14'
            LAYERS = ['patch_tokens']

            # PatchCore Configuration
            CORESET_SAMPLING_RATIO = 0.3
            N_NEIGHBORS = 3

            # Threshold Configuration
            PERCENTILE = 100.0
            THRESHOLD_MULTIPLIER = 1.15

            # Training Configuration
            BATCH_SIZE = 8
            NUM_WORKERS = 4

            # Dataset Paths
            CATEGORY = category_name
            DATASET_PATH = dataset_root
            CHECKPOINT_DIR = checkpoint_root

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
        config = CustomConfig()
        if not os.path.exists(config.train_path):
            print(f"WARNING: Training path not found: {config.train_path}")
            return False

        # Backup original Config
        original_config = train.Config

        # Replace Config and train
        train.Config = CustomConfig
        train.train()

        # Restore original Config
        train.Config = original_config

        print(f"✓ {category_name} completed successfully!")
        return True

    except Exception as e:
        print(f"✗ ERROR training {category_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    # Configuration
    DATASET_ROOT = r"mvtec_anomaly_detection"
    CHECKPOINT_ROOT = "checkpoints"

    print("=" * 100)
    print("MVTecAD FULL TRAINING")
    print("=" * 100)
    print(f"Dataset: {DATASET_ROOT}")
    print(f"Checkpoints: {CHECKPOINT_ROOT}")
    print(f"Categories: {len(CATEGORIES)}")
    print("=" * 100)

    # Train each category
    results = {}
    start_time = time.time()

    for idx, category in enumerate(CATEGORIES, 1):
        print(f"\n[{idx}/{len(CATEGORIES)}] Starting: {category}")

        # Check if already trained
        checkpoint_path = os.path.join(CHECKPOINT_ROOT, category, "memory_bank.npz")
        if os.path.exists(checkpoint_path):
            print(f"⊙ Checkpoint exists, skipping {category}...")
            results[category] = "SKIPPED"
            continue

        # Train
        category_start = time.time()
        success = train_single_category(category, DATASET_ROOT, CHECKPOINT_ROOT)
        category_time = time.time() - category_start

        results[category] = "SUCCESS" if success else "FAILED"
        print(f"Time for {category}: {category_time/60:.2f} minutes")

        # Cleanup memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    # Summary
    total_time = time.time() - start_time

    print("\n" + "=" * 100)
    print("TRAINING SUMMARY")
    print("=" * 100)

    success = sum(1 for r in results.values() if r == "SUCCESS")
    failed = sum(1 for r in results.values() if r == "FAILED")
    skipped = sum(1 for r in results.values() if r == "SKIPPED")

    print(f"Total: {len(CATEGORIES)} categories")
    print(f"  ✓ Success: {success}")
    print(f"  ✗ Failed: {failed}")
    print(f"  ⊙ Skipped: {skipped}")
    print(f"\nTotal time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")

    print("\nResults:")
    for cat, status in results.items():
        symbol = "✓" if status == "SUCCESS" else "✗" if status == "FAILED" else "⊙"
        print(f"  {symbol} {cat:15s} - {status}")

    print("=" * 100)


if __name__ == "__main__":
    main()