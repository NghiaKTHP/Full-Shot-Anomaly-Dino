# AnomalyDINO Full-Shot

Anomaly detection using DINOv2 with full-shot learning and coreset sampling for MVTec AD dataset.

## Overview

This project implements an anomaly detection system based on [AnomalyDINO](https://github.com/dammsi/AnomalyDINO) but modified to use:
- **Full-shot learning** instead of few-shot learning (using all training samples)
- **Coreset sampling** to reduce memory bank size while maintaining performance
- **DINOv2** as the feature extractor backbone

## Features

- Full-shot training on all available training images
- Efficient coreset sampling with dimensionality reduction
- Support for all MVTec AD categories
- GPU-accelerated feature extraction and inference
- Automatic threshold computation from validation set
- Heatmap visualization for detected anomalies

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- PyTorch 2.0+
- See [requirements.txt](requirements.txt) for full dependencies

## Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd AnomalyDinoFullyShot
```

2. Create virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. Download MVTec AD dataset:
```bash
# Download from: https://www.mvtec.com/company/research/datasets/mvtec-ad
# Extract to: ./mvtec_anomaly_detection/
```

## Usage

### Training

Train on a single category:

```python
# Edit train.py to configure:
# - CATEGORY: category name (e.g., 'bottle', 'cable', etc.)
# - DATASET_PATH: path to MVTec AD dataset
# - BACKBONE: DINOv2 model variant
# - CORESET_SAMPLING_RATIO: coreset ratio (0.1 = 10%)

python train.py
```

Train on all MVTec AD categories:

```python
# Edit train_mvtec.py to configure dataset paths
python train_mvtec.py
```

### Inference

Run inference on test images:

```python
from inference import PatchCoreInference

# Initialize inference engine
inference = PatchCoreInference(
    checkpoint_dir="checkpoints/bottle",
    decision_threshold=0.5
)

# Predict single image
result = inference.predict_from_path("test_image.jpg")
print(f"Score: {result.pred_score:.4f}")
print(f"Label: {'Anomaly' if result.pred_label == 1 else 'Normal'}")

# Predict entire folder
inference.predict_folder(
    input_folder="test_images/",
    output_folder="output/"
)
```

## Project Structure

```
AnomalyDinoFullyShot/
├── train.py              # Training script (single category)
├── train_mvtec.py        # Training script (all categories)
├── inference.py          # Inference engine
├── benchmark.py          # Benchmark evaluation script
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Configuration

### Model Configuration

- `INPUT_SIZE`: Input image size (default: 1078)
- `BACKBONE`: DINOv2 variant
  - `dinov2_vits14`: Small (21M params)
  - `dinov2_vitb14`: Base (86M params)
  - `dinov2_vitl14`: Large (300M params)
  - `dinov2_vitg14`: Giant (1.1B params)

### PatchCore Configuration

- `CORESET_SAMPLING_RATIO`: Coreset sampling ratio (0.1-1.0)
  - Lower values = smaller memory bank, faster inference
  - Higher values = better accuracy, more memory
- `N_NEIGHBORS`: Number of neighbors for scoring (default: 3)

### Threshold Configuration

- `PERCENTILE`: Threshold computation method
  - `100.0`: Use max validation score (recommended)
  - `<100`: Use percentile + margin
- `THRESHOLD_MULTIPLIER`: Safety margin multiplier (when PERCENTILE < 100)

## Algorithm

1. **Feature Extraction**: Extract patch-level features using DINOv2
2. **Coreset Sampling**: Apply greedy coreset sampling with dimensionality reduction to select representative patches
3. **Memory Bank**: Store coreset features as reference for normal samples
4. **Threshold Computation**: Compute threshold from validation set (OK samples only)
5. **Inference**: Find nearest neighbors in memory bank and compute anomaly scores

## Results

### Benchmark Results on MVTec AD

Evaluated on all 15 categories of MVTec AD dataset using:
- **Backbone**: DINOv2-ViT-L/14 (Large)
- **Input Size**: 518x518
- **Coreset Ratio**: 0.1 (10%)
- **Neighbors**: 3

| Category | Accuracy | Precision | Recall | F1-Score | AUROC | AUPRC |
|----------|----------|-----------|--------|----------|-------|-------|
| bottle | 96.39% | 100.00% | 95.24% | 97.56% | 100.00% | 100.00% |
| cable | 87.33% | 100.00% | 79.35% | 88.48% | 93.64% | 96.05% |
| capsule | 84.09% | 96.81% | 83.49% | 89.66% | 94.97% | 98.76% |
| carpet | 94.02% | 98.81% | 93.26% | 95.95% | 99.56% | 99.86% |
| grid | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |
| hazelnut | 89.09% | 100.00% | 82.86% | 90.63% | 99.18% | 99.55% |
| leather | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |
| metal_nut | 96.52% | 100.00% | 95.70% | 97.80% | 99.80% | 99.95% |
| pill | 74.85% | 99.01% | 70.92% | 82.64% | 94.71% | 98.64% |
| screw | 30.00% | 100.00% | 5.88% | 11.11% | 92.72% | 96.98% |
| tile | 95.73% | 94.38% | 100.00% | 97.11% | 100.00% | 100.00% |
| toothbrush | 83.33% | 84.85% | 93.33% | 88.89% | 94.44% | 97.93% |
| transistor | 95.00% | 94.87% | 92.50% | 93.67% | 98.08% | 95.57% |
| wood | 89.87% | 88.24% | 100.00% | 93.75% | 94.56% | 96.67% |
| zipper | 98.01% | 98.33% | 99.16% | 98.74% | 99.89% | 99.97% |
| **Average** | **87.62%** | **97.02%** | **86.11%** | **88.40%** | **97.44%** | **98.66%** |

**Note**: The "screw" category shows lower performance, which is consistent with known challenges in detecting subtle defects in this category.

### Output Files

Checkpoints are saved in `checkpoints/<category>/`:
- `memory_bank.npz`: Coreset features and metadata
- `config.pkl`: Model configuration

Inference outputs are saved in `output/`:
- `good/`: Normal images
- `defect/`: Anomalous images with heatmaps
- `results.csv`: Detailed predictions

## Citation

If you use this code, please cite the original AnomalyDINO paper:

```bibtex
@inproceedings{damm2024anomalydino,
  title={AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2},
  author={Simon Damm and Mike Laszkiewicz and Johannes Lederer and Asja Fischer},
  booktitle={Proceedings of the Winter Conference on Applications of Computer Vision (WACV 2025)},
  year={2025},
  url={https://arxiv.org/abs/2405.14529}
}
```

## Acknowledgments

This project builds upon the following works:

- **AnomalyDINO**: Original few-shot anomaly detection framework
  - Repository: https://github.com/dammsi/AnomalyDINO
  - License: Apache-2.0

- **DINOv2**: Self-supervised vision transformer for feature extraction
  - Repository: https://github.com/facebookresearch/dinov2
  - License: Apache-2.0

- **MVTec AD Dataset**: Industrial anomaly detection benchmark
  - Website: https://www.mvtec.com/company/research/datasets/mvtec-ad
  - License: CC BY-NC-SA 4.0

## License

This project is licensed under the **Apache-2.0 License**, following the original AnomalyDINO repository.

**Note**: The MVTec AD dataset is licensed under CC BY-NC-SA 4.0 and is intended for research purposes only.
