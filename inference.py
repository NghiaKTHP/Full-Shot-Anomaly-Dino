import os
import pickle
import numpy as np
import torch
from typing import Tuple
from PIL import Image
from torchvision import transforms
import shutil
from pathlib import Path
from tqdm import tqdm
import cv2
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


class DINOv2FeatureExtractor(torch.nn.Module):
    """
    DINOv2 Feature Extractor for inference
    """
    def __init__(self, backbone_name='dinov2_vitl14'):
        super().__init__()
        print(f"Loading DINOv2 model: {backbone_name}")
        self.backbone = torch.hub.load('facebookresearch/dinov2', backbone_name)
        self.backbone.eval()

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.patch_size = self.backbone.patch_size
        print(f"Model loaded. Patch size: {self.patch_size}")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extract features from input image
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            features: [N_patches, feature_dim]
            patch_shape: (grid_h, grid_w)
        """
        with torch.no_grad():
            B, C, H, W = x.shape

            # Crop to be divisible by patch_size
            cropped_height = H - (H % self.patch_size)
            cropped_width = W - (W % self.patch_size)
            x = x[:, :, :cropped_height, :cropped_width]

            # Extract features
            features = self.backbone.get_intermediate_layers(x)[0]
            # features shape: [B, N_patches, feature_dim]

            B, N_patches, feature_dim = features.shape
            features = features.reshape(-1, feature_dim)

            # Calculate grid size
            grid_h = cropped_height // self.patch_size
            grid_w = cropped_width // self.patch_size

        return features, (grid_h, grid_w)


def euclidean_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute euclidean distance between two tensors
    """
    x_norm = x.pow(2).sum(dim=-1, keepdim=True)
    y_norm = y.pow(2).sum(dim=-1, keepdim=True)
    res = x_norm - 2 * torch.matmul(x, y.transpose(-2, -1)) + y_norm.transpose(-2, -1)
    return res.clamp_min_(0).sqrt_()


class AnomalyDetector:
    """
    Single-head anomaly detector
    """
    def __init__(self, memory_bank_tensor: torch.Tensor, threshold: float,
                 n_neighbors: int, device: torch.device,
                 min_score: float, max_score: float,
                 decision_threshold: float = 0.5):

        self.threshold = threshold
        self.n_neighbors = n_neighbors
        self.device = device
        self.decision_threshold = decision_threshold

        if not isinstance(memory_bank_tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(memory_bank_tensor)}")

        if memory_bank_tensor.device.type != self.device.type:
            raise ValueError(f"Tensor must be on {self.device.type}, got {memory_bank_tensor.device.type}")

        self.memory_bank_tensor = memory_bank_tensor

        # Normalization parameters
        if min_score is None or max_score is None:
            raise ValueError("Missing min_score/max_score; normalization is required.")
        if max_score == min_score:
            raise ValueError("Invalid min/max: max_score equals min_score.")

        self.min_score = float(min_score)
        self.max_score = float(max_score)
        self.norm_range = self.max_score - self.min_score
        self.norm_offset = float(self.threshold)

        print(f"AnomalyDetector initialized")
        print(f"  Memory bank size: {memory_bank_tensor.shape}")
        print(f"  Threshold: {threshold:.4f}")
        print(f"  N neighbors: {n_neighbors}")
        print(f"  Decision threshold: {decision_threshold}")

    def search(self, queries: torch.Tensor, k: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find k-nearest neighbors in memory bank
        """
        if queries.device != self.device:
            queries = queries.to(self.device)

        distances = euclidean_dist(queries, self.memory_bank_tensor)

        if k == 1:
            distances, indices = distances.min(1)
            distances = distances.unsqueeze(1)
            indices = indices.unsqueeze(1)
        else:
            distances, indices = distances.topk(k, dim=1, largest=False)

        return distances, indices

    def predict(self, features: torch.Tensor) -> Tuple[float, bool, torch.Tensor]:
        """
        Predict anomaly score for input features
        Args:
            features: Feature tensor [N_patches, feature_dim]
        Returns:
            normalized_score: Anomaly score (0-1)
            is_anomaly: Whether the image is anomalous
            patch_scores: Per-patch anomaly scores
        """
        if features.device != self.device:
            features = features.to(self.device)

        # Find nearest neighbors
        distances, indices = self.search(features, 1)

        if self.n_neighbors == 1:
            # Simple max distance
            patch_scores = distances.squeeze()
            anomaly_score = float(torch.max(patch_scores).item())
        else:
            # Weighted scoring with neighborhood
            patch_scores = distances.squeeze()
            max_patch_idx = torch.argmax(patch_scores)
            max_patch_score = patch_scores[max_patch_idx]
            max_patch_feature = features[max_patch_idx:max_patch_idx+1]

            nn_idx = indices.squeeze()[max_patch_idx]
            nn_feature = self.memory_bank_tensor[nn_idx:nn_idx+1]

            effective_neighbors = min(self.n_neighbors, self.memory_bank_tensor.shape[0])
            support_distances, support_indices = self.search(nn_feature, effective_neighbors)
            support_features = self.memory_bank_tensor[support_indices.squeeze()]

            distances_to_supports = euclidean_dist(max_patch_feature, support_features)
            weights = 1 - torch.softmax(distances_to_supports.squeeze(), dim=0)
            anomaly_score = float((weights[0] * max_patch_score).item())

        # Normalize score to [0, 1]
        normalized_score = ((anomaly_score - self.norm_offset) / self.norm_range) + 0.5
        normalized_score = max(0.0, min(1.0, normalized_score))
        is_anomaly = normalized_score >= self.decision_threshold

        return normalized_score, is_anomaly, patch_scores


class InferenceResult:
    """
    Result container for inference
    """
    def __init__(self, pred_score: float, pred_label: int, anomaly_map: torch.Tensor,
                 patch_shape: Tuple[int, int], threshold: float,
                 min_score: float = None, max_score: float = None):
        self.pred_score = pred_score
        self.pred_label = pred_label
        self.anomaly_map = anomaly_map
        self.patch_shape = patch_shape
        self.threshold = threshold
        self.min_score = min_score
        self.max_score = max_score

    def __repr__(self):
        return (f"InferenceResult(score={self.pred_score:.4f}, "
                f"label={'Anomaly' if self.pred_label == 1 else 'Normal'}, "
                f"patch_shape={self.patch_shape})")


class PatchCoreInference:
    """
    Main inference class for PatchCore with DINOv2
    """
    def __init__(self, checkpoint_dir: str, decision_threshold: float = 0.5):
        """
        Initialize inference engine
        Args:
            checkpoint_dir: Path to checkpoint directory (e.g., 'checkpoints/bottle')
            decision_threshold: Threshold for binary classification (0-1)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = checkpoint_dir
        self.decision_threshold = decision_threshold

        print(f"Initializing PatchCore Inference")
        print(f"  Checkpoint: {checkpoint_dir}")
        print(f"  Device: {self.device}")
        print(f"  Decision threshold: {decision_threshold}")

        # Load config
        config_path = os.path.join(checkpoint_dir, "config.pkl")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path, "rb") as f:
            self.config = pickle.load(f)

        # Load memory bank
        memory_bank_path = os.path.join(checkpoint_dir, "memory_bank.npz")
        if not os.path.exists(memory_bank_path):
            raise FileNotFoundError(f"Memory bank not found: {memory_bank_path}")

        print("\nLoading memory bank...")
        data = np.load(memory_bank_path)

        self.threshold = float(data['threshold'])
        self.patch_shape = tuple(data['patch_shape'])
        self.min_score = float(data['min_score'])
        self.max_score = float(data['max_score'])
        self.input_size = int(data.get('input_size', 518))
        self.n_neighbors = int(data.get('n_neighbors', 3))

        memory_bank = data['memory_bank']
        memory_bank_tensor = torch.from_numpy(memory_bank.astype(np.float32)).to(self.device)

        print(f"  Memory bank size: {memory_bank.shape}")
        print(f"  Threshold: {self.threshold:.4f}")
        print(f"  Min/Max scores: {self.min_score:.4f} / {self.max_score:.4f}")
        print(f"  Input size: {self.input_size}")
        print(f"  N neighbors: {self.n_neighbors}")

        # Initialize feature extractor
        backbone_name = self.config.get('backbone', 'dinov2_vitl14')
        self.model = DINOv2FeatureExtractor(backbone_name).to(self.device)
        self.model.eval()

        # Initialize detector
        self.detector = AnomalyDetector(
            memory_bank_tensor=memory_bank_tensor,
            threshold=self.threshold,
            n_neighbors=self.n_neighbors,
            device=self.device,
            min_score=self.min_score,
            max_score=self.max_score,
            decision_threshold=decision_threshold
        )

        # Prepare image transform
        normalize_mean = self.config.get('normalize_mean', [0.485, 0.456, 0.406])
        normalize_std = self.config.get('normalize_std', [0.229, 0.224, 0.225])

        self.transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size),
                            interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])

        print("\nInference engine ready!")

    def predict(self, image: Image.Image) -> InferenceResult:
        """
        Predict anomaly score for an image
        Args:
            image: PIL Image (RGB)
        Returns:
            InferenceResult object
        """
        if not isinstance(image, Image.Image):
            raise ValueError(f"image must be PIL.Image, got {type(image)}")

        # Preprocess image
        image_tensor = self.transform(image)
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device, dtype=torch.float32)

        # Extract features
        with torch.no_grad():
            features, patch_shape = self.model(image_tensor)

        # Predict
        anomaly_score, is_anomaly, patch_scores = self.detector.predict(features)

        return InferenceResult(
            pred_score=anomaly_score,
            pred_label=1 if is_anomaly else 0,
            anomaly_map=patch_scores,
            patch_shape=patch_shape,
            threshold=self.threshold,
            min_score=self.min_score,
            max_score=self.max_score
        )

    def predict_from_path(self, image_path: str) -> InferenceResult:
        """
        Predict anomaly score from image path
        Args:
            image_path: Path to image file
        Returns:
            InferenceResult object
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert('RGB')
        return self.predict(image)

    def generate_heatmap(self, anomaly_map: torch.Tensor, patch_shape: Tuple[int, int],
                        original_image: Image.Image) -> np.ndarray:
        """
        Generate heatmap overlay on original image
        Args:
            anomaly_map: Per-patch anomaly scores
            patch_shape: (H_patches, W_patches)
            original_image: Original PIL Image
        Returns:
            Heatmap overlay image (numpy array)
        """
        H_patches, W_patches = patch_shape

        # Reshape anomaly map to grid
        if anomaly_map.dim() == 1:
            anomaly_map = anomaly_map.reshape(H_patches, W_patches)
        elif anomaly_map.dim() == 0:
            anomaly_map = anomaly_map.reshape(1, 1)

        # Convert to numpy and normalize
        anomaly_map_np = anomaly_map.cpu().numpy()
        anomaly_map_np = (anomaly_map_np - anomaly_map_np.min()) / (anomaly_map_np.max() - anomaly_map_np.min() + 1e-8)

        # Resize to original image size
        original_size = original_image.size  # (W, H)
        heatmap = cv2.resize(anomaly_map_np, original_size, interpolation=cv2.INTER_CUBIC)

        # Apply colormap
        heatmap = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend with original image
        original_np = np.array(original_image)
        overlay = cv2.addWeighted(original_np, 0.5, heatmap_colored, 0.5, 0)

        return overlay

    def predict_folder(self, input_folder: str, output_folder: str = "output"):
        """
        Predict all images in a folder and save results
        Args:
            input_folder: Path to input folder containing images
            output_folder: Path to output folder (will be cleared before processing)
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)

        if not input_path.exists():
            raise FileNotFoundError(f"Input folder not found: {input_folder}")

        # Clear output folder
        if output_path.exists():
            print(f"Clearing output folder: {output_folder}")
            shutil.rmtree(output_path)

        # Create output structure
        good_dir = output_path / "good"
        defect_dir = output_path / "defect"
        good_dir.mkdir(parents=True, exist_ok=True)
        defect_dir.mkdir(parents=True, exist_ok=True)

        # Find all images
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(input_path.glob(f"*{ext}")))
            image_files.extend(list(input_path.glob(f"*{ext.upper()}")))

        image_files = sorted(set(image_files))
        print(f"\nFound {len(image_files)} images in {input_folder}")

        if len(image_files) == 0:
            print("No images found!")
            return

        # Process each image
        results_summary = []
        print(f"\nProcessing images...")

        for img_path in tqdm(image_files, desc="Inference"):
            try:
                # Load original image
                original_image = Image.open(img_path).convert('RGB')

                # Predict
                result = self.predict(original_image)

                # Prepare output
                img_name = img_path.name
                is_defect = result.pred_label == 1

                if is_defect:
                    # Save to defect folder with heatmap
                    # Save original image
                    output_img_path = defect_dir / img_name
                    original_image.save(output_img_path)

                    # Generate and save heatmap
                    heatmap = self.generate_heatmap(result.anomaly_map, result.patch_shape, original_image)
                    heatmap_name = img_path.stem + "_heatmap" + img_path.suffix
                    heatmap_path = defect_dir / heatmap_name
                    Image.fromarray(heatmap).save(heatmap_path)

                    results_summary.append({
                        'image': img_name,
                        'label': 'Defect',
                        'score': result.pred_score,
                        'output': str(output_img_path)
                    })
                else:
                    # Save to good folder
                    output_img_path = good_dir / img_name
                    original_image.save(output_img_path)

                    results_summary.append({
                        'image': img_name,
                        'label': 'Good',
                        'score': result.pred_score,
                        'output': str(output_img_path)
                    })

            except Exception as e:
                print(f"\nError processing {img_path.name}: {e}")
                results_summary.append({
                    'image': img_path.name,
                    'label': 'Error',
                    'score': -1,
                    'output': str(e)
                })

        # Print summary
        print("\n" + "="*80)
        print("INFERENCE SUMMARY")
        print("="*80)

        good_count = sum(1 for r in results_summary if r['label'] == 'Good')
        defect_count = sum(1 for r in results_summary if r['label'] == 'Defect')
        error_count = sum(1 for r in results_summary if r['label'] == 'Error')

        print(f"Total images: {len(image_files)}")
        print(f"  Good: {good_count}")
        print(f"  Defect: {defect_count}")
        print(f"  Errors: {error_count}")
        print(f"\nResults saved to: {output_folder}")
        print(f"  Good images: {good_dir}")
        print(f"  Defect images (with heatmaps): {defect_dir}")
        print("="*80)

        # Save results to CSV
        csv_path = output_path / "results.csv"
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("Image,Label,Score,Output\n")
            for r in results_summary:
                f.write(f"{r['image']},{r['label']},{r['score']:.4f},{r['output']}\n")
        print(f"\nDetailed results saved to: {csv_path}")


# Example usage
if __name__ == "__main__":
    # Initialize inference engine
    inference = PatchCoreInference(
        checkpoint_dir="checkpoints/42",
        decision_threshold=0.5
    )

    # ===== Option 1: Predict single image =====
    # result = inference.predict_from_path("test_image.jpg")
    # print("\nPrediction Result:")
    # print(f"  Score: {result.pred_score:.4f}")
    # print(f"  Label: {'Anomaly' if result.pred_label == 1 else 'Normal'}")
    # print(f"  Patch shape: {result.patch_shape}")

    # ===== Option 2: Predict entire folder =====
    inference.predict_folder(
        input_folder=r"Dataset\42\test\defect",
        output_folder="output"
    )
