import os
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from typing import Tuple
import warnings
import gc
warnings.filterwarnings('ignore')

class Config:
    # Model Configuration
    INPUT_SIZE = 1078  # DINOv2 input size (448 or 518)
    BACKBONE = 'dinov2_vits14'  # dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14
    LAYERS = ['patch_tokens']  # DINOv2 uses patch tokens directly

    # PatchCore Configuration
    CORESET_SAMPLING_RATIO = 0.1
    N_NEIGHBORS = 3

    # Threshold Configuration
    PERCENTILE = 100.0  # 100.0 = use max OK score, <100 = use percentile
    THRESHOLD_MULTIPLIER = 1.15  # Only used when PERCENTILE < 100

    # Training Configuration
    BATCH_SIZE = 8
    NUM_WORKERS = 4

    # MVTechAD Dataset Paths
    CATEGORY = "42"  # MVTechAD category name
    DATASET_PATH = r"D:\Nghia\Python-Workspace\AnomalyDINO\Dataset"  # Root path to MVTecAD dataset

    # Checkpoint Configuration
    CHECKPOINT_DIR = "checkpoints"

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def train_path(self):
        """Path to training data: {DATASET_PATH}/{CATEGORY}/train/good"""
        return os.path.join(self.DATASET_PATH, self.CATEGORY, "train", "good")

    @property
    def test_path(self):
        """Path to test data: {DATASET_PATH}/{CATEGORY}/test"""
        return os.path.join(self.DATASET_PATH, self.CATEGORY, "test")

    @property
    def checkpoint_dir(self):
        """Checkpoint directory for this category"""
        return os.path.join(self.CHECKPOINT_DIR, self.CATEGORY)

# =========================
# DINOv2-based Feature Extractor
# =========================
class DINOv2FeatureExtractor(torch.nn.Module):
    """
    DINOv2 Feature Extractor for PatchCore
    """
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        print(f"Loading DINOv2 model: {config.BACKBONE}")

        # Load DINOv2 model from torch hub
        self.backbone = torch.hub.load('facebookresearch/dinov2', config.BACKBONE)
        self.backbone.eval()

        # Freeze all parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # DINOv2 patch size (default is 14x14)
        self.patch_size = self.backbone.patch_size

        print(f"DINOv2 model initialized")
        print(f"  Patch size: {self.patch_size}")
        print(f"  Feature dimension: {self.backbone.embed_dim}")

    def prepare_image(self, img_tensor: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Prepare image tensor and calculate grid size
        img_tensor: [B, C, H, W]
        Returns: cropped tensor and (grid_h, grid_w)
        """
        B, C, H, W = img_tensor.shape

        # Crop to be divisible by patch_size
        cropped_height = H - (H % self.patch_size)
        cropped_width = W - (W % self.patch_size)

        img_tensor = img_tensor[:, :, :cropped_height, :cropped_width]

        # Calculate grid size (number of patches per dimension)
        grid_h = cropped_height // self.patch_size
        grid_w = cropped_width // self.patch_size

        return img_tensor, (grid_h, grid_w)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extract features from DINOv2
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            features: [N_patches, feature_dim] - features of all patches from batch
            patch_shape: (H_patches, W_patches) - grid size of 1 image
        """
        with torch.no_grad():
            # Prepare image (crop to be divisible by patch_size)
            x, grid_size = self.prepare_image(x)

            # Extract features from DINOv2
            # get_intermediate_layers returns a list, take the last layer
            features = self.backbone.get_intermediate_layers(x)[0]
            # features shape: [B, N_patches, feature_dim]
            # N_patches = grid_h * grid_w

            B, N_patches, feature_dim = features.shape

            # Reshape to [B * N_patches, feature_dim]
            features = features.reshape(-1, feature_dim)

            # Grid size of 1 image
            H_patches, W_patches = grid_size

        return features, (H_patches, W_patches)

# =========================
# Coreset Sampling
# =========================
@torch.no_grad()
def greedy_coreset_sampling(features: np.ndarray, ratio: float, device: torch.device) -> np.ndarray:
    """
    Greedy coreset sampling with dimensionality reduction
    """
    from sklearn.random_projection import SparseRandomProjection

    N = len(features)
    n_samples = max(1, int(N * ratio))

    if ratio >= 1.0 or n_samples >= N:
        return np.arange(N)

    print(f"Coreset: selecting {n_samples} from {N} patches with dimensionality reduction")

    # Dimensionality reduction
    projection_model = SparseRandomProjection(eps=0.9, random_state=42)
    features_reduced = projection_model.fit_transform(features)
    print(f"Dimensionality reduction: {features.shape[1]} -> {features_reduced.shape[1]}")

    del projection_model
    gc.collect()

    features_tensor = torch.from_numpy(features_reduced.astype(np.float32)).to(device)

    del features_reduced
    gc.collect()

    coreset_indices = []
    min_distances = torch.full((N,), float('inf'), device=device)

    # Random starting point
    idx = np.random.randint(N)
    coreset_indices.append(idx)

    features_norm_sq = (features_tensor ** 2).sum(dim=1, keepdim=True)

    with tqdm(total=n_samples-1, desc="Coreset sampling") as pbar:
        for i in range(n_samples - 1):
            curr_feat = features_tensor[idx:idx+1]
            curr_norm_sq = features_norm_sq[idx:idx+1]

            dot_product = torch.matmul(features_tensor, curr_feat.T)
            dist_sq = features_norm_sq + curr_norm_sq.T - 2 * dot_product
            distances = torch.sqrt(torch.clamp(dist_sq, min=0.0)).squeeze()

            min_distances = torch.minimum(min_distances, distances)

            idx = torch.argmax(min_distances).item()
            coreset_indices.append(idx)
            min_distances[idx] = 0

            del distances, curr_feat, dot_product, dist_sq
            if i % 100 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            pbar.update(1)

    del features_tensor, min_distances, features_norm_sq
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return np.array(coreset_indices)

# =========================
# Dataset
# =========================
class MVTecADDataset(Dataset):
    """
    MVTecAD Dataset
    For training: loads from {root}/train/good
    For testing: loads from {root}/test/{defect_type}
    """
    def __init__(self, root_dir: str, transform=None, is_train=True):
        self.root_path = Path(root_dir)
        self.transform = transform
        self.is_train = is_train

        self.images = []
        self.labels = []
        self.defect_types = []

        if is_train:
            # Training: load from train/good
            good_dir = self.root_path / "train" / "good"
            if good_dir.exists():
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
                    for img_path in good_dir.glob(ext):
                        self.images.append(img_path)
                        self.labels.append(0)  # good = 0
                        self.defect_types.append("good")
        else:
            # Testing: load from test/{defect_type}
            test_dir = self.root_path / "test"
            if test_dir.exists():
                for defect_dir in test_dir.iterdir():
                    if defect_dir.is_dir():
                        defect_name = defect_dir.name
                        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
                            for img_path in defect_dir.glob(ext):
                                self.images.append(img_path)
                                # good = 0, defect = 1
                                label = 0 if defect_name == "good" else 1
                                self.labels.append(label)
                                self.defect_types.append(defect_name)

        self.images = sorted(self.images)

        print(f"Loaded {len(self.images)} images ({'train' if is_train else 'test'})")
        if not is_train:
            unique_defects = set(self.defect_types)
            print(f"Defect types: {sorted(unique_defects)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        label = self.labels[idx]
        defect_type = self.defect_types[idx]

        return img, str(img_path), label, defect_type

# =========================
# Utility Functions
# =========================
def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.ipc_collect()

def print_memory_usage(label=""):
    try:
        import psutil
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        ram_gb = mem_info.rss / 1024**3
        print(f"[{label}] RAM: {ram_gb:.2f}GB", end="")

        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / 1024**3
            vram_reserved = torch.cuda.memory_reserved() / 1024**3
            print(f" | VRAM: {vram_gb:.2f}GB (reserved: {vram_reserved:.2f}GB)")
        else:
            print()
    except:
        pass

@torch.no_grad()
def find_knn_gpu_chunked(features: torch.Tensor, memory_bank: torch.Tensor, k: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Find k-nearest neighbors using GPU with smart chunking
    Returns distances and indices
    """
    N = features.shape[0]
    M = memory_bank.shape[0]
    device = features.device

    if torch.cuda.is_available():
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        allocated_vram_gb = torch.cuda.memory_allocated() / (1024**3)
        free_vram_gb = total_vram_gb - allocated_vram_gb

        memory_per_chunk_gb = (M * 4) / (1024**3)
        safe_chunk_size = max(100, int((free_vram_gb * 0.3) / memory_per_chunk_gb))
    else:
        safe_chunk_size = 1000

    all_distances = []
    all_indices = []

    memory_bank_norm_sq = (memory_bank ** 2).sum(dim=1, keepdim=True)

    for i in tqdm(range(0, N, safe_chunk_size), desc="  Finding KNN", leave=False):
        end_idx = min(i + safe_chunk_size, N)
        x_chunk = features[i:end_idx]

        x_norm_sq = (x_chunk ** 2).sum(dim=1, keepdim=True)
        xy = torch.matmul(x_chunk, memory_bank.T)
        dist_sq = x_norm_sq + memory_bank_norm_sq.T - 2 * xy
        distances_chunk = torch.sqrt(torch.clamp(dist_sq, min=0.0))

        topk_distances, topk_indices = torch.topk(distances_chunk, k=k, largest=False, dim=1)

        all_distances.append(topk_distances.cpu())
        all_indices.append(topk_indices.cpu())

        del x_chunk, x_norm_sq, xy, dist_sq, distances_chunk, topk_distances, topk_indices

        if i % (safe_chunk_size * 3) == 0:
            torch.cuda.empty_cache()

    distances = torch.cat(all_distances, dim=0).to(device)
    indices = torch.cat(all_indices, dim=0).to(device)

    del all_distances, all_indices, memory_bank_norm_sq
    torch.cuda.empty_cache()

    return distances, indices

def compute_anomaly_scores(features: torch.Tensor, memory_bank: torch.Tensor,
                          patch_shape: Tuple[int, int], n_neighbors: int) -> list:
    """Compute anomaly scores using GPU KNN with chunking"""

    distances, locations = find_knn_gpu_chunked(features, memory_bank, k=1)

    patch_scores = distances.squeeze()
    locations = locations.squeeze()

    del distances
    torch.cuda.empty_cache()

    H, W = patch_shape
    total_patches = patch_scores.shape[0]
    num_images = total_patches // (H * W)

    if num_images == 0:
        return [float(torch.max(patch_scores).item())]

    patch_scores = patch_scores.reshape(num_images, H * W)
    locations = locations.reshape(num_images, H * W)

    if n_neighbors == 1:
        image_scores = torch.max(patch_scores, dim=1)[0]
    else:
        image_scores = []
        features_reshaped = features.reshape(num_images, H * W, -1)

        for img_idx in range(num_images):
            img_patch_scores = patch_scores[img_idx]
            img_locations = locations[img_idx]
            img_features = features_reshaped[img_idx]

            max_patch_idx = torch.argmax(img_patch_scores)
            max_patch_score = img_patch_scores[max_patch_idx]
            max_patch_feature = img_features[max_patch_idx:max_patch_idx+1]

            nn_idx = img_locations[max_patch_idx]
            nn_sample = memory_bank[nn_idx:nn_idx+1]

            effective_neighbors = min(n_neighbors, memory_bank.shape[0])

            support_distances, support_indices = find_knn_gpu_chunked(nn_sample, memory_bank, k=effective_neighbors)
            support_features = memory_bank[support_indices.squeeze()]

            distances_to_supports, _ = find_knn_gpu_chunked(max_patch_feature, support_features, k=effective_neighbors)
            distances_to_supports = distances_to_supports.squeeze()

            weights = (1 - torch.softmax(distances_to_supports, dim=0))

            weighted_score = (weights[0] * max_patch_score).item()
            image_scores.append(weighted_score)

        image_scores = torch.tensor(image_scores, device=features.device)

    return image_scores.cpu().numpy().tolist()

def compute_threshold_from_ok_scores(ok_scores: list, percentile: float = 100.0, 
                                     margin_multiplier: float = 1.15) -> Tuple[float, str]:
    """
    Compute threshold based on OK samples distribution
    
    Args:
        ok_scores: List of anomaly scores from OK/good samples
        percentile: Percentile to use
                   - 100.0: use max OK score (most anomalous OK)
                   - <100: use percentile value (e.g., 99.0 = top 1% anomalous OK)
        margin_multiplier: Safety margin multiplier (only used when percentile < 100)
    
    Returns:
        threshold: Computed threshold value
        description: Description of threshold method
    """
    if len(ok_scores) == 0:
        raise ValueError("No OK scores provided for threshold computation")
    
    ok_scores_array = np.array(ok_scores)
    
    # Thống kê cơ bản
    mean_score = float(np.mean(ok_scores_array))
    std_score = float(np.std(ok_scores_array))
    min_score = float(np.min(ok_scores_array))
    max_score = float(np.max(ok_scores_array))
    
    print(f"\nOK Scores Statistics (n={len(ok_scores)}):")
    print(f"  Mean: {mean_score:.4f}")
    print(f"  Std:  {std_score:.4f}")
    print(f"  Min:  {min_score:.4f}")
    print(f"  Max:  {max_score:.4f}")
    
    # Tính threshold dựa trên percentile
    if percentile >= 100.0:
        # Trường hợp 100%: lấy max OK score
        threshold = max_score
        description = "MaxOK"
        
        print(f"\nThreshold Method: Max OK Score")
        print(f"  Threshold = max(OK scores) = {threshold:.4f}")
        print(f"  => Using the most anomalous OK sample as threshold")
        
    else:
        # Trường hợp < 100%: lấy percentile + margin
        base_threshold = float(np.percentile(ok_scores_array, percentile))
        threshold = base_threshold * margin_multiplier
        description = f"P{int(percentile)}xOK{margin_multiplier}"
        
        print(f"\nThreshold Method: Percentile {percentile}% of OK")
        print(f"  Base threshold (P{percentile}): {base_threshold:.4f}")
        print(f"  Margin multiplier: {margin_multiplier}x")
        print(f"  Final threshold: {threshold:.4f}")
        print(f"  => Top {100-percentile:.1f}% anomalous OK samples have score > base")
    
    return threshold, description

def split_dataset_indices(total_samples: int, val_ratio: float = 0.2, seed: int = 42):
    """Split dataset into train and validation indices"""
    val_size = int(total_samples * val_ratio)
    train_size = total_samples - val_size

    indices = list(range(total_samples))
    np.random.seed(seed)
    np.random.shuffle(indices)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    return train_indices, val_indices, train_size, val_size

def extract_features_batch(model: DINOv2FeatureExtractor, dataset: MVTecADDataset,
                          indices: list, device: torch.device, batch_size: int = 4) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Extract features from dataset in batches"""
    subset = Subset(dataset, indices)
    dataloader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    all_features = []
    patch_shape = None

    with torch.no_grad():
        for batch, _, _, _ in tqdm(dataloader, desc="Extracting features"):
            batch = batch.to(device)
            features, shape = model(batch)
            all_features.append(features.cpu().numpy())

            del batch, features
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if patch_shape is None:
                patch_shape = shape

    result = np.vstack(all_features)

    del all_features, dataloader, subset
    gc.collect()

    return result, patch_shape

def save_checkpoint(config: Config, coreset_features: np.ndarray, threshold: float,
                   patch_shape: Tuple[int, int], min_score: float, max_score: float):
    """Save memory bank and metadata"""
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Save memory bank
    np.savez(
        os.path.join(config.checkpoint_dir, "memory_bank.npz"),
        memory_bank=coreset_features.astype(np.float32),
        threshold=threshold,
        min_score=min_score,
        max_score=max_score,
        patch_shape=patch_shape,
        input_size=config.INPUT_SIZE,
        n_neighbors=config.N_NEIGHBORS,
        coreset_ratio=config.CORESET_SAMPLING_RATIO,
        feature_dim=coreset_features.shape[1],
        export_time=np.datetime64('now').astype(str)
    )

    # Save config
    config_dict = {
        'backbone': config.BACKBONE,
        'backbone_type': 'dinov2',
        'normalize_mean': [0.485, 0.456, 0.406],
        'normalize_std': [0.229, 0.224, 0.225],
        'layers': config.LAYERS,
        'percentile': config.PERCENTILE,
        'threshold_multiplier': config.THRESHOLD_MULTIPLIER,
        'category': config.CATEGORY,
        'input_size': config.INPUT_SIZE,
        'n_neighbors': config.N_NEIGHBORS,
        'coreset_ratio': config.CORESET_SAMPLING_RATIO,
        'version': 'dinov2_mvtecad_v1'
    }

    with open(os.path.join(config.checkpoint_dir, "config.pkl"), "wb") as f:
        pickle.dump(config_dict, f)

    print(f"Checkpoint saved to: {config.checkpoint_dir}")

# =========================
# Main Training Function
# =========================
def train():
    """Train PatchCore model on MVTecAD dataset"""
    config = Config()

    print("=" * 80)
    print(f"Training PatchCore with DINOv2")
    print(f"Category: {config.CATEGORY}")
    print(f"Backbone: {config.BACKBONE}")
    print(f"Input Size: {config.INPUT_SIZE}")
    print(f"Coreset Ratio: {config.CORESET_SAMPLING_RATIO}")
    print(f"N Neighbors: {config.N_NEIGHBORS}")
    print(f"Device: {config.DEVICE}")
    print("=" * 80)

    # Check paths
    if not os.path.exists(config.train_path):
        raise FileNotFoundError(f"Training path not found: {config.train_path}")

    print(f"\nDataset paths:")
    print(f"  Train: {config.train_path}")
    print(f"  Test: {config.test_path}")

    # Initialize model
    print("\nInitializing DINOv2 model...")
    model = DINOv2FeatureExtractor(config).to(config.DEVICE)
    model.eval()

    print_memory_usage("After model initialization")

    # Prepare transform
    transform = transforms.Compose([
        transforms.Resize((config.INPUT_SIZE, config.INPUT_SIZE),
                         interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Load training dataset
    print("\nLoading training dataset...")
    train_dataset = MVTecADDataset(
        root_dir=os.path.join(config.DATASET_PATH, config.CATEGORY),
        transform=transform,
        is_train=True
    )

    total_samples = len(train_dataset)
    if total_samples == 0:
        raise ValueError(f"No training images found in {config.train_path}")

    # Split into train and validation
    train_indices, val_indices, train_size, val_size = split_dataset_indices(total_samples)
    print(f"Training samples: {train_size}, Validation samples: {val_size}")

    # Extract training features
    print("\nExtracting training features...")
    all_features, patch_shape = extract_features_batch(
        model, train_dataset, train_indices, config.DEVICE, config.BATCH_SIZE
    )
    print(f"Training patches: {len(all_features)}, Feature dim: {all_features.shape[1]}, Patch shape: {patch_shape}")
    print_memory_usage("After feature extraction")

    # Apply coreset sampling
    print(f"\nApplying coreset sampling (ratio={config.CORESET_SAMPLING_RATIO})...")
    coreset_indices = greedy_coreset_sampling(
        all_features,
        config.CORESET_SAMPLING_RATIO,
        config.DEVICE
    )
    coreset_features = all_features[coreset_indices]
    print(f"Coreset size: {len(coreset_features)}")

    del all_features, coreset_indices
    gc.collect()
    print_memory_usage("After coreset sampling")

    # Compute threshold using validation set (OK samples only)
    print("\nComputing threshold from validation set (OK samples)...")
    memory_bank_tensor = torch.from_numpy(coreset_features.astype(np.float32)).to(config.DEVICE)

    val_features, _ = extract_features_batch(
        model, train_dataset, val_indices, config.DEVICE, config.BATCH_SIZE
    )
    val_features_tensor = torch.from_numpy(val_features.astype(np.float32)).to(config.DEVICE)

    del val_features
    gc.collect()

    validation_scores = compute_anomaly_scores(
        val_features_tensor, memory_bank_tensor, patch_shape, config.N_NEIGHBORS
    )

    # Tính threshold chỉ dựa trên validation OK scores
    threshold, threshold_mode = compute_threshold_from_ok_scores(
        validation_scores,
        percentile=config.PERCENTILE,
        margin_multiplier=config.THRESHOLD_MULTIPLIER
    )

    val_min = float(min(validation_scores))
    val_max = float(max(validation_scores))

    print(f"\nThreshold computed: {threshold:.4f} (mode: {threshold_mode})")
    print(f"Validation score range: [{val_min:.4f}, {val_max:.4f}]")

    # Save checkpoint
    print("\nSaving checkpoint...")
    save_checkpoint(config, coreset_features, threshold, patch_shape, val_min, val_max)

    # Save memory bank size before cleanup
    memory_bank_size = len(coreset_features)

    # Cleanup
    del memory_bank_tensor, val_features_tensor, coreset_features, validation_scores
    del train_dataset
    cleanup_memory()

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED!")
    print(f"Category: {config.CATEGORY}")
    print(f"Memory bank size: {memory_bank_size} patches")
    print(f"Threshold mode: {threshold_mode}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Saved to: {config.checkpoint_dir}")
    print_memory_usage("Final")
    print("=" * 80)

if __name__ == "__main__":
    train()