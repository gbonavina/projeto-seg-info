"""Handcrafted descriptors on a CASIA2 image and on its ELA image."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import _build_transform, collect_casia2_samples, load_image

# Same input the CNNs see: src.preprocessing eval transform at 224x224.
IMAGE_SIZE = 224
HSV_BINS = 8
LBP_P = 8
LBP_R = 1
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 3)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)

CACHE_VERSION = "cnn-input-224-v2"
N_JOBS = 8  # CPU cores used for extraction and the random forest
DEFAULT_CACHE = ROOT / "descriptors" / "cache" / "features.npz"

_VIEW_GROUPS = (
    ("stats", 6),
    ("hsv", HSV_BINS * 3),
    ("lbp", LBP_P + 2),
    ("glcm", len(GLCM_PROPS) * len(GLCM_DISTANCES)),
    ("hog", None),
)


def _hog_length(size: int = IMAGE_SIZE) -> int:
    cell_y, cell_x = HOG_PIXELS_PER_CELL
    block_y, block_x = HOG_CELLS_PER_BLOCK
    if size % cell_y != 0 or size % cell_x != 0:
        raise ValueError(f"image size {size} is not divisible by the HOG cell")
    n_blocks_y = size // cell_y - block_y + 1
    n_blocks_x = size // cell_x - block_x + 1
    return n_blocks_y * n_blocks_x * block_y * block_x * HOG_ORIENTATIONS


def _feature_groups() -> list[tuple[str, int, int]]:
    sizes = []
    for name, size in _VIEW_GROUPS:
        sizes.append((name, _hog_length() if size is None else size))
    groups: list[tuple[str, int, int]] = []
    offset = 0
    for view in ("rgb", "ela"):
        for name, size in sizes:
            groups.append((f"{view}_{name}", offset, offset + size))
            offset += size
    return groups


FEATURE_GROUPS = _feature_groups()
FEATURES_PER_VIEW = FEATURE_GROUPS[len(FEATURE_GROUPS) // 2][1]
N_FEATURES = FEATURE_GROUPS[-1][2]


_EVAL_TRANSFORM = _build_transform(IMAGE_SIZE, train=False)


def _prepare(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Apply the CNN eval transform (Resize + ToTensor) and return HWC rgb + gray."""
    rgb = _EVAL_TRANSFORM(image).permute(1, 2, 0).numpy().astype(np.float32)
    gray = rgb2gray(rgb).astype(np.float32)
    return rgb, gray


def _channel_stats(rgb: np.ndarray) -> np.ndarray:
    mean = rgb.mean(axis=(0, 1))
    std = rgb.std(axis=(0, 1))
    return np.concatenate([mean, std]).astype(np.float32)


def _hsv_hist(rgb: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(rgb)
    parts = [
        np.histogram(hsv[:, :, channel], bins=HSV_BINS, range=(0.0, 1.0))[0]
        for channel in range(3)
    ]
    hist = np.concatenate(parts).astype(np.float32)
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def _lbp_hist(gray_u8: np.ndarray) -> np.ndarray:
    codes = local_binary_pattern(gray_u8, P=LBP_P, R=LBP_R, method="uniform")
    hist = np.histogram(codes, bins=LBP_P + 2, range=(0, LBP_P + 2))[0].astype(np.float32)
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def _glcm_features(gray: np.ndarray) -> np.ndarray:
    quantized = np.clip(gray * GLCM_LEVELS, 0, GLCM_LEVELS - 1).astype(np.uint8)
    matrix = graycomatrix(
        quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    parts = []
    for prop in GLCM_PROPS:
        values = graycoprops(matrix, prop).mean(axis=1)
        parts.append(np.nan_to_num(values, nan=0.0))
    return np.concatenate(parts).astype(np.float32)


def _hog_features(gray: np.ndarray) -> np.ndarray:
    features = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True,
    )
    return np.asarray(features, dtype=np.float32)


def describe(image: Image.Image) -> np.ndarray:
    """Descriptors for one RGB image: stats, HSV, LBP, GLCM, HOG."""
    rgb, gray = _prepare(image)
    gray_u8 = np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)
    features = np.concatenate(
        [
            _channel_stats(rgb),
            _hsv_hist(rgb),
            _lbp_hist(gray_u8),
            _glcm_features(gray),
            _hog_features(gray),
        ]
    )
    if features.shape != (FEATURES_PER_VIEW,):
        raise RuntimeError(f"expected {FEATURES_PER_VIEW} features, got {features.shape[0]}")
    return features


def describe_sample(path: str | Path) -> np.ndarray:
    """RGB descriptors concatenated with the same descriptors on the ELA image."""
    path = Path(path)
    rgb = load_image(path, use_ela=False)
    ela = load_image(path, use_ela=True)
    return np.concatenate([describe(rgb), describe(ela)]).astype(np.float32)


def _cache_is_current(cache_path: Path, y: np.ndarray) -> bool:
    if not cache_path.is_file():
        return False
    with np.load(cache_path) as data:
        version = str(data["version"]) if "version" in data else ""
        cached_y = data["y"]
        return (
            version == CACHE_VERSION
            and data["X"].shape == (len(y), N_FEATURES)
            and cached_y.shape == y.shape
            and np.array_equal(cached_y, y)
        )


def _load_cache(cache_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(cache_path) as data:
        return np.array(data["X"], dtype=np.float32), np.array(data["y"], dtype=np.int64)


def build_feature_matrix(
    samples: Sequence[tuple[Path, int]] | None = None,
    cache_path: str | Path | None = None,
    n_jobs: int = N_JOBS,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract descriptors for CASIA2 samples and cache ``X`` (float32) and ``y``."""
    if samples is None:
        samples = collect_casia2_samples()
    samples = list(samples)
    cache_path = Path(cache_path) if cache_path is not None else DEFAULT_CACHE
    y = np.asarray([label for _path, label in samples], dtype=np.int64)

    if _cache_is_current(cache_path, y):
        return _load_cache(cache_path)

    paths = [str(path) for path, _label in samples]
    if n_jobs == 1 or len(paths) <= 1:
        vectors = [describe_sample(path) for path in tqdm(paths, desc="Extracting descriptors")]
    else:
        extracted = Parallel(n_jobs=n_jobs, prefer="processes", return_as="generator")(
            delayed(describe_sample)(path) for path in paths
        )
        vectors = list(tqdm(extracted, total=len(paths), desc="Extracting descriptors"))
    X = np.stack(vectors).astype(np.float32)
    if X.shape != (len(samples), N_FEATURES):
        raise RuntimeError(f"expected feature matrix {(len(samples), N_FEATURES)}, got {X.shape}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y, version=np.array(CACHE_VERSION))
    return X, y


if __name__ == "__main__":
    features, labels = build_feature_matrix()
    print(features.shape, labels.shape)
