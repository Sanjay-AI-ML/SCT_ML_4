"""Hand segmentation and normalisation.

Why this module exists
----------------------
A first pass at this task fed raw downscaled pixels into PCA + RandomForest and
scored ~100% on a random split but ~45% on held-out subjects. The reason is
that raw frames carry a strong *subject signature*: near-infrared exposure,
background brightness, arm position and framing all differ per recording
session, and a high-capacity model happily memorises those instead of the hand
shape.

The fix implemented here removes that signature before any model sees the data:

1. Gaussian blur to suppress sensor noise.
2. **Otsu thresholding** -- a global, per-image threshold chosen automatically,
   so absolute brightness no longer matters.
3. Morphological open + close to drop speckles and fill holes.
4. Largest connected component -> the hand; everything else is discarded.
5. Tight bounding box, padded and squared, then resized to a fixed size, which
   normalises hand scale and position within the frame.
6. Optionally reduce to a **binary silhouette**, which discards illumination
   entirely and keeps only shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import Config, get_logger

LOGGER = get_logger(__name__)

#: Returned when a frame cannot be read or no hand-like component is found.
SegmentationFailure = None


class PreprocessingError(RuntimeError):
    """Raised when an image cannot be read from disk."""


# --------------------------------------------------------------------------- #
# Core segmentation
# --------------------------------------------------------------------------- #


def read_grayscale(path: str | Path) -> np.ndarray:
    """Read an image as ``uint8`` greyscale.

    Uses ``np.fromfile`` + ``cv2.imdecode`` rather than ``cv2.imread`` so that
    non-ASCII paths work on Windows.
    """
    path = Path(path)
    buffer = np.fromfile(str(path), dtype=np.uint8)
    if buffer.size == 0:
        raise PreprocessingError(f"Empty or unreadable file: {path}")
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise PreprocessingError(f"Not a decodable image: {path}")
    return image


def otsu_mask(image: np.ndarray, cfg: Config) -> np.ndarray:
    """Binary hand mask via Otsu thresholding + morphological cleanup.

    The polarity (hand bright vs hand dark) is decided automatically by keeping
    whichever side of the threshold occupies less than half the frame, which
    holds for LeapGestRecog and for typical webcam captures alike.

    Returns
    -------
    numpy.ndarray
        ``uint8`` array of the same shape as ``image``, values in {0, 255}.
    """
    kernel_size = cfg.blur_kernel
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Auto-polarity: the hand should be the minority region.
    if float(mask.mean()) > 127.5:
        mask = cv2.bitwise_not(mask)

    k = max(3, cfg.morph_kernel | 1)  # force odd, minimum 3
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element, iterations=2)
    return mask


def largest_component(mask: np.ndarray, cfg: Config) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box ``(x, y, w, h)`` of the largest foreground blob.

    Returns ``None`` when nothing exceeds
    :attr:`~src.config.Config.min_component_area_ratio` of the frame, which is
    the signal to fall back to the uncropped frame.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:  # background only
        return None

    # Label 0 is background; pick the largest of the rest.
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    area = int(stats[best, cv2.CC_STAT_AREA])

    frame_area = mask.shape[0] * mask.shape[1]
    if area < cfg.min_component_area_ratio * frame_area:
        return None

    # Drop every other blob so the silhouette contains the hand alone.
    mask[:] = np.where(labels == best, 255, 0).astype(np.uint8)

    x = int(stats[best, cv2.CC_STAT_LEFT])
    y = int(stats[best, cv2.CC_STAT_TOP])
    w = int(stats[best, cv2.CC_STAT_WIDTH])
    h = int(stats[best, cv2.CC_STAT_HEIGHT])
    return x, y, w, h


def _pad_box(
    box: Tuple[int, int, int, int], shape: Tuple[int, int], padding: float
) -> Tuple[int, int, int, int]:
    """Grow a bounding box by ``padding`` on each side, clipped to the image."""
    x, y, w, h = box
    height, width = shape
    dx = int(round(w * padding))
    dy = int(round(h * padding))
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(width, x + w + dx)
    y1 = min(height, y + h + dy)
    return x0, y0, x1 - x0, y1 - y0


def _square_pad(patch: np.ndarray) -> np.ndarray:
    """Zero-pad a patch to a square, preserving aspect ratio (no stretching)."""
    h, w = patch.shape[:2]
    if h == w:
        return patch
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(
        patch, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
    )


def segment_hand(image: np.ndarray, cfg: Config) -> Tuple[np.ndarray, bool]:
    """Full segmentation pipeline for one greyscale frame.

    Returns
    -------
    (patch, found)
        ``patch`` is a square ``uint8`` image of side
        :attr:`~src.config.Config.image_size`. ``found`` is ``False`` when
        segmentation fell back to the whole frame, which callers can use to
        report a failure rate.
    """
    mask = otsu_mask(image, cfg)
    box = largest_component(mask, cfg)
    found = box is not None

    if box is None:
        # Fall back to the full frame rather than dropping the sample.
        box = (0, 0, image.shape[1], image.shape[0])
    else:
        box = _pad_box(box, image.shape[:2], cfg.bbox_padding)

    x, y, w, h = box
    gray_patch = image[y : y + h, x : x + w]
    mask_patch = mask[y : y + h, x : x + w]

    if cfg.representation == "silhouette":
        patch = mask_patch
    elif cfg.representation == "masked":
        patch = cv2.bitwise_and(gray_patch, gray_patch, mask=mask_patch)
    else:  # "gray"
        patch = gray_patch

    patch = _square_pad(patch)
    size = cfg.image_size
    interpolation = cv2.INTER_AREA if patch.shape[0] > size else cv2.INTER_LINEAR
    patch = cv2.resize(patch, (size, size), interpolation=interpolation)
    return np.ascontiguousarray(patch, dtype=np.uint8), found


def preprocess_path(path: str | Path, cfg: Config) -> Tuple[np.ndarray, bool]:
    """Read one file and return its normalised hand patch."""
    return segment_hand(read_grayscale(path), cfg)


def preprocess_stages(path: str | Path, cfg: Config) -> dict:
    """Return every intermediate stage for one frame (used by the figures)."""
    image = read_grayscale(path)
    blurred = cv2.GaussianBlur(image, (cfg.blur_kernel, cfg.blur_kernel), 0)
    mask = otsu_mask(image, cfg)
    box = largest_component(mask.copy(), cfg)
    patch, found = segment_hand(image, cfg)
    return {
        "original": image,
        "blurred": blurred,
        "mask": mask,
        "bbox": box,
        "patch": patch,
        "found": found,
    }


# --------------------------------------------------------------------------- #
# Dataset construction
# --------------------------------------------------------------------------- #


def build_dataset(
    frame: pd.DataFrame,
    cfg: Config,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess every indexed frame into arrays, with an on-disk cache.

    Parameters
    ----------
    frame:
        Index produced by :func:`src.data_loader.build_index`.
    cfg:
        Active configuration; :attr:`~src.config.Config.cache_key` determines
        the cache filename, so changing any preprocessing option invalidates it.
    use_cache:
        Read from / write to ``outputs/cache``.

    Returns
    -------
    (X, y, subjects)
        ``X`` -- ``uint8`` array ``(n_samples, image_size, image_size)``
        ``y`` -- ``int16`` class ids
        ``subjects`` -- ``<U2`` subject ids, the grouping variable for CV
    """
    cfg.ensure_dirs()
    cache_path = cfg.cache_path

    if use_cache and cache_path.is_file():
        LOGGER.info("Loading cached features from %s", cache_path.name)
        with np.load(cache_path, allow_pickle=False) as data:
            cached = (data["X"], data["y"], data["subjects"])
        if len(cached[0]) == len(frame):
            return cached
        LOGGER.warning(
            "Cache holds %d samples but the index has %d -- rebuilding",
            len(cached[0]),
            len(frame),
        )

    paths = frame["path"].tolist()
    LOGGER.info(
        "Preprocessing %d frames (representation=%s, size=%d)",
        len(paths),
        cfg.representation,
        cfg.image_size,
    )

    results = Parallel(n_jobs=cfg.n_jobs, verbose=5 if cfg.verbose else 0)(
        delayed(preprocess_path)(path, cfg) for path in paths
    )

    X = np.stack([patch for patch, _ in results]).astype(np.uint8)
    found = np.array([ok for _, ok in results], dtype=bool)
    y = frame["label"].to_numpy(dtype=np.int16)
    subjects = frame["subject"].to_numpy(dtype="<U2")

    failure_rate = 1.0 - found.mean()
    LOGGER.info(
        "Segmentation succeeded on %.2f%% of frames (%d fell back to full frame)",
        100.0 * found.mean(),
        int((~found).sum()),
    )
    if failure_rate > 0.05:
        LOGGER.warning(
            "Segmentation failed on %.1f%% of frames -- inspect "
            "outputs/figures/preprocessing_stages.png",
            100.0 * failure_rate,
        )

    if use_cache:
        np.savez_compressed(cache_path, X=X, y=y, subjects=subjects, found=found)
        LOGGER.info("Cached features -> %s", cache_path.name)

    return X, y, subjects


def as_image_batch(X: np.ndarray) -> np.ndarray:
    """Normalise any accepted image input to ``(n_samples, h, w)``.

    Handles a single ``(h, w)`` image, a ``(n, h, w)`` stack and a channel-last
    ``(n, h, w, 1)`` tensor. Using this instead of :func:`numpy.squeeze` matters
    for batches of size one, where ``squeeze`` would collapse the batch axis.
    """
    X = np.asarray(X)
    if X.ndim == 2:
        return X[np.newaxis, ...]
    if X.ndim == 4 and X.shape[-1] == 1:
        return X[..., 0]
    if X.ndim == 3:
        return X
    raise ValueError(f"expected (h,w), (n,h,w) or (n,h,w,1); got {X.shape}")


def to_float(X: np.ndarray) -> np.ndarray:
    """Scale ``uint8`` images to ``float32`` in ``[0, 1]``."""
    return X.astype(np.float32) / 255.0


def flatten(X: np.ndarray) -> np.ndarray:
    """Flatten ``(n, h, w)`` images to ``(n, h*w)`` float32 vectors."""
    return to_float(X).reshape(len(X), -1)


def add_channel(X: np.ndarray) -> np.ndarray:
    """Shape images as ``(n, h, w, 1)`` float32 for Keras."""
    return to_float(as_image_batch(X))[..., np.newaxis]


__all__ = [
    "PreprocessingError",
    "read_grayscale",
    "otsu_mask",
    "largest_component",
    "segment_hand",
    "preprocess_path",
    "preprocess_stages",
    "build_dataset",
    "as_image_batch",
    "to_float",
    "flatten",
    "add_channel",
]
