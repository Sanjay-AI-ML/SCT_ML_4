"""Central configuration for the hand gesture recognition project.

Every tunable lives here so that scripts, the notebook and the tests all read
from a single source of truth. Values can be overridden per-run from the CLI
(see ``src/train.py``) without editing this file.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

#: Repository root (the directory that contains ``src/``).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

#: Canonical gesture label order. Index in this list == integer class id.
GESTURE_CLASSES: Tuple[str, ...] = (
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down",
)

#: Human readable names used in figures, reports and the demo page.
GESTURE_DISPLAY_NAMES: Dict[str, str] = {
    "01_palm": "Palm",
    "02_l": "L",
    "03_fist": "Fist",
    "04_fist_moved": "Fist (moved)",
    "05_thumb": "Thumb",
    "06_index": "Index",
    "07_ok": "OK",
    "08_palm_moved": "Palm (moved)",
    "09_c": "C",
    "10_down": "Down",
}

#: All ten recording subjects in LeapGestRecog.
ALL_SUBJECTS: Tuple[str, ...] = tuple(f"{i:02d}" for i in range(10))


# --------------------------------------------------------------------------- #
# Configuration object
# --------------------------------------------------------------------------- #


@dataclass
class Config:
    """Runtime configuration.

    Notes
    -----
    The defaults encode the central lesson of this project: the dataset is
    *grouped* by subject, so a random train/test split leaks subject identity
    and produces a wildly optimistic score. Evaluation therefore defaults to
    holding out entire subjects (:attr:`holdout_subjects`) and to grouped
    cross-validation (:attr:`n_cv_folds`).
    """

    # -- Filesystem ------------------------------------------------------- #
    project_root: Path = PROJECT_ROOT
    archive_path: Path = PROJECT_ROOT / "archive.zip"
    data_dir: Path = PROJECT_ROOT / "data"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    # -- Preprocessing ---------------------------------------------------- #
    #: Output side length of the square hand crop, in pixels.
    image_size: int = 64
    #: Gaussian blur kernel applied before Otsu thresholding (must be odd).
    blur_kernel: int = 5
    #: Kernel size for the morphological open/close that cleans the mask.
    morph_kernel: int = 5
    #: Fractional padding added around the detected hand bounding box.
    bbox_padding: float = 0.12
    #: Reject connected components smaller than this fraction of the frame.
    min_component_area_ratio: float = 0.005
    #: Image representation fed to the models.
    #:   ``silhouette`` -- binary hand mask (illumination invariant, default)
    #:   ``masked``     -- greyscale hand, background zeroed
    #:   ``gray``       -- raw greyscale crop (keeps subject-specific lighting)
    representation: str = "silhouette"

    # -- Data ------------------------------------------------------------- #
    #: Optional cap on images per (subject, gesture) pair; ``None`` = all 200.
    max_images_per_class: int | None = None
    #: Subjects held out from every training run for the headline score.
    holdout_subjects: Tuple[str, ...] = ("08", "09")
    #: Number of grouped CV folds (10 subjects / 5 folds = 2 subjects per fold).
    n_cv_folds: int = 5

    # -- Models ----------------------------------------------------------- #
    #: Which pipelines to run: any of ``cnn``, ``hog_svm``, ``pca_rf``.
    models: List[str] = field(default_factory=lambda: ["cnn", "hog_svm", "pca_rf"])
    #: Component budget for PCA in the ``pca_rf`` baseline. A fixed budget with
    #: the randomized solver is used rather than a variance target, because a
    #: variance target forces a full SVD of a 16000x4096 matrix -- minutes of
    #: compute and gigabytes of RAM for no benefit. The variance actually
    #: retained is logged at fit time.
    pca_components: int = 150
    #: Trees in the RandomForest baseline.
    rf_n_estimators: int = 300
    #: HOG descriptor parameters (scikit-image ``hog``).
    hog_orientations: int = 9
    hog_pixels_per_cell: Tuple[int, int] = (8, 8)
    hog_cells_per_block: Tuple[int, int] = (2, 2)

    # -- CNN -------------------------------------------------------------- #
    cnn_epochs: int = 30
    cnn_batch_size: int = 64
    cnn_learning_rate: float = 1e-3
    cnn_dropout: float = 0.3
    #: Fraction of the *training subjects* used for validation (still grouped).
    cnn_val_fraction: float = 0.2
    #: Augmentation ranges. Horizontal flip is enabled because the dataset
    #: contains a single hand and mirroring is a plausible real-world variation.
    aug_rotation_deg: float = 12.0
    aug_shift: float = 0.10
    aug_zoom: float = 0.10
    aug_horizontal_flip: bool = True
    early_stopping_patience: int = 6

    # -- Misc ------------------------------------------------------------- #
    random_seed: int = 42
    n_jobs: int = -1
    verbose: bool = True

    # -- Derived paths ---------------------------------------------------- #
    @property
    def raw_dir(self) -> Path:
        """Directory into which ``archive.zip`` is extracted."""
        return self.data_dir / "raw"

    @property
    def cache_dir(self) -> Path:
        return self.outputs_dir / "cache"

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures"

    @property
    def models_dir(self) -> Path:
        return self.outputs_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.outputs_dir / "reports"

    @property
    def train_subjects(self) -> Tuple[str, ...]:
        """Subjects not in :attr:`holdout_subjects`."""
        return tuple(s for s in ALL_SUBJECTS if s not in self.holdout_subjects)

    @property
    def cache_key(self) -> str:
        """Identifies a preprocessing configuration, used as a cache filename."""
        cap = self.max_images_per_class or "all"
        return (
            f"leapgest_{self.representation}_{self.image_size}px"
            f"_pad{self.bbox_padding:g}_n{cap}"
        )

    @property
    def cache_path(self) -> Path:
        return self.cache_dir / f"{self.cache_key}.npz"

    # -- Helpers ---------------------------------------------------------- #
    def ensure_dirs(self) -> None:
        """Create every output directory this project writes to."""
        for path in (
            self.data_dir,
            self.raw_dir,
            self.outputs_dir,
            self.cache_dir,
            self.figures_dir,
            self.models_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, object]:
        """JSON-serialisable view of the configuration."""
        out: Dict[str, object] = {}
        for key, value in asdict(self).items():
            out[key] = str(value) if isinstance(value, Path) else value
        return out

    def validate(self) -> None:
        """Fail fast on configurations that cannot possibly work."""
        if self.representation not in {"silhouette", "masked", "gray"}:
            raise ValueError(
                f"representation must be silhouette|masked|gray, got {self.representation!r}"
            )
        if self.blur_kernel % 2 == 0 or self.blur_kernel < 1:
            raise ValueError("blur_kernel must be a positive odd integer")
        if self.image_size < 16:
            raise ValueError("image_size must be at least 16")
        unknown = set(self.holdout_subjects) - set(ALL_SUBJECTS)
        if unknown:
            raise ValueError(f"unknown holdout subjects: {sorted(unknown)}")
        if len(self.holdout_subjects) >= len(ALL_SUBJECTS):
            raise ValueError("at least one subject must remain for training")
        if not 2 <= self.n_cv_folds <= len(self.train_subjects):
            raise ValueError(
                f"n_cv_folds must be between 2 and {len(self.train_subjects)}"
            )
        known_models = {"cnn", "hog_svm", "pca_rf"}
        unknown_models = set(self.models) - known_models
        if unknown_models:
            raise ValueError(f"unknown models: {sorted(unknown_models)}")


#: Importable default configuration.
CFG = Config()


# --------------------------------------------------------------------------- #
# Reproducibility & logging
# --------------------------------------------------------------------------- #


def set_seed(seed: int = CFG.random_seed) -> None:
    """Seed every RNG that influences this project.

    TensorFlow is seeded only if it is already importable, so the classical
    pipelines remain usable without a deep learning install.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # pragma: no cover - depends on optional dependency
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:  # noqa: BLE001 - TF is genuinely optional
        pass


def get_logger(name: str = "gesture", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger, safe to call repeatedly."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger


def display_name(gesture: str) -> str:
    """Map a raw folder name (``01_palm``) to a display name (``Palm``)."""
    return GESTURE_DISPLAY_NAMES.get(gesture, gesture)


DISPLAY_LABELS: Tuple[str, ...] = tuple(display_name(g) for g in GESTURE_CLASSES)
