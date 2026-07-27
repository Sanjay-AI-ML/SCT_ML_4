"""Feature extraction for the classical baselines.

Two transformers are provided, both implementing the scikit-learn estimator API
so they can be dropped straight into a :class:`~sklearn.pipeline.Pipeline`:

``HOGTransformer``
    Histogram of Oriented Gradients -- a shape descriptor built from local
    gradient orientations. On a normalised hand silhouette it encodes finger
    configuration while being largely insensitive to small translations.

``FlattenTransformer``
    Raw pixel vectors, used by the PCA + RandomForest baseline that this
    project keeps around as the documented "what not to do" reference point.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin

from .config import Config


def _as_images(X: np.ndarray) -> np.ndarray:
    """Accept ``(n, h, w)``, ``(n, h, w, 1)`` or flat ``(n, h*w)`` input."""
    X = np.asarray(X)
    if X.ndim == 4 and X.shape[-1] == 1:
        return X[..., 0]
    if X.ndim == 3:
        return X
    if X.ndim == 2:
        side = int(round(np.sqrt(X.shape[1])))
        if side * side != X.shape[1]:
            raise ValueError(f"cannot reshape {X.shape} into square images")
        return X.reshape(-1, side, side)
    raise ValueError(f"unsupported input shape {X.shape}")


class FlattenTransformer(BaseEstimator, TransformerMixin):
    """Flatten images to ``float32`` vectors scaled to ``[0, 1]``."""

    def fit(self, X, y=None):  # noqa: D102 - sklearn API
        return self

    def transform(self, X) -> np.ndarray:  # noqa: D102 - sklearn API
        images = _as_images(X)
        return (images.reshape(len(images), -1).astype(np.float32)) / 255.0


class HOGTransformer(BaseEstimator, TransformerMixin):
    """Histogram of Oriented Gradients descriptor.

    Parameters
    ----------
    orientations:
        Number of gradient orientation bins.
    pixels_per_cell, cells_per_block:
        HOG cell/block geometry, in pixels and cells respectively.
    block_norm:
        Block normalisation scheme; ``L2-Hys`` is the standard choice.
    n_jobs:
        Passed to :class:`joblib.Parallel`. ``1`` disables parallelism, which
        is preferable when this transformer is already inside a parallel CV.
    """

    def __init__(
        self,
        orientations: int = 9,
        pixels_per_cell: Tuple[int, int] = (8, 8),
        cells_per_block: Tuple[int, int] = (2, 2),
        block_norm: str = "L2-Hys",
        n_jobs: int = 1,
    ) -> None:
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.block_norm = block_norm
        self.n_jobs = n_jobs

    def fit(self, X, y=None):  # noqa: D102 - sklearn API
        return self

    def _descriptor(self, image: np.ndarray) -> np.ndarray:
        return hog(
            image,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm=self.block_norm,
            feature_vector=True,
        ).astype(np.float32)

    def transform(self, X) -> np.ndarray:  # noqa: D102 - sklearn API
        images = _as_images(X).astype(np.float32) / 255.0
        if self.n_jobs == 1:
            descriptors = [self._descriptor(img) for img in images]
        else:
            descriptors = Parallel(n_jobs=self.n_jobs)(
                delayed(self._descriptor)(img) for img in images
            )
        return np.stack(descriptors)


def hog_transformer_from_config(cfg: Config, n_jobs: int = 1) -> HOGTransformer:
    """Build a :class:`HOGTransformer` from the project configuration."""
    return HOGTransformer(
        orientations=cfg.hog_orientations,
        pixels_per_cell=tuple(cfg.hog_pixels_per_cell),
        cells_per_block=tuple(cfg.hog_cells_per_block),
        n_jobs=n_jobs,
    )


__all__ = ["FlattenTransformer", "HOGTransformer", "hog_transformer_from_config"]
