"""Model definitions: one CNN and two classical baselines.

All three expose the same minimal interface -- ``fit``, ``predict``,
``predict_proba``, ``save``, ``load`` -- so that :mod:`src.train` and
:mod:`src.evaluate` never need to branch on model type.

Registry
--------
``cnn``
    Small VGG-style convolutional network on 64x64 hand crops, with on-graph
    augmentation. The reference model.
``hog_svm``
    HOG descriptor -> standardisation -> linear SVM. Fast, strong, and a good
    sanity check that the segmentation is doing its job.
``pca_rf``
    Flattened pixels -> PCA -> RandomForest. Kept deliberately: this is the
    pipeline that scored ~100% on a random split and ~45% across subjects, and
    it is reported alongside the others to make the leakage lesson concrete.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import GESTURE_CLASSES, Config, get_logger
from .features import FlattenTransformer, hog_transformer_from_config

LOGGER = get_logger(__name__)

MODEL_REGISTRY: Tuple[str, ...] = ("cnn", "hog_svm", "pca_rf")

MODEL_DESCRIPTIONS: Dict[str, str] = {
    "cnn": "CNN on 64x64 hand crops (4 conv blocks, BN, dropout, augmentation)",
    "hog_svm": "HOG descriptor + StandardScaler + LinearSVC",
    "pca_rf": "Flattened pixels + PCA(150 components) + RandomForest",
}


# --------------------------------------------------------------------------- #
# Classical pipelines
# --------------------------------------------------------------------------- #


class SklearnModel:
    """Thin adapter giving a scikit-learn pipeline the project's model API."""

    def __init__(self, name: str, pipeline: Pipeline) -> None:
        self.name = name
        self.pipeline = pipeline
        self.history: Dict[str, list] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, validation_data=None) -> "SklearnModel":
        """Fit the pipeline. ``validation_data`` is accepted and ignored."""
        self.pipeline.fit(X, y)
        pca = self.pipeline.named_steps.get("pca")
        if pca is not None:
            LOGGER.info(
                "[%s] PCA kept %d components explaining %.1f%% of the variance",
                self.name,
                pca.n_components_,
                100.0 * float(pca.explained_variance_ratio_.sum()),
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.pipeline.predict(X))

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Class probabilities, or ``None`` for estimators without them."""
        final = self.pipeline[-1]
        if hasattr(final, "predict_proba"):
            return np.asarray(self.pipeline.predict_proba(X))
        if hasattr(final, "decision_function"):
            scores = np.asarray(self.pipeline.decision_function(X))
            scores = scores - scores.max(axis=1, keepdims=True)
            exp = np.exp(scores)
            return exp / exp.sum(axis=1, keepdims=True)
        return None

    def save(self, path: Path) -> Path:
        path = Path(path).with_suffix(".joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        return path

    @classmethod
    def load(cls, path: Path, name: str = "sklearn") -> "SklearnModel":
        return cls(name, joblib.load(Path(path)))


def build_hog_svm(cfg: Config) -> SklearnModel:
    """HOG -> StandardScaler -> LinearSVC."""
    pipeline = Pipeline(
        steps=[
            ("hog", hog_transformer_from_config(cfg, n_jobs=cfg.n_jobs)),
            ("scaler", StandardScaler()),
            (
                "svm",
                LinearSVC(
                    C=1.0,
                    dual="auto",
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=cfg.random_seed,
                ),
            ),
        ]
    )
    return SklearnModel("hog_svm", pipeline)


def build_pca_rf(cfg: Config) -> SklearnModel:
    """Flattened pixels -> PCA -> RandomForest (the leakage-prone baseline)."""
    pipeline = Pipeline(
        steps=[
            ("flatten", FlattenTransformer()),
            (
                "pca",
                PCA(
                    n_components=cfg.pca_components,
                    svd_solver="randomized",
                    random_state=cfg.random_seed,
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=cfg.rf_n_estimators,
                    max_depth=None,
                    min_samples_leaf=1,
                    class_weight="balanced_subsample",
                    n_jobs=cfg.n_jobs,
                    random_state=cfg.random_seed,
                ),
            ),
        ]
    )
    return SklearnModel("pca_rf", pipeline)


# --------------------------------------------------------------------------- #
# CNN
# --------------------------------------------------------------------------- #


class CNNModel:
    """VGG-style CNN with on-graph augmentation.

    TensorFlow is imported lazily so that the classical pipelines remain usable
    in environments without a deep learning stack.
    """

    def __init__(self, cfg: Config, n_classes: int = len(GESTURE_CLASSES)) -> None:
        self.cfg = cfg
        self.name = "cnn"
        self.n_classes = n_classes
        self.model = None  # type: ignore[assignment]
        self.history: Dict[str, list] | None = None

    # -- construction ----------------------------------------------------- #
    @staticmethod
    def _tf():
        try:
            import tensorflow as tf
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "TensorFlow is required for the CNN model. Install it with "
                "`pip install tensorflow`, or run with `--models hog_svm pca_rf`."
            ) from exc
        return tf

    def _augmentation(self):
        tf = self._tf()
        layers = tf.keras.layers
        cfg = self.cfg
        blocks = [
            layers.RandomRotation(cfg.aug_rotation_deg / 360.0, fill_mode="constant"),
            layers.RandomTranslation(
                cfg.aug_shift, cfg.aug_shift, fill_mode="constant"
            ),
            layers.RandomZoom(cfg.aug_zoom, cfg.aug_zoom, fill_mode="constant"),
        ]
        if cfg.aug_horizontal_flip:
            blocks.insert(0, layers.RandomFlip("horizontal"))
        return tf.keras.Sequential(blocks, name="augmentation")

    def build(self, input_shape: Tuple[int, int, int]) -> Any:
        """Create and compile the Keras model."""
        tf = self._tf()
        layers = tf.keras.layers
        cfg = self.cfg

        def conv_block(x, filters: int, n_convs: int = 2):
            for _ in range(n_convs):
                x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D(2)(x)
            return layers.Dropout(cfg.cnn_dropout * 0.5)(x)

        inputs = layers.Input(shape=input_shape, name="image")
        x = self._augmentation()(inputs)
        x = conv_block(x, 32)
        x = conv_block(x, 64)
        x = conv_block(x, 128)
        x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(cfg.cnn_dropout)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(cfg.cnn_dropout)(x)
        outputs = layers.Dense(self.n_classes, activation="softmax", name="gesture")(x)

        model = tf.keras.Model(inputs, outputs, name="gesture_cnn")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.cnn_learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model = model
        return model

    # -- training --------------------------------------------------------- #
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "CNNModel":
        """Train on ``uint8`` images shaped ``(n, h, w)`` or ``(n, h, w, 1)``."""
        tf = self._tf()
        from .preprocessing import add_channel

        X_train = add_channel(X)
        if self.model is None:
            self.build(X_train.shape[1:])

        val = None
        callbacks = []
        monitor = "loss"
        if validation_data is not None:
            X_val, y_val = validation_data
            val = (add_channel(X_val), np.asarray(y_val))
            monitor = "val_loss"

        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                patience=self.cfg.early_stopping_patience,
                restore_best_weights=True,
                verbose=1 if self.cfg.verbose else 0,
            )
        )
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=max(2, self.cfg.early_stopping_patience // 2),
                min_lr=1e-6,
                verbose=1 if self.cfg.verbose else 0,
            )
        )

        history = self.model.fit(
            X_train,
            np.asarray(y),
            validation_data=val,
            epochs=self.cfg.cnn_epochs,
            batch_size=self.cfg.cnn_batch_size,
            callbacks=callbacks,
            verbose=1 if self.cfg.verbose else 2,
            shuffle=True,
        )
        self.history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        return self

    # -- inference -------------------------------------------------------- #
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from .preprocessing import add_channel

        if self.model is None:
            raise RuntimeError("CNNModel.predict called before fit/load")
        return np.asarray(
            self.model.predict(
                add_channel(X),
                batch_size=self.cfg.cnn_batch_size,
                verbose=0,
            )
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # -- persistence ------------------------------------------------------ #
    def save(self, path: Path) -> Path:
        path = Path(path).with_suffix(".keras")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        if self.history:
            path.with_suffix(".history.json").write_text(
                json.dumps(self.history, indent=2), encoding="utf-8"
            )
        return path

    @classmethod
    def load(cls, path: Path, cfg: Config) -> "CNNModel":
        tf = cls._tf()
        instance = cls(cfg)
        instance.model = tf.keras.models.load_model(Path(path))
        history_path = Path(path).with_suffix(".history.json")
        if history_path.is_file():
            instance.history = json.loads(history_path.read_text(encoding="utf-8"))
        return instance

    def summary(self) -> str:
        lines: list[str] = []
        if self.model is not None:
            self.model.summary(print_fn=lines.append)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def build_model(name: str, cfg: Config, n_classes: int = len(GESTURE_CLASSES)):
    """Instantiate a model by registry name."""
    if name == "cnn":
        return CNNModel(cfg, n_classes=n_classes)
    if name == "hog_svm":
        return build_hog_svm(cfg)
    if name == "pca_rf":
        return build_pca_rf(cfg)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_REGISTRY}")


def load_model(name: str, path: Path, cfg: Config):
    """Load a previously saved model by registry name."""
    if name == "cnn":
        return CNNModel.load(path, cfg)
    return SklearnModel.load(path, name)


__all__ = [
    "MODEL_REGISTRY",
    "MODEL_DESCRIPTIONS",
    "SklearnModel",
    "CNNModel",
    "build_model",
    "build_hog_svm",
    "build_pca_rf",
    "load_model",
]
