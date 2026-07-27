"""Metrics, reports and figures.

Everything that turns predictions into something a human can read lives here,
so that :mod:`src.train` stays a thin orchestration layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe; must precede pyplot

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from .config import DISPLAY_LABELS, GESTURE_CLASSES, Config, display_name, get_logger

LOGGER = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = "viridis"
FIG_DPI = 150


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Headline classification metrics.

    ``balanced_accuracy`` and ``macro_f1`` are reported alongside plain accuracy
    because a model can look good on accuracy while ignoring a minority gesture.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "n_samples": int(len(y_true)),
    }


def per_class_report(y_true: Sequence[int], y_pred: Sequence[int]) -> pd.DataFrame:
    """Precision / recall / F1 per gesture, as a dataframe."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(GESTURE_CLASSES))),
        target_names=list(DISPLAY_LABELS),
        output_dict=True,
        zero_division=0,
    )
    frame = pd.DataFrame(report).T
    frame.index.name = "class"
    return frame.round(4)


def per_subject_accuracy(
    y_true: Sequence[int], y_pred: Sequence[int], subjects: Sequence[str]
) -> pd.DataFrame:
    """Accuracy broken down by recording subject.

    The spread across subjects is the honest measure of generalisation: a large
    variance means the model is still leaning on session-specific cues.
    """
    frame = pd.DataFrame(
        {"subject": np.asarray(subjects), "y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}
    )
    frame["correct"] = frame["y_true"] == frame["y_pred"]
    out = (
        frame.groupby("subject")["correct"]
        .agg(accuracy="mean", n_samples="size")
        .reset_index()
    )
    out["accuracy"] = out["accuracy"].round(4)
    return out.sort_values("subject", ignore_index=True)


def summarise_cv(fold_metrics: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Mean and standard deviation across cross-validation folds."""
    frame = pd.DataFrame(list(fold_metrics))
    summary: Dict[str, float] = {}
    ignored = {"n_samples", "fold"}
    for column in frame.columns:
        if column in ignored or not np.issubdtype(frame[column].dtype, np.number):
            continue
        summary[f"{column}_mean"] = float(frame[column].mean())
        summary[f"{column}_std"] = float(frame[column].std(ddof=0))
    summary["n_folds"] = int(len(frame))
    return summary


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Saved figure -> %s", path.name)
    return path


def plot_class_distribution(frame: pd.DataFrame, cfg: Config) -> Path:
    """Frames per gesture and frames per subject, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    counts = frame["gesture"].value_counts().reindex(GESTURE_CLASSES).fillna(0)
    axes[0].bar(
        [display_name(g) for g in counts.index],
        counts.to_numpy(),
        color=sns.color_palette(PALETTE, len(counts)),
    )
    axes[0].set_title("Frames per gesture")
    axes[0].set_ylabel("frames")
    axes[0].tick_params(axis="x", rotation=45)

    subject_counts = frame["subject"].value_counts().sort_index()
    axes[1].bar(
        subject_counts.index,
        subject_counts.to_numpy(),
        color=sns.color_palette(PALETTE, len(subject_counts)),
    )
    axes[1].set_title("Frames per subject")
    axes[1].set_xlabel("subject")

    fig.suptitle("LeapGestRecog -- dataset composition", fontsize=14, y=1.02)
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / "class_distribution.png")


def plot_preprocessing_stages(stages: Mapping[str, object], cfg: Config) -> Path:
    """Original -> blurred -> Otsu mask + bounding box -> final crop."""
    import cv2

    original = np.asarray(stages["original"])
    overlay = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    box = stages.get("bbox")
    if box is not None:
        x, y, w, h = box  # type: ignore[misc]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 3)

    panels = [
        (original, "1. Original frame"),
        (np.asarray(stages["blurred"]), "2. Gaussian blur"),
        (np.asarray(stages["mask"]), "3. Otsu mask + cleanup"),
        (cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), "4. Largest component bbox"),
        (np.asarray(stages["patch"]), f"5. {cfg.representation} {cfg.image_size}px"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image, cmap=None if image.ndim == 3 else "gray")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(
        "Otsu bounding-box hand cropping removes background and illumination cues",
        fontsize=13,
        y=1.04,
    )
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / "preprocessing_stages.png")


def plot_sample_grid(
    X: np.ndarray, y: np.ndarray, cfg: Config, filename: str = "sample_gestures.png"
) -> Path:
    """One preprocessed example per gesture, plus a second row for variety."""
    rng = np.random.default_rng(cfg.random_seed)
    n_classes = len(GESTURE_CLASSES)
    fig, axes = plt.subplots(2, n_classes, figsize=(1.6 * n_classes, 4))

    for col, gesture in enumerate(GESTURE_CLASSES):
        idx = np.flatnonzero(np.asarray(y) == col)
        chosen = rng.choice(idx, size=min(2, len(idx)), replace=False) if len(idx) else []
        for row in range(2):
            ax = axes[row, col]
            ax.axis("off")
            if row < len(chosen):
                ax.imshow(X[chosen[row]], cmap="gray")
            if row == 0:
                ax.set_title(display_name(gesture), fontsize=9)

    fig.suptitle("Preprocessed hand crops by gesture", fontsize=13, y=1.03)
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / filename)


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    cfg: Config,
    title: str = "Confusion matrix",
    filename: str = "confusion_matrix.png",
    normalize: bool = True,
) -> Path:
    """Row-normalised confusion matrix over the ten gestures."""
    matrix = confusion_matrix(
        y_true, y_pred, labels=list(range(len(GESTURE_CLASSES)))
    ).astype(float)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f" if normalize else ".0f",
        cmap="Blues",
        vmin=0,
        vmax=1 if normalize else None,
        xticklabels=list(DISPLAY_LABELS),
        yticklabels=list(DISPLAY_LABELS),
        cbar_kws={"label": "recall" if normalize else "count"},
        ax=ax,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / filename)


def plot_training_curves(
    history: Mapping[str, Sequence[float]], cfg: Config, filename: str = "cnn_training_curves.png"
) -> Optional[Path]:
    """Loss and accuracy per epoch for the CNN."""
    if not history:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    epochs = np.arange(1, len(history.get("loss", [])) + 1)

    axes[0].plot(epochs, history.get("loss", []), label="train")
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, history.get("accuracy", []), label="train")
    if "val_accuracy" in history:
        axes[1].plot(epochs, history["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()

    fig.suptitle("CNN training history (held-out subjects used for validation)", y=1.02)
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / filename)


def plot_per_subject_accuracy(
    frame: pd.DataFrame, cfg: Config, filename: str = "per_subject_accuracy.png"
) -> Path:
    """Bar chart of accuracy per subject with the mean marked."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(
        frame["subject"],
        frame["accuracy"],
        color=sns.color_palette(PALETTE, len(frame)),
    )
    mean = float(frame["accuracy"].mean())
    ax.axhline(mean, color="crimson", linestyle="--", label=f"mean = {mean:.3f}")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("accuracy")
    ax.set_xlabel("subject")
    ax.set_title("Accuracy by recording subject (unseen subjects)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / filename)


def plot_model_comparison(
    results: pd.DataFrame, cfg: Config, filename: str = "model_comparison.png"
) -> Path:
    """Grouped bars comparing every model on the held-out subjects.

    ``results`` must contain columns ``model``, ``accuracy`` and ``macro_f1``;
    ``random_split_accuracy`` is plotted too when present, which is what makes
    the leakage gap visible at a glance.
    """
    metrics = [c for c in ("random_split_accuracy", "accuracy", "macro_f1") if c in results]
    labels = {
        "random_split_accuracy": "random split (leaky)",
        "accuracy": "unseen subjects",
        "macro_f1": "unseen subjects (macro F1)",
    }

    x = np.arange(len(results))
    width = 0.8 / max(len(metrics), 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        offset = (i - (len(metrics) - 1) / 2) * width
        bars = ax.bar(x + offset, results[metric], width, label=labels.get(metric, metric))
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(results["model"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("score")
    ax.set_title("Model comparison -- random split vs held-out subjects")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, cfg.figures_dir / filename)


# --------------------------------------------------------------------------- #
# Report persistence
# --------------------------------------------------------------------------- #


def save_json(payload: object, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Saved report -> %s", path.name)
    return path


def save_table(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    LOGGER.info("Saved table -> %s", path.name)
    return path


__all__ = [
    "compute_metrics",
    "per_class_report",
    "per_subject_accuracy",
    "summarise_cv",
    "plot_class_distribution",
    "plot_preprocessing_stages",
    "plot_sample_grid",
    "plot_confusion_matrix",
    "plot_training_curves",
    "plot_per_subject_accuracy",
    "plot_model_comparison",
    "save_json",
    "save_table",
]
