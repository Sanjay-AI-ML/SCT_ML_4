"""Export a trained ``hog_svm`` pipeline to JSON for client-side inference.

``index.html`` runs gesture prediction entirely in the browser: a JavaScript
port of the same Otsu segmentation and HOG feature extraction used in
training, feeding a JavaScript port of the linear SVM decision rule. Both
ports were checked against their Python/scikit-image counterparts on real
frames before shipping (see the callout in the "Live gesture prediction"
section of the page) and produce bit-identical predictions.

This script produces the JSON that page reads. Run it any time you retrain
``hog_svm`` and want the browser demo to reflect the new weights.

Usage
-----
::

    python -m src.train --models hog_svm          # produces outputs/models/hog_svm.joblib
    python -m src.export_web_model                # -> outputs/models/hog_svm_web.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import data_loader, evaluate, preprocessing
from .config import DISPLAY_LABELS, GESTURE_CLASSES, Config, get_logger
from .models import SklearnModel

LOGGER = get_logger("export_web_model")


def export(cfg: Config, model_path: Path, n_samples_per_gesture: int = 1) -> Path:
    """Write ``hog_svm_web.json`` (and a small ``sample_crops.json``) to disk.

    Re-evaluates the model on the configured held-out subjects so the exported
    ``meta`` block (accuracy, macro F1, frame counts) always matches the model
    being shipped, even if it was trained in a separate run whose own report
    is no longer at hand.
    """
    model = SklearnModel.load(model_path, "hog_svm")
    pipeline = model.pipeline
    if "hog" not in pipeline.named_steps or "svm" not in pipeline.named_steps:
        raise ValueError(
            f"{model_path} does not look like a hog_svm pipeline "
            f"(steps: {list(pipeline.named_steps)})"
        )

    scaler = pipeline.named_steps["scaler"]
    svm = pipeline.named_steps["svm"]
    hog = pipeline.named_steps["hog"]

    index, X, y, subjects = _load_dataset(cfg)
    held_out_accuracy = held_out_macro_f1 = None
    X_test = y_test = None
    if index is not None:
        _, test_mask = data_loader.subject_split(subjects, cfg.holdout_subjects)
        X_test, y_test = X[test_mask], y[test_mask]
        y_pred = model.predict(X_test)
        metrics = evaluate.compute_metrics(y_test, y_pred)
        held_out_accuracy = round(metrics["accuracy"], 4)
        held_out_macro_f1 = round(metrics["macro_f1"], 4)
        LOGGER.info(
            "Re-evaluated on held-out subjects %s: accuracy=%.4f macro_f1=%.4f",
            list(cfg.holdout_subjects), held_out_accuracy, held_out_macro_f1,
        )
    else:
        LOGGER.warning(
            "Dataset not available -- shipping without held-out accuracy in meta"
        )

    payload = {
        "meta": {
            "model": "hog_svm",
            "image_size": cfg.image_size,
            "representation": cfg.representation,
            "bbox_padding": cfg.bbox_padding,
            "blur_kernel": cfg.blur_kernel,
            "morph_kernel": cfg.morph_kernel,
            "trained_on_frames": int(len(index)) if index is not None else None,
            "max_images_per_class": cfg.max_images_per_class,
            "held_out_subjects": list(cfg.holdout_subjects),
            "held_out_accuracy": held_out_accuracy,
            "held_out_macro_f1": held_out_macro_f1,
        },
        "hog": {
            "orientations": hog.orientations,
            "pixels_per_cell": list(hog.pixels_per_cell),
            "cells_per_block": list(hog.cells_per_block),
        },
        "classes": [int(c) for c in svm.classes_],
        "gesture_ids": list(GESTURE_CLASSES),
        "gesture_labels": list(DISPLAY_LABELS),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "svm_coef": svm.coef_.tolist(),
        "svm_intercept": svm.intercept_.tolist(),
    }

    out_path = cfg.models_dir / "hog_svm_web.json"
    out_path.write_text(json.dumps(payload))
    LOGGER.info("Wrote %s (%.0f KB)", out_path, out_path.stat().st_size / 1024)

    if X_test is not None and y_test is not None:
        _export_sample_crops(
            cfg, X_test, y_test, n_samples_per_gesture, out_path.parent / "sample_crops.json"
        )
    else:
        LOGGER.warning("Skipping sample_crops.json -- no held-out data available")
    return out_path


def _load_dataset(cfg: Config):
    """Best-effort dataset load; returns ``(None, None, None, None)`` if unavailable."""
    try:
        index = data_loader.build_index(cfg)
    except data_loader.DatasetError:
        return None, None, None, None
    X, y, subjects = preprocessing.build_dataset(index, cfg)
    return index, X, y, subjects


def _export_sample_crops(
    cfg: Config,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_per_gesture: int,
    out_path: Path,
) -> None:
    """A handful of real, preprocessed held-out-subject crops for the demo page."""
    rng = np.random.default_rng(cfg.random_seed)
    samples = []
    for gesture_idx, gesture_id in enumerate(GESTURE_CLASSES):
        candidates = np.flatnonzero(y_test == gesture_idx)
        if len(candidates) == 0:
            continue
        for pick in rng.choice(candidates, size=min(n_per_gesture, len(candidates)), replace=False):
            ok, buf = cv2.imencode(".png", X_test[pick])
            samples.append(
                {
                    "gesture_id": gesture_id,
                    "gesture": DISPLAY_LABELS[gesture_idx],
                    "png_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
                }
            )

    out_path.write_text(json.dumps(samples))
    LOGGER.info("Wrote %s (%d samples)", out_path, len(samples))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.export_web_model",
        description="Export a trained hog_svm model to JSON for index.html.",
    )
    parser.add_argument(
        "--model-path", type=Path, default=None,
        help="Path to hog_svm.joblib (defaults to outputs/models/hog_svm.joblib).",
    )
    parser.add_argument(
        "--samples-per-gesture", type=int, default=1,
        help="Held-out sample crops to export per gesture for the demo page.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()
    model_path = args.model_path or (cfg.models_dir / "hog_svm.joblib")
    if not model_path.exists():
        LOGGER.error(
            "No model at %s. Run `python -m src.train --models hog_svm` first.", model_path
        )
        return 1
    export(cfg, model_path, n_samples_per_gesture=args.samples_per_gesture)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
