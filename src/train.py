"""Training and evaluation entry point.

Usage
-----
::

    python -m src.train                       # full run, all three models
    python -m src.train --models cnn          # CNN only
    python -m src.train --quick               # 40 frames/class, 5 epochs
    python -m src.train --representation gray # ablation: keep raw lighting

Protocol
--------
Every model is evaluated three ways, and all three numbers are reported:

1. **Held-out subjects** (the headline). Subjects 08 and 09 never appear in
   training, so the score answers "does this work on a person the model has
   never seen?".
2. **Grouped cross-validation** over the training subjects, which gives a mean
   and standard deviation instead of a single lucky/unlucky split.
3. **Random split** on the same data, included deliberately as a control. The
   gap between (3) and (1) is the subject-leakage effect this project is about.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

from . import data_loader, evaluate, preprocessing
from .config import GESTURE_CLASSES, Config, get_logger, set_seed
from .models import MODEL_DESCRIPTIONS, MODEL_REGISTRY, build_model

LOGGER = get_logger("train")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train",
        description="Train hand gesture recognition models on LeapGestRecog.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY),
        default=list(MODEL_REGISTRY),
        help="Which pipelines to train.",
    )
    parser.add_argument(
        "--representation",
        choices=("silhouette", "masked", "gray"),
        default=Config.representation,
        help="Image representation after Otsu cropping.",
    )
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--epochs", type=int, default=Config.cnn_epochs)
    parser.add_argument("--batch-size", type=int, default=Config.cnn_batch_size)
    parser.add_argument(
        "--holdout",
        nargs="+",
        default=list(Config.holdout_subjects),
        metavar="SUBJECT",
        help="Subject ids reserved for the headline evaluation.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Cap frames per (subject, gesture); omit to use all 200.",
    )
    parser.add_argument("--folds", type=int, default=Config.n_cv_folds)
    parser.add_argument("--seed", type=int, default=Config.random_seed)
    parser.add_argument(
        "--no-cache", action="store_true", help="Ignore the preprocessed-feature cache."
    )
    parser.add_argument(
        "--skip-cv", action="store_true", help="Skip grouped cross-validation."
    )
    parser.add_argument(
        "--cv-cnn",
        action="store_true",
        help="Include the CNN in cross-validation (slow: one full training run per fold).",
    )
    parser.add_argument(
        "--skip-random-baseline",
        action="store_true",
        help="Skip the leaky random-split control run.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: 40 frames per class, 5 epochs, no cross-validation.",
    )
    parser.add_argument("--quiet", action="store_true", help="Reduce log verbosity.")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    """Materialise a validated :class:`Config` from parsed CLI arguments."""
    cfg = replace(
        Config(),
        models=list(args.models),
        representation=args.representation,
        image_size=args.image_size,
        cnn_epochs=5 if args.quick else args.epochs,
        cnn_batch_size=args.batch_size,
        holdout_subjects=tuple(args.holdout),
        max_images_per_class=40 if args.quick else args.max_per_class,
        n_cv_folds=args.folds,
        random_seed=args.seed,
        verbose=not args.quiet,
    )
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _grouped_validation_split(
    subjects: np.ndarray, cfg: Config
) -> Tuple[np.ndarray, np.ndarray]:
    """Split training indices into fit/validation *by subject*.

    Validating on frames from subjects the model is also training on would
    reproduce the very leak this project is correcting, so validation subjects
    are disjoint from fit subjects.
    """
    unique = np.array(sorted(set(subjects)))
    n_val = max(1, int(round(len(unique) * cfg.cnn_val_fraction)))
    rng = np.random.default_rng(cfg.random_seed)
    val_subjects = rng.choice(unique, size=min(n_val, len(unique) - 1), replace=False)
    val_mask = np.isin(subjects, val_subjects)
    LOGGER.info("CNN validation subjects: %s", sorted(val_subjects.tolist()))
    return ~val_mask, val_mask


def _fit_and_score(
    name: str,
    cfg: Config,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    validation_data=None,
):
    """Train one model and return ``(model, predictions, metrics, seconds)``."""
    model = build_model(name, cfg)
    start = time.perf_counter()
    model.fit(X_train, y_train, validation_data=validation_data)
    elapsed = time.perf_counter() - start
    y_pred = model.predict(X_test)
    metrics = evaluate.compute_metrics(y_test, y_pred)
    metrics["train_seconds"] = round(elapsed, 2)
    return model, y_pred, metrics, elapsed


def _cross_validate(
    name: str,
    cfg: Config,
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
) -> Dict[str, float]:
    """Leave-subjects-out cross-validation within the training subjects."""
    n_subjects = len(set(subjects))
    n_splits = int(min(cfg.n_cv_folds, n_subjects))
    splitter = GroupKFold(n_splits=n_splits)
    fold_metrics: List[Dict[str, float]] = []

    for fold, (fit_idx, val_idx) in enumerate(splitter.split(X, y, groups=subjects), 1):
        held = sorted(set(subjects[val_idx]))
        LOGGER.info("[%s] CV fold %d/%d -- held-out subjects %s", name, fold, n_splits, held)
        _, _, metrics, _ = _fit_and_score(
            name, cfg, X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]
        )
        metrics["fold"] = fold
        metrics["held_out_subjects"] = ",".join(held)
        fold_metrics.append(metrics)
        LOGGER.info("[%s] fold %d accuracy = %.4f", name, fold, metrics["accuracy"])

    summary = evaluate.summarise_cv(
        [{k: v for k, v in m.items() if isinstance(v, (int, float))} for m in fold_metrics]
    )
    summary["folds"] = fold_metrics  # type: ignore[assignment]
    return summary


def _random_split_control(
    name: str, cfg: Config, X: np.ndarray, y: np.ndarray
) -> Dict[str, float]:
    """Stratified random 80/20 split -- the leaky control condition."""
    idx_train, idx_test = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        stratify=y,
        random_state=cfg.random_seed,
    )
    _, _, metrics, _ = _fit_and_score(
        name, cfg, X[idx_train], y[idx_train], X[idx_test], y[idx_test]
    )
    return metrics


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def run(cfg: Config, args: argparse.Namespace) -> Dict[str, object]:
    """Execute the full training and evaluation pipeline."""
    started = datetime.now(timezone.utc)
    set_seed(cfg.random_seed)
    cfg.ensure_dirs()

    LOGGER.info("Configuration: %s", cfg.cache_key)
    LOGGER.info("Models: %s", ", ".join(cfg.models))

    # -- data ------------------------------------------------------------- #
    index = data_loader.build_index(cfg)
    summary_table = data_loader.dataset_summary(index)
    evaluate.save_table(
        summary_table.reset_index(), cfg.reports_dir / "dataset_summary.csv"
    )
    evaluate.plot_class_distribution(index, cfg)

    stages = preprocessing.preprocess_stages(index["path"].iloc[0], cfg)
    evaluate.plot_preprocessing_stages(stages, cfg)

    X, y, subjects = preprocessing.build_dataset(index, cfg, use_cache=not args.no_cache)
    evaluate.plot_sample_grid(X, y, cfg)
    LOGGER.info("Dataset ready: X=%s y=%s", X.shape, y.shape)

    train_mask, test_mask = data_loader.subject_split(subjects, cfg.holdout_subjects)
    LOGGER.info(data_loader.describe_split(subjects, cfg.holdout_subjects))

    X_train_all, y_train_all = X[train_mask], y[train_mask]
    subjects_train = subjects[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    subjects_test = subjects[test_mask]

    # -- per model --------------------------------------------------------- #
    results: List[Dict[str, object]] = []
    best: Tuple[str, float] | None = None

    for name in cfg.models:
        LOGGER.info("=" * 72)
        LOGGER.info("Training %s -- %s", name, MODEL_DESCRIPTIONS[name])

        validation_data = None
        X_fit, y_fit = X_train_all, y_train_all
        if name == "cnn":
            fit_mask, val_mask = _grouped_validation_split(subjects_train, cfg)
            X_fit, y_fit = X_train_all[fit_mask], y_train_all[fit_mask]
            validation_data = (X_train_all[val_mask], y_train_all[val_mask])

        model, y_pred, metrics, elapsed = _fit_and_score(
            name, cfg, X_fit, y_fit, X_test, y_test, validation_data=validation_data
        )
        LOGGER.info(
            "[%s] held-out-subject accuracy = %.4f (macro F1 %.4f) in %.1fs",
            name,
            metrics["accuracy"],
            metrics["macro_f1"],
            elapsed,
        )

        record: Dict[str, object] = {
            "model": name,
            "description": MODEL_DESCRIPTIONS[name],
            **metrics,
        }

        # Reports and figures
        evaluate.plot_confusion_matrix(
            y_test,
            y_pred,
            cfg,
            title=f"{name} -- unseen subjects {list(cfg.holdout_subjects)} "
            f"(acc {metrics['accuracy']:.3f})",
            filename=f"confusion_matrix_{name}.png",
        )
        evaluate.save_table(
            evaluate.per_class_report(y_test, y_pred).reset_index(),
            cfg.reports_dir / f"per_class_{name}.csv",
        )
        subject_frame = evaluate.per_subject_accuracy(y_test, y_pred, subjects_test)
        evaluate.save_table(subject_frame, cfg.reports_dir / f"per_subject_{name}.csv")
        evaluate.plot_per_subject_accuracy(
            subject_frame, cfg, filename=f"per_subject_accuracy_{name}.png"
        )
        if name == "cnn" and getattr(model, "history", None):
            evaluate.plot_training_curves(model.history, cfg)

        # Control: random split
        if not args.skip_random_baseline:
            control = _random_split_control(name, cfg, X, y)
            record["random_split_accuracy"] = control["accuracy"]
            record["leakage_gap"] = round(
                control["accuracy"] - float(metrics["accuracy"]), 4
            )
            LOGGER.info(
                "[%s] random-split accuracy = %.4f -> leakage gap %.4f",
                name,
                control["accuracy"],
                record["leakage_gap"],
            )

        # Grouped cross-validation
        run_cv = not args.skip_cv and not args.quick and (name != "cnn" or args.cv_cnn)
        if run_cv:
            cv = _cross_validate(name, cfg, X_train_all, y_train_all, subjects_train)
            record["cv_accuracy_mean"] = round(float(cv["accuracy_mean"]), 4)
            record["cv_accuracy_std"] = round(float(cv["accuracy_std"]), 4)
            evaluate.save_json(cv, cfg.reports_dir / f"cv_{name}.json")
            LOGGER.info(
                "[%s] grouped CV accuracy = %.4f +/- %.4f",
                name,
                cv["accuracy_mean"],
                cv["accuracy_std"],
            )

        # Persist
        model_path = model.save(cfg.models_dir / f"{name}")
        record["model_path"] = str(model_path.relative_to(cfg.project_root))
        LOGGER.info("[%s] saved -> %s", name, model_path.name)

        results.append(record)
        if best is None or float(metrics["accuracy"]) > best[1]:
            best = (name, float(metrics["accuracy"]))

    # -- comparison -------------------------------------------------------- #
    results_frame = pd.DataFrame(results)
    evaluate.save_table(results_frame, cfg.reports_dir / "model_comparison.csv")
    evaluate.plot_model_comparison(results_frame, cfg)

    payload = {
        "generated_utc": started.isoformat(),
        "duration_seconds": round(
            (datetime.now(timezone.utc) - started).total_seconds(), 1
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "config": cfg.to_dict(),
        "dataset": {
            "n_frames": int(len(index)),
            "n_subjects": int(index["subject"].nunique()),
            "classes": list(GESTURE_CLASSES),
            "holdout_subjects": list(cfg.holdout_subjects),
        },
        "results": results,
        "best_model": {"name": best[0], "accuracy": best[1]} if best else None,
    }
    evaluate.save_json(payload, cfg.reports_dir / "results.json")
    _write_markdown_summary(results_frame, payload, cfg)

    LOGGER.info("=" * 72)
    LOGGER.info("Done in %.1fs", payload["duration_seconds"])
    if best:
        LOGGER.info("Best model: %s (%.4f on unseen subjects)", best[0], best[1])
    LOGGER.info("Artefacts written to %s", cfg.outputs_dir)
    return payload


def _write_markdown_summary(
    results: pd.DataFrame, payload: Dict[str, object], cfg: Config
) -> Path:
    """Emit a copy-pasteable results table for the README."""
    columns = [
        c
        for c in (
            "model",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "cv_accuracy_mean",
            "cv_accuracy_std",
            "random_split_accuracy",
            "leakage_gap",
            "train_seconds",
        )
        if c in results.columns
    ]
    table = results[columns].round(4)
    lines = [
        "# Results",
        "",
        f"Generated {payload['generated_utc']} | "
        f"{payload['dataset']['n_frames']} frames | "  # type: ignore[index]
        f"representation `{cfg.representation}` @ {cfg.image_size}px",
        "",
        f"Held-out subjects: `{', '.join(cfg.holdout_subjects)}`",
        "",
        table.to_markdown(index=False),
        "",
        "`accuracy` is measured on subjects the model never saw. "
        "`random_split_accuracy` is the same model scored on a random 80/20 "
        "split of the same frames; `leakage_gap` is the difference, i.e. how "
        "much a random split overstates real-world performance.",
        "",
    ]
    path = cfg.reports_dir / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved report -> %s", path.name)
    return path


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        LOGGER.error("Invalid configuration: %s", exc)
        return 2

    try:
        run(cfg, args)
    except data_loader.DatasetError as exc:
        LOGGER.error("%s", exc)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        LOGGER.warning("Interrupted by user")
        return 130
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
