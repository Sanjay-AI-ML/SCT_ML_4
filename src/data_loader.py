"""Dataset discovery, extraction and indexing for LeapGestRecog.

The Kaggle archive expands to::

    leapGestRecog/<subject 00-09>/<gesture 01_palm .. 10_down>/frame_*.png

Some mirrors of the archive ship the tree twice (``leapgestrecog/leapGestRecog/``
alongside ``leapGestRecog/``). Rather than hard-coding a root, this module
globs for frames, parses the subject and gesture from the directory names and
de-duplicates, which is robust to every layout observed in the wild.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import ALL_SUBJECTS, GESTURE_CLASSES, Config, get_logger

LOGGER = get_logger(__name__)

_SUBJECT_RE = re.compile(r"^\d{2}$")
_GESTURE_RE = re.compile(r"^\d{2}_[a-z_]+$")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

#: Integer id for each gesture folder name.
LABEL_TO_INDEX: Dict[str, int] = {g: i for i, g in enumerate(GESTURE_CLASSES)}
INDEX_TO_LABEL: Dict[int, str] = {i: g for g, i in LABEL_TO_INDEX.items()}


class DatasetError(RuntimeError):
    """Raised when the dataset is missing or structurally unusable."""


@dataclass(frozen=True)
class Sample:
    """A single frame on disk."""

    path: Path
    subject: str
    gesture: str

    @property
    def label(self) -> int:
        return LABEL_TO_INDEX[self.gesture]


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #


def extract_archive(cfg: Config, force: bool = False) -> Path:
    """Extract ``archive.zip`` into ``data/raw`` if it has not been extracted.

    Parameters
    ----------
    cfg:
        Active configuration.
    force:
        Re-extract even if frames are already present.

    Returns
    -------
    Path
        The directory containing the extracted dataset.

    Raises
    ------
    DatasetError
        If neither extracted frames nor the archive can be found.
    """
    cfg.ensure_dirs()
    raw_dir = cfg.raw_dir

    if not force and _has_frames(raw_dir):
        LOGGER.info("Dataset already extracted at %s", raw_dir)
        return raw_dir

    archive = Path(cfg.archive_path)
    if not archive.is_file():
        raise DatasetError(
            f"Neither extracted frames in {raw_dir} nor an archive at {archive}. "
            "Download LeapGestRecog from Kaggle and place archive.zip at the "
            "project root."
        )

    LOGGER.info("Extracting %s -> %s (this takes a minute)", archive.name, raw_dir)
    with zipfile.ZipFile(archive) as zf:
        _safe_extract(zf, raw_dir)

    if not _has_frames(raw_dir):
        raise DatasetError(
            f"{archive} was extracted but no frames matching the LeapGestRecog "
            "layout (<subject>/<gesture>/frame_*.png) were found."
        )
    LOGGER.info("Extraction complete")
    return raw_dir


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract a zip while rejecting path-traversal entries (zip-slip)."""
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if not str(target).startswith(str(dest)):
            raise DatasetError(f"Refusing unsafe archive entry: {member.filename!r}")
    zf.extractall(dest)


def _has_frames(root: Path) -> bool:
    if not root.is_dir():
        return False
    return next(_iter_frame_paths(root), None) is not None


def _iter_frame_paths(root: Path) -> Iterable[Path]:
    """Yield every file that sits in a ``<subject>/<gesture>/`` directory pair."""
    for path in root.rglob("*"):
        if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
            continue
        gesture_dir = path.parent
        subject_dir = gesture_dir.parent
        if _GESTURE_RE.match(gesture_dir.name) and _SUBJECT_RE.match(subject_dir.name):
            yield path


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #


def build_index(cfg: Config, extract: bool = True) -> pd.DataFrame:
    """Build a dataframe of every usable frame.

    Returns
    -------
    pandas.DataFrame
        Columns ``path``, ``subject``, ``gesture``, ``label``, sorted
        deterministically and de-duplicated across mirrored archive roots.
    """
    root = extract_archive(cfg) if extract else cfg.raw_dir
    if not root.is_dir():
        raise DatasetError(f"Dataset directory not found: {root}")

    records: Dict[Tuple[str, str, str], Path] = {}
    skipped_unknown_gesture = 0

    for path in _iter_frame_paths(root):
        gesture = path.parent.name
        subject = path.parent.parent.name
        if gesture not in LABEL_TO_INDEX:
            skipped_unknown_gesture += 1
            continue
        # De-duplicate mirrored copies of the same logical frame.
        records.setdefault((subject, gesture, path.name), path)

    if not records:
        raise DatasetError(f"No LeapGestRecog frames found under {root}")
    if skipped_unknown_gesture:
        LOGGER.warning(
            "Skipped %d frames in unrecognised gesture folders", skipped_unknown_gesture
        )

    frame = pd.DataFrame(
        [
            {
                "path": str(path),
                "subject": subject,
                "gesture": gesture,
                "label": LABEL_TO_INDEX[gesture],
                "filename": filename,
            }
            for (subject, gesture, filename), path in records.items()
        ]
    )
    frame = frame.sort_values(["subject", "gesture", "filename"], ignore_index=True)

    if cfg.max_images_per_class is not None:
        frame = (
            frame.groupby(["subject", "gesture"], group_keys=False)
            .head(cfg.max_images_per_class)
            .reset_index(drop=True)
        )

    _log_index_summary(frame)
    return frame


def _log_index_summary(frame: pd.DataFrame) -> None:
    LOGGER.info(
        "Indexed %d frames | %d subjects | %d gestures",
        len(frame),
        frame["subject"].nunique(),
        frame["gesture"].nunique(),
    )
    missing_subjects = set(ALL_SUBJECTS) - set(frame["subject"])
    if missing_subjects:
        LOGGER.warning("Missing subjects: %s", sorted(missing_subjects))
    missing_gestures = set(GESTURE_CLASSES) - set(frame["gesture"])
    if missing_gestures:
        LOGGER.warning("Missing gestures: %s", sorted(missing_gestures))


def dataset_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Frames per subject x gesture, as a wide table for reporting."""
    table = (
        frame.pivot_table(
            index="subject", columns="gesture", values="path", aggfunc="count"
        )
        .fillna(0)
        .astype(int)
    )
    table["total"] = table.sum(axis=1)
    return table


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #


def subject_split(
    subjects: Sequence[str], holdout: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Boolean masks for a subject-wise train/test split.

    Parameters
    ----------
    subjects:
        Per-sample subject ids (length ``n_samples``).
    holdout:
        Subject ids that must land in the test half.

    Returns
    -------
    (train_mask, test_mask)
        Complementary boolean arrays.
    """
    subjects_arr = np.asarray(subjects)
    test_mask = np.isin(subjects_arr, np.asarray(holdout))
    train_mask = ~test_mask
    if not train_mask.any():
        raise ValueError("subject split left no training samples")
    if not test_mask.any():
        raise ValueError(
            f"subject split left no test samples; holdout={list(holdout)} not in data"
        )
    return train_mask, test_mask


def describe_split(subjects: Sequence[str], holdout: Sequence[str]) -> str:
    """One-line human readable description of a split, for logs and reports."""
    train_mask, test_mask = subject_split(subjects, holdout)
    train_subjects = sorted(set(np.asarray(subjects)[train_mask]))
    return (
        f"train: {int(train_mask.sum())} frames from subjects {train_subjects} | "
        f"test: {int(test_mask.sum())} frames from subjects {sorted(set(holdout))}"
    )


__all__ = [
    "DatasetError",
    "Sample",
    "LABEL_TO_INDEX",
    "INDEX_TO_LABEL",
    "extract_archive",
    "build_index",
    "dataset_summary",
    "subject_split",
    "describe_split",
]
