"""Inference on new images and video.

Usage
-----
::

    python -m src.predict --image path/to/frame.png
    python -m src.predict --dir path/to/folder --model hog_svm --csv out.csv
    python -m src.predict --video path/to/clip.mp4 --model cnn
    python -m src.predict --webcam --model hog_svm            # live, press q to quit

The same Otsu crop used in training is applied here, so a raw camera frame --
or a frame pulled from a video file or a live webcam feed -- can be passed in
directly with no separate preprocessing step.

Video handling
--------------
LeapGestRecog trains on single frames, so a video is classified by running the
per-frame classifier over sampled frames (``--sample-every``) and combining the
results with a short rolling-majority vote (``--smooth-window``). Voting
absorbs the frame-to-frame flicker a single-frame classifier otherwise shows on
motion-blurred or transitional frames; it does not require retraining anything.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import GESTURE_CLASSES, Config, display_name, get_logger
from .models import load_model
from .preprocessing import preprocess_path, segment_hand

LOGGER = get_logger("predict")

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_MODEL_SUFFIX = {"cnn": ".keras", "hog_svm": ".joblib", "pca_rf": ".joblib"}


class GesturePredictor:
    """Loads a trained model once and classifies images or arrays.

    Examples
    --------
    >>> predictor = GesturePredictor("hog_svm")           # doctest: +SKIP
    >>> predictor.predict_path("frame.png")["gesture"]    # doctest: +SKIP
    'Palm'
    """

    def __init__(
        self,
        model_name: str = "cnn",
        model_path: Optional[Path] = None,
        cfg: Optional[Config] = None,
    ) -> None:
        self.cfg = cfg or Config()
        self.model_name = model_name
        path = Path(model_path) if model_path else self._default_path(model_name)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained {model_name} model at {path}. Run `python -m src.train` first."
            )
        LOGGER.info("Loading %s from %s", model_name, path.name)
        self.model = load_model(model_name, path, self.cfg)

    def _default_path(self, model_name: str) -> Path:
        suffix = _MODEL_SUFFIX.get(model_name, ".joblib")
        return self.cfg.models_dir / f"{model_name}{suffix}"

    # -- prediction ------------------------------------------------------- #
    def predict_batch(self, images: np.ndarray) -> pd.DataFrame:
        """Classify a stack of preprocessed ``uint8`` crops."""
        images = np.asarray(images)
        if images.ndim == 2:
            images = images[np.newaxis, ...]
        labels = np.asarray(self.model.predict(images)).astype(int)
        proba = self.model.predict_proba(images)

        rows: List[Dict[str, object]] = []
        for i, label in enumerate(labels):
            confidence = float(proba[i, label]) if proba is not None else float("nan")
            rows.append(
                {
                    "label": int(label),
                    "gesture_id": GESTURE_CLASSES[label],
                    "gesture": display_name(GESTURE_CLASSES[label]),
                    "confidence": round(confidence, 4),
                }
            )
        return pd.DataFrame(rows)

    def predict_path(self, path: str | Path) -> Dict[str, object]:
        """Preprocess and classify a single image file."""
        patch, found = preprocess_path(path, self.cfg)
        row = self.predict_batch(patch[np.newaxis, ...]).iloc[0].to_dict()
        row["path"] = str(path)
        row["hand_detected"] = bool(found)
        return row

    def predict_dir(self, directory: str | Path, recursive: bool = True) -> pd.DataFrame:
        """Classify every image in a directory."""
        directory = Path(directory)
        pattern = "**/*" if recursive else "*"
        paths = sorted(
            p
            for p in directory.glob(pattern)
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
        )
        if not paths:
            raise FileNotFoundError(f"No images found in {directory}")
        LOGGER.info("Classifying %d images", len(paths))
        return pd.DataFrame([self.predict_path(p) for p in paths])

    # -- video -------------------------------------------------------------- #
    def predict_video(
        self,
        source: str | Path | int,
        sample_every: int = 3,
        smooth_window: int = 7,
        max_frames: Optional[int] = None,
    ) -> pd.DataFrame:
        """Classify a video file (or webcam index) frame by frame.

        Parameters
        ----------
        source:
            A video file path, or an integer webcam index (``0`` for the
            default camera).
        sample_every:
            Classify one frame out of every ``sample_every`` decoded frames.
            Skipped frames still play at the source frame rate; this only
            controls inference cost.
        smooth_window:
            Width of the rolling-majority vote (in *sampled* frames) used to
            produce the ``smoothed_gesture`` column. ``1`` disables smoothing.
        max_frames:
            Stop after classifying this many sampled frames (``None`` = whole
            video). Required to be finite for a live webcam.

        Returns
        -------
        pandas.DataFrame
            One row per sampled frame: ``frame_index``, ``timestamp_s``,
            ``gesture``, ``confidence``, ``hand_detected``, ``smoothed_gesture``.
        """
        import cv2

        # cv2.VideoCapture wants a str or int, not a Path.
        cv2_source = source if isinstance(source, int) else str(source)
        capture = cv2.VideoCapture(cv2_source)
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video source: {source}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        rows: List[Dict[str, object]] = []
        vote_window: Deque[int] = deque(maxlen=max(1, smooth_window))
        frame_index = 0
        sampled = 0

        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                if frame_index % sample_every == 0:
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    patch, found = segment_hand(gray, self.cfg)
                    result = self.predict_batch(patch[np.newaxis, ...]).iloc[0].to_dict()
                    vote_window.append(int(result["label"]))
                    smoothed_label = Counter(vote_window).most_common(1)[0][0]

                    rows.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_s": round(frame_index / fps, 3),
                            "gesture": result["gesture"],
                            "confidence": result["confidence"],
                            "hand_detected": bool(found),
                            "smoothed_gesture": display_name(GESTURE_CLASSES[smoothed_label]),
                        }
                    )
                    sampled += 1
                    if max_frames is not None and sampled >= max_frames:
                        break
                frame_index += 1
        finally:
            capture.release()

        if not rows:
            raise ValueError(f"No frames could be read from {source}")
        LOGGER.info(
            "Classified %d/%d frames from %s", sampled, frame_index, source
        )
        return pd.DataFrame(rows)

    def stream_webcam(
        self,
        camera_index: int = 0,
        sample_every: int = 2,
        smooth_window: int = 7,
        display: bool = True,
    ) -> Iterator[Dict[str, object]]:
        """Yield live predictions from a webcam, optionally showing an overlay.

        This is a generator so callers can consume predictions programmatically
        (e.g. to drive a gesture-controlled UI) without depending on OpenCV's
        ``imshow``. The CLI (``--webcam``) drives it with ``display=True`` and
        exits on ``q``.
        """
        import cv2

        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_index}")

        vote_window: Deque[int] = deque(maxlen=max(1, smooth_window))
        frame_index = 0
        window_name = "Hand Gesture Recognition (q to quit)"

        try:
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break

                if frame_index % sample_every == 0:
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    patch, found = segment_hand(gray, self.cfg)
                    result = self.predict_batch(patch[np.newaxis, ...]).iloc[0].to_dict()
                    vote_window.append(int(result["label"]))
                    smoothed_label = Counter(vote_window).most_common(1)[0][0]
                    result["smoothed_gesture"] = display_name(
                        GESTURE_CLASSES[smoothed_label]
                    )
                    result["hand_detected"] = bool(found)
                    result["frame_index"] = frame_index

                    if display:
                        label = f"{result['smoothed_gesture']} ({result['confidence']:.2f})"
                        colour = (0, 220, 120) if found else (60, 60, 220)
                        cv2.putText(
                            frame_bgr, label, (16, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA,
                        )
                        cv2.imshow(window_name, frame_bgr)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                    yield result
                frame_index += 1
        finally:
            capture.release()
            if display:
                cv2.destroyAllWindows()


def summarise_video(frame: pd.DataFrame) -> Dict[str, object]:
    """Majority gesture, its share of frames, and mean confidence."""
    counts = frame["smoothed_gesture"].value_counts()
    top_gesture = counts.index[0]
    return {
        "n_frames_classified": int(len(frame)),
        "majority_gesture": top_gesture,
        "majority_share": round(float(counts.iloc[0] / len(frame)), 4),
        "mean_confidence": round(float(frame["confidence"].mean()), 4),
        "hand_detection_rate": round(float(frame["hand_detected"].mean()), 4),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.predict",
        description="Classify hand gestures with a trained model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Single image to classify.")
    source.add_argument("--dir", type=Path, help="Directory of images to classify.")
    source.add_argument("--video", type=Path, help="Video file to classify frame by frame.")
    source.add_argument(
        "--webcam", action="store_true", help="Classify a live webcam feed until 'q' is pressed."
    )
    parser.add_argument(
        "--model", default="cnn", choices=("cnn", "hog_svm", "pca_rf"),
        help="Which trained model to load.",
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None, help="Write results to CSV.")
    parser.add_argument(
        "--representation",
        choices=("silhouette", "masked", "gray"),
        default=Config.representation,
        help="Must match the representation the model was trained with.",
    )
    parser.add_argument(
        "--camera-index", type=int, default=0, help="Webcam device index (--webcam only)."
    )
    parser.add_argument(
        "--sample-every", type=int, default=3,
        help="Classify 1 of every N frames (--video/--webcam only).",
    )
    parser.add_argument(
        "--smooth-window", type=int, default=7,
        help="Rolling-majority vote width, in sampled frames (--video/--webcam only).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Stop after this many sampled frames (--video/--webcam only).",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Suppress the OpenCV preview window for --webcam (headless environments).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config(representation=args.representation)

    try:
        predictor = GesturePredictor(args.model, args.model_path, cfg)

        if args.image:
            frame = pd.DataFrame([predictor.predict_path(args.image)])
        elif args.dir:
            frame = predictor.predict_dir(args.dir)
        elif args.video:
            if args.video.suffix.lower() not in _VIDEO_SUFFIXES:
                LOGGER.warning(
                    "Unrecognised video extension %s -- attempting to open anyway",
                    args.video.suffix,
                )
            frame = predictor.predict_video(
                args.video,
                sample_every=args.sample_every,
                smooth_window=args.smooth_window,
                max_frames=args.max_frames,
            )
            summary = summarise_video(frame)
            print(
                f"Majority gesture: {summary['majority_gesture']} "
                f"({summary['majority_share']:.1%} of {summary['n_frames_classified']} "
                f"classified frames, mean confidence {summary['mean_confidence']:.2f}, "
                f"hand detected in {summary['hand_detection_rate']:.1%} of frames)"
            )
        else:  # args.webcam
            LOGGER.info("Starting webcam stream -- press 'q' in the preview window to quit")
            rows = list(
                predictor.stream_webcam(
                    camera_index=args.camera_index,
                    sample_every=args.sample_every,
                    smooth_window=args.smooth_window,
                    display=not args.no_display,
                )
            )
            frame = pd.DataFrame(rows)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    if not args.webcam:
        columns = [
            c
            for c in ("path", "frame_index", "gesture", "smoothed_gesture", "confidence", "hand_detected")
            if c in frame
        ]
        print(frame[columns].to_string(index=False))

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv, index=False)
        LOGGER.info("Wrote %s", args.csv)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
