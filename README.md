# Hand Gesture Recognition — LeapGestRecog

**SkillCraft ML Internship — Task 04**

Recognises ten hand gestures from near-infrared frames, with a pipeline built specifically to
generalise to **people the model has never seen**.

---

## The problem, stated honestly

LeapGestRecog is 20,000 frames — 10 subjects × 10 gestures × 200 frames — recorded in ten separate
sessions. Each session has its own infrared exposure, background brightness, arm position and
framing.

A first pass at this task fed raw downscaled pixels into PCA + RandomForest:

| Evaluation | Accuracy |
| --- | --- |
| Random 80/20 split | **~100%** |
| Held-out subjects | **~45%** |

The random split puts frames from the *same session* on both sides of the split, so the model can
score near-perfectly by recognising the **session** rather than the **gesture**. The 45% is the real
number. This repository is the fix.

## Two corrections

**1. Segment the hand before modelling.** Otsu thresholding chooses a cut point per image from its
own histogram, so absolute brightness stops mattering. Keeping only the largest connected component
discards everything that is not the hand, and cropping to a padded, squared bounding box normalises
hand scale and position. The default output is a binary silhouette — pure shape, no illumination.

```
frame → blur → Otsu threshold → open/close → largest component → padded square bbox → 64×64
```

**2. Evaluate by subject, never at random.** Subjects `08` and `09` are held out entirely;
cross-validation uses `GroupKFold` grouped by subject; even the CNN's validation split is by
subject, so early stopping is never tuned on a person the model trains on. The random split is
still run — as a *control*, reported as `leakage_gap`, so the size of the illusion is measured
rather than hidden.

## Models

| Name | Pipeline | Role |
| --- | --- | --- |
| `cnn` | 4 conv blocks (32→64→128→256), BatchNorm, GAP, dropout, on-graph augmentation | Reference model |
| `hog_svm` | HOG descriptor → StandardScaler → LinearSVC | Strong, fast, no GPU |
| `pca_rf` | Flattened pixels → PCA(150 comps) → RandomForest | The original pipeline, kept as the documented control |

`pca_rf` is deliberately retained: running it on *segmented* input isolates how much of the fix came
from preprocessing alone, independent of model capacity.

## Results

### Verified, reduced-scale run (real data, this environment)

The pipeline was executed end-to-end against the actual archive to confirm the fix works, not just
that the code runs. The execution sandbox used for that verification caps every command at 45
seconds on 2 CPU cores, so this run used 45 frames/class (4,500 of 20,000 — 22.5% of the full
dataset) instead of all of it, and skipped the CNN (no GPU, no time budget for training). Full
numbers are in `outputs/reports/results.json`.

| Model | Held-out subjects (08, 09) accuracy | Macro F1 |
| --- | --- | --- |
| `hog_svm` | **97.4%** | 0.974 |
| `pca_rf` (segmented input) | **81.1%** | 0.800 |

For comparison, `pca_rf` on *raw, unsegmented* pixels — the original pipeline — scored **~45%** on
the same held-out-subject protocol. Otsu segmentation alone took the same model family from ~45% to
81%; HOG features push it further, to 97.4%, on under a quarter of the data and with no deep
learning. This is strong evidence the leakage fix works; it is not the final number — the full
20,000-frame run (below) will very likely do better still.

### Full-scale run (do this next)

Run on your own machine, where there's no 45-second cap and TensorFlow can train the CNN:

```bash
python -m src.train
```

This uses all 20,000 frames, all three models (including `cnn`), grouped cross-validation, and the
random-split control, and writes `outputs/reports/RESULTS.md`, `results.json` and
`model_comparison.csv`. Every model is reported on three protocols:

| Column | Meaning |
| --- | --- |
| `accuracy` | Subjects `08`/`09`, never seen in training — **the headline number** |
| `cv_accuracy_mean ± std` | `GroupKFold` over the eight training subjects; the std is the honest error bar |
| `random_split_accuracy` | Same model, random 80/20 split — the leaky control |
| `leakage_gap` | `random_split_accuracy − accuracy`, i.e. how much a random split overstates reality |

Paste `outputs/reports/RESULTS.md` here once it's generated. `index.html` reads
`outputs/reports/results.json` and fills its tables in automatically — the reduced-scale numbers
above are already live in that file, so the demo page is not showing placeholders.

## Project structure

```
hand_gesture_recognition/
├── README.md
├── requirements.txt
├── index.html                        <- standalone live demo (segmentation + real model, in-browser)
├── archive.zip                       <- LeapGestRecog, from Kaggle
├── notebooks/
│   └── Hand_Gesture_Recognition.ipynb  <- main deliverable, end to end
├── src/
│   ├── config.py                     <- every tunable, one dataclass
│   ├── data_loader.py                <- extraction, indexing, subject splits
│   ├── preprocessing.py              <- Otsu segmentation + caching
│   ├── features.py                   <- HOG / flatten transformers (sklearn API)
│   ├── models.py                     <- CNN + classical pipelines, one interface
│   ├── evaluate.py                   <- metrics, reports, figures
│   ├── train.py                      <- CLI: full training + evaluation protocol
│   ├── predict.py                    <- CLI + GesturePredictor for image/video/webcam inference
│   ├── export_web_model.py           <- exports hog_svm weights to JSON for index.html
│   └── embed_web_assets.py           <- bakes that JSON into index.html (standalone build step)
└── outputs/
    ├── figures/                      <- confusion matrices, curves, comparisons
    ├── models/                       <- cnn.keras, hog_svm.joblib, pca_rf.joblib, hog_svm_web.json
    ├── reports/                      <- results.json, RESULTS.md, per-class CSVs
    └── cache/                        <- preprocessed arrays (auto-invalidated)
```

## Setup

```bash
pip install -r requirements.txt
```

Place `archive.zip` (LeapGestRecog, from Kaggle) at the project root. It is extracted automatically
on the first run.

TensorFlow is only needed for the `cnn` model — the classical pipelines run on scikit-learn alone.

## Usage

```bash
# Full protocol: all three models, grouped CV, random-split control
python -m src.train

# Two-minute smoke test (40 frames per class, 5 epochs, no CV)
python -m src.train --quick

# Single model
python -m src.train --models cnn --epochs 40

# Ablation: keep the raw greyscale crop instead of the silhouette
python -m src.train --representation gray

# Different held-out subjects
python -m src.train --holdout 03 07
```

Inference — images, folders, video files and a live webcam are all supported:

```bash
# Single image
python -m src.predict --image path/to/frame.png --model cnn

# Every image in a folder
python -m src.predict --dir path/to/folder --model hog_svm --csv predictions.csv

# Video file -- classifies sampled frames and reports the majority gesture
python -m src.predict --video path/to/clip.mp4 --model cnn --sample-every 3 --csv video_predictions.csv

# Live webcam -- on-screen overlay, press 'q' to quit
python -m src.predict --webcam --model hog_svm
```

Video and webcam frames go through the same Otsu segmentation as training, then a short
rolling-majority vote (`--smooth-window`, default 7 sampled frames) smooths out the frame-to-frame
flicker a single-frame classifier shows on motion-blurred or transitional frames.

Or from Python:

```python
from src.predict import GesturePredictor, summarise_video

predictor = GesturePredictor("cnn")
print(predictor.predict_path("frame.png"))
# {'gesture': 'Palm', 'confidence': 0.98, 'hand_detected': True, ...}

video_result = predictor.predict_video("clip.mp4", sample_every=3)
print(summarise_video(video_result))
# {'majority_gesture': 'Ok', 'majority_share': 0.83, 'mean_confidence': 0.91, ...}

for prediction in predictor.stream_webcam(camera_index=0):
    print(prediction["smoothed_gesture"], prediction["confidence"])
```

The notebook is the primary deliverable and walks through the whole story:

```bash
jupyter notebook notebooks/Hand_Gesture_Recognition.ipynb
```

**Live demo:** just open `index.html` — double-click it, no server, no internet connection, no build
step. It's fully standalone.

- **Segmentation walkthrough** — upload any image and watch the Otsu pipeline run stage by stage
  (blur → threshold → morphology → bounding box → crop), ported to JavaScript.
- **Live gesture prediction** — runs the *actual trained model* client-side: upload a photo, use
  your webcam, or click a real held-out-subject sample frame, and get a prediction with confidence
  bars, entirely in the browser. This isn't a mockup — `src`'s exported HOG+SVM weights are
  evaluated with a JS port of the same Otsu segmentation and HOG feature extraction used in
  training. The JS HOG implementation was checked against `skimage.feature.hog` on real frames
  before shipping (cosine similarity 1.000000, zero max absolute difference against the Python
  output), and the JS linear-SVM decision was checked against `sklearn`'s `decision_function` the
  same way — predictions from the page match `python -m src.predict` bit-for-bit on the same image.
- **Results table** — the training run's metrics are shown directly, no separate step needed.

The model weights, ten real held-out sample frames, and the results table are all **embedded
directly in `index.html`** as inline JSON (~90 KB total) rather than loaded with `fetch()`, so the
page has no dependency on being served over HTTP and works from a `file://` URL, an email
attachment, a USB stick, anywhere.

To refresh the embedded data after retraining:

```bash
python -m src.train --models hog_svm       # trains and saves outputs/models/hog_svm.joblib
python -m src.export_web_model             # -> outputs/models/hog_svm_web.json, sample_crops.json
python -m src.embed_web_assets             # bakes both, plus outputs/reports/results.json, into index.html
```

`embed_web_assets.py` is idempotent — re-running it just replaces the previously embedded JSON, so
`index.html` always reflects whatever you last exported.

## Design notes

- **Caching.** Preprocessed arrays are cached under `outputs/cache/`, keyed by the preprocessing
  configuration, so changing `--representation` or `--image-size` invalidates the cache
  automatically rather than silently serving stale features.
- **Segmentation fallback.** If no connected component exceeds 0.5% of the frame, the full frame is
  used instead of dropping the sample, and the failure rate is logged. A rate above 5% is a warning
  that thresholding is struggling.
- **Uniform model interface.** `fit` / `predict` / `predict_proba` / `save` / `load` across CNN and
  sklearn pipelines, so `train.py` and `evaluate.py` never branch on model type.
- **Determinism.** `set_seed` covers `random`, NumPy and TensorFlow; every estimator takes
  `random_state`.
- **PCA solver.** The baseline uses a fixed 150-component budget with the randomized solver rather
  than a variance target, which would force a full SVD of a 16000×4096 matrix. The variance
  actually retained is logged at fit time.
- **Windows-safe I/O.** Images are read via `np.fromfile` + `cv2.imdecode` rather than `cv2.imread`,
  which fails on non-ASCII paths.

## Known limitations

- Otsu assumes a roughly bimodal histogram. On cluttered RGB scenes it degrades — a skin-colour
  model or a hand-keypoint detector (e.g. MediaPipe) would be the next step.
- `03_fist` vs `04_fist_moved` and `01_palm` vs `08_palm_moved` differ by *motion*, which a single
  frame cannot express. Expect residual confusion between those pairs; it is visible in the
  confusion matrices.
- Ten subjects is a small population. The per-subject standard deviation, not the mean, is the
  meaningful uncertainty.

## Dataset

[LeapGestRecog — GTI-UPM, Kaggle](https://www.kaggle.com/datasets/gti-upm/leapgestrecog)

10 subjects × 10 gestures × 200 frames = 20,000 near-infrared images (Leap Motion sensor).

| id | gesture | id | gesture |
| --- | --- | --- | --- |
| 01 | palm | 06 | index |
| 02 | l | 07 | ok |
| 03 | fist | 08 | palm (moved) |
| 04 | fist (moved) | 09 | c |
| 05 | thumb | 10 | down |
