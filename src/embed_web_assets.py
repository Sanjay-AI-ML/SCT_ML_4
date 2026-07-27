"""Bake outputs/ JSON assets directly into index.html.

``index.html``'s "Live gesture prediction" section needs three things at
runtime: the exported model weights (``hog_svm_web.json``), a few real sample
crops (``sample_crops.json``), and the training results (``results.json``).
Loading them with ``fetch()`` requires the page to be served over HTTP, which
defeats the point of a demo someone should be able to just double-click.

This script embeds all three directly into the page as
``<script type="application/json">`` blocks, so the file works completely
standalone -- open it straight from disk, no server, no network. The page's
JS reads the embedded blocks first and only falls back to ``fetch()`` if
they're empty (e.g. someone hand-edited the file).

Usage
-----
::

    python -m src.train --models hog_svm     # (re)produces outputs/models/hog_svm.joblib
    python -m src.export_web_model            # -> outputs/models/hog_svm_web.json, sample_crops.json
    python -m src.embed_web_assets            # bakes them into index.html
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional, Sequence

from .config import Config, get_logger

LOGGER = get_logger("embed_web_assets")

_MARKERS = {
    "__EMBEDDED_HOG_SVM_MODEL_JSON__": ("outputs/models/hog_svm_web.json", True),
    "__EMBEDDED_SAMPLE_CROPS_JSON__": ("outputs/models/sample_crops.json", False),
    "__EMBEDDED_RESULTS_JSON__": ("outputs/reports/results.json", False),
}

# Matches `<script type="application/json" id="...">...marker-or-JSON...</script>`
# for exactly the three ids this script manages, so re-running it is idempotent
# (it replaces whatever JSON is already embedded, not just the raw markers).
_BLOCK_RE = re.compile(
    r'(<script type="application/json" id="(embedded-hog-svm-model|embedded-sample-crops|embedded-results)">\n)'
    r".*?"
    r"(\n</script>)",
    re.S,
)

_ID_TO_MARKER = {
    "embedded-hog-svm-model": "__EMBEDDED_HOG_SVM_MODEL_JSON__",
    "embedded-sample-crops": "__EMBEDDED_SAMPLE_CROPS_JSON__",
    "embedded-results": "__EMBEDDED_RESULTS_JSON__",
}


def embed(cfg: Config, html_path: Path, required: bool = True) -> Path:
    """Replace the embedded-JSON blocks in ``html_path`` with current data.

    Parameters
    ----------
    required:
        If ``True``, missing the model export (``hog_svm_web.json``) is an
        error. The other two assets (sample crops, results) are optional --
        their blocks are left empty and the page falls back to its normal
        "not available yet" messaging.
    """
    html = html_path.read_text(encoding="utf-8")

    payloads: dict[str, str] = {}
    for _marker_id, marker in _ID_TO_MARKER.items():
        rel_path, is_required = _MARKERS[marker]
        path = cfg.project_root / rel_path
        if not path.is_file():
            if is_required and required:
                raise FileNotFoundError(
                    f"{path} not found. Run `python -m src.export_web_model` first."
                )
            LOGGER.warning("%s not found -- leaving that block empty", path)
            payloads[marker] = ""
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        payloads[marker] = json.dumps(data, separators=(",", ":"))
        LOGGER.info("Embedding %s (%.0f KB)", rel_path, len(payloads[marker]) / 1024)

    def _replace(match: re.Match) -> str:
        block_id = match.group(2)
        marker = _ID_TO_MARKER[block_id]
        return match.group(1) + payloads[marker] + match.group(3)

    new_html, n_subs = _BLOCK_RE.subn(_replace, html)
    if n_subs != 3:
        raise RuntimeError(
            f"Expected to replace 3 embedded-data blocks in {html_path}, found {n_subs}. "
            "The page's markup may have changed -- check the <script type=\"application/json\"> "
            "blocks near the end of <body>."
        )

    html_path.write_text(new_html, encoding="utf-8")
    LOGGER.info("Updated %s", html_path)
    return html_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.embed_web_assets",
        description="Embed outputs/ JSON assets into index.html for a fully standalone demo page.",
    )
    parser.add_argument(
        "--html", type=Path, default=None, help="Path to index.html (defaults to project root)."
    )
    parser.add_argument(
        "--allow-missing-model",
        action="store_true",
        help="Don't error if hog_svm_web.json is missing; leave that block empty instead.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()
    html_path = args.html or (cfg.project_root / "index.html")
    if not html_path.is_file():
        LOGGER.error("%s not found", html_path)
        return 1
    try:
        embed(cfg, html_path, required=not args.allow_missing_model)
    except (FileNotFoundError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
