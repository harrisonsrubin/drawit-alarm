"""Doodle recognizer used to dismiss alarms.

Loads the MobileNetV3 QuickDraw classifier trained by models/train_mobilenet.py
(or the identical `mobilenet_A-I.pt` saved by colab/Nathan_models_A_I.ipynb)
from models/weights/.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.quickdraw import build_mobilenet, normalize_strokes, prep, render, select_categories  # noqa: E402

WEIGHTS_DIR = ROOT / "models" / "weights"
CATEGORIES_URL = (
    "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
)


def _categories_for(weights: Path) -> list[str]:
    meta = weights.with_suffix(".json")
    if meta.exists():
        return json.loads(meta.read_text())["categories"]
    # Colab weights come without metadata: rebuild the list from the letter range
    # in the filename (e.g. mobilenet_A-I.pt) exactly like the notebook does.
    m = re.search(r"_([A-Za-z])-([A-Za-z])\.pt$", weights.name)
    if not m:
        raise FileNotFoundError(f"No category list for {weights.name} (expected {meta.name})")
    with urllib.request.urlopen(CATEGORIES_URL, timeout=15) as r:
        all_cats = r.read().decode().splitlines()
    cats = select_categories(all_cats, m.group(1).lower(), m.group(2).lower())
    meta.write_text(json.dumps({"categories": cats}, indent=2))
    return cats


class Recognizer:
    def __init__(self, weights: Path | None = None):
        if weights is None:
            found = sorted(WEIGHTS_DIR.glob("mobilenet_*.pt"))
            if not found:
                raise FileNotFoundError(
                    f"No weights in {WEIGHTS_DIR}. Run `python -m models.train_mobilenet` "
                    "or copy mobilenet_A-I.pt from Google Drive there."
                )
            weights = found[0]
        self.weights = Path(weights)
        self.categories = _categories_for(self.weights)

        torch.set_num_threads(2)
        self.model = build_mobilenet(len(self.categories), pretrained=False)
        self.model.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def predict(self, strokes, k: int = 5) -> list[tuple[str, float]]:
        """strokes: [[xs], [ys]] in any pixel space -> top-k (category, probability)."""
        strokes = normalize_strokes(strokes)
        if not strokes:
            return []
        img = torch.from_numpy(render(strokes)[None])
        probs = F.softmax(self.model(prep(img, "cpu")), 1)[0].numpy()
        top = np.argsort(-probs)[:k]
        return [(self.categories[i], float(probs[i])) for i in top]


def load_recognizer() -> Recognizer | None:
    try:
        rec = Recognizer()
        print(f"[drawit] loaded {rec.weights.name} ({len(rec.categories)} categories)")
        return rec
    except Exception as e:  # app still works, falls back to a plain Dismiss button
        print(f"[drawit] doodle recognizer unavailable: {e}")
        return None
