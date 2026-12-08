"""Doodle recognizer used to dismiss alarms.

Loads every QuickDraw slice in models/weights/ (mobilenet_A-I.pt, mobilenet_J-R.pt,
mobilenet_S-Z.pt, trained in the Colab notebooks or by models/train_mobilenet.py),
so the app can ask for any of the 345 categories.

Each slice was trained separately, so their probabilities can't be compared with
each other. Instead a prediction is *routed by target*: the drawing is classified
by the model of the slice that contains the word the user was asked to draw
(option A in the project plan). The guesses therefore come from that slice's
90-157 classes, not from all 345.

If a slice also has StrokeGRU weights (gru_<S>-<E>.pt, saved by the notebooks to
Google Drive), its predictions are blended with MobileNet's: the GRU is better on
partially drawn doodles, MobileNet on finished ones. Set DRAWIT_MODE to
`mobilenet`, `gru` or `blend` to force one mode.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.quickdraw import (  # noqa: E402
    StrokeGRU,
    build_mobilenet,
    normalize_strokes,
    prep,
    render,
    select_categories,
    seq_batch,
    simplify_strokes,
    to_seq,
)

WEIGHTS_DIR = ROOT / "models" / "weights"
CATEGORIES_URL = (
    "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
)
MODES = ("mobilenet", "gru", "blend")
GRU_WEIGHT = 0.5  # share of the GRU in "blend" mode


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


def _load(model: torch.nn.Module, path: Path) -> torch.nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@dataclass
class SliceModel:
    """The MobileNet (and optional GRU) trained on one alphabetical slice."""

    tag: str
    categories: list[str]
    mobilenet: torch.nn.Module
    gru: torch.nn.Module | None = None

    @classmethod
    def load(cls, mobilenet_path: Path) -> "SliceModel":
        tag = mobilenet_path.stem.removeprefix("mobilenet_")
        cats = _categories_for(mobilenet_path)
        mob = _load(build_mobilenet(len(cats), pretrained=False), mobilenet_path)
        gru_path = mobilenet_path.with_name(f"gru_{tag}.pt")
        gru = _load(StrokeGRU(len(cats)), gru_path) if gru_path.exists() else None
        return cls(tag, cats, mob, gru)

    def resolve_mode(self, mode: str) -> str:
        if mode in ("gru", "blend") and self.gru is None:
            return "mobilenet"
        return mode

    @torch.no_grad()
    def probs(self, drawings: list, mode: str = "blend", normalized: bool = False) -> np.ndarray:
        """Batch of drawings ([[xs], [ys]] strokes each) -> (B, n_classes) probabilities.

        normalized=False applies the same steps as the live app: QuickDraw-style
        normalization, plus RDP simplification for the GRU. Pass normalized=True
        for drawings that are already in the dataset's format.
        """
        mode = self.resolve_mode(mode)
        if not normalized:
            drawings = [normalize_strokes(d) for d in drawings]
        out = 0.0
        if mode in ("mobilenet", "blend"):
            imgs = torch.from_numpy(np.stack([render(d) for d in drawings]))
            p_mob = F.softmax(self.mobilenet(prep(imgs, "cpu")), 1).numpy()
            out = p_mob if mode == "mobilenet" else (1 - GRU_WEIGHT) * p_mob
        if mode in ("gru", "blend"):
            seqs = [to_seq(d if normalized else simplify_strokes(d))[0] for d in drawings]
            p_gru = F.softmax(self.gru(*seq_batch(seqs, "cpu")), 1).numpy()
            out = p_gru if mode == "gru" else out + GRU_WEIGHT * p_gru
        return out


class Recognizer:
    def __init__(self, weights_dir: Path = WEIGHTS_DIR, mode: str | None = None):
        found = sorted(Path(weights_dir).glob("mobilenet_*.pt"))
        if not found:
            raise FileNotFoundError(
                f"No weights in {weights_dir}. Run `python -m models.train_mobilenet` "
                "or copy mobilenet_<S>-<E>.pt from Google Drive there."
            )
        torch.set_num_threads(2)
        self.slices = [SliceModel.load(p) for p in found]
        self._slice_of = {c: s for s in self.slices for c in s.categories}
        self.categories = sorted(self._slice_of)

        mode = mode or os.environ.get("DRAWIT_MODE") or "blend"
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode

    def slice_for(self, target: str | None) -> SliceModel:
        return self._slice_of.get(target, self.slices[0])

    def describe(self) -> str:
        parts = [f"{s.tag} ({len(s.categories)}, {s.resolve_mode(self.mode)})" for s in self.slices]
        return f"{len(self.categories)} categories: " + ", ".join(parts)

    def predict(self, strokes, target: str | None = None, k: int = 5) -> list[tuple[str, float]]:
        """strokes: [[xs], [ys]] in any pixel space -> top-k (category, probability).

        Uses the model of the slice that contains `target`.
        """
        strokes = normalize_strokes(strokes)
        if not strokes:
            return []
        sl = self.slice_for(target)
        probs = sl.probs([strokes], self.mode, normalized=False)[0]
        top = np.argsort(-probs)[:k]
        return [(sl.categories[i], float(probs[i])) for i in top]


def load_recognizer() -> Recognizer | None:
    try:
        rec = Recognizer()
        print(f"[drawit] loaded {rec.describe()}")
        return rec
    except Exception as e:  # app still works, falls back to a plain Dismiss button
        print(f"[drawit] doodle recognizer unavailable: {e}")
        return None
