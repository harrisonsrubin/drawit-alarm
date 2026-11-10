"""Shared QuickDraw code used by both training (models/train_mobilenet.py) and the app.

Mirrors colab/Nathan_models_A_I.ipynb exactly so that weights trained in Colab
(`mobilenet_A-I.pt`) and weights trained locally are interchangeable.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

IMG_SIZE = 28      # stored bitmap size (notebook: render(size=28))
NET_SIZE = 64      # size fed to MobileNet (notebook: F.interpolate(size=64))
LINE_WIDTH = 12    # stroke width on the 256x256 canvas

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def select_categories(all_cats: list[str], start: str = "a", end: str = "i") -> list[str]:
    """Every category whose first letter is in [start, end], sorted (notebook cell 2)."""
    return sorted(c for c in all_cats if start <= c[0].lower() <= end)


def render(strokes, size: int = IMG_SIZE, lw: int = LINE_WIDTH) -> np.ndarray:
    """QuickDraw strokes [[xs], [ys]] in 0..255 space -> uint8 (size, size) bitmap."""
    img = Image.new("L", (256, 256), 0)
    d = ImageDraw.Draw(img)
    for xs, ys in strokes:
        pts = list(zip(xs, ys))
        if len(pts) == 1:  # a single tap still leaves a dot
            pts = pts * 2
        d.line(pts, fill=255, width=lw)
    return np.array(img.resize((size, size), Image.BILINEAR))


def normalize_strokes(strokes):
    """Raw canvas strokes -> QuickDraw 'simplified' coordinate space.

    The dataset aligns each drawing to the top-left (min = 0) and scales it
    uniformly so the larger side spans 0..255. Canvas drawings must get the same
    treatment or the model sees something very different from its training data.
    """
    strokes = [(list(xs), list(ys)) for xs, ys in strokes if len(xs)]
    if not strokes:
        return []
    all_x = [x for xs, _ in strokes for x in xs]
    all_y = [y for _, ys in strokes for y in ys]
    min_x, min_y = min(all_x), min(all_y)
    span = max(max(all_x) - min_x, max(all_y) - min_y) or 1.0
    scale = 255.0 / span
    return [
        ([(x - min_x) * scale for x in xs], [(y - min_y) * scale for y in ys])
        for xs, ys in strokes
    ]


def prep(xb: torch.Tensor, device) -> torch.Tensor:
    """uint8 (B, 28, 28) -> normalized float (B, 3, 64, 64) (notebook cell 6)."""
    xb = xb.to(device).float().div(255).unsqueeze(1)
    xb = F.interpolate(xb, size=NET_SIZE, mode="bilinear", align_corners=False)
    return (xb.repeat(1, 3, 1, 1) - _MEAN.to(device)) / _STD.to(device)


def build_mobilenet(n_classes: int, pretrained: bool = True) -> nn.Module:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(1024, n_classes)
    return model


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
