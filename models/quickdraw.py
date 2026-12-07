"""Shared QuickDraw code used by training (models/train_mobilenet.py), evaluation
(eval/evaluate.py) and the app.

Mirrors the Colab notebooks exactly so that weights trained in Colab
(`mobilenet_<S>-<E>.pt`, `gru_<S>-<E>.pt`) and weights trained locally are
interchangeable. The bitmap code matches notebook cells 3/6; the stroke-sequence
code (`to_seq`, `StrokeGRU`) matches notebook cells 9/11.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

MAX_LEN = 128      # points per stroke sequence fed to the GRU (notebook cell 9)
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


# --------------------------------------------------------------------------- strokes
def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker line simplification of an (N, 2) polyline."""
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    seg = end - start
    norm = np.hypot(*seg)
    if norm == 0:
        dists = np.hypot(*(points - start).T)
    else:
        dists = np.abs(seg[0] * (points[:, 1] - start[1]) - seg[1] * (points[:, 0] - start[0])) / norm
    i = int(np.argmax(dists))
    if dists[i] <= eps:
        return np.stack([start, end])
    return np.concatenate([_rdp(points[: i + 1], eps)[:-1], _rdp(points[i:], eps)])


def simplify_strokes(strokes, eps: float = 2.0):
    """Apply QuickDraw's RDP simplification (epsilon 2.0) to already-normalized strokes.

    The dataset's "simplified" drawings were reduced this way, so a stroke has a
    handful of points. Canvas strokes have a point every ~2 px; without this step
    they would fill the GRU's 128-point window after one or two strokes and the
    deltas would be far smaller than anything seen in training. Bitmaps don't
    need it (rendering is unaffected).
    """
    out = []
    for xs, ys in strokes:
        pts = _rdp(np.column_stack([xs, ys]).astype(np.float64), eps)
        pts = np.round(pts)
        out.append((pts[:, 0].tolist(), pts[:, 1].tolist()))
    return out


def to_seq(drawing, max_len: int = MAX_LEN):
    """Strokes -> ((L, 3) float32 [dx, dy, pen_lift], stroke end indices) (notebook cell 9).

    dx/dy are deltas between consecutive points divided by 255; the first point is
    absolute. pen_lift is 1 on the last point of every stroke.
    """
    pts, ends = [], []
    for xs, ys in drawing:
        for j, (a, b) in enumerate(zip(xs, ys)):
            pts.append([a, b, 1.0 if j == len(xs) - 1 else 0.0])
        ends.append(len(pts))
    pts = np.array(pts, dtype=np.float32).reshape(-1, 3)
    seq = pts.copy()
    seq[1:, :2] = pts[1:, :2] - pts[:-1, :2]
    seq[:, :2] /= 255.0
    seq = seq[:max_len]
    ends = [e for e in ends if e <= max_len] or [len(seq)]
    return seq, ends


def seq_batch(seqs: list[np.ndarray], device) -> tuple[torch.Tensor, torch.Tensor]:
    """List of (L_i, 3) arrays -> padded (B, L, 3) tensor + lengths."""
    ts = [torch.from_numpy(np.ascontiguousarray(s)) for s in seqs]
    lengths = torch.tensor([len(t) for t in ts])
    x = nn.utils.rnn.pad_sequence(ts, batch_first=True).to(device)
    return x, lengths


class StrokeGRU(nn.Module):
    """Causal Conv1d front end + 2-layer GRU over (dx, dy, pen_lift) (notebook cell 11)."""

    def __init__(self, n_cls: int, hid: int = 128):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(3, 48, 5), nn.Conv1d(48, 64, 5), nn.Conv1d(64, 96, 3)])
        self.pads = [4, 4, 2]
        self.gru = nn.GRU(96, hid, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hid, n_cls)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:  # x: (B, L, 3)
        h = x.transpose(1, 2)
        for conv, p in zip(self.convs, self.pads):
            h = F.relu(conv(F.pad(h, (p, 0))))  # causal padding
        h = h.transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, hn = self.gru(packed)
        return self.fc(hn[-1])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
