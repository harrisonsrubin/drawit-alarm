"""Recreate the QuickDraw classifiers from the Colab notebooks (MobileNetV3 or StrokeGRU).

Usage (from the repo root):
    python -m models.train_mobilenet                    # MobileNet, a-i, 6000/class, 5 epochs
    python -m models.train_mobilenet --start j --end r  # MobileNet for the J-R slice
    python -m models.train_mobilenet --model gru --start s --end z   # StrokeGRU, 10 epochs
    python -m models.train_mobilenet --per-class 1000 --epochs 1   # quick smoke run

Steps (same as the notebook):
  1. Pick every QuickDraw category starting with START..END (a-i -> 157 classes).
  2. Take the first N *recognized* drawings per class from the simplified ndjson.
     Only those lines are streamed and cached (data/raw/), not the full ~60 MB files.
  3. Render to 28x28 bitmaps, split 80/10/10 stratified (random_state=42).
  4. Fine-tune ImageNet MobileNetV3-Small at 64x64 with AdamW for 5 epochs.
  5. Report val accuracy / macro P/R/F1 / ROC-AUC / PR-AUC, save weights.

With --model gru, steps 3-4 instead turn each drawing into a (dx, dy, pen_lift)
sequence (max 128 points) and train the StrokeGRU for 10 epochs, cutting half of
the training sequences at a random stroke boundary (notebook cells 9-12).

Outputs in models/weights/:
  mobilenet_<S>-<E>.pt / gru_<S>-<E>.pt     state_dict (same format as the Colab weights)
  mobilenet_<S>-<E>.json / gru_<S>-<E>.json category list + metrics, read by the app

Full test-set evaluation of every slice lives in eval/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.quickdraw import (StrokeGRU, build_mobilenet, pick_device, prep, render,
                              select_categories, seq_batch, to_seq)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
WEIGHTS = ROOT / "models" / "weights"

CATEGORIES_URL = (
    "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
)
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"


def urlopen(url: str, timeout: int = 60):
    """urllib.request.urlopen, using certifi's CA bundle when available (python.org
    builds on macOS ship without system certificates)."""
    try:
        import ssl

        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    return urllib.request.urlopen(url, timeout=timeout, context=ctx)


# --------------------------------------------------------------------------- data
def fetch_category(cat: str, n: int) -> str:
    """Stream the first n recognized drawings of a category into data/raw/<cat>.ndjson."""
    path = RAW / f"{cat}.ndjson"
    if path.exists():
        with open(path) as f:
            if sum(1 for _ in f) >= n:
                return f"cached  {cat}"
    kept = []
    with urlopen(BASE + quote(cat, safe="") + ".ndjson") as resp:
        for raw in resp:
            d = json.loads(raw)
            if d["recognized"]:
                kept.append(json.dumps({"key_id": d["key_id"], "drawing": d["drawing"]}))
                if len(kept) >= n:
                    break
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(kept) + "\n")
    tmp.rename(path)
    return f"fetched {cat} ({len(kept)})"


def fetch_all(cats: list[str], n: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"downloading first {n} recognized drawings for {len(cats)} categories ...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, msg in enumerate(ex.map(lambda c: fetch_category(c, n), cats), 1):
            print(f"  [{i:3d}/{len(cats)}] {msg}", flush=True)


def load_strokes(cats: list[str], n: int) -> list:
    """Raw strokes in the same order as load_dataset's bitmaps (category, then file order)."""
    missing = [c for c in cats if not (RAW / f"{c}.ndjson").exists()]
    if missing:
        fetch_all(missing, n)
    S = []
    for c in cats:
        with open(RAW / f"{c}.ndjson") as f:
            for k, line in enumerate(f):
                if k >= n:
                    break
                S.append(json.loads(line)["drawing"])
    return S


def all_categories() -> list[str]:
    with urlopen(CATEGORIES_URL, timeout=30) as r:
        return r.read().decode().splitlines()


def split(y: np.ndarray):
    """The notebooks' stratified 80/10/10 split (random_state=42)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=42)
    return tr, va, te


def render_category(args) -> tuple[np.ndarray, list[str]]:
    cat, n = args
    imgs, keys = [], []
    with open(RAW / f"{cat}.ndjson") as f:
        for line in f:
            d = json.loads(line)
            imgs.append(render(d["drawing"]))
            keys.append(d["key_id"])
            if len(imgs) >= n:
                break
    return np.stack(imgs), keys


def load_dataset(cats: list[str], n: int, tag: str):
    cache = CACHE / f"bitmaps_{tag}_n{n}.npz"
    if cache.exists():
        z = np.load(cache)
        if list(z["cats"]) == cats:
            print(f"loaded cached bitmaps {cache.relative_to(ROOT)}")
            return z["X"], z["y"]

    fetch_all(cats, n)

    print("rendering bitmaps ...")
    with Pool() as pool:
        parts = pool.map(render_category, [(c, n) for c in cats])
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([np.full(len(p[0]), i, dtype=np.int64) for i, p in enumerate(parts)])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, cats=np.array(cats))
    return X, y


# --------------------------------------------------------------------------- train
def batches(idx: np.ndarray, bs: int, shuffle: bool):
    if shuffle:
        idx = np.random.permutation(idx)
    for i in range(0, len(idx), bs):
        yield idx[i : i + bs]


@torch.no_grad()
def predict_probs(model, Xt, idx, dev, bs=1024):
    model.eval()
    out = []
    for b in batches(idx, bs, shuffle=False):
        out.append(F.softmax(model(prep(Xt[b], dev)), 1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def gru_predict_probs(gru, SEQ, idx, dev, bs=512, frac=None):
    """Softmax over sequences; with frac, keep only the first ceil(frac * strokes) strokes."""
    gru.eval()
    out = []
    for i in range(0, len(idx), bs):
        seqs = []
        for j in idx[i : i + bs]:
            s, ends = SEQ[j]
            if frac is not None:
                s = s[: ends[max(1, math.ceil(frac * len(ends))) - 1]]
            seqs.append(s)
        x, lengths = seq_batch(seqs, dev)
        out.append(F.softmax(gru(x, lengths), 1).cpu().numpy())
    return np.concatenate(out)


def train_gru(cats, y, tr, va, args, dev, tag):
    """Notebook cells 9-12: StrokeGRU with random stroke-boundary truncation."""
    S = load_strokes(cats, args.per_class)
    assert len(S) == len(y), "stroke and bitmap datasets are out of sync"
    SEQ = [to_seq(s) for s in S]
    lens = np.array([len(s) for s, _ in SEQ])
    print(f"median points {np.median(lens):.0f}   truncated by MAX_LEN {(lens == 128).mean():.2%}")

    gru = StrokeGRU(len(cats)).to(dev)
    print(sum(p.numel() for p in gru.parameters()), "params")
    opt = torch.optim.AdamW(gru.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    yt = torch.from_numpy(y)

    for epoch in range(args.epochs):
        gru.train()
        total, t0 = 0.0, time.time()
        for b in batches(tr, args.batch_size, shuffle=True):
            seqs = []
            for j in b:
                s, ends = SEQ[j]
                L = random.choice(ends) if random.random() < 0.5 else len(s)
                seqs.append(s[:L])
            x, lengths = seq_batch(seqs, dev)
            opt.zero_grad()
            loss = loss_fn(gru(x, lengths), yt[b].to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
        va_acc = (gru_predict_probs(gru, SEQ, va, dev).argmax(1) == y[va]).mean()
        print(f"epoch {epoch}  train loss {total/len(tr):.4f}  val acc {va_acc:.4f}  ({time.time()-t0:.0f}s)",
              flush=True)
    return gru, gru_predict_probs(gru, SEQ, va, dev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mobilenet", "gru"], default="mobilenet")
    ap.add_argument("--start", default="a")
    ap.add_argument("--end", default="i")
    ap.add_argument("--per-class", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=None, help="default: 5 (mobilenet) / 10 (gru)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = 5 if args.model == "mobilenet" else 10

    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 precision_recall_fscore_support, roc_auc_score)
    from sklearn.preprocessing import label_binarize

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    tag = f"{args.start.upper()}-{args.end.upper()}"

    all_cats = all_categories()
    cats = select_categories(all_cats, args.start, args.end)
    print(f"Training on {len(cats)} of {len(all_cats)} categories")

    X, y = load_dataset(cats, args.per_class, tag)
    print("dataset", X.shape, "min/max per class", np.bincount(y).min(), np.bincount(y).max())

    tr, va, te = split(y)
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")

    dev = args.device or pick_device()
    print("device", dev)

    if args.model == "gru":
        model, P = train_gru(cats, y, tr, va, args, dev, tag)
        test_acc = None
    else:
        model, P, test_acc = train_mobilenet(cats, X, y, tr, va, te, args, dev)

    # ---- evaluation (notebook cell 8); see eval/evaluate.py for the full test-set report
    yv, pred = y[va], P.argmax(1)
    Y1 = label_binarize(yv, classes=range(len(cats)))
    prec, rec, f1, _ = precision_recall_fscore_support(yv, pred, average="macro", zero_division=0)
    top3 = (np.argsort(-P, 1)[:, :3] == yv[:, None]).any(1).mean()
    metrics = {
        "val_accuracy": float(accuracy_score(yv, pred)),
        "val_top3_accuracy": float(top3),
        "val_macro_precision": float(prec),
        "val_macro_recall": float(rec),
        "val_macro_f1": float(f1),
        "val_roc_auc": float(roc_auc_score(Y1, P, average="macro")),
        "val_pr_auc": float(average_precision_score(Y1, P, average="macro")),
    }
    if test_acc is not None:
        metrics["test_accuracy"] = float(test_acc)
    for k, v in metrics.items():
        print(f"{k:22s} {v:.4f}")

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    pt = WEIGHTS / f"{args.model}_{tag}.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, pt)
    pt.with_suffix(".json").write_text(json.dumps({
        "categories": cats,
        "per_class": args.per_class,
        "epochs": args.epochs,
        "metrics": metrics,
    }, indent=2))
    print("saved", pt.relative_to(ROOT))


def train_mobilenet(cats, X, y, tr, va, te, args, dev):
    model = build_mobilenet(len(cats)).to(dev)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)

    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 3e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total, t0 = 0.0, time.time()
        for b in batches(tr, args.batch_size, shuffle=True):
            yb = yt[b].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(prep(Xt[b], dev)), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        va_acc = (predict_probs(model, Xt, va, dev).argmax(1) == y[va]).mean()
        print(f"epoch {epoch}  train loss {total/len(tr):.4f}  val acc {va_acc:.4f}  ({time.time()-t0:.0f}s)",
              flush=True)

    P = predict_probs(model, Xt, va, dev)
    test_acc = (predict_probs(model, Xt, te, dev).argmax(1) == y[te]).mean()
    return model, P, test_acc


if __name__ == "__main__":
    main()
