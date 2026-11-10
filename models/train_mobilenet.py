"""Recreate the MobileNetV3 QuickDraw classifier from colab/Nathan_models_A_I.ipynb.

Usage (from the repo root):
    python -m models.train_mobilenet                    # a-i, 6000/class, 5 epochs
    python -m models.train_mobilenet --per-class 1000 --epochs 1   # quick smoke run

Steps (same as the notebook):
  1. Pick every QuickDraw category starting with START..END (a-i -> 157 classes).
  2. Take the first N *recognized* drawings per class from the simplified ndjson.
     Only those lines are streamed and cached (data/raw/), not the full ~60 MB files.
  3. Render to 28x28 bitmaps, split 80/10/10 stratified (random_state=42).
  4. Fine-tune ImageNet MobileNetV3-Small at 64x64 with AdamW for 5 epochs.
  5. Report val accuracy / macro P/R/F1 / ROC-AUC / PR-AUC, save weights.

Outputs in models/weights/:
  mobilenet_<S>-<E>.pt          state_dict (same format as the Colab weights)
  mobilenet_<S>-<E>.json        category list + metrics, read by the app
"""

from __future__ import annotations

import argparse
import json
import os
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

from models.quickdraw import build_mobilenet, pick_device, prep, render, select_categories

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
WEIGHTS = ROOT / "models" / "weights"

CATEGORIES_URL = (
    "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
)
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"


# --------------------------------------------------------------------------- data
def fetch_category(cat: str, n: int) -> str:
    """Stream the first n recognized drawings of a category into data/raw/<cat>.ndjson."""
    path = RAW / f"{cat}.ndjson"
    if path.exists():
        with open(path) as f:
            if sum(1 for _ in f) >= n:
                return f"cached  {cat}"
    kept = []
    with urllib.request.urlopen(BASE + quote(cat, safe="") + ".ndjson", timeout=60) as resp:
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

    RAW.mkdir(parents=True, exist_ok=True)
    print(f"downloading first {n} recognized drawings for {len(cats)} categories ...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        for i, msg in enumerate(ex.map(lambda c: fetch_category(c, n), cats), 1):
            print(f"  [{i:3d}/{len(cats)}] {msg}", flush=True)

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="a")
    ap.add_argument("--end", default="i")
    ap.add_argument("--per-class", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    args = ap.parse_args()

    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 precision_recall_fscore_support, roc_auc_score)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import label_binarize

    torch.manual_seed(0)
    np.random.seed(0)
    tag = f"{args.start.upper()}-{args.end.upper()}"

    with urllib.request.urlopen(CATEGORIES_URL) as r:
        all_cats = r.read().decode().splitlines()
    cats = select_categories(all_cats, args.start, args.end)
    print(f"Training on {len(cats)} of {len(all_cats)} categories")

    X, y = load_dataset(cats, args.per_class, tag)
    print("dataset", X.shape, "min/max per class", np.bincount(y).min(), np.bincount(y).max())

    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=42)
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")

    dev = args.device or pick_device()
    print("device", dev)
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

    # ---- evaluation (notebook cell 8)
    P = predict_probs(model, Xt, va, dev)
    yv, pred = y[va], P.argmax(1)
    Y1 = label_binarize(yv, classes=range(len(cats)))
    prec, rec, f1, _ = precision_recall_fscore_support(yv, pred, average="macro", zero_division=0)
    top3 = (np.argsort(-P, 1)[:, :3] == yv[:, None]).any(1).mean()
    test_acc = (predict_probs(model, Xt, te, dev).argmax(1) == y[te]).mean()
    metrics = {
        "val_accuracy": float(accuracy_score(yv, pred)),
        "val_top3_accuracy": float(top3),
        "val_macro_precision": float(prec),
        "val_macro_recall": float(rec),
        "val_macro_f1": float(f1),
        "val_roc_auc": float(roc_auc_score(Y1, P, average="macro")),
        "val_pr_auc": float(average_precision_score(Y1, P, average="macro")),
        "test_accuracy": float(test_acc),
    }
    for k, v in metrics.items():
        print(f"{k:22s} {v:.4f}")

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    pt = WEIGHTS / f"mobilenet_{tag}.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, pt)
    (WEIGHTS / f"mobilenet_{tag}.json").write_text(json.dumps({
        "categories": cats,
        "per_class": args.per_class,
        "epochs": args.epochs,
        "metrics": metrics,
    }, indent=2))
    print("saved", pt.relative_to(ROOT))


if __name__ == "__main__":
    main()
