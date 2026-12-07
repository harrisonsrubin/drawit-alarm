"""Evaluate every trained slice the same way and write all report numbers to eval/results/.

Usage (from the repo root):
    python -m eval.evaluate                       # every slice in models/weights/, test split
    python -m eval.evaluate --slices S-Z          # one slice
    python -m eval.evaluate --split val           # validation split (matches the notebooks)
    python -m eval.evaluate --sim-per-class 5     # faster dismissal simulation
    python -m eval.evaluate --from-json           # rebuild summary.md/.csv from saved <slice>.json

For each slice (A-I, J-R, S-Z) and each available model (MobileNet; StrokeGRU and the
MobileNet+GRU blend if gru_<S>-<E>.pt is in models/weights/):
  1. Rebuilds the notebooks' data and 80/10/10 split (first 6000 recognized drawings
     per class, random_state=42). Data is cached in data/ (gitignored) and shared
     with models/train_mobilenet.py.
  2. Classification metrics on the split: accuracy, macro P/R/F1, ROC-AUC, PR-AUC,
     top-1/3/5 accuracy.
  3. Accuracy on partial drawings (25/50/75/100% of strokes), as in notebook cells 13-14.
  4. Model size and CPU latency for one drawing, as the app runs it.
  5. Most-confused class pairs and per-class accuracy.
  6. Dismissal simulation: replays drawings stroke by stroke through the app's exact
     pipeline (recognizer.SliceModel) and records how many strokes it takes before the
     target is in the top 3, i.e. when the alarm would stop.

Outputs:
  eval/results/<slice>.json           every number for that slice
  eval/results/per_class_<slice>.csv  per-class accuracy (MobileNet)
  eval/results/partial_<slice>.png    partial-drawing accuracy plot
  eval/results/summary.md / .csv      tables across slices, ready for the report
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from models.quickdraw import n_params, pick_device, prep, render, to_seq  # noqa: E402
from models.train_mobilenet import (  # noqa: E402
    gru_predict_probs,
    load_dataset,
    load_strokes,
    predict_probs,
    split,
)
from recognizer import GRU_WEIGHT, WEIGHTS_DIR, SliceModel  # noqa: E402

OUT = ROOT / "eval" / "results"
FRACS = [0.25, 0.5, 0.75, 1.0]
TOP_K_APP = 3


# --------------------------------------------------------------------------- metrics
def classification_metrics(P: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 precision_recall_fscore_support, roc_auc_score)
    from sklearn.preprocessing import label_binarize

    pred = P.argmax(1)
    Y1 = label_binarize(y, classes=range(P.shape[1]))
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    order = np.argsort(-P, 1)
    out = {
        "accuracy": accuracy_score(y, pred),
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
        "roc_auc": roc_auc_score(Y1, P, average="macro"),
        "pr_auc": average_precision_score(Y1, P, average="macro"),
    }
    for k in (1, 3, 5):
        out[f"top{k}_accuracy"] = (order[:, :k] == y[:, None]).any(1).mean()
    return {k: float(v) for k, v in out.items()}


def confusions(P: np.ndarray, y: np.ndarray, cats: list[str], n: int = 15):
    pred = P.argmax(1)
    pairs: dict[tuple[int, int], int] = {}
    for t, p in zip(y, pred):
        if t != p:
            pairs[(t, p)] = pairs.get((t, p), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:n]
    per_class = [(cats[c], float((pred[y == c] == c).mean()), int((y == c).sum())) for c in range(len(cats))]
    return [{"true": cats[t], "predicted": cats[p], "count": c} for (t, p), c in top], per_class


# --------------------------------------------------------------------------- partial drawings
@torch.no_grad()
def mobilenet_partial_probs(model, S, idx, frac, dev, bs=512):
    """Notebook cell 14: render the first ceil(frac * n_strokes) strokes."""
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        imgs = []
        for j in idx[i : i + bs]:
            k = max(1, math.ceil(frac * len(S[j])))
            imgs.append(render(S[j][:k]))
        xb = torch.from_numpy(np.stack(imgs))
        out.append(torch.softmax(model(prep(xb, dev)), 1).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- app-level
def latency_ms(sl: SliceModel, drawing, mode: str, runs: int = 30) -> float:
    sl.probs([drawing], mode)  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sl.probs([drawing], mode)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def simulate_dismissal(sl: SliceModel, S, y, idx, mode: str, bs: int = 256) -> dict:
    """Feed each drawing to the app pipeline one stroke at a time (the app predicts after
    every finished stroke) and record the first stroke at which the target is in the top 3."""
    prefixes, owners = [], []
    for j in idx:
        for k in range(1, len(S[j]) + 1):
            prefixes.append(S[j][:k])
            owners.append(j)
    hits = np.zeros(len(prefixes), dtype=bool)
    for i in range(0, len(prefixes), bs):
        P = sl.probs(prefixes[i : i + bs], mode, normalized=False)
        top = np.argsort(-P, 1)[:, :TOP_K_APP]
        hits[i : i + bs] = (top == y[np.array(owners[i : i + bs])][:, None]).any(1)

    strokes_needed, fractions, n_strokes = [], [], []
    pos = 0
    for j in idx:
        n = len(S[j])
        h = hits[pos : pos + n]
        pos += n
        n_strokes.append(n)
        if h.any():
            first = int(np.argmax(h)) + 1
            strokes_needed.append(first)
            fractions.append(first / n)
    solved = len(strokes_needed)
    return {
        "drawings": len(idx),
        "solved_rate": solved / len(idx),
        "mean_strokes_to_dismiss": float(np.mean(strokes_needed)) if solved else None,
        "median_strokes_to_dismiss": float(np.median(strokes_needed)) if solved else None,
        "mean_fraction_of_drawing": float(np.mean(fractions)) if solved else None,
        "mean_strokes_per_drawing": float(np.mean(n_strokes)),
        "dismissed_by_stroke": {
            str(k): float(sum(s <= k for s in strokes_needed) / len(idx)) for k in (1, 2, 3, 5)
        },
    }


# --------------------------------------------------------------------------- per slice
def evaluate_slice(tag: str, args, dev: str) -> dict:
    sl = SliceModel.load(WEIGHTS_DIR / f"mobilenet_{tag}.pt")
    cats = sl.categories
    modes = ["mobilenet"] + (["gru", "blend"] if sl.gru is not None else [])
    print(f"\n=== {tag}: {len(cats)} classes, models: {', '.join(modes)}")

    X, y = load_dataset(cats, args.per_class, tag)
    S = load_strokes(cats, args.per_class)
    assert len(S) == len(y), "stroke and bitmap datasets are out of sync"
    tr, va, te = split(y)
    idx = te if args.split == "test" else va
    ye = y[idx]
    print(f"{args.split} split: {len(idx)} drawings")

    # ---- full-drawing probabilities on the evaluation split
    sl.mobilenet.to(dev)
    probs = {"mobilenet": predict_probs(sl.mobilenet, torch.from_numpy(X), idx, dev)}
    partial = {"mobilenet": [float((mobilenet_partial_probs(sl.mobilenet, S, idx, f, dev).argmax(1) == ye).mean())
                             for f in FRACS]}
    if sl.gru is not None:
        sl.gru.to(dev)
        SEQ = {int(j): to_seq(S[j]) for j in idx}
        seq_list = [SEQ[int(j)] for j in idx]
        local = np.arange(len(idx))
        probs["gru"] = gru_predict_probs(sl.gru, seq_list, local, dev)
        probs["blend"] = (1 - GRU_WEIGHT) * probs["mobilenet"] + GRU_WEIGHT * probs["gru"]
        g_part, b_part = [], []
        for f in FRACS:
            pg = gru_predict_probs(sl.gru, seq_list, local, dev, frac=f)
            pm = mobilenet_partial_probs(sl.mobilenet, S, idx, f, dev)
            g_part.append(float((pg.argmax(1) == ye).mean()))
            b_part.append(float((((1 - GRU_WEIGHT) * pm + GRU_WEIGHT * pg).argmax(1) == ye).mean()))
        partial["gru"], partial["blend"] = g_part, b_part
        sl.gru.to("cpu").eval()
    sl.mobilenet.to("cpu").eval()

    metrics = {m: classification_metrics(P, ye) for m, P in probs.items()}
    for m, v in metrics.items():
        print(f"  {m:9s} acc {v['accuracy']:.4f}  top3 {v['top3_accuracy']:.4f}  F1 {v['macro_f1']:.4f}")
    for m, accs in partial.items():
        print(f"  partial {m:9s} " + "  ".join(f"{int(f*100)}%: {a:.3f}" for f, a in zip(FRACS, accs)))

    pairs, per_class = confusions(probs["mobilenet"], ye, cats)

    # ---- size and latency, single drawing on CPU exactly like the app
    sample = S[int(idx[0])]
    size = {"mobilenet": n_params(sl.mobilenet)}
    if sl.gru is not None:
        size["gru"] = n_params(sl.gru)
    latency = {m: latency_ms(sl, sample, m) for m in modes}

    # ---- dismissal simulation
    rng = np.random.default_rng(0)
    sim_idx = np.concatenate([
        rng.choice(idx[ye == c], size=min(args.sim_per_class, int((ye == c).sum())), replace=False)
        for c in range(len(cats))
    ]) if args.sim_per_class > 0 else np.array([], dtype=int)
    simulation = {}
    if len(sim_idx):
        for m in modes:
            t0 = time.time()
            simulation[m] = simulate_dismissal(sl, S, y, sim_idx, m)
            r = simulation[m]
            print(f"  dismissal {m:9s} solved {r['solved_rate']:.3f}  "
                  f"mean strokes {r['mean_strokes_to_dismiss']}  ({time.time()-t0:.0f}s)")

    result = {
        "slice": tag,
        "n_classes": len(cats),
        "split": args.split,
        "n_eval": int(len(idx)),
        "per_class_drawings": args.per_class,
        "gru_weight_in_blend": GRU_WEIGHT if sl.gru is not None else None,
        "metrics": metrics,
        "partial_fractions": FRACS,
        "partial_accuracy": partial,
        "params": size,
        "cpu_latency_ms": latency,
        "dismissal_simulation": simulation,
        "most_confused": pairs,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(result, indent=2))
    with open(OUT / f"per_class_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "accuracy", "n"])
        w.writerows(sorted(per_class, key=lambda r: r[1]))
    plot_partial(tag, partial)
    return result


def plot_partial(tag: str, partial: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, skipping plot)")
        return
    labels = {"mobilenet": "MobileNet (bitmap)", "gru": "GRU (strokes)", "blend": "Blend"}
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m, accs in partial.items():
        ax.plot([f * 100 for f in FRACS], accs, marker="o", label=labels[m])
    ax.set_xlabel("% of strokes seen")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Accuracy on partial drawings ({tag})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(OUT / f"partial_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- summary
def write_summary(results: list[dict]) -> None:
    def f(v):
        return "—" if v is None else f"{v:.3f}"

    rows, md = [], []
    md.append(f"# Evaluation summary ({results[0]['split']} split)\n")
    md.append("## Classification\n")
    md.append("| Slice | Model | Classes | Accuracy | Top-3 | Top-5 | Macro F1 | ROC-AUC | PR-AUC | Params | CPU ms |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        for m, v in r["metrics"].items():
            params = r["params"].get(m) if m != "blend" else sum(r["params"].values())
            md.append(f"| {r['slice']} | {m} | {r['n_classes']} | {f(v['accuracy'])} | {f(v['top3_accuracy'])} | "
                      f"{f(v['top5_accuracy'])} | {f(v['macro_f1'])} | {f(v['roc_auc'])} | {f(v['pr_auc'])} | "
                      f"{params:,} | {r['cpu_latency_ms'][m]:.1f} |")
            rows.append({"slice": r["slice"], "model": m, "n_classes": r["n_classes"], **v,
                         "params": params, "cpu_latency_ms": r["cpu_latency_ms"][m],
                         **{f"partial_{int(fr*100)}": a for fr, a in zip(FRACS, r["partial_accuracy"][m])},
                         **{f"sim_{k}": v2 for k, v2 in r["dismissal_simulation"].get(m, {}).items()
                            if not isinstance(v2, dict)}})

    md.append("\n## Accuracy on partial drawings\n")
    md.append("| Slice | Model | " + " | ".join(f"{int(x*100)}%" for x in FRACS) + " |")
    md.append("|---|---|" + "---|" * len(FRACS))
    for r in results:
        for m, accs in r["partial_accuracy"].items():
            md.append(f"| {r['slice']} | {m} | " + " | ".join(f(a) for a in accs) + " |")

    if any(r["dismissal_simulation"] for r in results):
        md.append("\n## Dismissal simulation (target in top 3, checked after each stroke)\n")
        md.append("| Slice | Model | Drawings | Dismissed | Mean strokes | Mean % of drawing | By stroke 1 | By stroke 3 |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in results:
            for m, s in r["dismissal_simulation"].items():
                md.append(f"| {r['slice']} | {m} | {s['drawings']} | {f(s['solved_rate'])} | "
                          f"{f(s['mean_strokes_to_dismiss'])} | {f(s['mean_fraction_of_drawing'])} | "
                          f"{f(s['dismissed_by_stroke']['1'])} | {f(s['dismissed_by_stroke']['3'])} |")

    md.append("\n## Most confused pairs (MobileNet)\n")
    for r in results:
        md.append(f"**{r['slice']}:** " + ", ".join(
            f"{p['true']} → {p['predicted']} ({p['count']})" for p in r["most_confused"][:8]) + "\n")

    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    with open(OUT / "summary.csv", "w", newline="") as fh:
        keys = list(dict.fromkeys(k for row in rows for k in row))  # first-seen order
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT}/summary.md and summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slices", nargs="*", default=None, help="e.g. A-I J-R S-Z (default: all in models/weights)")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--per-class", type=int, default=6000)
    ap.add_argument("--sim-per-class", type=int, default=20,
                    help="drawings per class for the dismissal simulation (0 to skip)")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    ap.add_argument("--from-json", action="store_true",
                    help="skip evaluation; combine the saved eval/results/<slice>.json files "
                         "(e.g. from separate per-slice runs) into summary.md/.csv")
    args = ap.parse_args()

    if args.from_json:
        files = [OUT / f"{t}.json" for t in args.slices] if args.slices else sorted(OUT.glob("?-?.json"))
        results = [json.loads(f.read_text()) for f in files]
        if not results:
            sys.exit(f"no <slice>.json files in {OUT}")
        if len({r["split"] for r in results}) > 1:
            sys.exit("the saved results mix test and val splits; re-run them on one split")
        print("combining", ", ".join(r["slice"] for r in results))
        write_summary(results)
        return

    tags = args.slices or [p.stem.removeprefix("mobilenet_") for p in sorted(WEIGHTS_DIR.glob("mobilenet_*.pt"))]
    dev = args.device or pick_device()
    print("device", dev, "slices", tags)
    torch.manual_seed(0)
    results = [evaluate_slice(t, args, dev) for t in tags]
    write_summary(results)


if __name__ == "__main__":
    main()
