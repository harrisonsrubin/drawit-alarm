# drawit-alarm
DrawIt Alarm Clock: Stroke-Based Doodle Recognition to Dismiss Your Alarm

**Try it:** https://harrisonsrubin.github.io/drawit-alarm/web/ (runs entirely in the browser) ·
**Project page:** https://harrisonsrubin.github.io/drawit-alarm/

## In the browser (GitHub Pages)

GitHub Pages publishes the repository root of `main`: the project page (`index.html`)
and the alarm app (`web/`); `.nojekyll` tells Pages to serve the files as they are.
The app is a JavaScript port of the Dash app that runs both models in the browser with
no server or libraries. Its predictions match the Python app (100% top-1 agreement on
900 test drawings). After retraining, refresh its weights with:

```bash
python -m models.export_web               # models/weights/*.pt -> web/models/
python3 -m http.server 8765               # from the repo root; preview at http://localhost:8765
```

GitHub Pages settings: **Deploy from a branch → `main` / `(root)`** (the current setting). Changes go live after they are merged into `main`.

## Quick start (Python app)

```bash
pip install -r app/requirements.txt

# Model weights (mobilenet_* and gru_* for A-I, J-R, S-Z) are already in models/weights/.
python app/app.py                          # http://127.0.0.1:8050
```

When an alarm rings you're asked to draw a random QuickDraw category (any of the 345).
The model guesses live after every stroke; the alarm stops once your target is in its
top-3 guesses.

Each alphabetical slice (A–I, J–R, S–Z) has its own model, so a drawing is scored by the
model of the slice that contains the target word. The guesses you see therefore come from
that slice's 90–157 classes. If `gru_<slice>.pt` is present, MobileNet and the GRU are
averaged (the GRU is better on half-finished drawings). Force one model with
`DRAWIT_MODE=mobilenet|gru|blend python app/app.py`.

Every challenge (start, solved, rerolled, with seconds and stroke count) is logged to
`data/logs/challenges.jsonl`.

## Reproducing the results

```bash
# Retrain (optional, the notebooks in colab/ do the same on a T4)
python -m models.train_mobilenet --start a --end i            # MobileNet, 5 epochs
python -m models.train_mobilenet --model gru --start s --end z  # StrokeGRU, 10 epochs

# Every number for the report: test-set metrics, top-1/3/5, partial-drawing accuracy,
# model size, CPU latency, confusions, and the stroke-by-stroke dismissal simulation
python -m eval.evaluate                    # all slices in models/weights/ -> eval/results/
python -m eval.evaluate --split val        # validation split, comparable to the notebooks
```

Both scripts download only the first 6,000 recognized drawings per category and cache
them in `data/` (gitignored), so they share one download.

| Path | What |
| --- | --- |
| `colab/` | Training notebooks, one per slice (A–I Nathan, J–R Harrison, S–Z Grace) |
| `models/quickdraw.py` | Shared rendering, stroke sequences, MobileNet and StrokeGRU definitions (match the notebooks) |
| `models/train_mobilenet.py` | Local re-creation of the notebooks' training (`--model mobilenet` or `gru`) |
| `models/weights/` | `mobilenet_<slice>.pt` (+ optional `gru_<slice>.pt`) and `.json` (category list and metrics) |
| `eval/evaluate.py` | Uniform evaluation of every slice, writes `eval/results/` |
| `app/recognizer.py` | Loads all slices and classifies canvas strokes, routed by target |
| `app/app.py`, `app/assets/` | Dash alarm clock UI + drawing canvas |
| `models/export_web.py` | Exports the weights for the browser app |
| `index.html`, `web/` | GitHub Pages site: project page and the in-browser alarm app |
| `data/` | Downloaded drawings, bitmap caches and app logs (gitignored) |
