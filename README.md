# drawit-alarm
DrawIt Alarm Clock: Stroke-Based Doodle Recognition to Dismiss Your Alarm

## Quick start

```bash
pip install -r app/requirements.txt

# 1. Model weights: mobilenet_{A-I,J-R,S-Z}.pt are already in models/weights/.
#    Optional: copy gru_{A-I,J-R,S-Z}.pt from Google Drive (drawit-alarm-data/weights/)
#    into models/weights/ to enable the stroke-based GRU.

# 2. Run the alarm clock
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
| `data/` | Downloaded drawings, bitmap caches and app logs (gitignored) |
