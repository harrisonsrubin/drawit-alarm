# drawit-alarm
DrawIt Alarm Clock: Stroke-Based Doodle Recognition to Dismiss Your Alarm

## Quick start

```bash
pip install -r app/requirements.txt

# 1. Get model weights (pick one)
python -m models.train_mobilenet          # retrain locally (~1 GB download, ~30 min on Apple Silicon)
#   ...or copy mobilenet_A-I.pt from Google Drive (drawit-alarm-data/weights/) into models/weights/

# 2. Run the alarm clock
python app/app.py                          # http://127.0.0.1:8050
```

When an alarm rings you're asked to draw a random QuickDraw category (A–I, 157 classes).
The MobileNetV3 model from `colab/Nathan_models_A_I.ipynb` guesses live as you draw; the
alarm stops once your target is in its top-3 guesses.

| Path | What |
| --- | --- |
| `models/quickdraw.py` | Shared rendering / preprocessing / model definition (matches the notebook) |
| `models/train_mobilenet.py` | Local re-creation of the notebook's MobileNet training run |
| `models/weights/` | `mobilenet_A-I.pt` + `.json` (category list and metrics) |
| `app/recognizer.py` | Loads the weights and classifies canvas strokes |
| `app/app.py`, `app/assets/` | Dash alarm clock UI + drawing canvas |
