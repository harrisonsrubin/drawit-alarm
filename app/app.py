"""DrawIt Alarm — a Dash alarm clock you stop by drawing a doodle.

Run:  python app/app.py   then open http://127.0.0.1:8050

The clock, alarm checking, sound and drawing canvas run client-side
(assets/alarm.js) so the time shown is the browser's local time and the alarm
can play audio. Python handles adding / toggling / deleting alarms (persisted in
localStorage) and classifies the doodle with the QuickDraw models
(recognizer.py): any of the 345 categories can be asked for, and each drawing
is scored by the model of the slice that contains the target word. When the
weights are missing, a plain Dismiss button is shown instead.

Every challenge is logged to data/logs/challenges.jsonl (gitignored) with the
time and number of strokes it took, for the report's usage numbers.
"""

import json
import random
import time
import uuid
from pathlib import Path

from dash import (
    ALL,
    ClientsideFunction,
    Dash,
    Input,
    Output,
    State,
    ctx,
    dcc,
    html,
    no_update,
)

from recognizer import load_recognizer

TOP_K = 3  # alarm stops when the target is among the model's top-K guesses
LOG_FILE = Path(__file__).resolve().parents[1] / "data" / "logs" / "challenges.jsonl"

FONTS = "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;700&display=swap"

app = Dash(__name__, title="DrawIt Alarm", update_title=None, external_stylesheets=[FONTS])
server = app.server


def to_12h(hhmm: str) -> tuple[str, str]:
    h, m = map(int, hhmm.split(":"))
    return f"{(h % 12) or 12}:{m:02d}", "AM" if h < 12 else "PM"


def alarm_row(alarm: dict) -> html.Div:
    clock, suffix = to_12h(alarm["time"])
    on = alarm.get("enabled", True)
    return html.Div(
        className="alarm" + ("" if on else " off"),
        children=[
            html.Div(
                className="alarm-time",
                children=[clock, html.Span(suffix, className="alarm-ampm")],
            ),
            html.Div(alarm.get("label") or "Alarm", className="alarm-label"),
            html.Button(
                html.Span(className="knob"),
                id={"type": "toggle", "id": alarm["id"]},
                className="switch" + (" on" if on else ""),
                title="Enable / disable",
            ),
            html.Button(
                "✕",
                id={"type": "delete", "id": alarm["id"]},
                className="icon-btn",
                title="Delete alarm",
            ),
        ],
    )


RECOGNIZER = load_recognizer()


def challenge_panel() -> html.Div:
    return html.Div(
        className="challenge",
        children=[
            html.Div(
                className="prompt",
                children=[html.Span("Draw ", className="prompt-pre"), html.Span(id="target-text")],
            ),
            html.Div(
                className="canvas-wrap",
                children=[
                    html.Canvas(id="draw-canvas", className="draw-canvas"),
                    html.Div("draw here", className="canvas-hint"),
                ],
            ),
            html.Div(id="guesses", className="guesses"),
            html.Div(
                className="challenge-tools",
                children=[
                    html.Button("Clear", id="clear-btn", className="btn small ghost"),
                    html.Button("New word ↻", id="reroll-btn", className="btn small ghost"),
                ],
            ),
        ],
    )


app.layout = html.Div(
    className="app",
    children=[
        # Animated background
        html.Div(
            className="bg",
            children=[html.Div(className=f"blob b{i}") for i in range(1, 4)]
            + [html.Div(className="grain")],
        ),
        html.Main(
            className="shell",
            children=[
                # ---- Clock -------------------------------------------------
                html.Section(
                    className="card clock-card",
                    children=[
                        html.Div(
                            id="dial",
                            className="dial",
                            children=[
                                html.Div(className="dial-ticks"),
                                html.Div(className="dial-ring glow"),
                                html.Div(className="dial-ring"),
                                html.Div(
                                    className="dial-face",
                                    children=[
                                        html.Div(id="clock-time", className="time"),
                                        html.Div(
                                            className="sub",
                                            children=[
                                                html.Span(id="clock-sec", className="sec"),
                                                html.Span(id="clock-ampm", className="ampm"),
                                            ],
                                        ),
                                        html.Div(id="clock-date", className="date"),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(id="next-alarm", className="next"),
                    ],
                ),
                # ---- Alarms ------------------------------------------------
                html.Section(
                    className="card alarms-card",
                    children=[
                        html.Div(
                            className="card-head",
                            children=[html.H2("Alarms"), html.Span(id="alarm-count", className="pill")],
                        ),
                        html.Div(
                            className="add-row",
                            children=[
                                html.Div(
                                    className="time-picker",
                                    children=[
                                        dcc.Input(id="new-hour", type="number", min=1, max=12, value=7,
                                                  className="digit", debounce=False),
                                        html.Span(":", className="colon"),
                                        dcc.Input(id="new-min", type="number", min=0, max=59, value=0,
                                                  className="digit", debounce=False),
                                        dcc.RadioItems(
                                            id="new-ampm",
                                            options=["AM", "PM"],
                                            value="AM",
                                            className="seg",
                                            inputClassName="seg-input",
                                            labelClassName="seg-label",
                                        ),
                                    ],
                                ),
                                dcc.Input(id="new-label", type="text", placeholder="Label (optional)",
                                          maxLength=40, className="text-input"),
                                html.Button("Set alarm", id="add-btn", className="btn primary"),
                            ],
                        ),
                        html.Div(id="add-error", className="error"),
                        html.Div(id="alarm-list", className="alarm-list"),
                    ],
                ),
            ],
        ),
        # ---- Ringing overlay ---------------------------------------------
        html.Div(
            id="overlay",
            className="overlay",
            children=[
                html.Div(
                    className="overlay-inner",
                    children=[
                        html.Div(
                            className="overlay-head",
                            children=[
                                html.Div(className="pulse", children=[html.Div("⏰", className="bell")]),
                                html.Div([
                                    html.Div(id="overlay-time", className="overlay-time"),
                                    html.Div(id="overlay-label", className="overlay-label"),
                                ]),
                            ],
                        ),
                        challenge_panel() if RECOGNIZER else html.Div(),
                        html.Div(
                            className="overlay-actions",
                            children=[
                                html.Button("Snooze 5 min", id="snooze-btn", className="btn ghost"),
                                html.Button(
                                    "Dismiss", id="dismiss-btn", className="btn primary",
                                    style=None if RECOGNIZER is None else {"display": "none"},
                                ),
                            ],
                        ),
                    ],
                )
            ],
        ),
        dcc.Store(id="alarms", storage_type="local", data=[]),
        dcc.Store(id="ring", data={"active": False, "fired": [], "snooze": None}),
        dcc.Store(id="target"),
        dcc.Store(id="strokes", data=[]),
        dcc.Store(id="solved"),
        dcc.Interval(id="tick", interval=200),
    ],
)


# ---- Alarm CRUD (server side) ---------------------------------------------
@app.callback(
    Output("alarms", "data"),
    Output("add-error", "children"),
    Input("add-btn", "n_clicks"),
    Input({"type": "toggle", "id": ALL}, "n_clicks"),
    Input({"type": "delete", "id": ALL}, "n_clicks"),
    State("new-hour", "value"),
    State("new-min", "value"),
    State("new-ampm", "value"),
    State("new-label", "value"),
    State("alarms", "data"),
    prevent_initial_call=True,
)
def edit_alarms(_add, _tog, _del, hour, minute, ampm, label, alarms):
    # Pattern-matched buttons also "fire" with value None when the list re-renders.
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update, no_update

    alarms = list(alarms or [])
    trig = ctx.triggered_id

    if trig == "add-btn":
        try:
            hour, minute = int(hour), int(minute)
        except (TypeError, ValueError):
            return no_update, "Enter a valid time."
        if not (1 <= hour <= 12 and 0 <= minute <= 59):
            return no_update, "Hour must be 1–12 and minutes 0–59."
        h24 = hour % 12 + (12 if ampm == "PM" else 0)
        alarms.append({
            "id": uuid.uuid4().hex[:8],
            "time": f"{h24:02d}:{minute:02d}",
            "label": (label or "").strip(),
            "enabled": True,
        })
    elif trig["type"] == "toggle":
        for a in alarms:
            if a["id"] == trig["id"]:
                a["enabled"] = not a.get("enabled", True)
    elif trig["type"] == "delete":
        alarms = [a for a in alarms if a["id"] != trig["id"]]

    alarms.sort(key=lambda a: a["time"])
    return alarms, ""


@app.callback(
    Output("alarm-list", "children"),
    Output("alarm-count", "children"),
    Input("alarms", "data"),
)
def render_alarms(alarms):
    alarms = alarms or []
    if not alarms:
        return html.Div("No alarms yet — set one above.", className="empty"), "0"
    active = sum(a.get("enabled", True) for a in alarms)
    return [alarm_row(a) for a in alarms], f"{active} on"


# ---- Clock / ringing (client side, see assets/alarm.js) --------------------
app.clientside_callback(
    ClientsideFunction(namespace="alarm", function_name="tick"),
    Output("clock-time", "children"),
    Output("clock-sec", "children"),
    Output("clock-ampm", "children"),
    Output("clock-date", "children"),
    Output("dial", "style"),
    Output("next-alarm", "children"),
    Output("ring", "data"),
    Input("tick", "n_intervals"),
    Input("snooze-btn", "n_clicks"),
    Input("dismiss-btn", "n_clicks"),
    Input("solved", "data"),
    State("alarms", "data"),
    State("ring", "data"),
)

app.clientside_callback(
    ClientsideFunction(namespace="alarm", function_name="overlay"),
    Output("overlay", "className"),
    Output("overlay-time", "children"),
    Output("overlay-label", "children"),
    Input("ring", "data"),
)


# ---- Doodle challenge (server side) ----------------------------------------
def with_article(word: str) -> str:
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


# The current challenge (single-user local app), used for logging only.
CHALLENGE: dict = {}


def log_event(event: str, **fields) -> None:
    """Append one JSON line to data/logs/challenges.jsonl; never breaks the app."""
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps({"event": event, "ts": time.time(), **fields}) + "\n")
    except OSError as e:
        print(f"[drawit] could not write log: {e}")


def end_challenge(outcome: str, **fields) -> None:
    if not CHALLENGE:
        return
    log_event(
        outcome,
        target=CHALLENGE["target"],
        slice=CHALLENGE["slice"],
        mode=CHALLENGE["mode"],
        seconds=round(time.time() - CHALLENGE["start"], 2),
        strokes=CHALLENGE["strokes"],
        guesses=CHALLENGE["guesses"],
        **fields,
    )
    CHALLENGE.clear()


if RECOGNIZER is not None:

    def start_drawing_hint():
        return html.Span("Start drawing — I'll guess as you go.", className="muted")

    @app.callback(
        Output("target", "data"),
        Output("target-text", "children"),
        Output("guesses", "children", allow_duplicate=True),
        Input("ring", "data"),
        Input("reroll-btn", "n_clicks"),
        State("target", "data"),
        prevent_initial_call=True,
    )
    def new_challenge(ring, _reroll, current):
        ring = ring or {}
        rerolled = ctx.triggered_id == "reroll-btn"
        # A new word each time an alarm starts ringing, or when asked for one.
        if not (rerolled or (ring.get("active") and not ring.get("solvedAt"))):
            return no_update, no_update, no_update
        choices = [c for c in RECOGNIZER.categories if c != current]
        word = random.choice(choices)
        if rerolled:
            end_challenge("rerolled")
        sl = RECOGNIZER.slice_for(word)
        CHALLENGE.update(target=word, slice=sl.tag, mode=sl.resolve_mode(RECOGNIZER.mode),
                         start=time.time(), strokes=0, guesses=0)
        log_event("start", target=word, slice=sl.tag, mode=CHALLENGE["mode"])
        return word, with_article(word), start_drawing_hint()

    # `target` must be State, not Input: ring -> target -> solved -> ring would be a
    # dependency cycle. `strokes` is only set from JS (set_props), so no cycle there.
    @app.callback(
        Output("guesses", "children"),
        Output("solved", "data"),
        Input("strokes", "data"),
        State("target", "data"),
    )
    def guess(strokes, target):
        if not strokes or not target:
            return start_drawing_hint(), no_update
        top = RECOGNIZER.predict(strokes, target=target, k=5)
        hit = target in [c for c, _ in top[:TOP_K]]
        if CHALLENGE.get("target") == target:
            CHALLENGE["strokes"] = len(strokes)
            CHALLENGE["guesses"] += 1
        chips = [
            html.Span(
                [c, html.Span(f"{p:.0%}", className="chip-p")],
                className="chip" + (" hit" if c == target else ""),
            )
            for c, p in top[:TOP_K]
        ]
        if hit:
            if CHALLENGE.get("target") == target:
                end_challenge("solved", rank=[c for c, _ in top].index(target) + 1)
            return [html.Span(f"✓ That's {with_article(target)}!", className="success"), *chips], time.time()
        return [html.Span("I see…", className="muted"), *chips], no_update

    app.clientside_callback(
        ClientsideFunction(namespace="alarm", function_name="resetCanvas"),
        Output("draw-canvas", "title"),
        Input("target", "data"),
    )


if __name__ == "__main__":
    app.run(debug=True)
