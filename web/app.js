// DrawIt Alarm, static build for GitHub Pages (served from web/ on the main branch).
//
// Same behavior as app/app.py + app/assets/alarm.js, with the Python parts
// (alarm list, word choice, doodle recognition) ported to the browser:
//  - any of the 345 QuickDraw categories can be asked for
//  - each drawing is scored by the models of the slice (A-I, J-R, S-Z) that contains
//    the target word: MobileNet and the stroke GRU, averaged 50/50 ("blend")
//  - the alarm stops when the target is in the top 3 guesses
// Force a model with ?mode=mobilenet, ?mode=gru or ?mode=blend.

import { fetchSlice, softmax } from "./nn.js";
import { normalizeStrokes, render, simplifyStrokes, toSeq } from "./preprocess.js";

const MODELS_URL = new URL("./models", import.meta.url).href;
const TOP_K = 3;
const GRU_WEIGHT = 0.5;
const SNOOZE_MS = 5 * 60 * 1000;
const SOLVED_HOLD_MS = 1400; // show the "✓ That's a …!" celebration before closing
const STORE_KEY = "drawit-alarms";
const MODE = (() => {
  const m = new URLSearchParams(location.search).get("mode");
  return ["mobilenet", "gru", "blend"].includes(m) ? m : "blend";
})();

const $ = (id) => document.getElementById(id);
const pad = (n) => String(n).padStart(2, "0");
const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS = ["January", "February", "March", "April", "May", "June", "July",
                "August", "September", "October", "November", "December"];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const withArticle = (w) => ("aeiou".includes(w[0].toLowerCase()) ? "an " : "a ") + w;

function to12(hhmm) {
  const [h, m] = hhmm.split(":").map(Number);
  return `${(h % 12) || 12}:${pad(m)} ${h < 12 ? "AM" : "PM"}`;
}

// ================================================================== alarms (was Python)
let alarms = [];
try { alarms = JSON.parse(localStorage.getItem(STORE_KEY)) || []; } catch { alarms = []; }
const saveAlarms = () => { try { localStorage.setItem(STORE_KEY, JSON.stringify(alarms)); } catch { /* private mode */ } };

function renderAlarms() {
  const list = $("alarm-list");
  if (!alarms.length) {
    list.innerHTML = `<div class="empty">No alarms yet — set one above.</div>`;
    $("alarm-count").textContent = "0";
    return;
  }
  list.innerHTML = alarms.map((a) => {
    const on = a.enabled !== false;
    const [clock, suffix] = to12(a.time).split(" ");
    return `<div class="alarm${on ? "" : " off"}">
      <div class="alarm-time">${clock}<span class="alarm-ampm">${suffix}</span></div>
      <div class="alarm-label">${esc(a.label || "Alarm")}</div>
      <button class="switch${on ? " on" : ""}" data-toggle="${a.id}" title="Enable / disable"><span class="knob"></span></button>
      <button class="icon-btn" data-delete="${a.id}" title="Delete alarm">✕</button>
    </div>`;
  }).join("");
  $("alarm-count").textContent = `${alarms.filter((a) => a.enabled !== false).length} on`;
}

$("alarm-list").addEventListener("click", (e) => {
  const t = e.target.closest("button");
  if (!t) return;
  if (t.dataset.toggle) {
    const a = alarms.find((x) => x.id === t.dataset.toggle);
    if (a) a.enabled = a.enabled === false;
  } else if (t.dataset.delete) {
    alarms = alarms.filter((x) => x.id !== t.dataset.delete);
  }
  saveAlarms(); renderAlarms();
});

$("new-ampm").addEventListener("change", () => {
  for (const label of $("new-ampm").querySelectorAll("label"))
    label.classList.toggle("selected", label.querySelector("input").checked);
});

$("add-btn").addEventListener("click", () => {
  const hour = Number($("new-hour").value), minute = Number($("new-min").value);
  const err = $("add-error");
  if ($("new-hour").value === "" || $("new-min").value === "" || !Number.isInteger(hour) || !Number.isInteger(minute)) {
    err.textContent = "Enter a valid time."; return;
  }
  if (hour < 1 || hour > 12 || minute < 0 || minute > 59) {
    err.textContent = "Hour must be 1–12 and minutes 0–59."; return;
  }
  const pm = document.querySelector('#new-ampm input:checked').value === "PM";
  const h24 = (hour % 12) + (pm ? 12 : 0);
  alarms.push({
    id: Math.random().toString(16).slice(2, 10),
    time: `${pad(h24)}:${pad(minute)}`,
    label: $("new-label").value.trim(),
    enabled: true,
  });
  alarms.sort((a, b) => a.time.localeCompare(b.time));
  err.textContent = "";
  $("new-label").value = "";
  saveAlarms(); renderAlarms();
});

// ================================================================== sound
let audioCtx = null, beepTimer = null;
const unlock = () => {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
  } catch { /* no audio */ }
};
["pointerdown", "keydown"].forEach((ev) => document.addEventListener(ev, unlock));

function beepBurst() {
  if (!audioCtx) return;
  const t0 = audioCtx.currentTime;
  [0, 0.18, 0.36].forEach((offset, i) => {
    const osc = audioCtx.createOscillator(), gain = audioCtx.createGain();
    osc.type = "triangle";
    osc.frequency.value = i === 2 ? 1320 : 880;
    gain.gain.setValueAtTime(0.0001, t0 + offset);
    gain.gain.exponentialRampToValueAtTime(0.35, t0 + offset + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + offset + 0.15);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start(t0 + offset);
    osc.stop(t0 + offset + 0.16);
  });
}
function startSound() { if (beepTimer) return; unlock(); beepBurst(); beepTimer = setInterval(beepBurst, 1000); }
function stopSound() { clearInterval(beepTimer); beepTimer = null; }

// ================================================================== models (was recognizer.py)
let SLICE_OF = null;        // category -> slice tag
let CATEGORIES = [];        // all categories
const sliceCache = new Map(); // tag -> Promise<slice>

const indexReady = fetch(`${MODELS_URL}/index.json`)
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((index) => {
    SLICE_OF = new Map();
    for (const s of index) for (const c of s.categories) SLICE_OF.set(c, s.slice);
    CATEGORIES = [...SLICE_OF.keys()].sort();
  });

function loadSlice(tag) {
  if (!sliceCache.has(tag)) {
    const p = fetchSlice(MODELS_URL, tag);
    p.catch(() => sliceCache.delete(tag)); // allow a retry
    sliceCache.set(tag, p);
  }
  return sliceCache.get(tag);
}

function predict(slice, strokes, k = 5) {
  const norm = normalizeStrokes(strokes);
  if (!norm.length) return [];
  const useGru = MODE !== "mobilenet" && slice.hasGru;
  const useMob = MODE !== "gru" || !slice.hasGru;
  let probs = null;
  if (useMob) probs = softmax(slice.mobilenetLogits(render(norm)));
  if (useGru) {
    const { seq, L } = toSeq(simplifyStrokes(norm));
    const g = softmax(slice.gruLogits(seq, L));
    probs = probs ? probs.map((v, i) => (1 - GRU_WEIGHT) * v + GRU_WEIGHT * g[i]) : g;
  }
  return [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, k)
    .map((i) => [slice.categories[i], probs[i]]);
}

// ================================================================== challenge
const challenge = { target: null, slice: null, token: 0 };
const hint = () => `<span class="muted">Start drawing — I'll guess as you go.</span>`;

async function newChallenge() {
  const token = ++challenge.token;
  clearCanvas();
  $("dismiss-btn").style.display = "none";
  $("model-status").textContent = "";
  try { await indexReady; } catch {
    return modelFailed("Couldn't load the model list.");
  }
  const choices = CATEGORIES.filter((c) => c !== challenge.target);
  const word = choices[Math.floor(Math.random() * choices.length)];
  challenge.target = word;
  challenge.slice = null;
  $("target-text").textContent = withArticle(word);
  $("guesses").innerHTML = `<span class="chip loading">Loading the model…</span>`;
  try {
    const slice = await loadSlice(SLICE_OF.get(word));
    if (token !== challenge.token) return; // a newer challenge started meanwhile
    challenge.slice = slice;
    const how = MODE === "blend" && slice.hasGru ? "MobileNet + GRU" : MODE === "gru" && slice.hasGru ? "GRU" : "MobileNet";
    $("model-status").textContent = `${how} · categories ${slice.tag.replace("-", "–")} · runs in your browser`;
    guess();
  } catch (e) {
    if (token === challenge.token) modelFailed("Couldn't load the model.");
  }
}

function modelFailed(msg) {
  $("guesses").innerHTML = `<span class="muted">${msg} Use Dismiss instead.</span>`;
  $("dismiss-btn").style.display = "";
}

function guess() {
  if (!challenge.slice || !ring.active || ring.solvedAt) return;
  if (!strokes.length) { $("guesses").innerHTML = hint(); return; }
  const top = predict(challenge.slice, strokes, 5);
  const target = challenge.target;
  const hit = top.slice(0, TOP_K).some(([c]) => c === target);
  const chips = top.slice(0, TOP_K).map(([c, p]) =>
    `<span class="chip${c === target ? " hit" : ""}">${esc(c)}<span class="chip-p">${Math.round(p * 100)}%</span></span>`).join("");
  if (hit) {
    $("guesses").innerHTML = `<span class="success">✓ That's ${esc(withArticle(target))}!</span>${chips}`;
    ring.solvedAt = Date.now();
    updateOverlay();
  } else {
    $("guesses").innerHTML = `<span class="muted">I see…</span>${chips}`;
  }
}

$("reroll-btn").addEventListener("click", () => { if (ring.active && !ring.solvedAt) newChallenge(); });

// ================================================================== drawing canvas
// Strokes are kept QuickDraw-style: [[xs...], [ys...]] per stroke, in CSS pixels.
let strokes = [], current = null;
const canvas = () => $("draw-canvas");

function fitCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; redraw(); }
}
function styleCtx(ctx) {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.lineWidth = 6; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.strokeStyle = "#f5f3ff";
  ctx.shadowColor = "rgba(168, 85, 247, 0.9)"; ctx.shadowBlur = 14;
}
function drawStroke(ctx, xs, ys) {
  ctx.beginPath();
  ctx.moveTo(xs[0], ys[0]);
  if (xs.length === 1) ctx.lineTo(xs[0] + 0.01, ys[0]);
  for (let i = 1; i < xs.length; i++) ctx.lineTo(xs[i], ys[i]);
  ctx.stroke();
}
function redraw() {
  const c = canvas(), ctx = c.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, c.width, c.height);
  styleCtx(ctx);
  for (const [xs, ys] of strokes) drawStroke(ctx, xs, ys);
  if (current) drawStroke(ctx, current[0], current[1]);
  c.parentElement.classList.toggle("has-ink", strokes.length > 0 || !!current);
}
function clearCanvas() { strokes = []; current = null; redraw(); }
function pos(e, c) { const r = c.getBoundingClientRect(); return [Math.round(e.clientX - r.left), Math.round(e.clientY - r.top)]; }

canvas().addEventListener("pointerdown", (e) => {
  const c = canvas();
  e.preventDefault();
  fitCanvas(c);
  try { c.setPointerCapture(e.pointerId); } catch { /* not capturable; document handlers still work */ }
  const [x, y] = pos(e, c);
  current = [[x], [y]];
  redraw();
});
document.addEventListener("pointermove", (e) => {
  if (!current) return;
  const [x, y] = pos(e, canvas());
  const n = current[0].length - 1;
  if (Math.hypot(x - current[0][n], y - current[1][n]) < 2) return;
  current[0].push(x); current[1].push(y);
  redraw();
});
const endStroke = () => {
  if (!current) return;
  strokes.push(current); current = null;
  redraw();
  guess(); // the app predicts after every finished stroke
};
document.addEventListener("pointerup", endStroke);
document.addEventListener("pointercancel", endStroke);
$("clear-btn").addEventListener("click", () => { clearCanvas(); guess(); });
window.addEventListener("resize", () => fitCanvas(canvas()));

// ================================================================== ringing + clock
const ring = { active: false, fired: [], snooze: null, solvedAt: null, label: "", time: "" };

function startRing(label, time) {
  Object.assign(ring, { active: true, solvedAt: null, label, time, snooze: null });
  updateOverlay();
  newChallenge();
  requestAnimationFrame(() => fitCanvas(canvas()));
}
function stopRing() {
  Object.assign(ring, { active: false, solvedAt: null });
  challenge.token++;
  updateOverlay();
}

function updateOverlay() {
  const solved = ring.active && !!ring.solvedAt;
  $("overlay").className = "overlay" + (ring.active ? " show" : "") + (solved ? " solved" : "");
  if (ring.active && !solved) { startSound(); document.title = "⏰ " + (ring.label || "Alarm"); }
  else { stopSound(); document.title = "DrawIt Alarm"; }
  $("overlay-time").textContent = ring.active && ring.time ? to12(ring.time) : "";
  $("overlay-label").textContent = ring.active ? ring.label : "";
}

$("snooze-btn").addEventListener("click", () => {
  if (!ring.active || ring.solvedAt) return;
  ring.snooze = { at: Date.now() + SNOOZE_MS, label: ring.label, time: ring.time };
  ring.active = false;
  challenge.token++;
  updateOverlay();
});
$("dismiss-btn").addEventListener("click", () => { if (ring.active) { ring.snooze = null; stopRing(); } });
$("test-btn").addEventListener("click", () => {
  const now = new Date();
  startRing("Test alarm", `${pad(now.getHours())}:${pad(now.getMinutes())}`);
});

function nextAlarmText(now) {
  if (ring.snooze) {
    const t = new Date(ring.snooze.at);
    return `💤 Snoozed until ${to12(pad(t.getHours()) + ":" + pad(t.getMinutes()))}`;
  }
  let best = null;
  for (const a of alarms) {
    if (a.enabled === false) continue;
    const [h, m] = a.time.split(":").map(Number);
    const target = new Date(now);
    target.setHours(h, m, 0, 0);
    if (target <= now) target.setDate(target.getDate() + 1);
    const diff = target - now;
    if (best === null || diff < best.diff) best = { diff, a };
  }
  if (!best) return "No active alarms";
  const mins = Math.ceil(best.diff / 60000), hrs = Math.floor(mins / 60), rem = mins % 60;
  return `Next alarm in ${hrs ? `${hrs}h ${rem}m` : `${rem}m`} · ${to12(best.a.time)}`;
}

function tick() {
  const now = new Date();
  if (ring.active && ring.solvedAt && now - ring.solvedAt > SOLVED_HOLD_MS) {
    ring.snooze = null;
    stopRing();
  } else if (!ring.active) {
    const hm = pad(now.getHours()) + ":" + pad(now.getMinutes());
    const day = now.toDateString();
    for (const a of alarms) {
      const key = `${day}|${a.id}|${a.time}`;
      if (a.enabled !== false && a.time === hm && !ring.fired.includes(key)) {
        ring.fired = ring.fired.slice(-30).concat(key);
        startRing(a.label || "Wake up!", a.time);
        break;
      }
    }
    if (!ring.active && ring.snooze && now.getTime() >= ring.snooze.at) {
      startRing(ring.snooze.label, ring.snooze.time);
    }
  }
  const h = now.getHours();
  $("clock-time").textContent = `${(h % 12) || 12}:${pad(now.getMinutes())}`;
  $("clock-sec").textContent = pad(now.getSeconds());
  $("clock-ampm").textContent = h < 12 ? "AM" : "PM";
  $("clock-date").textContent = `${DAYS[now.getDay()]}, ${MONTHS[now.getMonth()]} ${now.getDate()}`;
  $("dial").style.setProperty("--p", ((now.getSeconds() + now.getMilliseconds() / 1000) / 60).toFixed(4));
  $("next-alarm").textContent = nextAlarmText(now);
}

renderAlarms();
tick();
setInterval(tick, 200);
