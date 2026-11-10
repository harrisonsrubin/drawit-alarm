// Client-side clock, alarm checking and sound for the Dash alarm app.
(function () {
  const pad = (n) => String(n).padStart(2, "0");
  const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  const MONTHS = ["January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December"];
  const SNOOZE_MS = 5 * 60 * 1000;
  const SOLVED_HOLD_MS = 1400;  // show the "✓ That's a …!" celebration before closing

  function to12(hhmm) {
    const [h, m] = hhmm.split(":").map(Number);
    return `${(h % 12) || 12}:${pad(m)} ${h < 12 ? "AM" : "PM"}`;
  }

  // ---- Sound (Web Audio; unlocked on first user interaction) ----
  let audioCtx = null;
  let beepTimer = null;
  const unlock = () => {
    try {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") audioCtx.resume();
    } catch (e) { /* no audio */ }
  };
  ["pointerdown", "keydown"].forEach((ev) => document.addEventListener(ev, unlock));

  function beepBurst() {
    if (!audioCtx) return;
    const t0 = audioCtx.currentTime;
    [0, 0.18, 0.36].forEach((offset, i) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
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
  function startSound() {
    if (beepTimer) return;
    unlock();
    beepBurst();
    beepTimer = setInterval(beepBurst, 1000);
  }
  function stopSound() {
    clearInterval(beepTimer);
    beepTimer = null;
  }

  function nextAlarmText(now, alarms, ring) {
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
    const mins = Math.ceil(best.diff / 60000);
    const hrs = Math.floor(mins / 60);
    const rem = mins % 60;
    const span = hrs ? `${hrs}h ${rem}m` : `${rem}m`;
    return `Next alarm in ${span} · ${to12(best.a.time)}`;
  }

  // ---- Drawing canvas ----
  // Strokes are kept QuickDraw-style: [[xs...], [ys...]] per stroke, in CSS pixels.
  // The server normalizes them to the dataset's 0..255 box before predicting.
  let strokes = [];
  let current = null;

  const canvas = () => document.getElementById("draw-canvas");

  function fitCanvas(c) {
    const r = c.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
    if (c.width !== w || c.height !== h) {
      c.width = w; c.height = h;
      redraw();
    }
  }

  function styleCtx(ctx) {
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#f5f3ff";
    ctx.shadowColor = "rgba(168, 85, 247, 0.9)";
    ctx.shadowBlur = 14;
  }

  function drawStroke(ctx, xs, ys) {
    ctx.beginPath();
    ctx.moveTo(xs[0], ys[0]);
    if (xs.length === 1) ctx.lineTo(xs[0] + 0.01, ys[0]);
    for (let i = 1; i < xs.length; i++) ctx.lineTo(xs[i], ys[i]);
    ctx.stroke();
  }

  function redraw() {
    const c = canvas();
    if (!c) return;
    const ctx = c.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    styleCtx(ctx);
    for (const [xs, ys] of strokes) drawStroke(ctx, xs, ys);
    if (current) drawStroke(ctx, current[0], current[1]);
    c.parentElement && c.parentElement.classList.toggle("has-ink", strokes.length > 0 || !!current);
  }

  function publish() {
    if (window.dash_clientside && window.dash_clientside.set_props) {
      window.dash_clientside.set_props("strokes", { data: strokes.map((s) => [s[0].slice(), s[1].slice()]) });
    }
  }

  function clearCanvas(notify) {
    strokes = [];
    current = null;
    redraw();
    if (notify) publish();
  }

  function pos(e, c) {
    const r = c.getBoundingClientRect();
    return [Math.round(e.clientX - r.left), Math.round(e.clientY - r.top)];
  }

  document.addEventListener("pointerdown", (e) => {
    const c = canvas();
    if (!c || e.target !== c) return;
    e.preventDefault();
    fitCanvas(c);
    c.setPointerCapture(e.pointerId);
    const [x, y] = pos(e, c);
    current = [[x], [y]];
    redraw();
  });
  document.addEventListener("pointermove", (e) => {
    const c = canvas();
    if (!c || !current) return;
    const [x, y] = pos(e, c);
    const n = current[0].length - 1;
    if (Math.hypot(x - current[0][n], y - current[1][n]) < 2) return;
    current[0].push(x); current[1].push(y);
    redraw();
  });
  const endStroke = () => {
    if (!current) return;
    strokes.push(current);
    current = null;
    redraw();
    publish();
  };
  document.addEventListener("pointerup", endStroke);
  document.addEventListener("pointercancel", endStroke);
  document.addEventListener("click", (e) => {
    if (e.target && e.target.id === "clear-btn") clearCanvas(true);
  });
  window.addEventListener("resize", () => { const c = canvas(); if (c) fitCanvas(c); });

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    alarm: {
      tick: function (_n, _snooze, _dismiss, _solved, alarms, ring) {
        const noUpdate = window.dash_clientside.no_update;
        const now = new Date();
        alarms = alarms || [];
        ring = Object.assign({ active: false, fired: [], snooze: null }, ring || {});
        const triggered = (window.dash_clientside.callback_context.triggered || [])
          .map((t) => t.prop_id);

        let newRing = noUpdate;
        if (triggered.includes("snooze-btn.n_clicks") && ring.active && !ring.solvedAt) {
          newRing = Object.assign({}, ring, {
            active: false,
            snooze: { at: now.getTime() + SNOOZE_MS, label: ring.label, time: ring.time },
          });
        } else if (triggered.includes("dismiss-btn.n_clicks") && ring.active) {
          newRing = Object.assign({}, ring, { active: false, snooze: null, solvedAt: null });
        } else if (triggered.includes("solved.data") && ring.active && !ring.solvedAt) {
          newRing = Object.assign({}, ring, { solvedAt: now.getTime() });
        } else if (ring.active && ring.solvedAt && now.getTime() - ring.solvedAt > SOLVED_HOLD_MS) {
          newRing = Object.assign({}, ring, { active: false, snooze: null, solvedAt: null });
        } else if (!ring.active) {
          const hm = pad(now.getHours()) + ":" + pad(now.getMinutes());
          const day = now.toDateString();
          for (const a of alarms) {
            const key = `${day}|${a.id}|${a.time}`;
            if (a.enabled !== false && a.time === hm && !ring.fired.includes(key)) {
              newRing = Object.assign({}, ring, {
                active: true, solvedAt: null, label: a.label || "Wake up!", time: a.time,
                fired: ring.fired.slice(-30).concat(key),
              });
              break;
            }
          }
          if (newRing === noUpdate && ring.snooze && now.getTime() >= ring.snooze.at) {
            newRing = Object.assign({}, ring, {
              active: true, solvedAt: null, label: ring.snooze.label, time: ring.snooze.time, snooze: null,
            });
          }
        }

        const h = now.getHours();
        const progress = (now.getSeconds() + now.getMilliseconds() / 1000) / 60;
        return [
          `${(h % 12) || 12}:${pad(now.getMinutes())}`,
          pad(now.getSeconds()),
          h < 12 ? "AM" : "PM",
          `${DAYS[now.getDay()]}, ${MONTHS[now.getMonth()]} ${now.getDate()}`,
          { "--p": progress.toFixed(4) },
          nextAlarmText(now, alarms, newRing === noUpdate ? ring : newRing),
          newRing,
        ];
      },

      overlay: function (ring) {
        const active = !!(ring && ring.active);
        const solved = active && !!ring.solvedAt;
        if (active && !solved) {
          startSound();
          document.title = "⏰ " + (ring.label || "Alarm");
        } else {
          stopSound();
          document.title = "DrawIt Alarm";
        }
        return [
          "overlay" + (active ? " show" : "") + (solved ? " solved" : ""),
          active && ring.time ? to12(ring.time) : "",
          active ? ring.label : "",
        ];
      },

      resetCanvas: function () {
        clearCanvas(false);
        return "";
      },
    },
  });
})();
