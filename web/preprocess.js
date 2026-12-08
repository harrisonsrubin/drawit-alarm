// Stroke preprocessing for the in-browser app: a JavaScript port of models/quickdraw.py.
// Strokes are QuickDraw-style: [[xs...], [ys...]] per stroke.
// Works in the browser and in Node (no DOM or canvas needed).

export const IMG_SIZE = 28;
export const MAX_LEN = 128;
const CANVAS = 256;
const LINE_WIDTH = 12;

// ------------------------------------------------------------------ normalization
// Align to the top-left and scale uniformly so the longer side spans 0..255,
// like the dataset's "simplified" drawings (normalize_strokes).
export function normalizeStrokes(strokes) {
  strokes = strokes.filter(([xs]) => xs.length);
  if (!strokes.length) return [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [xs, ys] of strokes) {
    for (const x of xs) { if (x < minX) minX = x; if (x > maxX) maxX = x; }
    for (const y of ys) { if (y < minY) minY = y; if (y > maxY) maxY = y; }
  }
  const span = Math.max(maxX - minX, maxY - minY) || 1;
  const scale = 255 / span;
  return strokes.map(([xs, ys]) => [xs.map((x) => (x - minX) * scale), ys.map((y) => (y - minY) * scale)]);
}

// ------------------------------------------------------------------ rendering
// Mirrors Pillow: ImageDraw.line(width=12) on a 256x256 "L" image, then
// Image.resize((28, 28), BILINEAR). Coordinates are truncated to ints like Pillow.
const roundUp = (f) => (f >= 0 ? Math.floor(f + 0.5) : -Math.floor(Math.abs(f) + 0.5));
const roundDown = (f) => (f >= 0 ? Math.ceil(f - 0.5) : -Math.ceil(Math.abs(f) - 0.5));

function fillPolygon(img, v) {
  // scanline fill of a convex quad (integer vertices), including its edges
  let ymin = Infinity, ymax = -Infinity;
  for (const [, y] of v) { if (y < ymin) ymin = y; if (y > ymax) ymax = y; }
  ymin = Math.max(ymin, 0); ymax = Math.min(ymax, CANVAS - 1);
  for (let y = ymin; y <= ymax; y++) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < v.length; i++) {
      const [x0, y0] = v[i], [x1, y1] = v[(i + 1) % v.length];
      if (y0 === y1) {
        if (y === y0) { lo = Math.min(lo, x0, x1); hi = Math.max(hi, x0, x1); }
        continue;
      }
      if (y < Math.min(y0, y1) || y > Math.max(y0, y1)) continue;
      const x = x0 + ((y - y0) * (x1 - x0)) / (y1 - y0);
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    }
    if (lo > hi) continue;
    const a = Math.max(roundUp(lo), 0), b = Math.min(roundDown(hi), CANVAS - 1);
    for (let x = a; x <= b; x++) img[y * CANVAS + x] = 255;
  }
}

function drawWideLine(img, x0, y0, x1, y1, width) {
  const dx = x1 - x0, dy = y1 - y0;
  if (dx === 0 && dy === 0) {
    if (x0 >= 0 && x0 < CANVAS && y0 >= 0 && y0 < CANVAS) img[y0 * CANVAS + x0] = 255;
    return;
  }
  const big = Math.hypot(dx, dy), small = (width - 1) / 2;
  const rMax = roundUp(small) / big, rMin = roundDown(small) / big;
  const dxmin = roundDown(rMin * dy), dxmax = roundDown(rMax * dy);
  const dymin = roundDown(rMin * dx), dymax = roundDown(rMax * dx);
  fillPolygon(img, [
    [x0 - dxmin, y0 + dymax],
    [x1 - dxmin, y1 + dymax],
    [x1 + dxmax, y1 - dymin],
    [x0 + dxmax, y0 - dymin],
  ]);
}

export function rasterize(strokes, width = LINE_WIDTH) {
  const img = new Uint8Array(CANVAS * CANVAS);
  for (const [xs, ys] of strokes) {
    const px = xs.map((x) => Math.trunc(x)), py = ys.map((y) => Math.trunc(y));
    if (px.length === 1) { drawWideLine(img, px[0], py[0], px[0], py[0], width); continue; }
    for (let i = 0; i + 1 < px.length; i++) drawWideLine(img, px[i], py[i], px[i + 1], py[i + 1], width);
  }
  return img;
}

// Pillow's ImagingResample with the bilinear (triangle) filter and its 8-bit
// fixed-point arithmetic: horizontal pass, then vertical pass.
const PRECISION_BITS = 32 - 8 - 2;
function coeffs(inSize, outSize) {
  const scale = inSize / outSize, filterscale = Math.max(scale, 1);
  const support = 1 * filterscale, ksize = Math.ceil(support) * 2 + 1;
  const bounds = [], kk = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    const k = new Float64Array(ksize);
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      let t = (x + xmin - center + 0.5) / filterscale;
      if (t < 0) t = -t;
      const w = t < 1 ? 1 - t : 0;
      k[x] = w; ww += w;
    }
    const ik = new Int32Array(ksize);
    for (let x = 0; x < xmax; x++) {
      const v = ww ? k[x] / ww : 0;
      ik[x] = Math.trunc(v < 0 ? v * (1 << PRECISION_BITS) - 0.5 : v * (1 << PRECISION_BITS) + 0.5);
    }
    bounds.push([xmin, xmax]); kk.push(ik);
  }
  return { bounds, kk };
}
const clip8 = (v) => { const r = Math.floor(v / (1 << PRECISION_BITS)); return r < 0 ? 0 : r > 255 ? 255 : r; };

let RESAMPLE = null;
export function resize(img, inSize = CANVAS, outSize = IMG_SIZE) {
  RESAMPLE = RESAMPLE || coeffs(inSize, outSize);
  const { bounds, kk } = RESAMPLE;
  // vertical extent needed by the second pass
  const ybox0 = bounds[0][0], ybox1 = bounds[outSize - 1][0] + bounds[outSize - 1][1];
  const rows = ybox1 - ybox0;
  const tmp = new Uint8Array(rows * outSize);
  const half = 1 << (PRECISION_BITS - 1);
  for (let y = 0; y < rows; y++) {
    const src = (y + ybox0) * inSize;
    for (let xx = 0; xx < outSize; xx++) {
      const [xmin, xmax] = bounds[xx], k = kk[xx];
      let ss = half;
      for (let x = 0; x < xmax; x++) ss += img[src + x + xmin] * k[x];
      tmp[y * outSize + xx] = clip8(ss);
    }
  }
  const out = new Uint8Array(outSize * outSize);
  for (let yy = 0; yy < outSize; yy++) {
    const [ymin, ymax] = bounds[yy], k = kk[yy];
    for (let xx = 0; xx < outSize; xx++) {
      let ss = half;
      for (let y = 0; y < ymax; y++) ss += tmp[(y + ymin - ybox0) * outSize + xx] * k[y];
      out[yy * outSize + xx] = clip8(ss);
    }
  }
  return out;
}

// normalized strokes -> 28x28 uint8 bitmap (models/quickdraw.py `render`)
export function render(strokes) {
  return resize(rasterize(strokes));
}

// ------------------------------------------------------------------ stroke sequences
// Ramer-Douglas-Peucker simplification (epsilon 2), as QuickDraw did (simplify_strokes)
function rdp(pts, eps) {
  if (pts.length < 3) return pts;
  const [sx, sy] = pts[0], [ex, ey] = pts[pts.length - 1];
  const dx = ex - sx, dy = ey - sy, norm = Math.sqrt(dx * dx + dy * dy);
  let imax = 0, dmax = -1;
  for (let i = 0; i < pts.length; i++) {
    const [px, py] = pts[i];
    const d = norm === 0 ? Math.hypot(px - sx, py - sy) : Math.abs(dx * (py - sy) - dy * (px - sx)) / norm;
    if (d > dmax) { dmax = d; imax = i; }
  }
  if (dmax <= eps) return [pts[0], pts[pts.length - 1]];
  return rdp(pts.slice(0, imax + 1), eps).slice(0, -1).concat(rdp(pts.slice(imax), eps));
}
// numpy's round: half to even
const roundEven = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };

export function simplifyStrokes(strokes, eps = 2.0) {
  return strokes.map(([xs, ys]) => {
    const pts = rdp(xs.map((x, i) => [x, ys[i]]), eps).map(([x, y]) => [roundEven(x), roundEven(y)]);
    return [pts.map((p) => p[0]), pts.map((p) => p[1])];
  });
}

// strokes -> {seq: Float32Array(L*3) of [dx/255, dy/255, pen_lift], L} (to_seq)
export function toSeq(strokes, maxLen = MAX_LEN) {
  const pts = [];
  for (const [xs, ys] of strokes)
    for (let j = 0; j < xs.length; j++) pts.push([xs[j], ys[j], j === xs.length - 1 ? 1 : 0]);
  const L = Math.min(pts.length, maxLen);
  const f = Math.fround;
  const seq = new Float32Array(L * 3);
  for (let t = 0; t < L; t++) {
    const [x, y, p] = pts[t];
    const dx = t === 0 ? f(x) : f(f(x) - f(pts[t - 1][0]));
    const dy = t === 0 ? f(y) : f(f(y) - f(pts[t - 1][1]));
    seq[t * 3] = f(dx / 255); seq[t * 3 + 1] = f(dy / 255); seq[t * 3 + 2] = p;
  }
  return { seq, L };
}
