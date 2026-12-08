// Dependency-free inference for the DrawIt models, exported by models/export_web.py.
//
// MobileNetV3-Small (BatchNorm folded into the convolutions) and the StrokeGRU are
// implemented directly on Float32Arrays. Works in the browser and in Node.
// Tensors are channel-major: x[c * H * W + y * W + x].

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const NET_SIZE = 64;

const relu = (v) => (v > 0 ? v : 0);
const relu6 = (v) => (v < 0 ? 0 : v > 6 ? 6 : v);
const hardswish = (v) => (v * relu6(v + 3)) / 6;
const hardsigmoid = (v) => relu6(v + 3) / 6;
const sigmoid = (v) => 1 / (1 + Math.exp(-v));
const ACT = { relu, hardswish };

export function softmax(logits) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

// ------------------------------------------------------------------ MobileNet ops
function conv2d(x, H, W, op, view) {
  const { cin, cout, k, stride, pad, groups } = op;
  const w = view(op.w), b = view(op.b);
  const Ho = Math.floor((H + 2 * pad - k) / stride) + 1;
  const Wo = Math.floor((W + 2 * pad - k) / stride) + 1;
  const out = new Float32Array(cout * Ho * Wo);
  const cinG = cin / groups, coutG = cout / groups;
  const act = op.act ? ACT[op.act] : null;

  if (k === 1 && stride === 1 && groups === 1) {
    // pointwise: out[oc] = sum_ic w[oc, ic] * x[ic]
    const HW = H * W;
    for (let oc = 0; oc < cout; oc++) {
      const o = out.subarray(oc * HW, (oc + 1) * HW);
      o.fill(b[oc]);
      for (let ic = 0; ic < cin; ic++) {
        const wv = w[oc * cin + ic];
        if (wv === 0) continue;
        const xi = ic * HW;
        for (let p = 0; p < HW; p++) o[p] += wv * x[xi + p];
      }
      if (act) for (let p = 0; p < HW; p++) o[p] = act(o[p]);
    }
    return { x: out, H, W };
  }

  for (let oc = 0; oc < cout; oc++) {
    const g = Math.floor(oc / coutG);
    for (let oy = 0; oy < Ho; oy++) {
      for (let ox = 0; ox < Wo; ox++) {
        let s = b[oc];
        for (let i = 0; i < cinG; i++) {
          const ic = g * cinG + i;
          const wBase = (oc * cinG + i) * k * k;
          for (let ky = 0; ky < k; ky++) {
            const iy = oy * stride - pad + ky;
            if (iy < 0 || iy >= H) continue;
            for (let kx = 0; kx < k; kx++) {
              const ix = ox * stride - pad + kx;
              if (ix < 0 || ix >= W) continue;
              s += w[wBase + ky * k + kx] * x[(ic * H + iy) * W + ix];
            }
          }
        }
        out[(oc * Ho + oy) * Wo + ox] = act ? act(s) : s;
      }
    }
  }
  return { x: out, H: Ho, W: Wo };
}

function squeezeExcite(x, H, W, op, view) {
  const { c, squeeze } = op;
  const w1 = view(op.w1), b1 = view(op.b1), w2 = view(op.w2), b2 = view(op.b2);
  const HW = H * W;
  const mean = new Float32Array(c);
  for (let ch = 0; ch < c; ch++) {
    let s = 0;
    for (let p = 0; p < HW; p++) s += x[ch * HW + p];
    mean[ch] = s / HW;
  }
  const hid = new Float32Array(squeeze);
  for (let j = 0; j < squeeze; j++) {
    let s = b1[j];
    for (let ch = 0; ch < c; ch++) s += w1[j * c + ch] * mean[ch];
    hid[j] = relu(s);
  }
  const out = new Float32Array(x.length);
  for (let ch = 0; ch < c; ch++) {
    let s = b2[ch];
    for (let j = 0; j < squeeze; j++) s += w2[ch * squeeze + j] * hid[j];
    const scale = hardsigmoid(s);
    for (let p = 0; p < HW; p++) out[ch * HW + p] = x[ch * HW + p] * scale;
  }
  return out;
}

function linear(v, op, view) {
  const w = view(op.w), b = view(op.b);
  const out = new Float32Array(op.out);
  const act = op.act ? ACT[op.act] : null;
  for (let o = 0; o < op.out; o++) {
    let s = b[o];
    const base = o * op.in;
    for (let i = 0; i < op.in; i++) s += w[base + i] * v[i];
    out[o] = act ? act(s) : s;
  }
  return out;
}

// uint8-range 28x28 bitmap -> normalized 3x64x64 input (models/quickdraw.py `prep`):
// /255, bilinear upsample (align_corners=False), copy to 3 channels, ImageNet normalize.
export function prepImage(img, size = 28) {
  const N = NET_SIZE, scale = size / N;
  const up = new Float32Array(N * N);
  const idx = new Int32Array(N * 2), lam = new Float32Array(N);
  for (let d = 0; d < N; d++) {
    let src = (d + 0.5) * scale - 0.5;
    if (src < 0) src = 0;
    const i0 = Math.floor(src);
    idx[2 * d] = i0;
    idx[2 * d + 1] = Math.min(i0 + 1, size - 1);
    lam[d] = src - i0;
  }
  for (let y = 0; y < N; y++) {
    const y0 = idx[2 * y], y1 = idx[2 * y + 1], ly = lam[y];
    for (let x = 0; x < N; x++) {
      const x0 = idx[2 * x], x1 = idx[2 * x + 1], lx = lam[x];
      const top = img[y0 * size + x0] * (1 - lx) + img[y0 * size + x1] * lx;
      const bot = img[y1 * size + x0] * (1 - lx) + img[y1 * size + x1] * lx;
      up[y * N + x] = (top * (1 - ly) + bot * ly) / 255;
    }
  }
  const out = new Float32Array(3 * N * N);
  for (let c = 0; c < 3; c++)
    for (let p = 0; p < N * N; p++) out[c * N * N + p] = (up[p] - MEAN[c]) / STD[c];
  return out;
}

function runMobilenet(ops, view, img) {
  let x = prepImage(img), H = NET_SIZE, W = NET_SIZE;
  let saved = null, vec = null;
  for (const op of ops) {
    switch (op.op) {
      case "conv": ({ x, H, W } = conv2d(x, H, W, op, view)); break;
      case "se": x = squeezeExcite(x, H, W, op, view); break;
      case "save": saved = x; break;
      case "add_saved": { const y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] + saved[i]; x = y; break; }
      case "global_avg_pool": {
        const C = x.length / (H * W), HW = H * W;
        vec = new Float32Array(C);
        for (let c = 0; c < C; c++) { let s = 0; for (let p = 0; p < HW; p++) s += x[c * HW + p]; vec[c] = s / HW; }
        break;
      }
      case "linear": vec = linear(vec, op, view); break;
      default: throw new Error("unknown op " + op.op);
    }
  }
  return vec; // logits
}

// ------------------------------------------------------------------ StrokeGRU
function runGru(spec, view, seq, L) {
  // seq: Float32Array (L x 3), row-major [dx, dy, pen_lift]
  let C = 3, h = new Float32Array(C * L);
  for (let t = 0; t < L; t++) for (let c = 0; c < 3; c++) h[c * L + t] = seq[t * 3 + c];
  for (const cv of spec.convs) {
    const w = view(cv.w), b = view(cv.b), out = new Float32Array(cv.cout * L);
    for (let oc = 0; oc < cv.cout; oc++) {
      for (let t = 0; t < L; t++) {
        let s = b[oc];
        for (let ic = 0; ic < cv.cin; ic++) {
          const wBase = (oc * cv.cin + ic) * cv.k;
          for (let j = 0; j < cv.k; j++) {
            const ti = t - cv.pad + j; // causal: left-padded by `pad` zeros
            if (ti >= 0) s += w[wBase + j] * h[ic * L + ti];
          }
        }
        out[oc * L + t] = relu(s);
      }
    }
    h = out; C = cv.cout;
  }
  // (C, L) -> per-step input vectors
  const Hd = spec.hidden;
  let inputs = [];
  for (let t = 0; t < L; t++) { const v = new Float32Array(C); for (let c = 0; c < C; c++) v[c] = h[c * L + t]; inputs.push(v); }
  let last = null;
  for (const layer of spec.layers) {
    const Wih = view(layer.w_ih), Whh = view(layer.w_hh), bih = view(layer.b_ih), bhh = view(layer.b_hh);
    const In = layer.in;
    let hs = new Float32Array(Hd);
    const outs = [];
    const gi = new Float32Array(3 * Hd), gh = new Float32Array(3 * Hd);
    for (const xt of inputs) {
      for (let r = 0; r < 3 * Hd; r++) {
        let a = bih[r], c = bhh[r];
        const bi = r * In, bh = r * Hd;
        for (let i = 0; i < In; i++) a += Wih[bi + i] * xt[i];
        for (let i = 0; i < Hd; i++) c += Whh[bh + i] * hs[i];
        gi[r] = a; gh[r] = c;
      }
      const next = new Float32Array(Hd);
      for (let j = 0; j < Hd; j++) {
        const r = sigmoid(gi[j] + gh[j]);
        const z = sigmoid(gi[Hd + j] + gh[Hd + j]);
        const n = Math.tanh(gi[2 * Hd + j] + r * gh[2 * Hd + j]);
        next[j] = (1 - z) * n + z * hs[j];
      }
      hs = next;
      outs.push(hs);
    }
    inputs = outs;
    last = hs;
  }
  const fc = spec.fc, w = view(fc.w), b = view(fc.b);
  const logits = new Float32Array(fc.out);
  for (let o = 0; o < fc.out; o++) { let s = b[o]; for (let i = 0; i < fc.in; i++) s += w[o * fc.in + i] * last[i]; logits[o] = s; }
  return logits;
}

// ------------------------------------------------------------------ public API
export function createSlice(manifest, buffer) {
  const data = new Float32Array(buffer);
  if (data.length !== manifest.floats) throw new Error(`weight file size mismatch for ${manifest.slice}`);
  const view = (ref) => data.subarray(ref.offset, ref.offset + ref.length);
  return {
    tag: manifest.slice,
    categories: manifest.categories,
    hasGru: !!manifest.gru,
    mobilenetLogits: (img28) => runMobilenet(manifest.mobilenet, view, img28),
    gruLogits: (seq, L) => runGru(manifest.gru, view, seq, L),
  };
}

export async function fetchSlice(baseUrl, tag) {
  const manifest = await (await fetch(`${baseUrl}/${tag}.json`)).json();
  const res = await fetch(`${baseUrl}/${manifest.bin}`);
  if (!res.ok) throw new Error(`could not load ${manifest.bin}`);
  return createSlice(manifest, await res.arrayBuffer());
}
