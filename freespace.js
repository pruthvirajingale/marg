/* Marg free-space check: finds the walkable floor ahead WITHOUT knowing what objects are, then measures how far the floor
   goes in each direction and suggests a way forward.

   How it works (all on a small 128x96 copy of the camera frame, so it is cheap enough to run many times a second):
   1. Learn what the floor looks like from a patch at the bottom centre of the picture (up to 3 colour clusters, so tiled or
      patterned floors work). The model is kept between frames and only updated while the patch still matches it.
   2. Every pixel close to the floor colours is floor. Anything else is "not floor": furniture, walls, people, bags, doors, steps.
   3. For each image column, walk up from the bottom until the floor ends. The row where it ends is where that thing touches the
      ground, which gives its distance from the camera height and angle (same ground-plane geometry as the rest of the app).
   4. Look at three lanes (left, ahead, right), each as wide as a person plus a margin, and report how far each one is clear.

   LIMITS, said plainly: it assumes the bottom centre of the view is floor. A floor that looks like the wall, a mirror or
   glossy reflections, very dark scenes, heavy shadows, a floor whose colour changes, and drops (stairs down, open drains) can
   all fool it. It sees things standing on the floor, not holes in it. Distances are rough. Keep using the cane. */
(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FreeSpace = factory(); })(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  /* sRGB -> CIE Lab (D65), enough accuracy for colour distances */
  function rgb2lab(r, g, b, out, o) {
    r /= 255; g /= 255; b /= 255;
    r = r > 0.04045 ? Math.pow((r + 0.055) / 1.055, 2.4) : r / 12.92; g = g > 0.04045 ? Math.pow((g + 0.055) / 1.055, 2.4) : g / 12.92; b = b > 0.04045 ? Math.pow((b + 0.055) / 1.055, 2.4) : b / 12.92;
    let x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047, y = r * 0.2126 + g * 0.7152 + b * 0.0722, z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883;
    const f = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116; x = f(x); y = f(y); z = f(z);
    out[o] = 116 * y - 16; out[o + 1] = 500 * (x - y); out[o + 2] = 200 * (y - z);
  }

  const DEFAULTS = { w: 128, h: 96, patch: { x0: 0.30, x1: 0.70, y0: 0.80, y1: 0.98 }, k: 3, T: 3.0, minRun: 3, sigmaMin: [5, 3, 3], sigmaMax: [15, 9, 9],
    lane: { half: 0.55, side: 1.6 }, cap: 8, relearnAfter: 8, bufFrames: 6 };

  /* small k-means on Lab feature rows (Float32Array n*3). returns [{mu:[3], var:[3], w}] */
  function kmeans(F, n, k, sigmaMin, sigmaMax) {
    if (n < 12) return [];
    const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => F[a * 3] - F[b * 3]), mu = [];
    for (let c = 0; c < k; c++) { const i = idx[Math.floor((c + 0.5) * n / k)]; mu.push([F[i * 3], F[i * 3 + 1], F[i * 3 + 2]]); }
    const asg = new Int32Array(n);
    for (let it = 0; it < 5; it++) {
      const sum = mu.map(() => [0, 0, 0, 0]);
      for (let i = 0; i < n; i++) {
        let b = 0, bd = 1e18; for (let c = 0; c < k; c++) { const d = (F[i * 3] - mu[c][0]) ** 2 + (F[i * 3 + 1] - mu[c][1]) ** 2 + (F[i * 3 + 2] - mu[c][2]) ** 2; if (d < bd) { bd = d; b = c; } }
        asg[i] = b; sum[b][0] += F[i * 3]; sum[b][1] += F[i * 3 + 1]; sum[b][2] += F[i * 3 + 2]; sum[b][3]++;
      }
      for (let c = 0; c < k; c++) if (sum[c][3]) mu[c] = [sum[c][0] / sum[c][3], sum[c][1] / sum[c][3], sum[c][2] / sum[c][3]];
    }
    const out = [];
    for (let c = 0; c < k; c++) {
      let m = 0; const v = [0, 0, 0]; for (let i = 0; i < n; i++) if (asg[i] === c) { m++; for (let j = 0; j < 3; j++) v[j] += (F[i * 3 + j] - mu[c][j]) ** 2; }
      if (m < 0.06 * n) continue;                                  // ignore tiny clusters (a stray shadow or a cable)
      out.push({ mu: mu[c], sd: v.map((x, j) => clamp(Math.sqrt(x / m), sigmaMin[j], sigmaMax[j])), w: m / n });
    }
    return out;
  }
  function isFloorPx(L, a, b, model, T) {
    for (const c of model) {
      const d = ((L - c.mu[0]) / c.sd[0]) ** 2 + ((a - c.mu[1]) / c.sd[1]) ** 2 + ((b - c.mu[2]) / c.sd[2]) ** 2;
      if (d < T * T) return true;
    } return false;
  }

  class FreeSpace {
    constructor(opt = {}) { this.o = Object.assign({}, DEFAULTS, opt); this.reset(); }
    reset() { this.model = null; this.buf = []; this.miss = 0; this.state = 'learning'; this.lab = null; }

    /* rgba: Uint8ClampedArray of w*h*4. cam: {hfov deg, tilt deg (positive looks down?? see app: same as makeCx), camH m}.
       Returns {ok, state, mask, rows, Z, lanes:{left,ahead,right}, floorFrac, note} */
    analyse(rgba, cam) {
      const { w, h, patch, T, minRun, lane, cap } = this.o;
      if (!this.lab || this.lab.length !== w * h * 3) this.lab = new Float32Array(w * h * 3);
      const lab = this.lab; for (let i = 0, p = 0; i < w * h; i++, p += 4) rgb2lab(rgba[p], rgba[p + 1], rgba[p + 2], lab, i * 3);
      // patch features
      const px0 = Math.floor(patch.x0 * w), px1 = Math.ceil(patch.x1 * w), py0 = Math.floor(patch.y0 * h), py1 = Math.ceil(patch.y1 * h);
      const pf = []; for (let y = py0; y < py1; y += 1) for (let x = px0; x < px1; x += 2) { const i = (y * w + x) * 3; pf.push(lab[i], lab[i + 1], lab[i + 2]); }
      const pn = pf.length / 3, PF = Float32Array.from(pf);
      let frac = 0;
      if (this.model) { let n = 0; for (let i = 0; i < pn; i++) if (isFloorPx(PF[i * 3], PF[i * 3 + 1], PF[i * 3 + 2], this.model, T)) n++; frac = n / pn; }
      if (!this.model || (this.state === 'learning' && this.buf.length < 2)) { this.buf.push(PF); if (this.buf.length > this.o.bufFrames) this.buf.shift(); this._fit(); this.miss = 0; this.state = 'ok'; frac = 1; }
      else if (frac >= 0.6) { this.buf.push(PF); if (this.buf.length > this.o.bufFrames) this.buf.shift(); this.miss = 0; this.state = 'ok'; if (this._tick = (this._tick || 0) + 1, this._tick % 5 === 0) this._fit(); }
      else { this.miss++; this.state = 'mismatch'; if (this.miss >= this.o.relearnAfter) { this.buf = [PF]; this._fit(); this.miss = 0; this.state = 'relearned'; } }
      const model = this.model || [];

      // camera geometry (same convention as MargCore.makeCx: horizon moves up when the phone tilts up)
      const f = (w / 2) / Math.tan((cam.hfov || 66) * Math.PI / 360), yh = h / 2 - f * Math.tan((cam.tilt || 0) * Math.PI / 180), camH = cam.camH || 1.3;
      const mask = new Uint8Array(w * h), rows = new Float32Array(w), Z = new Float32Array(w);
      let floorPx = 0, total = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; const fl = isFloorPx(lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2], model, T) ? 1 : 0; mask[i] = fl; if (y > yh) { total++; floorPx += fl; } }
      // per column: walk up from the bottom to the first run of minRun non-floor pixels, but never above the horizon
      const stop = Math.max(0, Math.floor(yh) + 1);
      for (let x = 0; x < w; x++) {
        let run = 0, edge = -1;
        for (let y = h - 1; y >= stop; y--) {
          if (!mask[y * w + x]) { run++; if (run >= minRun) { edge = y + run - 1; break; } } else run = 0;
        }
        if (edge < 0) { rows[x] = stop; Z[x] = cap; continue; }          // floor runs all the way to the horizon
        rows[x] = edge; const dy = edge - yh;
        Z[x] = dy <= 1 ? cap : clamp(camH * f / dy, 0.3, cap);
        if (edge >= h - 3) Z[x] = Math.min(Z[x], 1.0);                   // the obstacle already fills the bottom of the picture: it is very close
      }
      // A real floor cannot reach above the horizon. If floor-coloured pixels fill the centre strip well above it, the "floor" we learned is a wall or a door.
      let above = 0, aboveN = 0; const ya0 = Math.max(0, Math.floor(yh - 0.22 * h)), ya1 = Math.max(0, Math.floor(yh) - 2), xa0 = Math.floor(0.3 * w), xa1 = Math.ceil(0.7 * w);
      for (let y = ya0; y < ya1; y++) for (let x = xa0; x < xa1; x++) { aboveN++; above += mask[y * w + x]; }
      const wall = aboveN > 20 && above / aboveN > 0.55;
      // lanes in metres across the walking direction
      const mk = () => ({ z: cap, col: -1 });
      const L = { left: mk(), ahead: mk(), right: mk() }, cols = { left: [], ahead: [], right: [] };
      for (let x = 0; x < w; x++) {
        if (Z[x] >= cap) continue;
        const X = (x - w / 2) * Z[x] / f, key = Math.abs(X) <= lane.half ? 'ahead' : (X < -lane.half && X >= -lane.side ? 'left' : (X > lane.half && X <= lane.side ? 'right' : null));
        if (key) cols[key].push({ z: Z[x], x });
      }
      // An obstacle must be at least ~12 cm wide to count (a table leg, a person, a bag; not a cable or a single noisy column).
      // For each lane take the nearest distance that at least that many neighbouring columns agree on (within 15%).
      for (const key of ['left', 'ahead', 'right']) {
        const c = cols[key].sort((p, q) => p.z - q.z);
        for (let i = 0; i < c.length; i++) {
          const need = Math.max(2, Math.ceil(0.12 * f / c[i].z)); let n = 0; for (let j = i; j < c.length && c[j].z <= c[i].z * 1.15; j++) n++;
          if (n >= need) { L[key] = { z: c[i].z, col: c[i].x }; break; }
        }
      }
      if (wall) for (const k of ['left', 'ahead', 'right']) L[k] = { z: Math.min(L[k].z, 1.4), col: Math.floor(w / 2), wall: true };
      return { wall, ok: model.length > 0, state: this.state, mask, rows, Z, lanes: L, floorFrac: total ? floorPx / total : 0, patchMatch: frac, yh, f, w, h, model };
    }
    _fit() {
      const all = []; let n = 0; for (const b of this.buf) { all.push(b); n += b.length / 3; }
      const F = new Float32Array(n * 3); let o = 0; for (const b of all) { F.set(b, o); o += b.length; }
      const m = kmeans(F, n, this.o.k, this.o.sigmaMin, this.o.sigmaMax); if (m.length) this.model = m;
    }
  }

  /* ---------- guidance: turns lane distances into a short, stable instruction ---------- */
  const TH = { stop: 1.2, warn: 2.4, clear: 3.6 };
  class Guide {
    constructor() { this.level = 'clear'; this.pend = null; this.pendN = 0; this.advice = 'straight'; this.dir = null; this.dirCand = null; this.dirN = 0; }
    /* lanes: {left,ahead,right} distances in metres (cap = none seen). floorOk false when the floor could not be read. */
    step(lanes, floorOk, drop) {
      // median of the last three readings per lane, so one odd frame cannot flip the message (adds about 0.15 s of delay)
      const H = this.hist || (this.hist = { left: [], ahead: [], right: [] }), med = k => { const h = H[k]; h.push(lanes[k]); if (h.length > 3) h.shift(); const c = [...h].sort((p, q) => p - q); return c[Math.floor(c.length / 2)]; };
      const dz = drop == null ? null : Math.max(0.5, drop - 0.8);            // a drop is first seen on the far side of its edge, so report it nearer
      const a = Math.min(med('ahead'), dz == null ? 99 : dz), l = med('left'), r = med('right'), cur = this.level;
      // Hysteresis on the distance lines: it takes a clearly larger distance to relax a warning than it did to raise it.
      const stopT = cur === 'stop' ? TH.stop + 0.35 : TH.stop, warnT = (cur === 'stop' || cur === 'caution') ? TH.warn + 0.5 : TH.warn;
      let want = !floorOk ? 'unsure' : a < stopT ? 'stop' : a < warnT ? 'caution' : 'clear';
      let advice = 'straight';
      if (want === 'stop' || want === 'caution') {
        const need = Math.max(a + 1.0, TH.warn), prev = this.dir;                 // a side is only suggested if it is clearly freer than ahead
        const dist = { left: l, right: r };
        let pick = null;
        if (prev && dist[prev] > need && dist[prev] + 1.0 >= dist[prev === 'left' ? 'right' : 'left']) pick = prev;       // keep the earlier side unless the other is a metre better
        else { const best = l > r ? 'left' : 'right'; if (dist[best] > need) pick = best; }
        if (pick) { if (pick !== this.dirCand) { this.dirCand = pick; this.dirN = 1; } else this.dirN++; if (this.dirN >= 3 || prev === pick) { this.dir = pick; advice = pick; } else advice = prev || (want === 'stop' ? 'stop' : 'slow'); }
        else { this.dirCand = null; this.dirN = 0; this.dir = null; advice = want === 'stop' ? 'stop' : 'slow'; }
      } else { this.dir = null; this.dirCand = null; this.dirN = 0; }
      // hysteresis: need two agreeing frames to change level, except going to 'stop' is immediate
      if (want !== this.level) {
        if (want === 'stop') { this.level = want; this.pend = null; }
        else if (this.pend === want) { if (++this.pendN >= 2) { this.level = want; this.pend = null; } } else { this.pend = want; this.pendN = 1; }
      } else this.pend = null;
      if ((this.level === 'stop' || this.level === 'caution') && advice === 'straight') advice = this.level === 'stop' ? 'stop' : 'slow';
      this.advice = advice;
      const round = z => { if (z >= 8) return 'more than 8 metres'; const v = Math.round(z * 2) / 2; return v + (v === 1 ? ' metre' : ' metres'); };
      let text, short;
      if (this.level === 'unsure') { text = 'I cannot see the floor well. Go slowly and use your cane.'; short = 'Floor unclear'; }
      else if (this.level === 'clear') { text = 'No obstacle seen ahead, ' + round(Math.min(a, 8)) + '.'; short = 'No obstacle seen'; }
      else {
        const d = round(a), act = advice === 'left' ? 'Move left.' : advice === 'right' ? 'Move right.' : advice === 'stop' ? 'Stop.' : 'Slow down.';
        if (dz != null && dz <= a + 0.01) { text = 'Possible drop or step down ahead, ' + d + '. Stop and check with your cane.'; short = 'Possible drop'; advice = 'stop'; }
        else { text = (this.level === 'stop' ? 'Obstacle very close, ' : 'Obstacle ahead, ') + d + '. ' + act; short = (this.level === 'stop' ? 'Stop' : 'Obstacle ahead'); }
      }
      return { level: this.level, advice: this.level === 'clear' || this.level === 'unsure' ? 'straight' : advice, text, short, ahead: a, left: l, right: r };
    }
  }
  return { FreeSpace, Guide, TH, DEFAULTS, rgb2lab };
});
