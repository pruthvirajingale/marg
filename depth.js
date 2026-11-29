/* Marg depth navigation: turns a METRIC depth map (metres, one value per pixel, from a monocular depth network) into
   obstacle distances for three lanes, and flags drops (floor missing ahead).

   Unlike the colour-based floor check it does not care what colour the floor is, so plain walls, patterned floors and
   shade do not fool it. Geometry: each pixel becomes a 3D point; with the phone height and tilt we know where the floor
   plane is, so every point has a height above the floor. Points clearly above the floor in a lane are obstacles; points
   clearly BELOW the floor are a drop (steps down, open drain, kerb).

   Convention (same as freespace.js / core.js): tilt in degrees, positive = phone looks down. Camera axes: x right,
   y down, z forward. Height above floor = camH - Down, Down = y*cos(t) + z*sin(t), Forward = z*cos(t) - y*sin(t).

   LIMITS, said plainly: monocular depth is an estimate (typically 10-20% off, worse on glass, mirrors, glossy floors and
   very dark scenes). The scale is re-checked every frame against the floor at your feet, so a wrong phone height is partly
   corrected, but if the floor at your feet is not visible the last good scale is kept. A drop flag is a warning to check
   with the cane, not a measurement. */
(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.DepthNav = factory(); })(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const D2R = Math.PI / 180;
  const CFG = { lane: { half: 0.55, side: 1.6 }, cap: 8, maxRange: 7, minCount: 6,
    obstH0: 0.12, obstH1: 2.0, obstSlope: 0.03, dropH0: 0.25, dropSlope: 0.05, dropMax: 3.5, dropCount: 8,
    scalePatch: { x0: 0.30, x1: 0.70, y0: 0.80, y1: 0.98 }, scaleMin: 0.7, scaleMax: 1.45, madMax: 0.16, ema: 0.35 };

  class DepthNav {
    constructor(opt) { this.o = Object.assign({}, CFG, opt || {}); this.scale = 1; this.scaleOk = false; this.dropRun = 0; this.hasScale = false; }

    /* depth: Float32Array w*h of metric z-depth. cam: {hfov (deg, across the width), tilt, camH, aspect = frameHeight/frameWidth}
       The depth map may be squashed from the real picture: only normalised positions are used, so that is fine. */
    analyse(depth, w, h, cam) {
      const o = this.o, th = (cam.tilt || 0) * D2R, ct = Math.cos(th), st = Math.sin(th), camH = cam.camH || 1.3;
      const tx = Math.tan((cam.hfov || 66) * D2R / 2), asp = cam.aspect || (h / w), ty = tx * asp;
      const xr = i => ((i + 0.5) / w - 0.5) * 2 * tx, yr = j => ((j + 0.5) / h - 0.5) * 2 * ty;

      // 1. scale check: at the feet the floor should be where geometry says
      const P = o.scalePatch, rat = [];
      for (let j = Math.floor(P.y0 * h); j < Math.min(h, Math.ceil(P.y1 * h)); j += 2) {
        const den = yr(j) * ct + st; if (den < 0.08) continue; const exp = camH / den;
        for (let i = Math.floor(P.x0 * w); i < Math.ceil(P.x1 * w); i += 2) { const d = depth[j * w + i]; if (d > 0.05) rat.push(exp / d); }
      }
      let scaleFresh = false;
      if (rat.length >= 12) {
        rat.sort((a, b) => a - b); const med = rat[rat.length >> 1], dev = rat.map(r => Math.abs(r - med)).sort((a, b) => a - b), mad = dev[dev.length >> 1] / med;
        if (mad <= o.madMax && med >= o.scaleMin && med <= o.scaleMax) { this.scale = this.hasScale ? this.scale + o.ema * (med - this.scale) : med; this.hasScale = true; scaleFresh = true; }
      }
      this.scaleOk = scaleFresh;
      const s = this.scale;

      // 2. classify every sampled point
      const L = { left: [], ahead: [], right: [] }, drop = [], st2 = Math.max(1, Math.round(w / 56)); let floorN = 0, total = 0;
      for (let j = 0; j < h; j += st2) {
        const y = yr(j);
        for (let i = 0; i < w; i += st2) {
          const d = depth[j * w + i] * s; if (!(d > 0.1) || !isFinite(d)) continue;
          const X = xr(i) * d, Y = y * d, Z = d, down = Y * ct + Z * st, fwd = Z * ct - Y * st, H = camH - down;
          if (fwd < 0.25 || fwd > o.maxRange) continue;
          total++;
          const tol = o.obstH0 + o.obstSlope * fwd;
          if (Math.abs(H) <= tol) { floorN++; continue; }
          const a = Math.abs(X);
          if (H > tol && H < o.obstH1) {
            if (a <= o.lane.half) L.ahead.push(fwd); else if (X < 0 && a <= o.lane.side) L.left.push(fwd); else if (X > 0 && a <= o.lane.side) L.right.push(fwd);
          } else if (H < -(o.dropH0 + o.dropSlope * fwd) && fwd < o.dropMax && a <= o.lane.half + 0.2) drop.push(fwd);
        }
      }
      // 3. distance per lane: third-nearest point, so a few stray pixels never decide
      const pick = arr => { if (arr.length < o.minCount) return o.cap; arr.sort((p, q) => p - q); return Math.min(o.cap, arr[Math.min(3, arr.length - 1)]); };
      const lanes = { left: { z: pick(L.left) }, ahead: { z: pick(L.ahead) }, right: { z: pick(L.right) } };
      // 4. drop: needs agreement on two consecutive frames
      let dropZ = null;
      if (drop.length >= o.dropCount) { drop.sort((p, q) => p - q); this.dropRun++; if (this.dropRun >= 2) dropZ = drop[Math.min(2, drop.length - 1)]; } else this.dropRun = 0;
      return { ok: total > 40, lanes, drop: dropZ, scale: s, scaleOk: scaleFresh, floorFrac: total ? floorN / total : 0, points: total };
    }
  }

  /* Combine the depth reading with the colour floor check. Depth is trusted first. The colour check may pull a lane in no
     closer than 2 m (it cannot declare a stop on its own while depth sees clear space), and a colour "far" never relaxes depth. */
  function merge(colour, depth) {
    const out = {};
    for (const k of ['left', 'ahead', 'right']) {
      const c = colour[k], d = depth.lanes[k].z;
      out[k] = c < d ? Math.max(c, Math.min(d, 2.0)) : d;
    }
    return out;
  }

  return { DepthNav, merge, CFG };
});
