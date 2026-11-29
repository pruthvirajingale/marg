/* Marg core: the pure logic (tracking, distance, time-to-collision, risk, alert levels).
   No DOM and no camera. The app, the simulator and the replay evaluator all import THIS file,
   so what is tested is what runs on the phone. Works in the browser (window.MargCore) and Node (require). */
(function (root, factory){
  if (typeof module === 'object' && module.exports) module.exports = factory(); else root.MargCore = factory();
})(typeof self !== 'undefined' ? self : this, function (){
'use strict';
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;

/* ================= knowledge ================= */
const HEIGHT = {person:1.65,rider:1.7,bicycle:1.0,motorcycle:1.2,car:1.5,bus:3.0,truck:3.0,train:3.5,"fire hydrant":0.7,"stop sign":2.0,bench:0.9,cat:0.3,dog:0.55,horse:1.6,sheep:0.9,cow:1.4,elephant:2.8,bear:1.2,umbrella:0.9,suitcase:0.6,chair:0.9,couch:0.85,"potted plant":0.6,bed:0.6,"dining table":0.75,refrigerator:1.7,tv:0.6,skateboard:0.15,
  autorickshaw:1.7,pushcart:1.2,animal:0.8,tractor:2.2,pole:5.0,door:2.0,barrier:1.0,'two-wheeler':1.3,van:2.0,
  stall:1.8,almirah:1.8,desk:0.75,'water cooler':1.0,dustbin:0.6,'gas cylinder':0.5,'shoe rack':0.6,bucket:0.3,'traffic cone':0.7,bollard:0.8,goat:0.7,camel:2.0,pig:0.7,wheelchair:1.0,pillar:3.0,stool:0.5,
  pothole:0,'speed-bump':0,stairs:0,'stairs down':0,manhole:0,'open manhole':0,couch:0.85,'water drum':0.9,'pedestal fan':1.2,garbage:0,'electrical box':1.2,'fire extinguisher':0.5,table:0.75,'road damage':0,crack:0,shelf:1.5,toilet:0.4,sink:0.85,'washing machine':0.9,bag:0.4,box:0.4,mirror:1.5};
const LABEL_MAP = {
  'three-wheeler':'autorickshaw','three wheeler':'autorickshaw','threewheeler':'autorickshaw','3-wheeler':'autorickshaw','auto':'autorickshaw','auto-rickshaw':'autorickshaw','auto rickshaw':'autorickshaw','rickshaw':'autorickshaw','e-rickshaw':'autorickshaw','tuk-tuk':'autorickshaw',
  'two-wheeler':'two-wheeler','two wheeler':'two-wheeler','2-wheeler':'two-wheeler','motorcycle':'two-wheeler','motorbike':'two-wheeler','scooter':'two-wheeler','parked scooter':'two-wheeler','moped':'two-wheeler',
  'hatchback':'car','sedan':'car','suv':'car','muv':'car','jeep':'car','taxi':'car',
  'lcv':'truck','tempo':'truck','mini-bus':'bus','minibus':'bus','tempo-traveller':'van','tempo traveller':'van','ambulance':'van',
  'pedestrian':'person','man':'person','woman':'person','boy':'person','girl':'person',
  'handcart':'pushcart','push cart':'pushcart','cart':'pushcart','street vendor stall':'stall',
  'vehicle fallback':'car','speed breaker':'speed-bump','speed bump':'speed-bump','speedbump':'speed-bump','pot hole':'pothole',
  'stray animal':'animal','stray dog':'dog','buffalo':'cow','bull':'cow','cattle':'cow','ox':'cow',
  'electric pole':'pole','road divider':'barrier','barricade':'barrier',
  'cupboard':'almirah','steel almirah':'almirah','cabinetry':'almirah','wardrobe':'almirah','bookcase':'almirah','filing cabinet':'almirah','chest of drawers':'almirah',
  'plastic chair':'chair','sofa':'couch','sofa bed':'couch','cot':'bed','glass door':'door','television':'tv','houseplant':'potted plant','waste container':'dustbin','trash can':'dustbin',
  'kitchen & dining room table':'dining table','coffee table':'dining table','luggage and bags':'suitcase'
};
const norm = l => { const k = String(l).toLowerCase().trim(); return LABEL_MAP[k] ?? k; };
const GROUND_HAZARD = new Set(['pothole','speed-bump','manhole','open drain','crack','waterlogging','zebra crossing','stairs','stairs down','garbage','road damage','open manhole']);
const VEH_GROUP = new Set(['car','bus','truck','two-wheeler','autorickshaw','van','bicycle']);
const NOT_GROUNDED = new Set(["traffic light","umbrella","tv","laptop","kite","airplane","bird","stop sign","clock","ceiling fan","window"]);
const VEHICLES = new Set(["car","bus","truck","motorcycle","two-wheeler","van","bicycle","train","autorickshaw","tractor"]);

/* ================= geometry / statistics ================= */
function iou(a, b){
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); const u = a.w * a.h + b.w * b.h - i; return u > 0 ? i / u : 0;
}
function linfit(xs, ys){
  const n = xs.length; if (n < 2) return {slope:0, r2:0, se:Infinity, n};
  const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++){ const dx = xs[i] - mx, dy = ys[i] - my; sxx += dx * dx; sxy += dx * dy; syy += dy * dy; }
  const slope = sxx > 1e-9 ? sxy / sxx : 0; const r2 = (sxx > 1e-9 && syy > 1e-12) ? (sxy * sxy) / (sxx * syy) : 0;
  const se = (n > 2 && sxx > 1e-9) ? Math.sqrt(Math.max(0, syy - slope * sxy) / (n - 2) / sxx) : Infinity;   // standard error of the slope
  return {slope, r2, se, n};
}
const median = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };

/* ================= tracker ================= */
class Tracker {
  constructor(){ this.tracks = []; this.nextId = 1; }
  update(dets, t){
    const pairs = [];
    this.tracks.forEach((tr, i) => dets.forEach((d, j) => {
      if (tr.label !== d.label) return;
      const ar = (d.w * d.h) / Math.max(1, tr.box.w * tr.box.h);   // a box that doubles in area between detections is a new object, not an approach
      if (ar > 2.2 || ar < 0.45) return;
      const v = iou(tr.box, d);
      // match on overlap, or (for fast-closing objects whose box jumps) on nearby centres of similar size
      const near = Math.hypot((tr.box.x + tr.box.w / 2) - (d.x + d.w / 2), (tr.box.y + tr.box.h / 2) - (d.y + d.h / 2)) < 0.5 * Math.max(tr.box.w, d.w, tr.box.h * 0.5, d.h * 0.5);
      if (v > 0.25 || (near && v > 0.08)) pairs.push([v + (near ? 0.2 : 0), i, j]);
    }));
    pairs.sort((a, b) => b[0] - a[0]);
    const ti = new Set(), dj = new Set();
    for (const [, i, j] of pairs){ if (ti.has(i) || dj.has(j)) continue; ti.add(i); dj.add(j); this._push(this.tracks[i], dets[j], t); }
    dets.forEach((d, j) => { if (!dj.has(j)){ const tr = {id:this.nextId++, label:d.label, hist:[], box:null, score:d.score, lastT:t, born:t, hits:0}; this._push(tr, d, t); this.tracks.push(tr); } });
    this.tracks = this.tracks.filter(tr => t - tr.lastT < 900);
    return this.tracks;
  }
  _push(tr, d, t){
    const a = tr.box ? 0.6 : 1; const b = tr.box || d;
    tr.box = {x:lerp(b.x, d.x, a), y:lerp(b.y, d.y, a), w:lerp(b.w, d.w, a), h:lerp(b.h, d.h, a)};
    tr.score = d.score; tr.lastT = t; tr.hits++;
    tr.hist.push({t, x:tr.box.x, y:tr.box.y, w:tr.box.w, h:tr.box.h});
    while (tr.hist.length && t - tr.hist[0].t > 2200) tr.hist.shift();
  }
}

/* ================= camera model ================= */
function makeCx({vw, vh, hfov = 66, tilt = 0, camH = 1.3, q, adaptive = true}){
  const f = (vw / 2) / Math.tan(hfov * Math.PI / 360);
  return {vw, vh, f, horizonY:vh / 2 - f * Math.tan(tilt * Math.PI / 180), camH, q:q || {sharp:1, steady:1}, adaptive};
}

/* ================= the three raw cues ================= */
const BASE_W = {A:0.35, B:0.30, C:0.35};
function cueSet(tr, cx, o = {}){
  const H = tr.hist, last = H[H.length - 1], now = last.t;
  const win = H.filter(p => now - p.t <= 1500);
  const span = win.length > 1 ? (now - win[0].t) / 1000 : 0;
  const q = cx.q; const cues = {};

  // A: looming. ln(scale) grows at 1/TTC for a constant closing speed.
  if (win.length >= 5 && span >= 0.5){
    // when the box is cut by the top or bottom of the frame its height stops growing, so use width alone for those frames
    const cutV = p => p.y + p.h >= cx.vh - 4 || p.y <= 3, cutH = p => p.x + p.w >= cx.vw - 4 || p.x <= 3;
    const anyCutV = win.some(cutV), anyCutH = win.some(cutH);
    const sz = anyCutV && !anyCutH ? (p => Math.log(p.w)) : anyCutH && !anyCutV ? (p => Math.log(p.h)) : (p => 0.5 * (Math.log(p.w) + Math.log(p.h)));
    const ts = win.map(p => (p.t - win[0].t) / 1000), ys = win.map(sz);
    const fit = linfit(ts, ys);
    // the fitted slope is the approach rate about half a window ago; for a constant closing speed r = slope / (1 - slope T / 2) restores "now"
    const T = span, rNow = o.delag ? fit.slope / Math.max(0.3, 1 - fit.slope * T / 2) : fit.slope; const rate = fit.slope > 0.03 ? rNow : 0;
    cues.A = {rate, T, z:null, rel: clamp(win.length / 8) * (rate > 0 ? clamp(fit.r2 * 1.2) : 0.5) * q.sharp * q.steady, fit};
  }

  // B: distance from the object's known real height. C: distance from where it meets the ground.
  const prior = HEIGHT[tr.label]; const known = prior != null && prior > 0; const Hreal = known ? prior : 1.0;
  const zB = win.map(p => cx.f * Hreal / Math.max(p.h, 1));
  const edge = p => p.y + p.h >= cx.vh - 4;
  const grounded = !NOT_GROUNDED.has(tr.label);
  const zC = win.map(p => { const bottom = Math.min(p.y + p.h, cx.vh); const dy = bottom - cx.horizonY; return (grounded && dy > 6) ? cx.camH * cx.f / dy : null; });
  const truncated = edge(last) || last.y <= 3; const smallBox = last.h < 24;
  function distCue(zs, rel){
    const zNow = median(zs.slice(-3).filter(v => v != null)); if (!isFinite(zNow)) return null;
    let rate = 0; const idx = zs.map((v, i) => v != null ? i : -1).filter(i => i >= 0);
    if (idx.length >= 4 && span >= 0.5){
      const fit = linfit(idx.map(i => (win[i].t - win[0].t) / 1000), idx.map(i => zs[i]));
      const v = -fit.slope; if (v > 0.15) rate = v / Math.max(zNow, 0.3);
    }
    return {rate, z:zNow, rel};
  }
  const relB = clamp(tr.score) * (known ? 1 : 0.5) * (truncated ? 0.4 : 1) * (smallBox ? 0.5 : 1) * q.sharp;
  const useB = !GROUND_HAZARD.has(tr.label);
  if (useB){ const cB = distCue(zB, relB); if (cB) cues.B = cB; }
  let relC = 0;
  if (grounded){
    const dyLast = Math.min(last.y + last.h, cx.vh) - cx.horizonY;
    relC = (edge(last) ? 0.3 : 1) * (dyLast >= 20 ? 1 : 0.4) * q.sharp * q.steady * clamp(tr.score + 0.2);
    const cC = distCue(zC, relC); if (cC) cues.C = cC;
  }
  return {cues, win, span, last, now, zB, zC, relB, relC, useB, grounded, Hreal, known};
}

/* ================= risk ================= */
function riskOf(Z, ttc, box, label, confirmed, cx){
  const rT = isFinite(ttc) ? clamp(1 - ttc / 6) : 0;
  const rZ = Z != null ? clamp(1 - Z / 4.5) : 0;
  let risk = Math.max(rT, 0.8 * rZ);
  const cxn = (box.x + box.w / 2) / cx.vw;
  risk *= clamp(1.4 - 2.2 * Math.abs(cxn - 0.5), 0.25, 1) * (VEHICLES.has(label) ? 1.1 : 1) * (confirmed ? 1 : 0.5);
  return clamp(risk);
}
const confLabel = (c) => c >= 0.6 ? 'high' : c >= 0.3 ? 'medium' : 'low';

/* ================= estimator 1: reliability-weighted fusion of the cues (the original method) ================= */
function estimateFusion(tr, cx, opt = {}){
  const set = opt.cues || 'ABC';
  const cs = cueSet(tr, cx, {delag:!!opt.delag}); const {cues, last} = cs;
  let sw = 0, sRate = 0, sZ = 0, swZ = 0; const w = {A:0, B:0, C:0};
  for (const k of ['A', 'B', 'C']){
    const c = cues[k]; if (!c || !set.includes(k)) continue;
    const wk = BASE_W[k] * (cx.adaptive ? c.rel : 1); w[k] = wk; sw += wk; sRate += wk * c.rate;
    if (c.z != null){ sZ += wk * c.z; swZ += wk; }
  }
  const out = {id:tr.id, label:tr.label, box:tr.box, w, cues, conf:sw, Z:null, ttc:Infinity, ttcLo:Infinity, sigZ:null, risk:0, confirmed:tr.hits >= 2, est:'fusion'};
  if (sw < 0.02){ out.confLabel = 'low'; return out; }
  const rate = sRate / sw; out.ttc = rate > 0.05 ? 1 / rate : Infinity; out.ttcLo = out.ttc;
  out.Z = swZ > 0 ? sZ / swZ : null;
  out.confLabel = confLabel(sw);
  out.risk = riskOf(out.Z, out.ttc, last, tr.label, out.confirmed, cx);
  return out;
}

/* ================= estimator 2: extended Kalman filter on [distance Z, approach rate r] =================
   r = 1 / time-to-collision = (closing speed) / Z. For a constant closing speed the motion is exact:
       Z' = Z (1 - r dt)        r' = r / (1 - r dt)
   Measurements (all linear in the state, each with its own noise):
       height cue   Z = f H / h_px                  noise ~15% of Z, worse when the camera view is poor
       ground cue   Z = camH f / (bottom - horizon) noise ~12% of Z
       looming      r = slope of ln(box size)       noise from the regression's own standard error
   Because TTC = 1 / r comes from looming alone, it does not depend on camera height, tilt or field of view
   being set correctly. Distance does. Measurements more than 4 standard deviations off are rejected as outliers.
   A box cut by the edge of the frame only says "at least this close", so it is used as an upper bound.
   Unlike the fusion method it carries a real uncertainty (P), so it can say how sure it is. */
const EKFP = {sigmaZ:0.3, sigmaR:0.15, sigmaR0:1.5, loomK:3, gate:4, bB:0.15, bC:0.12, sys:0.12};   // sys: share of distance error that is a shared calibration offset and cannot average out over frames   // tuned on development seeds only, see EVALUATION.md
function ekfInit(Z0, sZ){ return {x:[Z0, 0], P:[[sZ * sZ, 0], [0, EKFP.sigmaR0 * EKFP.sigmaR0]], lastT:null, n:0, rejects:0}; }
function ekfPredict(e, dt){
  const Z = e.x[0], r = e.x[1], d = Math.max(0.2, 1 - r * dt), P = e.P;
  const f00 = d, f01 = -Z * dt, f11 = 1 / (d * d);
  e.x[0] = Z * d; e.x[1] = clamp(r / d, -0.6, 3);
  const p00 = f00 * (f00 * P[0][0] + f01 * P[1][0]) + f01 * (f00 * P[0][1] + f01 * P[1][1]) + EKFP.sigmaZ * EKFP.sigmaZ * dt;
  const p01 = f11 * (f00 * P[0][1] + f01 * P[1][1]);
  const p11 = f11 * f11 * P[1][1] + EKFP.sigmaR * EKFP.sigmaR * dt;
  P[0][0] = p00; P[0][1] = p01; P[1][0] = p01; P[1][1] = p11;
}
function ekfUpdate(e, y, hx, h0, h1, R){
  const P = e.P, PH0 = P[0][0] * h0 + P[0][1] * h1, PH1 = P[1][0] * h0 + P[1][1] * h1;
  const S = h0 * PH0 + h1 * PH1 + R, inn = y - hx;
  if (!(S > 0) || inn * inn / S > EKFP.gate * EKFP.gate) return false;
  const K0 = PH0 / S, K1 = PH1 / S, HP0 = h0 * P[0][0] + h1 * P[1][0], HP1 = h0 * P[0][1] + h1 * P[1][1];
  e.x[0] += K0 * inn; e.x[1] += K1 * inn;
  P[0][0] -= K0 * HP0; P[0][1] -= K0 * HP1; P[1][0] -= K1 * HP0; P[1][1] -= K1 * HP1;
  P[0][1] = P[1][0] = 0.5 * (P[0][1] + P[1][0]);
  e.x[0] = Math.max(e.x[0], 0.3); e.x[1] = clamp(e.x[1], -0.6, 3);
  return true;
}
function estimateEKF(tr, cx, opt = {}){
  const cs = cueSet(tr, cx); const {win, last, zB, zC, relB, relC, useB, cues} = cs;
  const conservative = !!opt.conservative;
  let e = tr.ekf;
  const rB = Math.max(relB, 0.15), rC = Math.max(relC, 0.15);
  const sdB = z => EKFP.bB * z / rB, sdC = z => EKFP.bC * z / rC;
  const cutBox = p => p.y + p.h >= cx.vh - 4 || p.y <= 3;     // box cut by the frame: the object is CLOSER than the cues say
  const distMeas = i => { const m = [], cut = cutBox(win[i]); const add = (z, s) => m.push([z, cut ? Math.max(s, 0.3 * z) : s, cut]);
    if (useB && cs.known && zB[i] != null) add(zB[i], sdB(zB[i])); else if (useB && zB[i] != null) add(zB[i], 2.5 * sdB(zB[i]));
    if (zC[i] != null) add(zC[i], sdC(zC[i])); return m; };
  const init = i => { const m = distMeas(i); if (!m.length) return ekfInit(6, 4);
    let sw = 0, sz = 0; for (const [z, s] of m){ const wt = 1 / (s * s); sw += wt; sz += wt * z; } return ekfInit(sz / sw, Math.max(0.3, 1 / Math.sqrt(sw))); };
  if (!e){ e = tr.ekf = init(Math.max(0, win.length - 1)); e.lastT = last.t; e.n = 1; }
  else {
    for (let i = 0; i < win.length; i++){
      const p = win[i]; if (p.t <= e.lastT) continue;
      const dt = (p.t - e.lastT) / 1000; ekfPredict(e, dt); e.lastT = p.t; e.n++;
      const ms = distMeas(i); let any = false;
      for (const [z, s, cut] of ms){
        if (cut && e.x[0] <= z){ any = true; continue; }                     // cut box is only an upper bound
        if (ekfUpdate(e, z, e.x[0], 1, 0, s * s)) any = true;
      }
      if (ms.length && !any){ if (++e.rejects >= 3){ const r0 = e.x[1]; tr.ekf = e = init(i); e.x[1] = r0; e.lastT = p.t; e.n = 1; } } else if (any) e.rejects = 0;
    }
  }
  // looming: the slope of ln(size) measures r directly (noise inflated because successive windows overlap)
  const A = cues.A;
  if (A && A.fit && isFinite(A.fit.se)){
    const rel = Math.max(0.1, (A.rel || 0));
    const T = A.T || 0, rr = e.x[1], den = 1 + rr * T / 2;       // the slope is r seen half a window ago: slope = r / (1 + r T / 2)
    ekfUpdate(e, A.fit.slope, rr / den, 0, 1 / (den * den), Math.max(0.03 * 0.03, EKFP.loomK * EKFP.loomK * A.fit.se * A.fit.se) / rel);
  }
  const Z = e.x[0], r = e.x[1], sigZ = Math.sqrt(Math.max(0, e.P[0][0]) + Math.pow(EKFP.sys * e.x[0], 2)), sigR = Math.sqrt(Math.max(0, e.P[1][1]));
  const v = r * Z;
  const ttc = r > 0.05 ? 1 / r : Infinity;
  let ttcLo = ttc;
  if (isFinite(ttc)) ttcLo = Math.max(0.2, ttc - 1.28 * sigR / (r * r));      // 90% lower bound by the delta method
  const conf = clamp(1 - 3 * sigZ / Math.max(Z, 0.5)) * (e.n < 3 ? 0.4 : 1);
  const use = conservative ? ttcLo : ttc;
  const out = {id:tr.id, label:tr.label, box:tr.box, w:{A:0, B:0, C:0}, cues, conf, Z, v, sigZ, sigR, ttc:use, ttcMid:ttc, ttcLo, risk:0, confirmed:tr.hits >= 2, est:'ekf', confLabel:confLabel(conf)};
  out.risk = riskOf(Z, use, last, tr.label, out.confirmed, cx);
  return out;
}

/* ================= estimator registry ================= */
const ESTIMATORS = {
  'fusion-v1':    {name:'Fusion v1 (as first shipped)', run:(tr, cx) => estimateFusion(tr, Object.assign({}, cx, {adaptive:true}))},
  'fusion':       {name:'Fusion (adaptive)',  run:(tr, cx) => estimateFusion(tr, Object.assign({}, cx, {adaptive:true}), {delag:true})},
  'fusion-fixed': {name:'Fusion (fixed weights)', run:(tr, cx) => estimateFusion(tr, Object.assign({}, cx, {adaptive:false}), {delag:true})},
  'ekf':          {name:'Kalman filter',      run:(tr, cx) => estimateEKF(tr, cx)},
  'ekf-cons':     {name:'Kalman, cautious',   run:(tr, cx) => estimateEKF(tr, cx, {conservative:true})},
  'A':            {name:'Looming only',       run:(tr, cx) => estimateFusion(tr, Object.assign({}, cx, {adaptive:true}), {cues:'A', delag:true})},
  'B':            {name:'Height cue only',    run:(tr, cx) => estimateFusion(tr, Object.assign({}, cx, {adaptive:true}), {cues:'B'})},
  'C':            {name:'Ground cue only',    run:(tr, cx) => estimateFusion(tr, Object.assign({}, cx, {adaptive:true}), {cues:'C'})}
};

/* ================= alert levels ================= */
const LEVELS = ['CLEAR', 'CAUTION', 'WARNING', 'DANGER'], UP = [0.2, 0.5, 0.75], DOWN = [0.14, 0.42, 0.68];
class AlertState {
  constructor(){ this.risk = 0; this.level = 0; this.levelT = 0; this.lowConf = false; }
  update(topRisk, t, lowConf){
    const r = topRisk;
    this.risk = r > this.risk ? lerp(this.risk, r, 0.6) : lerp(this.risk, r, 0.15);
    this.lowConf = !!lowConf;
    let up = 0; for (let i = 0; i < 3; i++) if (this.risk >= UP[i]) up = i + 1;
    if (up > this.level){ this.level = up; this.levelT = t; }
    else if (up < this.level){ let dn = 0; for (let i = 0; i < 3; i++) if (this.risk >= DOWN[i]) dn = i + 1; if (dn < this.level && t - this.levelT > 600){ this.level = Math.max(dn, this.level - 1); this.levelT = t; } }
    return this.level;
  }
}


/* ================= camera height self-calibration =================
   A hand- or wrist-held camera is not at the assumed 1.3 m. The ground-plane distance Z = camH f / (bottom - horizon) is wrong by the
   same factor. A standing adult is a known size, so for a whole, unclipped person box: Z = f H / h  and  Z = camH f / dy  give
   camH = H dy / h. Taking the median over many people and many moments gives the real height. Only trusted when enough
   samples agree; otherwise the setting is used unchanged. */
class CamCal {
  constructor(){ this.s = []; this.lastT = new Map(); this.value = null; this.n = 0; }
  add(tr, cx, t){
    if (tr.label !== 'person') return;
    const p = tr.hist[tr.hist.length - 1]; if (!p || tr.score < 0.5 || tr.hits < 3) return;
    if (p.y + p.h >= cx.vh - 4 || p.y <= 3 || p.x <= 3 || p.x + p.w >= cx.vw - 4) return;       // clipped boxes give wrong heights
    if (p.h < 0.15 * cx.vh || p.h > 0.9 * cx.vh) return;                                          // too small to measure, or too close to be whole
    const dy = p.y + p.h - cx.horizonY; if (dy < 20) return;
    const asp = p.h / Math.max(1, p.w); if (asp < 1.4 || asp > 4.5) return;                       // a standing person is clearly taller than wide
    if (t - (this.lastT.get(tr.id) || -1e9) < 400) return; this.lastT.set(tr.id, t);               // at most one sample per person per 0.4 s
    this.s.push(HEIGHT.person * dy / p.h); if (this.s.length > 80) this.s.shift();
    if (this.lastT.size > 200) this.lastT.clear();
  }
  estimate(prior){
    const n = this.s.length; this.n = n; if (n < 8){ this.value = null; return prior; }
    const m = median(this.s), mad = median(this.s.map(v => Math.abs(v - m)));
    if (mad / m > 0.14){ this.value = null; return prior; }                                       // samples disagree: do not trust
    const lo = prior * 0.55, hi = prior * 1.45, v = clamp(m, lo, hi), w = Math.min(1, n / 20);      // blend in gradually
    this.value = prior * (1 - w) + v * w; return this.value;
  }
}

/* ================= the whole pipeline: detections in, risk and alert level out ================= */
class Pipeline {
  constructor(opt = {}){ this.tracker = new Tracker(); this.alert = new AlertState(); this.estimator = opt.estimator || 'fusion'; this.minScore = opt.minScore ?? 0.35; this.top = null; this.selfCal = opt.selfCal !== false; this.cal = new CamCal(); }
  step(dets, t, cx){
    const vw = cx.vw, vh = cx.vh;
    const keep = dets.filter(d => d.score >= this.minScore && d.w * d.h > 0.004 * vw * vh);
    const tracks = this.tracker.update(keep, t);
    if (this.selfCal){ for (const tr of tracks) this.cal.add(tr, cx, t); const h = this.cal.estimate(cx.camH); if (h !== cx.camH) cx = Object.assign({}, cx, {camH:h}); }
    this.camH = cx.camH;
    const est = (ESTIMATORS[this.estimator] || ESTIMATORS.fusion).run;
    const res = tracks.filter(tr => tr.hist.length >= 2 || t - tr.born < 1).map(tr => est(tr, cx));
    res.sort((a, b) => b.risk - a.risk);
    const top = res[0] || null;
    const lowConf = (cx.q.all != null ? cx.q.all < 0.3 : false) || (!!top && top.conf < 0.05);
    this.alert.update(top ? top.risk : 0, t, lowConf);
    this.top = top;
    return {res, top, risk:this.alert.risk, level:this.alert.level, lowConf};
  }
}

return {CamCal, clamp, lerp, HEIGHT, LABEL_MAP, norm, GROUND_HAZARD, VEH_GROUP, NOT_GROUNDED, VEHICLES, iou, linfit, median, Tracker, makeCx, BASE_W, cueSet,
  riskOf, confLabel, estimateFusion, estimateEKF, EKFP, ESTIMATORS, LEVELS, UP, DOWN, AlertState, Pipeline};
});
