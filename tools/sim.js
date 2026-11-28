/* Synthetic walking-run generator for Marg's estimators.
   It builds a world (user walking, obstacles at known distances), projects it through a camera whose true
   parameters differ from what the app assumes, adds detector noise, dropouts, wrong labels and ghost boxes,
   and returns a "run" in the same format a recorded real run has (see tools/replay_eval.js).

   WHAT THIS PROVES AND WHAT IT DOES NOT
   It shows whether the estimator logic behaves sensibly when the world looks the way these assumptions say.
   It does NOT show how the phone camera and real detectors behave. Only recorded real runs can do that. */
'use strict';

function rng(seed){
  let a = seed >>> 0;
  const u01 = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const n = (m = 0, s = 1) => { let x = 0, y = 0; while (x < 1e-12) x = u01(); y = u01(); return m + s * Math.sqrt(-2 * Math.log(x)) * Math.cos(2 * Math.PI * y); };
  return {u01, n, u:(lo, hi) => lo + (hi - lo) * u01(), pick:a2 => a2[Math.floor(u01() * a2.length) % a2.length], chance:p => u01() < p};
}
const hashSeed = (...p) => { let h = 2166136261; for (const c of p.join('|')){ h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };

/* real-world size of each thing: [height m, width m, spread of height among real examples] */
const SIZE = {person:[1.65, 0.5, 0.07], 'two-wheeler':[1.3, 0.8, 0.10], autorickshaw:[1.7, 1.4, 0.10], car:[1.5, 1.8, 0.10], dustbin:[0.6, 0.5, 0.20], chair:[0.9, 0.5, 0.15],
  pole:[5, 0.25, 0.10], pushcart:[1.2, 1.2, 0.20], cow:[1.4, 1.2, 0.15], almirah:[1.8, 0.9, 0.10], door:[2.0, 0.9, 0.05], dog:[0.55, 0.5, 0.2], bench:[0.9, 1.5, 0.1], 'potted plant':[0.6, 0.4, 0.2]};

/* how far the real world departs from what the app assumes (camH 1.3 m, tilt 0, hfov 66) */
const CONDITIONS = {
  clean:   {camH:0,    tilt:0, hfov:0,   osc:0.2, bob:0.01, pdet:0.97, score:0.85, label:0.01, ghost:0.05, sharp:0.90, steady:0.90},
  typical: {camH:0.08, tilt:2, hfov:2.5, osc:0.6, bob:0.02, pdet:0.90, score:0.72, label:0.04, ghost:0.25, sharp:0.75, steady:0.70},
  harsh:   {camH:0.18, tilt:4, hfov:6,   osc:1.5, bob:0.04, pdet:0.75, score:0.58, label:0.10, ghost:0.80, sharp:0.45, steady:0.40}
};
const ASSUMED = {hfov:66, tilt:0, camH:1.3};
const VW = 640, VH = 480, EVENT_Z = 1.0, CORRIDOR = 0.7;

const TYPES = {
  approach_walker: r => ({label:'person', Z0:r.u(8, 14), X0:clampN(r.n(0, 0.25), 0.5), oz:-r.u(0.2, 1.8), user:r.u(0.9, 1.4), ox:0}),
  static_obstacle: r => ({label:r.pick(['pole', 'dustbin', 'chair', 'pushcart', 'almirah', 'door', 'cow']), Z0:r.u(6, 10), X0:clampN(r.n(0, 0.25), 0.5), oz:0, user:r.u(0.9, 1.4), ox:0}),
  vehicle_head_on: r => ({label:r.pick(['two-wheeler', 'autorickshaw', 'car']), Z0:r.u(18, 30), X0:clampN(r.n(0, 0.3), 0.5), oz:-r.u(4, 9), user:r.u(1.0, 1.3), ox:0}),
  pass_by: r => { const veh = r.chance(0.5), s = r.chance(0.5) ? 1 : -1; return {label:veh ? r.pick(['two-wheeler', 'autorickshaw']) : 'person', Z0:r.u(8, 14), X0:s * r.u(veh ? 1.8 : 1.3, veh ? 3.5 : 2.8), oz:-(veh ? r.u(3, 8) : r.u(0.3, 1.6)), user:r.u(0.9, 1.4), ox:0}; },
  stop_wait: r => ({label:'person', Z0:r.u(7, 10), X0:r.n(0, 0.2), oz:0, user:r.u(0.9, 1.3), ox:0, stopZ:r.u(2.5, 4.5)}),
  receding: r => { const user = r.u(0.9, 1.3), cv = r.u(-0.25, 0.1); return {label:'person', Z0:r.u(3, 6), X0:r.n(0, 0.2), oz:user - cv, user, ox:0}; },
  ghost_only: r => ({label:null, user:r.u(0.9, 1.4)})
};
function clampN(x, m){ return Math.max(-m, Math.min(m, x)); }

function makeRun(type, cond, seed, opt = {}){
  const C = CONDITIONS[cond], r = rng(hashSeed(type, cond, seed));
  const P = TYPES[type](r), T = type === 'vehicle_head_on' ? 12000 : 18000;
  // true camera
  const camT = {camH:ASSUMED.camH + (opt.camHOffset || 0) + r.n(0, C.camH), tilt:r.n(0, C.tilt), hfov:ASSUMED.hfov + r.n(0, C.hfov)};
  const f = (VW / 2) / Math.tan(camT.hfov * Math.PI / 360);
  const phase = r.u(0, 6.28), gaitHz = r.u(1.6, 2.0);
  // true size of this particular object
  let H = 0, W = 0, hbias = 1;
  if (P.label){ const [h0, w0, sd] = SIZE[P.label]; H = h0 * Math.exp(r.n(0, sd)); W = w0 * Math.exp(r.n(0, sd)); hbias = Math.exp(r.n(0, 0.04)); }
  // run-level camera quality
  const q0 = {sharp:Math.max(0.1, Math.min(1, r.n(C.sharp, 0.08))), steady:Math.max(0.1, Math.min(1, r.n(C.steady, 0.08)))};
  const nm = 1 / Math.max(0.4, Math.sqrt(q0.sharp * q0.steady));       // assumption: a poor-looking camera view really means noisier boxes
  let Z = P.Z0, X = P.X0, t = 0, u = 0; const frames = []; let eventT = null; let ghosts = [];
  const ghostRate = C.ghost * (type === 'ghost_only' ? 2 : 1);

  while (t < T){
    const dt = Math.max(80, 150 + r.n(0, 25)), ds = dt / 1000; t += dt;
    // user speed (ramps up; stops in the stop_wait scenario)
    let target = P.user * Math.min(1, t / 800);
    if (P.stopZ && Z <= P.stopZ) target = 0;
    u += Math.max(-1.5 * ds, Math.min(1.5 * ds, target - u));
    const v = P.label ? u - P.oz : 0;                              // closing speed
    const Zprev = Z;
    if (P.label){ Z -= v * ds; X += P.ox * ds; }
    if (P.label && eventT == null && Z <= EVENT_Z && Zprev > EVENT_Z && Math.abs(X) <= CORRIDOR) eventT = t - dt + dt * (Zprev - EVENT_Z) / Math.max(1e-6, Zprev - Z);   // exact crossing time
    const bob = u > 0.3 ? C.bob * Math.sin(phase + 2 * Math.PI * gaitHz * t / 1000) : 0;
    const pitch = u > 0.3 ? C.osc * Math.sin(phase * 1.7 + 2 * Math.PI * gaitHz * t / 1000) : 0;
    const horT = VH / 2 - f * Math.tan((camT.tilt + pitch) * Math.PI / 180), camHT = camT.camH + bob;
    const q = {sharp:Math.max(0.05, Math.min(1, q0.sharp + r.n(0, 0.04))), steady:Math.max(0.05, Math.min(1, q0.steady + r.n(0, 0.05))), bright:0.9, clear:0.9};
    q.all = Math.pow(q.bright * q.sharp * q.steady * q.clear, 0.25);
    const dets = []; let truth = null;

    if (P.label && Z > 0.6){
      const h = f * H / Z, w = f * W / Z, bottom = horT + camHT * f / Z, top = bottom - h, xc = VW / 2 + f * X / Z;
      truth = {Z, v, label:P.label, box:clipBox(xc - w / 2, top, w, h)};
      if (truth.box){
        const vis = (truth.box.w * truth.box.h) / (w * h), small = h < 30;
        const pd = C.pdet * (small ? 0.5 : 1) * (vis < 0.9 ? 0.85 : 1) * (vis < 0.5 ? 0.5 : 1);
        if (r.chance(pd)){
          const hh = h * hbias * (1 + r.n(0, 0.04 * nm)), ww = w * (1 + r.n(0, 0.05 * nm));
          const cx2 = xc + r.n(0, 0.04 * w * nm), by = bottom + r.n(0, 0.03 * h * nm);          // localisation error scales with the box side it acts on
          const b = clipBox(cx2 - ww / 2, by - hh, ww, hh);
          if (b){ const lab = r.chance(C.label) ? r.pick(['chair', 'dog', 'bench', 'potted plant']) : P.label;
            const sc = Math.max(0.2, Math.min(0.99, r.n(C.score * (vis < 0.9 ? 0.9 : 1) * (small ? 0.85 : 1), 0.12))); dets.push(Object.assign({label:lab, score:sc}, b)); }
        }
      }
    }
    // ghost boxes: short-lived false detections
    if (r.chance(1 - Math.exp(-ghostRate * ds))){
      const lab = r.pick(['chair', 'person', 'dog', 'bench', 'potted plant']), [h0, w0] = SIZE[lab], hp = r.u(0.06, 0.4) * VH, wp = hp * w0 / h0;
      ghosts.push({label:lab, x:r.u(0, VW - wp), y:r.u(0, VH - hp), w:wp, h:hp, life:1 + Math.floor(r.u(0, 4))});
    }
    ghosts = ghosts.filter(g => g.life-- > 0);
    for (const g of ghosts) dets.push({x:g.x + r.n(0, 3), y:g.y + r.n(0, 3), w:g.w * (1 + r.n(0, 0.05)), h:g.h * (1 + r.n(0, 0.05)), label:g.label, score:r.u(0.36, 0.7)});

    frames.push({t, dets, q, truth});
    if (eventT != null && t >= eventT || (P.label && Z <= 0.6)) break;
  }
  return {id:`${type}/${cond}/${seed}`, type, cond, label:P.label, hazard:eventT != null, eventT, durMs:t, cam:{vw:VW, vh:VH, hfov:ASSUMED.hfov, tilt:ASSUMED.tilt, camH:ASSUMED.camH}, frames};
}
function clipBox(x, y, w, h){
  const x1 = Math.max(0, x), y1 = Math.max(0, y), x2 = Math.min(VW, x + w), y2 = Math.min(VH, y + h);
  return (x2 - x1 > 4 && y2 - y1 > 4) ? {x:x1, y:y1, w:x2 - x1, h:y2 - y1} : null;
}

module.exports = {rng, makeRun, TYPES, CONDITIONS, ASSUMED, EVENT_Z, CORRIDOR};
