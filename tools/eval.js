/* Shared evaluation: turns a run (simulated or recorded) into per-estimator metrics.
   Run format:
     {id, type, hazard:bool, eventT:ms|null, cam:{vw,vh,hfov,tilt,camH},
      frames:[{t, dets:[{x,y,w,h,label,score}], q:{sharp,steady,all}, truth:{Z,v,label?,box?}|null}]}
   truth.Z is the true distance in metres, truth.v the true closing speed (m/s, positive = approaching). */
'use strict';
const Core = require('../core.js');

const BANDS = [[0, 2], [2, 4], [4, 7], [7, 12]];
const bandOf = z => BANDS.findIndex(([a, b]) => z >= a && z < b);
const LEAD_NEEDED = 1.0;            // seconds of warning before reaching the obstacle that counts as "in time"

function matchTarget(res, tf){
  if (!tf) return null; let best = null, bs = 0;
  for (const r of res){
    if (tf.box){ const v = Core.iou(r.box, tf.box); if (v > 0.2 && v > bs){ bs = v; best = r; } }
    else if (!tf.label || r.label === tf.label){ const a = r.box.w * r.box.h; if (a > bs){ bs = a; best = r; } }
  }
  return best;
}

function evaluateRun(run, estimator){
  const P = new Core.Pipeline({estimator, minScore:0.35});
  const rec = {id:run.id, type:run.type, hazard:run.hazard, estimator, dist:BANDS.map(() => []), signed:BANDS.map(() => []), ttcLn:[], ttcMissing:0, ttcN:0,
    cov:{n:0, hit:0}, byConf:{high:[], medium:[], low:[]}, tracked:0, truthFrames:0, firstWarnT:null, firstAlertT:null, noAlert:false, edges2:0, edges3:0, minutes:0, maxLevel:0, lead:null, missed:false};
  let prevL = 0;
  for (const fr of run.frames){
    const cx = Core.makeCx({vw:run.cam.vw, vh:run.cam.vh, hfov:run.cam.hfov, tilt:run.cam.tilt, camH:run.cam.camH, q:fr.q});
    const out = P.step(fr.dets, fr.t, cx);
    const L = out.level; rec.maxLevel = Math.max(rec.maxLevel, L);
    if (L >= 2 && prevL < 2) rec.edges2++; if (L >= 3 && prevL < 3) rec.edges3++;
    if (L >= 2 && rec.firstWarnT == null && (run.eventT == null || fr.t <= run.eventT)) rec.firstWarnT = fr.t;
    if (L >= 1 && rec.firstAlertT == null && (run.eventT == null || fr.t <= run.eventT)) rec.firstAlertT = fr.t;
    prevL = L;
    const tf = fr.truth; if (!tf) continue;
    const bi = bandOf(tf.Z); if (bi < 0) continue;
    rec.truthFrames++;
    const m = matchTarget(out.res, tf); if (!m) continue; rec.tracked++;
    if (m.Z != null){
      const e = (m.Z - tf.Z) / tf.Z; rec.dist[bi].push(Math.abs(e)); rec.signed[bi].push(e);
      const lab = m.confLabel || 'low'; rec.byConf[lab].push(Math.abs(e));
      if (m.sigZ != null){ rec.cov.n++; if (Math.abs(m.Z - tf.Z) <= 1.64 * m.sigZ) rec.cov.hit++; }
    }
    if (tf.v > 0.5 && tf.Z / tf.v <= 8){
      rec.ttcN++; const tt = tf.Z / tf.v;
      if (isFinite(m.ttc) && m.ttc > 0) rec.ttcLn.push(Math.log(m.ttc / tt)); else rec.ttcMissing++;
    }
  }
  rec.minutes = (run.frames.length ? run.frames[run.frames.length - 1].t : 0) / 60000;
  if (run.hazard){ rec.lead = rec.firstWarnT != null ? (run.eventT - rec.firstWarnT) / 1000 : null; rec.missed = rec.lead == null || rec.lead < LEAD_NEEDED; rec.noAlert = rec.firstAlertT == null || (run.eventT - rec.firstAlertT) / 1000 < LEAD_NEEDED; }
  return rec;
}

/* ---------- statistics ---------- */
const sum = a => a.reduce((x, y) => x + y, 0);
const quant = (a, p) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y), i = (s.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };
const flat = (recs, f) => recs.flatMap(f);

const METRICS = {
  // distance: typical relative error (median of |error| / true distance), by band and overall
  distMedAPE:  recs => quant(flat(recs, r => r.dist.flat()), 0.5),
  distP90APE:  recs => quant(flat(recs, r => r.dist.flat()), 0.9),
  distBias:    recs => quant(flat(recs, r => r.signed.flat()), 0.5),
  // time-to-collision: typical multiplicative error (1.00 = perfect, 1.5 = off by half), and how often there is no estimate at all
  ttcFactor:   recs => Math.exp(quant(flat(recs, r => r.ttcLn.map(Math.abs)), 0.5)),
  ttcWithin50: recs => { const a = flat(recs, r => r.ttcLn); return a.length ? a.filter(x => Math.abs(x) <= Math.log(1.5)).length / a.length : NaN; },
  ttcNoEst:    recs => { const n = sum(recs.map(r => r.ttcN)); return n ? sum(recs.map(r => r.ttcMissing)) / n : NaN; },
  // alerts
  missRate:    recs => { const h = recs.filter(r => r.hazard); return h.length ? h.filter(r => r.missed).length / h.length : NaN; },
  noAlertRate: recs => { const h = recs.filter(r => r.hazard); return h.length ? h.filter(r => r.noAlert).length / h.length : NaN; },
  leadMedian:  recs => quant(recs.filter(r => r.hazard && r.lead != null).map(r => r.lead), 0.5),
  falseWarnPerMin: recs => { const n = recs.filter(r => !r.hazard); const m = sum(n.map(r => r.minutes)); return m ? sum(n.map(r => r.edges2)) / m : NaN; },
  falseDangerPerMin: recs => { const n = recs.filter(r => !r.hazard); const m = sum(n.map(r => r.minutes)); return m ? sum(n.map(r => r.edges3)) / m : NaN; },
  trackedFrac: recs => { const n = sum(recs.map(r => r.truthFrames)); return n ? sum(recs.map(r => r.tracked)) / n : NaN; },
  coverage90:  recs => { const n = sum(recs.map(r => r.cov.n)); return n ? sum(recs.map(r => r.cov.hit)) / n : NaN; }
};
const bandMetric = bi => recs => quant(flat(recs, r => r.dist[bi]), 0.5);

function bootstrap(recs, fn, B = 400, seed = 12345){
  const base = fn(recs); if (!recs.length || !isFinite(base)) return {v:base, lo:NaN, hi:NaN};
  const R = require('./sim.js').rng(seed), vals = [];
  for (let b = 0; b < B; b++){ const s = []; for (let i = 0; i < recs.length; i++) s.push(recs[Math.floor(R.u01() * recs.length)]); const v = fn(s); if (isFinite(v)) vals.push(v); }
  return {v:base, lo:quant(vals, 0.025), hi:quant(vals, 0.975)};
}
function confTable(recs){
  const out = {}; for (const k of ['high', 'medium', 'low']){ const a = flat(recs, r => r.byConf[k]); out[k] = {n:a.length, med:quant(a, 0.5)}; } return out;
}
module.exports = {evaluateRun, METRICS, bandMetric, bootstrap, confTable, BANDS, LEAD_NEEDED, quant};
