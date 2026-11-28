/* Simulation benchmark. Usage: node tools/bench.js [runsPerType=100]
   Uses HELD-OUT seeds (10000 and up). Parameters were tuned on seeds 0-11 only. Prints markdown and writes tools/benchmark_results.json. */
'use strict';
const fs = require('fs'), path = require('path');
const Sim = require('./sim.js'), Ev = require('./eval.js'), Core = require('../core.js');
const N = +process.argv[2] || 100, SEED0 = 10000;
const EST = ['fusion-v1', 'fusion', 'fusion-fixed', 'A', 'B', 'C', 'ekf', 'ekf-cons'];
const NAME = {'fusion-v1':'Fusion v1 (first shipped)', fusion:'Fusion (adaptive, lag-corrected)', 'fusion-fixed':'Fusion (fixed weights)', A:'Looming only', B:'Height cue only', C:'Ground cue only', ekf:'Kalman filter', 'ekf-cons':'Kalman, cautious'};
const pct = x => isFinite(x) ? (100 * x).toFixed(0) + '%' : '–', n2 = x => isFinite(x) ? x.toFixed(2) : '–', n1 = x => isFinite(x) ? x.toFixed(1) : '–';
const ci = (b, f) => isFinite(b.v) ? `${f(b.v)} [${f(b.lo)}–${f(b.hi)}]` : '–';
const out = {meta:{runsPerType:N, seed0:SEED0, tunedOn:'seeds 0-11', ekfParams:Core.EKFP, date:new Date().toISOString().slice(0, 10)}, conditions:{}};
const lines = [];
const P = s => { lines.push(s); console.log(s); };

function runSet(cond, extra = {}, n = N){
  const runs = []; for (const t of Object.keys(Sim.TYPES)) for (let i = 0; i < n; i++) runs.push(Sim.makeRun(t, cond, SEED0 + i, extra)); return runs;
}
for (const cond of ['clean', 'typical', 'harsh']){
  const runs = runSet(cond), hz = runs.filter(r => r.hazard).length;
  P(`\n### Condition: ${cond}  (${runs.length} runs, ${hz} with a real collision course, ${runs.length - hz} without)\n`);
  P('| Method | Distance error, typical | Distance error, worst 10% | TTC off by (typical) | TTC within ±50% | No TTC when approaching | Missed warnings | No alert at all | Median warning lead (s) | False WARNING per min | False DANGER per min |');
  P('|---|---|---|---|---|---|---|---|---|---|---|');
  out.conditions[cond] = {};
  for (const e of EST){
    const recs = runs.map(r => Ev.evaluateRun(r, e)), M = Ev.METRICS, B = (f, B = 120) => Ev.bootstrap(recs, f, B);
    const row = {dist:B(M.distMedAPE), p90:B(M.distP90APE), ttc:B(M.ttcFactor), in50:B(M.ttcWithin50), noEst:B(M.ttcNoEst), miss:B(M.missRate), noAlert:B(M.noAlertRate), lead:B(M.leadMedian), fa2:B(M.falseWarnPerMin), fa3:B(M.falseDangerPerMin),
      cov:M.coverage90(recs), tracked:M.trackedFrac(recs), conf:Ev.confTable(recs), bands:Ev.BANDS.map((_, bi) => Ev.bootstrap(recs, Ev.bandMetric(bi), 80))};
    out.conditions[cond][e] = row;
    P(`| ${NAME[e]} | ${ci(row.dist, pct)} | ${pct(row.p90.v)} | ×${ci(row.ttc, n2)} | ${ci(row.in50, pct)} | ${pct(row.noEst.v)} | ${ci(row.miss, pct)} | ${pct(row.noAlert.v)} | ${n1(row.lead.v)} | ${ci(row.fa2, n2)} | ${n2(row.fa3.v)} |`);
  }
  P(`\nDistance error by true range (typical error as % of true distance, 95% interval):\n`);
  P('| Method | 0–2 m | 2–4 m | 4–7 m | 7–12 m |'); P('|---|---|---|---|---|');
  for (const e of ['fusion', 'ekf']) P(`| ${NAME[e]} | ${out.conditions[cond][e].bands.map(b => ci(b, pct)).join(' | ')} |`);
  const k = out.conditions[cond].ekf;
  P(`\nKalman filter: its own 90% distance interval contained the true distance ${pct(k.cov)} of the time (target 90%). Error by the confidence label it shows: high ${pct(k.conf.high.med)} (n=${k.conf.high.n}), medium ${pct(k.conf.medium.med)} (n=${k.conf.medium.n}), low ${pct(k.conf.low.med)} (n=${k.conf.low.n}).`);
}

/* how much does a wrong camera height matter (typical conditions otherwise) */
P('\n### Wrong camera height (typical conditions; the app assumes 1.3 m)\n');
P('| True camera height error | Fusion distance error | Kalman distance error | Fusion TTC off by | Kalman TTC off by |'); P('|---|---|---|---|---|');
out.camSweep = {};
for (const off of [-0.3, -0.15, 0, 0.15, 0.3]){
  const runs = runSet('typical', {camHOffset:off}, Math.max(30, Math.floor(N / 3))), M = Ev.METRICS, f = runs.map(r => Ev.evaluateRun(r, 'fusion')), k = runs.map(r => Ev.evaluateRun(r, 'ekf'));
  out.camSweep[off] = {fusionDist:M.distMedAPE(f), ekfDist:M.distMedAPE(k), fusionTtc:M.ttcFactor(f), ekfTtc:M.ttcFactor(k)};
  P(`| ${off > 0 ? '+' : ''}${off.toFixed(2)} m | ${pct(M.distMedAPE(f))} | ${pct(M.distMedAPE(k))} | ×${n2(M.ttcFactor(f))} | ×${n2(M.ttcFactor(k))} |`);
}
fs.writeFileSync(path.join(__dirname, 'benchmark_results.json'), JSON.stringify(out, null, 1));
fs.writeFileSync(path.join(__dirname, 'benchmark_results.md'), lines.join('\n') + '\n');
