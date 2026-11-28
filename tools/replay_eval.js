/* Replay recorded Marg test runs and report accuracy.
   Usage:  node tools/replay_eval.js runs_folder_or_files...   [--est fusion,ekf]
           node tools/replay_eval.js --make-sample             (writes sample_run.json from the simulator, to test this tool)
   A run file comes from the app (Settings > Test run recorder). Ground truth comes from the tape marks you tapped:
   distance between marks is interpolated linearly in time (so walk at a steady pace). */
'use strict';
const fs = require('fs'), path = require('path');
const Ev = require('./eval.js');

function toRun(raw){
  const run = {id:raw.id, type:raw.label || 'none', hazard:!!raw.hazard, eventT:null, cam:raw.cam, frames:raw.frames.map(f => ({t:f.t, dets:f.dets, q:f.q, truth:null}))};
  const m = (raw.markers || []).slice().sort((a, b) => a.t - b.t);
  if (m.length < 2 || !raw.hazard){ run.hazard = false; if (raw.hazard) run.note = 'needs at least 2 tape marks; evaluated as a clear-path run'; return run; }
  const seg = i => { const a = m[i], b = m[i + 1]; return {a, b, v:(a.Z - b.Z) / Math.max(0.2, (b.t - a.t) / 1000)}; };
  const last = m[m.length - 1], lv = seg(m.length - 2).v;
  run.eventT = last.Z <= 1.0 ? last.t : (lv > 0.2 ? last.t + 1000 * (last.Z - 1.0) / lv : null);
  run.hazard = run.eventT != null;
  for (const fr of run.frames){
    if (fr.t < m[0].t || fr.t > last.t) continue;
    for (let i = 0; i < m.length - 1; i++) if (fr.t >= m[i].t && fr.t <= m[i + 1].t){ const s = seg(i), k = (fr.t - s.a.t) / Math.max(1, s.b.t - s.a.t);
      fr.truth = {Z:s.a.Z + (s.b.Z - s.a.Z) * k, v:s.v, label:raw.label}; break; }
  }
  if (run.eventT != null) run.frames = run.frames.filter(f => f.t <= run.eventT + 300);
  return run;
}

function makeSample(){
  const Sim = require('./sim.js'), run = Sim.makeRun('static_obstacle', 'typical', 777), marks = [];
  for (const Z of [6, 5, 4, 3, 2, 1]){ const f = run.frames.find(fr => fr.truth && fr.truth.Z <= Z); if (f) marks.push({t:f.t, Z}); }
  const raw = {format:'marg-run-1', id:'sample-from-simulator', label:run.label, hazard:true, cam:run.cam, markers:marks, frames:run.frames.map(f => ({t:Math.round(f.t), dets:f.dets, q:f.q}))};
  fs.writeFileSync(path.join(__dirname, 'sample_run.json'), JSON.stringify(raw)); console.log('wrote tools/sample_run.json (' + raw.frames.length + ' frames, ' + marks.length + ' marks)');
}

function main(){
  const args = process.argv.slice(2);
  if (args.includes('--make-sample')) return makeSample();
  const ei = args.indexOf('--est'); const ests = ei >= 0 ? args[ei + 1].split(',') : ['fusion', 'ekf'];
  const files = []; for (const a of args.filter((x, i) => !x.startsWith('--') && (ei < 0 || (i !== ei + 1)))){
    if (fs.statSync(a).isDirectory()) fs.readdirSync(a).filter(f => f.endsWith('.json')).forEach(f => files.push(path.join(a, f))); else files.push(a); }
  if (!files.length){ console.log('Give run files or a folder. See the header of this file.'); return; }
  const runs = files.map(f => { try { const r = JSON.parse(fs.readFileSync(f, 'utf8')); return r.frames ? toRun(r) : null; } catch (e) { console.log('skipped', f, e.message); return null; } }).filter(Boolean);
  const hz = runs.filter(r => r.hazard).length;
  console.log(`${runs.length} runs: ${hz} walk-toward runs, ${runs.length - hz} clear-path runs. ${runs.filter(r => r.note).length ? 'Notes: ' + runs.filter(r => r.note).map(r => r.id + ' ' + r.note).join('; ') : ''}`);
  if (hz < 10) console.log('WARNING: fewer than 10 walk-toward runs. Numbers below are anecdotes, not evidence. Aim for 30 or more.');
  const pct = x => isFinite(x) ? (100 * x).toFixed(0) + '%' : '–', n2 = x => isFinite(x) ? x.toFixed(2) : '–';
  console.log('\n| Method | Distance error (typical) | Worst 10% | TTC off by | TTC within ±50% | Missed warnings | Median lead s | False WARNING/min |\n|---|---|---|---|---|---|---|---|');
  for (const e of ests){ const recs = runs.map(r => Ev.evaluateRun(r, e)), M = Ev.METRICS;
    console.log(`| ${e} | ${pct(M.distMedAPE(recs))} | ${pct(M.distP90APE(recs))} | ×${n2(M.ttcFactor(recs))} | ${pct(M.ttcWithin50(recs))} | ${pct(M.missRate(recs))} | ${n2(M.leadMedian(recs))} | ${n2(M.falseWarnPerMin(recs))} |`); }
  console.log(`\nClear-path walking time in these runs: about ${(runs.filter(r => !r.hazard).reduce((a, r) => a + (r.frames.length ? r.frames[r.frames.length - 1].t : 0), 0) / 60000).toFixed(1)} min. The false-alarm rate needs at least 20 min to mean anything.`);
}
main();
