/* Marg: camera-based obstacle guidance. All processing runs on the device. */
(() => {
'use strict';
const $ = id => document.getElementById(id);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const store = {
  get(k, d){ try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v){ try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }
};

/* ================= knowledge: classes, heights, label mapping ================= */
const COCO = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"];
const OBST = new Set(["person","bicycle","car","motorcycle","bus","train","truck","fire hydrant","stop sign","bench","cat","dog","horse","sheep","cow","elephant","bear","umbrella","suitcase","chair","couch","potted plant","bed","dining table","refrigerator","tv","skateboard"]);
const {HEIGHT, norm, GROUND_HAZARD, VEH_GROUP, NOT_GROUNDED, VEHICLES, iou, Pipeline, makeCx, ESTIMATORS} = MargCore;
const PRETTY = {'stairs down':'Stairs down','open drain':'Open drain','open manhole':'Open manhole',garbage:'Garbage',manhole:'Manhole',pothole:'Pothole','road damage':'Damaged road',rider:'Rider',animal:'Animal',autorickshaw:'Auto-rickshaw','two-wheeler':'Two-wheeler','speed-bump':'Speed breaker',pushcart:'Pushcart',tv:'TV',almirah:'Almirah',stall:'Street stall'};
const pretty = l => PRETTY[l] || (l.charAt(0).toUpperCase() + l.slice(1));

const STREET_VOCAB = ["auto rickshaw","e-rickshaw","pushcart","street vendor stall","cow","stray dog","buffalo","goat","pothole","speed breaker","open drain","manhole","parked scooter","motorcycle","bicycle","bus","truck","tractor","electric pole","pillar","barricade","traffic cone","bollard","road divider","stairs","dustbin","gate","person"];
const INDOOR_VOCAB = ["door","glass door","stairs","pillar","steel almirah","cupboard","bench","desk","plastic chair","chair","table","sofa","cot","bed","water cooler","dustbin","gas cylinder","shoe rack","bucket","suitcase","potted plant","refrigerator","television","ceiling fan","pedestal fan","water drum","mattress","floor mat","pooja shelf","school bag","person"];

/* ================= model registry (built-in, downloaded in the browser) ================= */
const MP_BASE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MP_MODELS = 'https://storage.googleapis.com/mediapipe-models/object_detector/';
const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
const TFJS_T = 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';
const MODELS = [
  {id:'coco-lite', name:'COCO-SSD lite (TF.js)', kind:'cocossd', base:'lite_mobilenet_v2', note:'Fastest. About 5 MB. 80 everyday classes.'},
  {id:'coco-mnv2', name:'COCO-SSD MobileNetV2 (TF.js)', kind:'cocossd', base:'mobilenet_v2', note:'More accurate than lite, slower.'},
  {id:'mp-lite0', name:'EfficientDet-Lite0 (MediaPipe)', kind:'mediapipe', url:MP_MODELS+'efficientdet_lite0/float16/1/efficientdet_lite0.tflite', note:'Small and quick. Uses the GPU when available. About 7 MB.'},
  {id:'mp-lite2', name:'EfficientDet-Lite2 (MediaPipe)', kind:'mediapipe', url:MP_MODELS+'efficientdet_lite2/float16/1/efficientdet_lite2.tflite', note:'More accurate than Lite0, slower. About 14 MB.'},
  {id:'yolos-tiny', name:'YOLOS-tiny (Transformers.js)', kind:'hf', model:'Xenova/yolos-tiny', tier:'slow', note:'Transformer detector. Slow on phones, so it runs in the background.'},
  {id:'detr-r50', name:'DETR ResNet-50 (Transformers.js)', kind:'hf', model:'Xenova/detr-resnet-50', tier:'slow', note:'Most accurate generic model here. Large download, very slow, runs in the background.'},
  {id:'custom-onnx', name:'Your own YOLO (.onnx file or URL)', kind:'onnx-custom', note:'For models you trained or converted. Supports YOLOv5, v8, v11 and end-to-end outputs.'},
  {id:'motion', name:'Motion blobs (offline baseline)', kind:'motion', note:'Finds moving regions only. Works with no download.'}
];

/* ================= settings ================= */
const S = {minScore:0.35, hfov:66, camH:1.3, tilt:0, estimator:'ekf', obst:true, lowlight:true, vib:true, beep:false, speak:false};
const SETTING_IDS = ['conf','fov','camH','tilt','estimator','obst','lowlight','vib','beep','speak'];
function readSettings(){
  S.minScore = +$('conf').value; S.hfov = +$('fov').value; S.camH = +$('camH').value || 1.3; S.tilt = +$('tilt').value; S.estimator = $('estimator').value;
  for (const k of ['obst','lowlight','vib','beep','speak']) S[k] = $(k).checked;
  $('estNote').textContent = S.estimator === 'fusion' ? 'Blends three cues. Simple and fast.' : S.estimator === 'ekf-cons' ? 'Warns earlier and more often. In tests it raised many false alarms.' : 'Tracks distance and approach speed over time and knows how sure it is.';
  if (typeof pipe !== 'undefined'){ pipe.estimator = S.estimator; pipe.minScore = S.minScore; }
  $('vConf').textContent = S.minScore.toFixed(2); $('vFov').textContent = S.hfov + '°'; $('vTilt').textContent = S.tilt + '°';
  store.set('marg-settings', S);
}
function restoreSettings(){
  const o = store.get('marg-settings', null); if (!o) return;
  $('conf').value = o.minScore ?? 0.35; $('fov').value = o.hfov ?? 66; $('camH').value = o.camH ?? 1.3; $('tilt').value = o.tilt ?? 0; if (o.estimator) $('estimator').value = o.estimator;
  for (const k of ['obst','lowlight','vib','beep','speak']) if (o[k] != null) $(k).checked = o[k];
}

/* ================= geometry / statistics ================= */
function nms(list, thr = 0.45){
  list.sort((p, q) => q.score - p.score); const keep = [];
  for (const d of list) if (keep.every(k => k.label !== d.label || iou(k, d) < thr)) keep.push(d);
  return keep.slice(0, 40);
}
/* ================= camera quality (the reliability signals) ================= */
const qc = document.createElement('canvas'); qc.width = 96; qc.height = 72;
const qx = qc.getContext('2d', {willReadFrequently:true});
let prevGray = null;
const Q = {bright:1, sharp:1, steady:1, clear:1, all:1, mean:0, lap:0, diff:0, sd:0};
function updateQuality(v){
  qx.drawImage(v, 0, 0, 96, 72);
  const d = qx.getImageData(0, 0, 96, 72).data, n = 96 * 72, g = new Float32Array(n);
  let sum = 0; for (let i = 0; i < n; i++){ g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]; sum += g[i]; }
  const mean = sum / n; let vr = 0; for (let i = 0; i < n; i++){ const e = g[i] - mean; vr += e * e; } const sd = Math.sqrt(vr / n);
  let ls = 0, lq = 0, c = 0;
  for (let y = 1; y < 71; y++) for (let x = 1; x < 95; x++){ const i = y * 96 + x; const l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - 96] - g[i + 96]; ls += l; lq += l * l; c++; }
  const lap = lq / c - (ls / c) * (ls / c);
  let diff = 0; if (prevGray){ for (let i = 0; i < n; i++) diff += Math.abs(g[i] - prevGray[i]); diff /= n; } prevGray = g;
  Q.mean = mean; Q.sd = sd; Q.lap = lap; Q.diff = diff;
  Q.bright = clamp((mean / 255 - 0.06) / 0.2); Q.sharp = clamp((lap - 8) / 80); Q.steady = 1 - clamp((diff - 5) / 22); Q.clear = clamp((sd - 4) / 12);
  Q.all = Math.pow(Math.max(1e-4, Q.bright * Q.sharp * Q.steady * Q.clear), 0.25);
}
const relRows = [['bright','Light'],['sharp','Sharp'],['steady','Steady'],['clear','Lens'],['all','Overall']];
$('rel').innerHTML = relRows.map(([k, n]) => `<span>${n}</span><div class="bar"><i id="rb-${k}"></i></div><b id="rv-${k}">–</b>`).join('');
$('rchips').innerHTML = relRows.slice(0, 4).map(([k, n]) => `<span class="rchip" id="rc-${k}">${n}</span>`).join('');
function paintQuality(){
  for (const [k] of relRows){
    const e = $('rb-' + k), col = Q[k] > 0.6 ? 'var(--accent)' : Q[k] > 0.3 ? 'var(--warn)' : 'var(--bad)';
    e.style.width = (Q[k] * 100).toFixed(0) + '%'; e.style.background = col; $('rv-' + k).textContent = Q[k].toFixed(2);
    const c = $('rc-' + k); if (c) c.className = 'rchip ' + (Q[k] > 0.6 ? 'ok' : Q[k] > 0.3 ? 'mid' : 'bad');
  }
}

/* ================= loaders ================= */
const loaded = {};
const loadScript = src => loaded[src] ||= new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => { delete loaded[src]; rej(new Error('Could not load ' + src.split('/').slice(-3).join('/') + '. Check your internet connection.')); }; document.head.appendChild(s); });
async function fetchBuf(url, cb){
  const r = await fetch(url); if (!r.ok) throw new Error('Download failed (' + r.status + '): ' + url);
  const total = +r.headers.get('content-length') || 0; if (!r.body || !r.body.getReader) return r.arrayBuffer();
  const rd = r.body.getReader(), parts = []; let got = 0;
  for (;;){ const {done, value} = await rd.read(); if (done) break; parts.push(value); got += value.length; cb && cb(got, total); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts){ out.set(p, o); o += p.length; } return out.buffer;
}

/* ================= detector runners: each returns {detect(source) -> [{x,y,w,h,label,score}]} ================= */
const work = document.createElement('canvas'); const wx = work.getContext('2d', {willReadFrequently:true});

async function makeRunner(m, log, extra){
  if (m.kind === 'motion'){
    const gw = 64, gh = 48, c = document.createElement('canvas'); c.width = gw; c.height = gh; const x = c.getContext('2d', {willReadFrequently:true}); let prev = null;
    return {async detect(v){
      const vw = v.videoWidth, vh = v.videoHeight; x.drawImage(v, 0, 0, gw, gh); const d = x.getImageData(0, 0, gw, gh).data;
      const g = new Float32Array(gw * gh); for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
      const act = new Uint8Array(gw * gh); if (prev) for (let i = 0; i < g.length; i++) act[i] = Math.abs(g[i] - prev[i]) > 22 ? 1 : 0; prev = g;
      const seen = new Uint8Array(gw * gh), out = [];
      for (let s = 0; s < act.length; s++){
        if (!act[s] || seen[s]) continue; const st = [s]; seen[s] = 1; let x1 = gw, y1 = gh, x2 = 0, y2 = 0, n = 0;
        while (st.length){ const i = st.pop(); const px = i % gw, py = (i / gw) | 0; n++; x1 = Math.min(x1, px); x2 = Math.max(x2, px); y1 = Math.min(y1, py); y2 = Math.max(y2, py);
          for (const j of [i - 1, i + 1, i - gw, i + gw]){ if (j < 0 || j >= act.length || !act[j] || seen[j]) continue; if ((j === i - 1 && px === 0) || (j === i + 1 && px === gw - 1)) continue; seen[j] = 1; st.push(j); } }
        if (n >= 14) out.push({x:x1 / gw * vw, y:y1 / gh * vh, w:(x2 - x1 + 1) / gw * vw, h:(y2 - y1 + 1) / gh * vh, label:'moving object', score:0.6});
      }
      return out.sort((a, b) => b.w * b.h - a.w * a.h).slice(0, 3);
    }};
  }
  if (m.kind === 'cocossd'){
    log('Loading TensorFlow.js…'); await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
    log('Loading COCO-SSD…'); await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js');
    try { await tf.setBackend('webgl'); } catch (e) {} await tf.ready();
    log('Downloading model weights…'); const net = await cocoSsd.load({base:m.base});
    return {async detect(v){ const r = await net.detect(v, 25, 0.2); return r.map(o => ({x:o.bbox[0], y:o.bbox[1], w:o.bbox[2], h:o.bbox[3], label:o.class, score:o.score})); }};
  }
  if (m.kind === 'mediapipe'){
    log('Loading MediaPipe…'); const mod = await import(MP_BASE + '/vision_bundle.mjs');
    const fileset = await mod.FilesetResolver.forVisionTasks(MP_BASE + '/wasm'); log('Downloading model…');
    const mk = delegate => mod.ObjectDetector.createFromOptions(fileset, {baseOptions:{modelAssetPath:m.url, delegate}, runningMode:'VIDEO', scoreThreshold:0.2, maxResults:25});
    let det; try { det = await mk('GPU'); } catch (e) { log('GPU unavailable, using CPU…'); det = await mk('CPU'); }
    let lastTs = 0;
    return {async detect(v){ const ts = Math.max(performance.now(), lastTs + 1); lastTs = ts; const r = det.detectForVideo(v, ts);
      return (r.detections || []).map(d => ({x:d.boundingBox.originX, y:d.boundingBox.originY, w:d.boundingBox.width, h:d.boundingBox.height, label:d.categories[0].categoryName, score:d.categories[0].score})); }};
  }
  if (m.kind === 'hf' || m.kind === 'owl'){
    log('Loading Transformers.js…'); const T = await import(TFJS_T); T.env.allowLocalModels = false;
    const task = m.kind === 'owl' ? 'zero-shot-object-detection' : 'object-detection';
    const pipe = await T.pipeline(task, m.model, {quantized:true, progress_callback:p => { if (p.status === 'progress') log('Downloading ' + (p.file || 'model') + ' ' + Math.round(p.progress || 0) + '%'); }});
    const vocab = m.kind === 'owl' ? (extra && extra.vocab) : null;
    return {async detect(v){
      const W = m.kind === 'owl' ? 512 : 384, H = Math.round(W * v.videoHeight / v.videoWidth); work.width = W; work.height = H; wx.drawImage(v, 0, 0, W, H);
      const url = work.toDataURL('image/jpeg', 0.85); const sx = v.videoWidth / W;
      const out = m.kind === 'owl' ? await pipe(url, vocab, {threshold:0.1, topk:30, top_k:30, percentage:false}) : await pipe(url, {threshold:0.2, percentage:false});
      return out.map(o => ({x:o.box.xmin * sx, y:o.box.ymin * sx, w:(o.box.xmax - o.box.xmin) * sx, h:(o.box.ymax - o.box.ymin) * sx, label:o.label, score:o.score}));
    }};
  }
  if (m.kind === 'onnx' || m.kind === 'onnx-custom'){
    log('Loading ONNX Runtime…'); if (!window.ort) await loadScript(ORT_BASE + 'ort.min.js'); try { ort.env.wasm.wasmPaths = ORT_BASE; } catch (e) {}
    let buf;
    if (extra && extra.file) buf = await extra.file.arrayBuffer();
    else buf = await fetchBuf(extra && extra.url ? extra.url : m.url, (g, t) => log('Downloading model ' + (g / 1048576).toFixed(1) + (t ? ' of ' + (t / 1048576).toFixed(1) : '') + ' MB'));
    log('Starting model…'); const sess = await ort.InferenceSession.create(new Uint8Array(buf), {executionProviders:['wasm']});
    const SZ = (extra && extra.size) || m.size || 640; const names = (extra && extra.names && extra.names.length) ? extra.names : COCO;
    const cv = document.createElement('canvas'); cv.width = cv.height = SZ; const cx2 = cv.getContext('2d', {willReadFrequently:true});
    return {async detect(v){
      const vw = v.videoWidth, vh = v.videoHeight, sc = Math.min(SZ / vw, SZ / vh), nw = Math.round(vw * sc), nh = Math.round(vh * sc), px = (SZ - nw) / 2, py = (SZ - nh) / 2;
      cx2.fillStyle = '#727272'; cx2.fillRect(0, 0, SZ, SZ); cx2.drawImage(v, px, py, nw, nh);
      const d = cx2.getImageData(0, 0, SZ, SZ).data, n = SZ * SZ, f = new Float32Array(3 * n);
      for (let i = 0; i < n; i++){ f[i] = d[4 * i] / 255; f[n + i] = d[4 * i + 1] / 255; f[2 * n + i] = d[4 * i + 2] / 255; }
      const res = await sess.run({[sess.inputNames[0]]:new ort.Tensor('float32', f, [1, 3, SZ, SZ])});
      const o = res[sess.outputNames[0]], dm = o.dims, a = o.data, out = [];
      const push = (x1, y1, x2, y2, score, c) => { x1 = (x1 - px) / sc; x2 = (x2 - px) / sc; y1 = (y1 - py) / sc; y2 = (y2 - py) / sc;
        x1 = clamp(x1, 0, vw); x2 = clamp(x2, 0, vw); y1 = clamp(y1, 0, vh); y2 = clamp(y2, 0, vh);
        if (x2 - x1 > 2 && y2 - y1 > 2) out.push({x:x1, y:y1, w:x2 - x1, h:y2 - y1, label:names[c] ?? ('class ' + c), score}); };
      if (dm.length === 3 && dm[2] === 6 && dm[1] <= 1500){            // end-to-end rows: x1 y1 x2 y2 score class
        for (let i = 0; i < dm[1]; i++){ const b = i * 6; if (a[b + 4] > 0.2) push(a[b], a[b + 1], a[b + 2], a[b + 3], a[b + 4], Math.round(a[b + 5])); }
        return out;
      }
      if (dm.length === 3 && dm[1] < dm[2]){                            // channels first: [1, 4+nc, N]
        const N = dm[2], nc = dm[1] - 4;
        for (let i = 0; i < N; i++){ let best = 0, bc = 0; for (let c = 0; c < nc; c++){ const s = a[(4 + c) * N + i]; if (s > best){ best = s; bc = c; } }
          if (best > 0.2){ const cx = a[i], cy = a[N + i], w = a[2 * N + i], h = a[3 * N + i]; push(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, bc); } }
      } else if (dm.length === 3){                                      // rows: [1, N, 5+nc] with objectness
        const N = dm[1], st = dm[2], nc = st - 5;
        for (let i = 0; i < N; i++){ const b = i * st, ob = a[b + 4]; if (ob < 0.2) continue; let best = 0, bc = 0; for (let c = 0; c < nc; c++){ const s = a[b + 5 + c]; if (s > best){ best = s; bc = c; } }
          const sc2 = ob * best; if (sc2 > 0.2) push(a[b] - a[b + 2] / 2, a[b + 1] - a[b + 3] / 2, a[b] + a[b + 2] / 2, a[b + 1] + a[b + 3] / 2, sc2, bc); }
      } else throw new Error('Unsupported model output shape [' + dm.join(',') + ']');
      return nms(out);
    }};
  }
  throw new Error('Unknown model type');
}

/* ================= app state ================= */
const video = $('video'), ov = $('ov'), octx = ov.getContext('2d');
let pipe = new Pipeline({estimator:S.estimator, minScore:S.minScore});
const A = {running:false, stream:null, facing:'environment', members:[], installed:[], busy:false, paused:false, rr:-1, fps:0, lat:0, lastDetT:0, risk:0, level:0, levelT:0, lowConf:false, lastQ:0, fileMode:false, log:[], top:null, nextKey:1, tProc:0, lastSay:0, lastSayKey:''};
let wakeLock = null;
const live = () => A.members.filter(m => m.enabled && m.runner);
const sel = $('model');
sel.innerHTML = MODELS.map(m => `<option value="${m.id}">${esc(m.name)}</option>`).join('');
const status = t => { $('status').textContent = t; };
function chip(t, cls){ const c = $('chip'); c.textContent = t; c.className = 'chip' + (cls ? ' ' + cls : ''); }
function showNote(){ const m = MODELS.find(x => x.id === sel.value); $('modelNote').textContent = m.note || ''; $('customBox').classList.toggle('hide', m.kind !== 'onnx-custom'); }
function refreshChip(){
  const n = live().length;
  if (!n) chip(A.running ? 'no detector' : 'idle'); else chip(`${A.fps.toFixed(1)} fps · ${n} model${n > 1 ? 's' : ''}`, A.running ? 'live' : '');
  $('btnBench').disabled = !(A.running && n);
}

/* ---- members (the active ensemble) ---- */
function memberLine(m){ return m.state === 'ready' ? (m.lat ? m.lat.toFixed(0) + ' ms · ' + m.n + ' found' : 'ready') : m.state === 'loading' ? (m.msg || 'loading…') : 'failed: ' + (m.err || ''); }
function renderMembers(){
  $('members').innerHTML = A.members.map(m => `<div class="mem" data-k="${m.key}">
    <div class="mem-top"><div><div class="mname">${esc(m.name)}</div>${m.group ? `<div class="mgroup">${esc(m.group)}</div>` : ''}</div>
      <label class="tog" style="min-height:40px"><input type="checkbox" data-a="en" ${m.enabled ? 'checked' : ''} aria-label="Enabled"></label></div>
    <div class="mm"><span class="status-pill ${m.state}" id="ms-${m.key}">${esc(memberLine(m))}</span></div>
    <div class="mm"><span>Weight</span><input type="number" data-a="w" value="${m.weight}" min="0.2" max="3" step="0.1" aria-label="Weight">
      <select data-a="tier" aria-label="Speed"><option value="fast" ${m.tier !== 'slow' ? 'selected' : ''}>Every frame</option><option value="slow" ${m.tier === 'slow' ? 'selected' : ''}>Background</option></select>
      <label class="tog" style="min-height:40px;gap:8px"><input type="checkbox" data-a="sp" ${m.specialist ? 'checked' : ''}>India specialist</label>
      <button data-a="rm">Remove</button></div></div>`).join('') || '<p class="hint" style="margin:0">No detector yet. Tap Start guiding on the Guide tab, or add one below.</p>';
  renderInstalled();
}
function updateMemberLine(m){ const e = $('ms-' + m.key); if (e){ e.textContent = memberLine(m); e.className = 'status-pill ' + m.state; } }
function newMember(name, o = {}){
  return {key:A.nextKey++, name, weight:o.weight || 1, specialist:!!o.specialist, enabled:true, runner:o.runner || null, lastDets:[], lastT:0, lastRunStart:0, lat:0, n:0,
    state:o.runner ? 'ready' : 'loading', msg:'', err:'', labels:o.labels || null, tier:o.tier || 'fast', cadence:o.cadence || 3500, scale:o.scale || 1, keep:o.keep || null, min:o.min || 0, group:o.group || '', ref:o.ref || null};
}
async function addMember(modelOrId, extra = {}){
  const m = typeof modelOrId === 'string' ? MODELS.find(x => x.id === modelOrId) : modelOrId;
  if (m.kind === 'onnx-custom' && !(extra.file || extra.url)){ status('Choose an .onnx file or enter a URL first.'); return null; }
  const names = extra.names && extra.names.length ? extra.names : null;
  const tier = extra.tier || m.tier || 'fast';
  const mem = newMember(extra.label || m.name, {specialist:extra.specialist, tier, scale:m.kind === 'owl' ? 2.5 : 1, group:extra.group, ref:extra.ref, min:extra.minScore || 0,
    keep:extra.keep && extra.keep.length ? new Set(extra.keep.map(norm)) : null});
  A.members.push(mem); renderMembers(); chip('loading…');
  try {
    mem.runner = await makeRunner(m, t => { mem.msg = t; updateMemberLine(mem); status(mem.name + ': ' + t); }, extra);
    const base = m.kind === 'motion' ? ['moving object'] : m.kind === 'owl' ? extra.vocab : (names || COCO);
    mem.labels = new Set(base.map(norm)); if (mem.keep) mem.labels = new Set([...mem.labels].filter(l => mem.keep.has(l)));
    mem.state = 'ready'; status('Ready: ' + mem.name);
  } catch (e) { console.error(e); mem.state = 'failed'; mem.err = e.message || String(e); status('Could not load ' + mem.name + ': ' + mem.err); }
  renderMembers(); refreshChip(); saveActive(); return mem;
}
function addRunnerMember(name, runner, o = {}){        // used by tests and for plugging in a custom runner
  const mem = newMember(name, {...o, runner, labels:new Set((o.labels || COCO).map(norm))}); A.members.push(mem); renderMembers(); refreshChip(); return mem;
}
function formExtra(){
  const file = $('onnxFile').files[0], url = $('onnxUrl').value.trim();
  return {file, url, size:+$('onnxSize').value, names:$('onnxNames').value.split('\n').map(x => x.trim()).filter(Boolean), label:$('onnxLabel').value.trim() || (file ? file.name : 'Custom YOLO'), specialist:$('onnxSpec').checked};
}
function vocabLines(){ return $('owlVocab').value.split('\n').map(x => x.trim()).filter(Boolean); }

/* ---- active set persistence and installed models ---- */
function saveActive(){
  store.set('marg-active', A.members.filter(m => m.ref).map(m => m.ref));
}
async function addFromRef(r){
  if (r.t === 'b') return addMember(r.id);
  if (r.t === 'o') return addMember({id:'owlvit', kind:'owl', model:'Xenova/owlvit-base-patch32', name:'Scene scanner (OWL-ViT)'}, {vocab:r.vocab, tier:'slow', label:'Scene scanner (OWL-ViT)', ref:r, group:'Open vocabulary'});
  if (r.t === 'i'){ const e = A.installed.find(x => x.id === r.id); if (e) return addInstalled(e); }
}
async function addInstalled(e){
  let names = e.names || null;
  if (!names && e.names_file){ try { names = (await (await fetch('models/' + e.names_file)).text()).split('\n').map(x => x.trim()).filter(Boolean); } catch (err) {} }
  const url = new URL('models/' + e.file, location.href).href;
  return addMember({id:'inst:' + e.id, kind:'onnx', url, size:e.size || 640, name:e.name}, {names, label:e.name, specialist:!!e.specialist, keep:e.keep, minScore:e.minScore, group:e.group, tier:e.tier || 'fast', ref:{t:'i', id:e.id}});
}
async function loadInstalled(){
  try { const r = await fetch('models/models.json', {cache:'no-cache'}); if (r.ok){ const j = await r.json(); A.installed = Array.isArray(j.models) ? j.models : []; } } catch (e) { A.installed = []; }
  renderInstalled();
}
function renderInstalled(){
  const el = $('installed');
  if (!A.installed.length){ el.innerHTML = '<p class="hint" style="margin:0">No extra models installed yet. Run tools/convert_india_models.py (see the README) to add India-trained and indoor models. They appear here.</p>'; return; }
  el.innerHTML = A.installed.map(e => { const on = A.members.some(m => m.ref && m.ref.t === 'i' && m.ref.id === e.id);
    return `<div class="inst"><div><div class="mname">${esc(e.name)}</div><p>${esc(e.group || '')}${e.note ? ' · ' + esc(e.note) : ''}</p></div><button data-inst="${esc(e.id)}" ${on ? 'disabled' : ''}>${on ? 'Added' : 'Add'}</button></div>`; }).join('');
}
async function autoStartModels(){
  const saved = store.get('marg-active', null);
  let refs = Array.isArray(saved) && saved.length ? saved : [{t:'b', id:'coco-lite'}, ...A.installed.filter(e => e.autoload).map(e => ({t:'i', id:e.id}))];
  for (const r of refs) await addFromRef(r);
}

/* ================= ensemble: merge boxes from every fresh model ================= */
function fuseMembers(now){
  const fresh = A.members.filter(m => m.enabled && m.runner && m.lastT && now - m.lastT < Math.max(2500, m.lat * 3, m.tier === 'slow' ? m.cadence * 1.6 : 0));
  if (!fresh.length) return [];
  const all = [];
  for (const m of fresh){ const age = now - m.lastT, fr = m.tier === 'slow' ? clamp(1 - age / (m.cadence * 1.6), 0.3, 1) : 1;
    for (const d of m.lastDets) all.push({x:d.x, y:d.y, w:d.w, h:d.h, label:d.label, score:d.score * fr, m}); }
  all.sort((a, b) => b.score - a.score);
  const cl = [];
  for (const d of all){
    const c = cl.find(c => c.label === d.label && !c.ms.has(d.m.key) && iou(c.box, d) > 0.55);
    if (c){
      c.items.push(d); c.ms.add(d.m.key); let sw = 0, bx = 0, by = 0, bw = 0, bh = 0;
      for (const it of c.items){ const wt = it.score * it.m.weight; sw += wt; bx += wt * it.x; by += wt * it.y; bw += wt * it.w; bh += wt * it.h; }
      c.box = {x:bx / sw, y:by / sw, w:bw / sw, h:bh / sw};
    } else cl.push({label:d.label, box:{x:d.x, y:d.y, w:d.w, h:d.h}, items:[d], ms:new Set([d.m.key])});
  }
  for (const c of cl){
    const cover = fresh.filter(m => m.labels && m.labels.has(c.label)); const den = cover.reduce((a, m) => a + m.weight, 0) || 1;   // only models that can name a class vote against it
    c.score = Math.min(1, c.items.reduce((a, it) => a + it.score * it.m.weight, 0) / den);
    c.spec = c.items.some(it => it.m.specialist);
  }
  const specs = cl.filter(c => c.spec && VEH_GROUP.has(c.label));     // a specialist's vehicle labels win over generic ones
  return cl.filter(c => c.spec || !VEH_GROUP.has(c.label) || !specs.some(sp => iou(sp.box, c.box) > 0.45))
           .map(c => ({x:c.box.x, y:c.box.y, w:c.box.w, h:c.box.h, label:c.label, score:c.score}));
}

/* ================= camera ================= */
const boost = document.createElement('canvas'), bctx = boost.getContext('2d');
function frameSource(){          // brighten dark frames so detectors see more
  if (S.lowlight && Q.bright < 0.45 && video.videoWidth){
    if (boost.width !== video.videoWidth || boost.height !== video.videoHeight){ boost.width = video.videoWidth; boost.height = video.videoHeight; }
    bctx.filter = `brightness(${lerp(1.0, 2.3, 1 - Q.bright / 0.45).toFixed(2)}) contrast(1.15)`; bctx.drawImage(video, 0, 0); bctx.filter = 'none';
    boost.videoWidth = boost.width; boost.videoHeight = boost.height; return boost;
  }
  return video;
}
async function startCamera(){
  stopCamera();
  try { A.stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:A.facing, width:{ideal:640}, height:{ideal:480}}, audio:false}); }
  catch (e) { status('Camera blocked or unavailable (' + e.message + '). Marg needs camera permission and an https address.'); chip('error', 'err'); return false; }
  video.srcObject = A.stream; video.loop = false; A.fileMode = false; await video.play().catch(() => {});
  $('ph').classList.add('hide'); $('btnFlip').disabled = false;
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch (e) {}
  return true;
}
function stopCamera(){ if (A.stream){ A.stream.getTracks().forEach(t => t.stop()); A.stream = null; } video.srcObject = null; }
function setRunningUI(on){
  const b = $('btnStart'); b.textContent = on ? 'Stop guiding' : 'Start guiding'; b.classList.toggle('stop', on);
}
async function startAll(){
  if (!(await startCamera())) return;
  A.running = true; setRunningUI(true); startHaptics(); refreshChip(); tick();
  if (!A.members.length) await autoStartModels();
}
function stopAll(){
  A.running = false; stopCamera(); $('ph').classList.remove('hide'); setRunningUI(false); $('btnFlip').disabled = true;
  try { navigator.vibrate && navigator.vibrate(0); } catch (e) {} try { wakeLock && wakeLock.release(); } catch (e) {}
  clearTimeout(hTimer); octx.clearRect(0, 0, ov.width, ov.height); A.risk = 0; A.level = 0; setNear('Ready', 'Tap Start guiding', 0); refreshChip();
}

/* ================= main loop ================= */
function pickMember(now){
  const ok = live(); if (!ok.length) return null;
  const due = ok.filter(m => m.tier === 'slow' && now - m.lastRunStart >= m.cadence).sort((a, b) => a.lastRunStart - b.lastRunStart);
  if (due.length) return due[0];
  const fast = ok.filter(m => m.tier !== 'slow'); if (!fast.length) return null;
  A.rr = (A.rr + 1) % fast.length; return fast[A.rr];
}
function tick(){
  if (!A.running) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (vw && video.readyState >= 2){
    if (ov.width !== vw || ov.height !== vh){ ov.width = vw; ov.height = vh; $('viewport').style.aspectRatio = vw + '/' + vh; }
    const now = performance.now();
    if (now - A.lastQ > 200){ A.lastQ = now; updateQuality(video); paintQuality(); }
    if (!A.busy && !A.paused){
      const m = pickMember(now);
      if (m){
        A.busy = true; m.lastRunStart = now; const src = frameSource();
        m.runner.detect(src).then(d => {
          const t1 = performance.now();
          m.lastDets = d.map(x => ({x:x.x, y:x.y, w:x.w, h:x.h, score:Math.min(0.99, x.score * m.scale), raw:x.label, label:norm(x.label)})).filter(x => (!m.keep || m.keep.has(x.label)) && x.score >= m.min);
          m.lastT = t1; m.lat = m.lat ? lerp(m.lat, t1 - now, 0.3) : t1 - now; m.n = m.lastDets.filter(x => x.score >= S.minScore).length; updateMemberLine(m);
          onDetections(fuseMembers(t1), t1, t1 - now);
        }).catch(e => { console.error(e); status('Detection error (' + m.name + '): ' + (e.message || e)); })
          .finally(() => { A.busy = false; });
      }
    }
  }
  requestAnimationFrame(tick);
}

const LEVELS = MargCore.LEVELS;
const dirOf = (box, vw) => { const c = (box.x + box.w / 2) / vw; return c < 0.36 ? 'left' : c > 0.64 ? 'right' : 'ahead'; };

function onDetections(raw, t, ms){
  const vw = video.videoWidth, vh = video.videoHeight; if (!vw) return;
  A.lat = A.lat ? lerp(A.lat, ms, 0.2) : ms; const dt = A.lastDetT ? t - A.lastDetT : 0; A.lastDetT = t; if (dt > 0) A.fps = A.fps ? lerp(A.fps, 1000 / dt, 0.2) : 1000 / dt;
  const t0 = performance.now();
  let dets = raw;
  if (S.obst) dets = dets.filter(d => !COCO.includes(d.label) || OBST.has(d.label));
  const f = (vw / 2) / Math.tan(S.hfov * Math.PI / 360), horizonY = vh / 2 - f * Math.tan(S.tilt * Math.PI / 180);
  const cx = makeCx({vw, vh, hfov:S.hfov, tilt:S.tilt, camH:S.camH, q:Q});
  pipe.estimator = S.estimator; pipe.minScore = S.minScore;
  const out = pipe.step(dets, t, cx), res = out.res, top = out.top;
  A.risk = out.risk; A.level = out.level; A.lowConf = out.lowConf; A.top = top; A.tProc = performance.now() - t0;
  if (REC.on) recFrame(t, dets, vw, vh);
  render(res, vw, vh); announce(top, vw, t);
  if (A.log.length < 6000) A.log.push([Math.round(t), live().map(m => m.name).join('+').replace(/,/g, ';'), ms.toFixed(1), res.length, A.risk.toFixed(3), top ? top.label : '', top && top.Z != null ? top.Z.toFixed(2) : '', top && isFinite(top.ttc) ? top.ttc.toFixed(2) : '', Q.all.toFixed(2), S.estimator]);
}

/* ================= rendering ================= */
const STOPS = [[34, 211, 238], [251, 191, 36], [248, 113, 113]];
function riskColor(r){ r = clamp(r); const k = r < 0.5 ? 0 : 1, u = r < 0.5 ? r * 2 : (r - 0.5) * 2, a = STOPS[k], b = STOPS[k + 1]; return `rgb(${a.map((v, i) => Math.round(lerp(v, b[i], u))).join(',')})`; }
function setNear(title, meta, level){ $('nearTitle').textContent = title; $('nearMeta').textContent = meta; $('nearest').className = 'near ' + ['', 'caution', 'warning', 'danger'][level]; }
function render(res, vw, vh){
  octx.clearRect(0, 0, vw, vh); const lw = Math.max(2, vw / 220), fs = Math.max(13, vw / 36);
  octx.font = `600 ${fs}px "Space Grotesk", system-ui, sans-serif`; octx.textBaseline = 'top';
  for (const r of res){
    const b = r.box, col = riskColor(r.risk); octx.lineWidth = lw; octx.strokeStyle = col; octx.strokeRect(b.x, b.y, b.w, b.h);
    let txt = pretty(r.label); if (r.Z != null) txt += ' ' + r.Z.toFixed(1) + ' m'; if (isFinite(r.ttc) && r.ttc < 15) txt += ' · ' + r.ttc.toFixed(1) + ' s';
    const tw = octx.measureText(txt).width + 10, ty = Math.max(0, b.y - fs - 6);
    octx.fillStyle = col; octx.fillRect(b.x, ty, tw, fs + 6); octx.fillStyle = '#03141b'; octx.fillText(txt, b.x + 5, ty + 3);
  }
  const rk = A.risk; $('riskfill').style.width = (rk * 100).toFixed(0) + '%'; $('riskfill').style.background = riskColor(rk);
  let cls = ['clear', 'caution', 'warning', 'danger'][A.level], label = LEVELS[A.level];
  if (A.lowConf && A.level < 2){ cls = 'low'; label = 'LOW CONFIDENCE'; }
  const st = $('state'); st.className = 'pill ' + cls; st.textContent = label;
  const top = A.top;
  if (top && A.risk >= 0.12){
    const parts = []; if (top.Z != null) parts.push((top.confLabel === 'low' ? 'about ' : '') + top.Z.toFixed(1) + ' m'); if (isFinite(top.ttc) && top.ttc < 15) parts.push('reaches you in ' + top.ttc.toFixed(1) + ' s');
    setNear(pretty(top.label) + ' ' + dirOf(top.box, vw), DROP_NOTE[top.label] ? DROP_NOTE[top.label] : (parts.join(' · ') || 'Nearby'), A.level);
  } else if (A.lowConf) setNear('Camera view is poor', Q.bright < 0.3 ? 'Too dark to see the path well' : Q.clear < 0.3 ? 'The lens may be covered' : Q.sharp < 0.3 ? 'Image is blurred' : 'Hold the phone steady', 0);
  else setNear('Path clear', res.length ? res.length + ' object' + (res.length > 1 ? 's' : '') + ' in view, none close' : 'No obstacles in view', 0);
  $('dets').querySelector('tbody').innerHTML = res.slice(0, 6).map(r => { return `<tr><td>${esc(pretty(r.label))}</td><td>${r.Z != null ? r.Z.toFixed(1) + ' m' : '–'}</td><td>${isFinite(r.ttc) && r.ttc < 30 ? r.ttc.toFixed(1) + ' s' : '–'}</td><td style="color:${riskColor(r.risk)}">${r.risk.toFixed(2)}</td><td>${r.confLabel || ''}</td></tr>`; }).join('') || '<tr><td colspan="5" style="color:var(--muted)">No obstacles in view</td></tr>';
  $('pipe').textContent = `Last detector pass ${A.lat.toFixed(0)} ms · merge and risk ${A.tProc.toFixed(1)} ms · ${live().length} active · ${A.fps.toFixed(1)} updates per second`;
  refreshChip();
}

/* ================= alerts: haptics, beeps, speech ================= */
let hTimer = null, actx = null;
function beep(freq, ms){
  try { actx = actx || new (window.AudioContext || window.webkitAudioContext)(); const o = actx.createOscillator(), g = actx.createGain(); o.frequency.value = freq; o.type = 'sine';
    g.gain.value = 0.0001; g.gain.exponentialRampToValueAtTime(0.12, actx.currentTime + 0.01); g.gain.exponentialRampToValueAtTime(0.0001, actx.currentTime + ms / 1000); o.connect(g); g.connect(actx.destination); o.start(); o.stop(actx.currentTime + ms / 1000 + 0.02); } catch (e) {}
}
function startHaptics(){ clearTimeout(hTimer); hapticStep(); }
function hapticStep(){
  if (!A.running) return;
  const r = A.risk; let next = 250;
  if (A.lowConf && r < 0.2){ if (S.vib && navigator.vibrate) navigator.vibrate([60, 90, 60]); if (S.beep) beep(300, 90); next = 1800; }
  else if (r >= 0.12){
    const period = lerp(900, 130, Math.pow(r, 0.8)), on = Math.max(25, period * lerp(0.12, 0.75, r)); next = period;
    if (S.vib && navigator.vibrate) navigator.vibrate(on); if (S.beep) beep(lerp(420, 1100, r), Math.min(on, 90));
  }
  hTimer = setTimeout(hapticStep, next);
}
function say(text){ if (!('speechSynthesis' in window)) return; try { const u = new SpeechSynthesisUtterance(text); u.lang = 'en-IN'; u.rate = 1.05; speechSynthesis.cancel(); speechSynthesis.speak(u); } catch (e) {} }
const DROP_NOTE = {'stairs down':'Stairs going down. Stop and use your cane.', stairs:'Up or down is not known. Use your cane.', 'open drain':'Use your cane.', 'open manhole':'Do not step forward.', pothole:'Use your cane.'};
function announce(top, vw, t){
  if (!top || A.level < 1 || A.risk < 0.2) return;
  const dir = dirOf(top.box, vw), key = top.label + dir + A.level;
  if (key === A.lastSayKey && t - A.lastSay < 6000) return; if (t - A.lastSay < 2200) return;
  A.lastSay = t; A.lastSayKey = key;
  const txt = DROP_NOTE[top.label] ? `${pretty(top.label)} ${dir}. ${DROP_NOTE[top.label]}` : `${pretty(top.label)} ${dir}${top.Z != null ? ', ' + Math.round(top.Z) + ' metres' : ''}`;
  $('announce').textContent = txt; if (S.speak) say(txt);
}

/* ================= benchmark and export ================= */
async function bench(){
  const ms = live(); if (!ms.length || !A.running) return; $('btnBench').disabled = true; A.paused = true; while (A.busy) await sleep(50);
  let sum = 0; const tb = $('bench').querySelector('tbody');
  const row = (name, avg, p95, objs) => { const tr = document.createElement('tr'); tr.innerHTML = `<td>${esc(name)}</td><td>${avg.toFixed(0)}</td><td>${p95 == null ? '–' : p95.toFixed(0)}</td><td>${(1000 / avg).toFixed(1)}</td><td>${objs == null ? '–' : objs.toFixed(1)}</td>`; tb.appendChild(tr); };
  for (const m of ms){
    const times = []; let objs = 0;
    try { for (let i = 0; i < 30; i++){ status(`Benchmarking ${m.name}… ${i + 1}/30`); const t0 = performance.now(); const d = await m.runner.detect(frameSource()); times.push(performance.now() - t0); objs += d.filter(x => x.score * m.scale >= S.minScore).length; await new Promise(r => requestAnimationFrame(r)); } }
    catch (e) { status('Benchmark error: ' + e.message); }
    if (times.length){ const s2 = [...times].sort((a, b) => a - b), avg = times.reduce((a, b) => a + b, 0) / times.length; sum += avg; row(m.name, avg, s2[Math.min(s2.length - 1, Math.floor(s2.length * 0.95))], objs / times.length); }
  }
  if (ms.length > 1 && sum) row('Full pass, all models', sum, null, null);
  A.paused = false; status('Benchmark finished.'); refreshChip();
}
function downloadCsv(){
  const head = 'time_ms,models,latency_ms,tracks,risk,top_label,top_dist_m,top_ttc_s,camera_reliability,fusion\n';
  const blob = new Blob([head + A.log.map(r => r.join(',')).join('\n')], {type:'text/csv'}); const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'marg-session.csv'; document.body.appendChild(a); a.click(); a.remove();
}


/* ================= test-run recorder (ground truth from floor tape) ================= */
const REC = {on:false, t0:0, frames:[], marks:[], list:[], next:0, cam:null, vw:0, vh:0};
const r1 = v => +v.toFixed(1);
function recFrame(t, dets, vw, vh){
  REC.vw = vw; REC.vh = vh;
  REC.frames.push({t:Math.round(t - REC.t0), dets:dets.map(d => ({x:r1(d.x), y:r1(d.y), w:r1(d.w), h:r1(d.h), label:d.label, score:+d.score.toFixed(3)})), q:{sharp:+Q.sharp.toFixed(3), steady:+Q.steady.toFixed(3), all:+Q.all.toFixed(3)}});
}
function recInfo(){ $('recInfo').textContent = REC.on ? `Recording: ${REC.frames.length} frames. Next tape: ${REC.next < REC.list.length ? REC.list[REC.next] + ' m' : 'none left'}. Tap Mark as you pass it.` : 'Not recording. Start the camera first.'; }
function recStop(){
  REC.on = false; $('btnRec').textContent = 'Start recording'; $('btnMark').disabled = true;
  if (REC.frames.length < 10){ $('recInfo').textContent = 'Recording too short to save.'; return; }
  const label = $('recLabel').value.trim().toLowerCase();
  const run = {format:'marg-run-1', id:'run-' + new Date().toISOString().replace(/[:.]/g, '-'), label:norm(label || 'none'), hazard:!!label && label !== 'none', cam:{vw:REC.vw, vh:REC.vh, hfov:REC.cam.hfov, tilt:REC.cam.tilt, camH:REC.cam.camH}, markers:REC.marks, frames:REC.frames, estimatorAtRecord:S.estimator};
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(run)], {type:'application/json'})); a.download = run.id + '.json'; document.body.appendChild(a); a.click(); a.remove();
  $('recInfo').textContent = `Saved ${REC.frames.length} frames and ${REC.marks.length} tape marks.`;
}
$('btnRec').addEventListener('click', () => {
  if (REC.on) return recStop();
  if (!A.running){ $('recInfo').textContent = 'Start the camera first (Guide tab).'; return; }
  REC.list = $('recMarks').value.split(/[ ,;]+/).map(Number).filter(x => x > 0); REC.next = 0; REC.marks = []; REC.frames = []; REC.t0 = performance.now(); REC.cam = {hfov:S.hfov, tilt:S.tilt, camH:S.camH};
  REC.on = true; $('btnRec').textContent = 'Stop and save'; $('btnMark').disabled = false; pipe = new Pipeline({estimator:S.estimator, minScore:S.minScore}); recInfo();
});
$('btnMark').addEventListener('click', () => { if (!REC.on || REC.next >= REC.list.length) return; REC.marks.push({t:Math.round(performance.now() - REC.t0), Z:REC.list[REC.next++]}); recInfo(); });
setInterval(() => { if (REC.on) recInfo(); }, 1000);

/* ================= wiring ================= */
SETTING_IDS.forEach(id => $(id).addEventListener('input', readSettings));
function setCam(h, tilt){ $('camH').value = h; $('tilt').value = tilt; readSettings(); }
$('pChest').addEventListener('click', () => setCam(1.3, 0)); $('pWrist').addEventListener('click', () => setCam(1.0, 5)); $('pHand').addEventListener('click', () => setCam(1.1, 10));
$('btnTestVib').addEventListener('click', () => { try { navigator.vibrate ? navigator.vibrate([200, 100, 400]) : status('This browser cannot vibrate. Use Chrome on Android.'); } catch (e) {} });
$('btnTestBeep').addEventListener('click', () => beep(800, 250));
$('btnTestVoice').addEventListener('click', () => say('Auto-rickshaw left, 3 metres'));

sel.addEventListener('change', showNote);
$('btnAdd').addEventListener('click', () => { const id = sel.value; addMember(id, id === 'custom-onnx' ? formExtra() : {ref:id === 'custom-onnx' || id === 'motion' ? null : {t:'b', id}}); });
$('pFast').addEventListener('click', async () => { await addMember('coco-lite', {ref:{t:'b', id:'coco-lite'}}); await addMember('mp-lite0', {ref:{t:'b', id:'mp-lite0'}}); });
$('pClear').addEventListener('click', () => { A.members = []; renderMembers(); refreshChip(); saveActive(); });
$('btnOwlStreet').addEventListener('click', () => { $('owlVocab').value = STREET_VOCAB.join('\n'); });
$('btnOwlIndoor').addEventListener('click', () => { $('owlVocab').value = INDOOR_VOCAB.join('\n'); });
$('btnOwlAdd').addEventListener('click', () => { const v = vocabLines(); if (!v.length){ status('Add at least one word to look for.'); return; } addFromRef({t:'o', vocab:v}); });
$('installed').addEventListener('click', e => { const id = e.target.dataset.inst; if (!id) return; const en = A.installed.find(x => x.id === id); if (en) addInstalled(en); });

const memOf = e => { const el = e.target.closest('.mem'); return el ? A.members.find(x => x.key === +el.dataset.k) : null; };
$('members').addEventListener('input', e => { const m = memOf(e); if (m && e.target.dataset.a === 'w') m.weight = clamp(+e.target.value || 1, 0.2, 3); });
$('members').addEventListener('change', e => { const m = memOf(e); if (!m) return; const a = e.target.dataset.a;
  if (a === 'en'){ m.enabled = e.target.checked; refreshChip(); } if (a === 'sp') m.specialist = e.target.checked; if (a === 'tier') m.tier = e.target.value; });
$('members').addEventListener('click', e => { if (e.target.dataset.a !== 'rm') return; const m = memOf(e); if (!m) return; A.members = A.members.filter(x => x !== m); renderMembers(); refreshChip(); saveActive(); });

$('btnStart').addEventListener('click', () => { A.running ? stopAll() : startAll(); });
$('btnFlip').addEventListener('click', async () => { A.facing = A.facing === 'environment' ? 'user' : 'environment'; await startCamera(); });
$('fileVideo').addEventListener('change', e => {
  const f = e.target.files[0]; if (!f) return; stopCamera(); A.fileMode = true; video.srcObject = null; video.src = URL.createObjectURL(f); video.loop = true; video.muted = true;
  video.play().catch(() => {}); $('ph').classList.add('hide'); $('btnFlip').disabled = true; setRunningUI(true);
  if (!A.running){ A.running = true; startHaptics(); tick(); if (!A.members.length) autoStartModels(); } refreshChip();
});
$('btnBench').addEventListener('click', bench); $('btnCsv').addEventListener('click', downloadCsv);

document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(x => { x.classList.toggle('active', x === b); x.removeAttribute('aria-current'); }); b.setAttribute('aria-current', 'page');
  document.querySelectorAll('.pane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + b.dataset.tab)); window.scrollTo(0, 0);
}));
document.addEventListener('visibilitychange', async () => { if (!document.hidden && A.running && !A.fileMode){ try { wakeLock = await navigator.wakeLock?.request('screen'); } catch (e) {} } });

let deferredInstall = null;
window.addEventListener('beforeinstallprompt', e => { e.preventDefault(); deferredInstall = e; $('btnInstall').classList.remove('hide'); });
$('btnInstall').addEventListener('click', async () => { if (!deferredInstall) return; deferredInstall.prompt(); try { await deferredInstall.userChoice; } catch (e) {} deferredInstall = null; $('btnInstall').classList.add('hide'); });
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) navigator.serviceWorker.register('sw.js').catch(() => {});

if (!store.get('marg-onboarded', false)) $('welcome').classList.remove('hide');
$('btnWelcome').addEventListener('click', () => { store.set('marg-onboarded', true); $('welcome').classList.add('hide'); });

restoreSettings(); readSettings(); showNote(); paintQuality(); renderMembers();
$('owlVocab').value = STREET_VOCAB.join('\n');
loadInstalled();
window.__lab = {Core:MargCore, pipe:() => pipe, Q, S, A, addMember, addRunnerMember, fuseMembers, norm, loadInstalled, autoStartModels};
})();
