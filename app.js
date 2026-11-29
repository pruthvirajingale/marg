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
const S = {minScore:0.35, hfov:66, camH:1.3, tilt:0, estimator:'ekf', obst:true, lowlight:true, vib:true, beep:false, speak:true, fsmap:true, level:true, clearEvery:8, place:'indoor', gpu:false, shareLoc:false, v:2};
const SETTING_IDS = ['conf','fov','camH','tilt','estimator','obst','lowlight','vib','beep','speak','fsmap','level','clearEvery','place','gpu'];
function readSettings(){
  S.minScore = +$('conf').value; S.hfov = +$('fov').value; S.camH = +$('camH').value || 1.3; S.tilt = +$('tilt').value; S.estimator = $('estimator').value; S.clearEvery = +$('clearEvery').value; S.place = $('place').value;
  for (const k of ['obst','lowlight','vib','beep','speak','fsmap','level','gpu']) S[k] = $(k).checked;
  $('estNote').textContent = S.estimator === 'fusion' ? 'Blends three cues. Simple and fast.' : S.estimator === 'ekf-cons' ? 'Warns earlier and more often. In tests it raised many false alarms.' : 'Tracks distance and approach speed over time and knows how sure it is.';
  if (typeof pipe !== 'undefined'){ pipe.estimator = S.estimator; pipe.minScore = S.minScore; }
  $('vConf').textContent = S.minScore.toFixed(2); $('vFov').textContent = S.hfov + '°'; $('vTilt').textContent = S.tilt + '°';
  store.set('marg-settings', S);
}
function restoreSettings(){
  const o = store.get('marg-settings', null); if (!o) return;
  $('conf').value = o.minScore ?? 0.35; $('fov').value = o.hfov ?? 66; $('camH').value = o.camH ?? 1.3; $('tilt').value = o.tilt ?? 0; if (o.estimator) $('estimator').value = o.estimator;
  for (const k of ['obst','lowlight','vib','beep','speak','fsmap','level','gpu']) if (o[k] != null) $(k).checked = o[k];
  if (o.clearEvery != null) $('clearEvery').value = o.clearEvery;
  if (o.place) $('place').value = o.place;
  S.shareLoc = !!o.shareLoc; if ($('shareLoc')) $('shareLoc').checked = S.shareLoc;
  if (o.v !== 2) $('speak').checked = true;           // spoken guidance is on by default from this version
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
  Q.bright = clamp((mean / 255 - 0.06) / 0.2); Q.sharp = clamp((lap - 8) / 80); Q.steady = FS.rate != null && performance.now() - FS.rateT < 800 ? 1 - clamp((FS.rate - 120) / 220) : 1 - clamp((diff - 18) / 30); Q.clear = clamp((sd - 4) / 12);
  Q.all = Math.pow(Math.max(1e-4, Q.bright * Q.sharp * Q.clear), 1 / 3) * (0.6 + 0.4 * Q.steady);      // shaking only lowers trust a little; darkness, blur and a covered lens lower it a lot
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

/* ONNX Runtime loader. With "Use phone GPU" on, tries the WebGPU build first and falls back to the plain CPU build (WebAssembly) on any failure. */
async function loadOrt(){
  if (window.ort) return; const gpuOk = S.gpu && 'gpu' in navigator;
  if (gpuOk){ try { await loadScript(ORT_BASE + 'ort.webgpu.min.js'); } catch (e) { log('GPU runtime could not load, using CPU.'); } }
  if (!window.ort) await loadScript(ORT_BASE + 'ort.min.js');
  try { ort.env.wasm.wasmPaths = ORT_BASE; } catch (e) {}
}
let ortEp = 'cpu';
async function mkSession(bytes){
  const tries = (S.gpu && 'gpu' in navigator) ? [['webgpu'], ['wasm']] : [['wasm']];
  let err; for (const ep of tries){ try { const s = await ort.InferenceSession.create(bytes, {executionProviders:ep}); ortEp = ep[0] === 'webgpu' ? 'gpu' : 'cpu'; return s; } catch (e) { err = e; log('Could not start on ' + ep[0] + ': ' + ((e && e.message) || e).toString().slice(0, 90)); } }
  throw err;
}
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
    log('Loading ONNX Runtime…'); await loadOrt();
    let buf;
    if (extra && extra.file) buf = await extra.file.arrayBuffer();
    else buf = await fetchBuf(extra && extra.url ? extra.url : m.url, (g, t) => log('Downloading model ' + (g / 1048576).toFixed(1) + (t ? ' of ' + (t / 1048576).toFixed(1) : '') + ' MB'));
    log('Starting model…'); const sess = await mkSession(new Uint8Array(buf));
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
  const mem = newMember(extra.label || m.name, {specialist:extra.specialist, tier, scale:m.kind === 'owl' ? 2.5 : 1, group:extra.group, ref:extra.ref, min:extra.minScore || 0, cadence:extra.cadence,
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
  return addMember({id:'inst:' + e.id, kind:'onnx', url, size:e.size || 640, name:e.name}, {names, label:e.name, specialist:!!e.specialist, keep:e.keep, minScore:e.minScore, cadence:e.cadence, group:e.group, tier:e.tier || 'fast', ref:{t:'i', id:e.id}});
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
  FS.eng = null; FS.guide = new FreeSpace.Guide(); FS.out = null; FS.lastKey = ''; FS.lastRemind = performance.now();
  A.running = true; setRunningUI(true); startHaptics(); refreshChip(); tick(); if (S.shareLoc) ensureWatch();
  if (S.speak) setTimeout(() => say('Marg is on. I cannot see steps or drops. Keep using your cane.'), 400);
  if (!A.members.length) await autoStartModels();
}
function stopAll(){
  A.running = false; stopCamera(); $('ph').classList.remove('hide'); setRunningUI(false); $('btnFlip').disabled = true;
  try { navigator.vibrate && navigator.vibrate(0); } catch (e) {} try { wakeLock && wakeLock.release(); } catch (e) {}
  clearTimeout(hTimer); octx.clearRect(0, 0, ov.width, ov.height); A.risk = 0; A.level = 0; A.dRisk = 0; A.dLevel = 0; FS.out = null; FS.res = null; setNear('Ready', 'Tap Start guiding', 0); refreshChip();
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
    fsStep(now, vw, vh);
    if (!A.busy && !A.paused){
      const m = pickMember(now);
      if (m){
        A.busy = true; m.lastRunStart = now; const src = frameSource(); m.capTilt = camTilt();
        m.runner.detect(src).then(d => {
          const t1 = performance.now();
          m.lastDets = d.map(x => ({x:x.x, y:x.y, w:x.w, h:x.h, score:Math.min(0.99, x.score * m.scale), raw:x.label, label:norm(x.label)})).filter(x => (!m.keep || m.keep.has(x.label)) && x.score >= m.min);
          m.lastT = t1; m.lat = m.lat ? lerp(m.lat, t1 - now, 0.3) : t1 - now; m.n = m.lastDets.filter(x => x.score >= S.minScore).length; updateMemberLine(m);
          A.capTilt = m.capTilt; onDetections(fuseMembers(t1), t1, t1 - now);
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
  const cx = makeCx({vw, vh, hfov:S.hfov, tilt:A.capTilt != null ? A.capTilt : camTilt(), camH:S.camH, q:Q});
  pipe.estimator = S.estimator; pipe.minScore = S.minScore;
  const out = pipe.step(dets, t, cx), res = out.res, top = out.top;
  A.dRisk = out.risk; A.dLevel = out.level; A.lowConf = out.lowConf; A.top = top; A.tProc = performance.now() - t0; mergeLevels(); A.res = res;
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
  drawFreeSpace(vw, vh, lw, fs);
  const rk = A.risk; $('riskfill').style.width = (rk * 100).toFixed(0) + '%'; $('riskfill').style.background = riskColor(rk);
  let cls = ['clear', 'caution', 'warning', 'danger'][A.level], label = A.level === 0 ? 'NOTHING SEEN' : LEVELS[A.level];
  if (A.lowConf && A.level < 2){ cls = 'low'; label = 'LOW CONFIDENCE'; }
  const st = $('state'); st.className = 'pill ' + cls; st.textContent = label;
  const top = A.top;
  const fo = FS.out;
  if (top && A.dRisk >= 0.12){
    const parts = []; if (top.Z != null) parts.push((top.confLabel === 'low' ? 'about ' : '') + top.Z.toFixed(1) + ' m'); if (isFinite(top.ttc) && top.ttc < 15) parts.push('reaches you in ' + top.ttc.toFixed(1) + ' s');
    setNear(pretty(top.label) + ' ' + dirOf(top.box, vw), (DROP_NOTE[top.label] ? DROP_NOTE[top.label] : (parts.join(' · ') || 'Nearby')) + (fo && fo.level !== 'clear' && fo.level !== 'unsure' && /left|right/.test(fo.advice) ? ' · Move ' + fo.advice : ''), A.level);
  } else if (fo && (fo.level === 'stop' || fo.level === 'caution')) setNear(fo.short, fo.text, A.level);
  else if (A.lowConf) setNear('Camera view is poor', Q.bright < 0.3 ? 'Too dark to see the path well' : Q.clear < 0.3 ? 'The lens may be covered' : Q.sharp < 0.3 ? 'Image is blurred' : FS.rate > 120 ? 'The camera is moving fast. Slow your arm.' : 'The view is unclear. Use your cane.', 0);
  else if (fo && fo.level === 'clear') setNear('No obstacle seen', fo.text + ' I cannot see steps or drops. Use your cane.', 0);
  else if (fo && fo.level === 'unsure') setNear('Floor unclear', fo.text, 0);
  else setNear('Nothing detected', (res.length ? res.length + ' object' + (res.length > 1 ? 's' : '') + ' seen, none close. ' : '') + 'This does not mean the path is safe. Keep using your cane.', 0);
  $('dets').querySelector('tbody').innerHTML = res.slice(0, 6).map(r => { return `<tr><td>${esc(pretty(r.label))}</td><td>${r.Z != null ? r.Z.toFixed(1) + ' m' : '–'}</td><td>${isFinite(r.ttc) && r.ttc < 30 ? r.ttc.toFixed(1) + ' s' : '–'}</td><td style="color:${riskColor(r.risk)}">${r.risk.toFixed(2)}</td><td>${r.confLabel || ''}</td></tr>`; }).join('') || '<tr><td colspan="5" style="color:var(--muted)">No obstacles in view</td></tr>';
  $('pipe').textContent = `Last detector pass ${A.lat.toFixed(0)} ms · merge and risk ${A.tProc.toFixed(1)} ms · ${live().length} active · ${A.fps.toFixed(1)} updates per second · ${ortEp.toUpperCase()} · depth ${DP.status}${DP.ms ? ' ' + DP.ms.toFixed(0) + ' ms' : ''}`;
  refreshChip();
}

/* ================= alerts: haptics, beeps, speech ================= */
let hTimer = null, actx = null;
A.dRisk = 0; A.dLevel = 0; A.res = [];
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


/* ================= free space, tilt sensor and path guidance ================= */
const FS = {eng:null, guide:new FreeSpace.Guide(), cv:document.createElement('canvas'), ctx:null, res:null, out:null, t:0, pitch:null, lastKey:'', lastSayT:0, lastRemind:0, lastClearT:0};
const D2R = Math.PI / 180, R2D = 180 / Math.PI; FS.raw = {tilt:null, roll:0, t:0}; FS.rate = null; FS.rateT = 0;
window.addEventListener('deviceorientation', e => {                       // fused sensor: steady while walking, unlike a raw accelerometer
  if (e.beta == null || e.gamma == null) return; const b = e.beta * D2R, g = e.gamma * D2R;
  const ux = -Math.sin(g) * Math.cos(b), uy = Math.sin(b), uz = Math.cos(g) * Math.cos(b);        // world "up" in the phone's own axes
  FS.raw.tilt = Math.asin(Math.max(-1, Math.min(1, uz))) * R2D;           // + = camera pitched down
  FS.raw.roll = Math.atan2(ux, uy) * R2D; FS.raw.t = performance.now();    // sideways lean of the picture
});
window.addEventListener('devicemotion', e => { const r = e.rotationRate; if (!r || r.alpha == null) return; const v = Math.hypot(r.alpha, r.beta, r.gamma); FS.rate = FS.rate == null ? v : FS.rate * 0.7 + v * 0.3; FS.rateT = performance.now(); });
const sensorOk = () => S.level && FS.raw.tilt != null && performance.now() - FS.raw.t < 600 && /portrait-primary/.test((screen.orientation && screen.orientation.type) || 'portrait-primary');
const camTilt = () => sensorOk() ? clamp(FS.raw.tilt, -40, 70) : S.tilt;
const camRoll = () => sensorOk() ? clamp(FS.raw.roll, -10, 10) : 0;      // rolls beyond 10 degrees are left alone (the picture would need too much cropping)
function mergeLevels(){
  const g = FS.out, fl = !g ? 0 : g.level === 'stop' ? 2 : g.level === 'caution' ? 1 : 0, fr = !g ? 0 : g.level === 'stop' ? 0.62 : g.level === 'caution' ? 0.3 : 0;
  A.level = Math.max(A.dLevel, fl); A.risk = Math.max(A.dRisk, fr);
}

/* ---- depth model: metric depth from the camera picture (see depth.js) ---- */
const DP = {sess:null, kind:'', nav:new DepthNav.DepthNav(), busy:false, last:null, t:0, ms:0, status:'off', cv:null, ctx:null, loading:false, W:224, H:294};
async function loadDepth(){
  if (DP.loading || (DP.sess && DP.kind === S.place)) return; DP.loading = true;
  try {
    const url = 'models/depth_' + S.place + '.onnx', head = await fetch(url, {method:'HEAD'}); if (!head.ok){ DP.status = 'missing'; DP.sess = null; return; }
    await loadOrt();
    const buf = await (await fetch(url)).arrayBuffer(); DP.sess = await mkSession(new Uint8Array(buf));
    DP.kind = S.place; DP.nav = new DepthNav.DepthNav(); DP.last = null; DP.status = 'ready'; log('Depth model ready (' + S.place + ')');
  } catch (e) { DP.status = 'error'; DP.sess = null; log('Depth model failed: ' + (e.message || e)); }
  finally { DP.loading = false; }
}
async function depthStep(now, vw, vh){
  if (DP.busy || !DP.sess || vw >= vh || now - DP.t < 220) return;                 // portrait pictures only (the model is exported portrait)
  DP.busy = true; DP.t = now;
  try {
    const W = DP.W, H = DP.H; if (!DP.cv){ DP.cv = document.createElement('canvas'); DP.cv.width = W; DP.cv.height = H; DP.ctx = DP.cv.getContext('2d', {willReadFrequently:true}); }
    const tilt = camTilt(), roll = camRoll(), camH = pipe.camH || S.camH;
    DP.ctx.drawImage(video, 0, 0, W, H);
    if (Math.abs(roll) >= 1){ DP.ctx.save(); DP.ctx.translate(W / 2, H / 2); DP.ctx.rotate(-roll * D2R); DP.ctx.drawImage(video, -W / 2, -H / 2, W, H); DP.ctx.restore(); }
    const px = DP.ctx.getImageData(0, 0, W, H).data, n = W * H, f = new Float32Array(3 * n), M = [0.485, 0.456, 0.406], SD = [0.229, 0.224, 0.225];
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) f[c * n + i] = (px[i * 4 + c] / 255 - M[c]) / SD[c];
    const t0 = performance.now(), out = await DP.sess.run({[DP.sess.inputNames[0]]:new ort.Tensor('float32', f, [1, 3, H, W])});
    const d = out[DP.sess.outputNames[0]].data; DP.ms = performance.now() - t0;
    const r = DP.nav.analyse(d, W, H, {hfov:S.hfov, tilt, camH, aspect:vh / vw}); DP.last = {r, t:performance.now()}; DP.status = 'running';
  } catch (e) { DP.status = 'error'; log('Depth step failed: ' + (e.message || e)); }
  finally { DP.busy = false; }
}
function fsStep(now, vw, vh){
  if (now - FS.t < 140) return; FS.t = now;
  const long = 128, w = vw >= vh ? long : Math.round(long * vw / vh), h = vw >= vh ? Math.round(long * vh / vw) : long;
  if (!FS.eng || FS.eng.o.w !== w || FS.eng.o.h !== h){ FS.eng = new FreeSpace.FreeSpace({w, h}); FS.cv.width = w; FS.cv.height = h; FS.ctx = FS.cv.getContext('2d', {willReadFrequently:true}); }
  let r; try {
    const roll = camRoll();
    FS.ctx.drawImage(video, 0, 0, w, h);                                        // the plain picture also fills the corners the levelled picture leaves empty
    if (Math.abs(roll) >= 1){ FS.ctx.save(); FS.ctx.translate(w / 2, h / 2); FS.ctx.rotate(-roll * D2R); FS.ctx.drawImage(video, -w / 2, -h / 2, w, h); FS.ctx.restore(); }
    r = FS.eng.analyse(FS.ctx.getImageData(0, 0, w, h).data, {hfov:S.hfov, tilt:camTilt(), camH:(pipe.camH || S.camH)});
  } catch (e) { return; }
  // watchdog: a frozen camera must never read as "clear"
  if (video.currentTime !== FS.vt){ FS.vt = video.currentTime; FS.vtT = now; }
  if (now - (FS.vtT || now) > 2000){ if (now - (FS.frozenSay || 0) > 6000){ FS.frozenSay = now; fsSay('Camera has stopped. Stop and use your cane.', now); } FS.res = r; FS.out = {level:'stop', advice:'stop', text:'Camera stopped', short:'CAMERA STOPPED', ahead:0, left:0, right:0}; mergeLevels(); return; }
  loadDepth(); depthStep(now, vw, vh);
  const dr = DP.last && performance.now() - DP.last.t < 1200 && DP.last.r.ok ? DP.last.r : null;         // a depth reading no older than 1.2 s
  let lz = {left:r.lanes.left.z, ahead:r.lanes.ahead.z, right:r.lanes.right.z};
  if (dr) lz = DepthNav.merge(lz, dr);                                                                    // depth first; colour may only pull a lane in to 2 m
  // conservative distances: tilt/height error (~10%) plus what a walker covers during one analysis cycle (~0.3 m). Never makes a reading farther.
  for (const k of ['left','ahead','right']) if (lz[k] < 8) lz[k] = Math.max(0.3, lz[k] * 0.9 - 0.3);
  const seeing = (r.ok && r.floorFrac > 0.05 || (dr && dr.points > 200)) && Q.bright > 0.15 && Q.clear > 0.2;   // too dark or lens covered: say so instead of guessing
  r.depthOn = !!dr;
  FS.res = r; FS.out = FS.guide.step(lz, seeing, dr ? dr.drop : null);
  mergeLevels(); render(A.res || [], vw, vh); guidanceVoice(now);
}
function drawFreeSpace(vw, vh, lw, fs){
  const r = FS.res, g = FS.out; if (!r || !g) return;
  if (S.fsmap){                                                                  // red tint on everything that is not floor
    if (!FS.mapCv || FS.mapCv.width !== r.w || FS.mapCv.height !== r.h){ FS.mapCv = document.createElement('canvas'); FS.mapCv.width = r.w; FS.mapCv.height = r.h; FS.mapCtx = FS.mapCv.getContext('2d'); FS.mapImg = FS.mapCtx.createImageData(r.w, r.h); }
    const d = FS.mapImg.data; for (let i = 0; i < r.mask.length; i++){ const o = i * 4; d[o] = 248; d[o + 1] = 60; d[o + 2] = 60; d[o + 3] = r.mask[i] ? 0 : 90; }
    FS.mapCtx.putImageData(FS.mapImg, 0, 0); octx.imageSmoothingEnabled = false; octx.drawImage(FS.mapCv, 0, 0, vw, vh);
  }
  const sx = vw / r.w, sy = vh / r.h; octx.save(); octx.lineWidth = lw; octx.strokeStyle = 'rgba(250,204,21,.85)'; octx.beginPath();
  for (let x = 0; x < r.w; x++){ const X = (x + 0.5) * sx, Y = r.rows[x] * sy; x ? octx.lineTo(X, Y) : octx.moveTo(X, Y); } octx.stroke();
  const lanes = [['L', g.left, 0.17], ['A', g.ahead, 0.5], ['R', g.right, 0.83]];
  for (const [n, z, cx] of lanes){ const col = z < 1.2 ? '#f87171' : z < 2.4 ? '#fbbf24' : '#22d3ee', t = n + ' ' + (z >= 8 ? '8+' : z.toFixed(1)) + ' m', tw = octx.measureText(t).width + 10;
    octx.fillStyle = col; octx.fillRect(cx * vw - tw / 2, vh - fs - 10, tw, fs + 6); octx.fillStyle = '#03141b'; octx.fillText(t, cx * vw - tw / 2 + 5, vh - fs - 7); }
  octx.restore();
}
function fsSay(text, t){ FS.lastSayT = t; A.lastSay = Math.max(A.lastSay || 0, t - 1200); $('announce').textContent = text; if (S.speak) say(text); }
function guidanceVoice(t){
  const g = FS.out; if (!g || !S.speak || A.paused || !A.running) return;
  if (t - (A.lastSay || 0) < 2500 && FS.lastSayT !== A.lastSay) return;                        // a named-object warning was just spoken: let it finish
  const key = g.level + '|' + g.advice, changed = key !== FS.lastKey;
  if (g.level === 'stop' || g.level === 'caution'){
    if ((changed && t - FS.lastSayT > 1500) || t - FS.lastSayT > 4000){ FS.lastKey = key; fsSay(g.text, t); }
  } else if (g.level === 'unsure'){
    if (changed || t - FS.lastSayT > 6000){ FS.lastKey = key; fsSay(g.text, t); }
  } else {
    if (changed && t - FS.lastSayT > 1200){ FS.lastKey = key; FS.lastClearT = t; fsSay(g.text, t); }
    else if (S.clearEvery > 0 && t - Math.max(FS.lastSayT, FS.lastClearT) > S.clearEvery * 1000){ FS.lastClearT = t; fsSay(g.text, t); }
  }
  if (t - FS.lastRemind > 45000){ FS.lastRemind = t; if (t - FS.lastSayT > 2500) fsSay('I cannot see steps or drops. Keep using your cane.', t); }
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

/* ================= family link, live location and walking navigation ================= */
const FAM = {db:'', code:'', cloud:null, watch:null, pos:null, lastPush:0, route:null, nav:null, dest:null, wake:null, poll:null, q:[], lastDestId:'', lastSayId:'', lastCancelT:0, sosAckT:0, sosT:0, rerouteT:0, bat:null, failN:0, sosRetry:null};
function famSave(){ store.set('marg-fam', {db:FAM.db, code:FAM.code, lastDestId:FAM.lastDestId, lastSayId:FAM.lastSayId, lastCancelT:FAM.lastCancelT, sosAckT:FAM.sosAckT}); }
function famStatus(t){ const e = $('famStatus'); if (e) e.textContent = t || ''; }
function famLoad(){
  const o = store.get('marg-fam', {}) || {}; FAM.db = o.db || (window.MARG_CLOUD && window.MARG_CLOUD.dbUrl) || ''; FAM.code = o.code || ''; FAM.lastDestId = o.lastDestId || ''; FAM.lastSayId = o.lastSayId || ''; FAM.lastCancelT = o.lastCancelT || 0; FAM.sosAckT = o.sosAckT || 0;
  $('cloudDb').value = FAM.db; famRefresh();
}
function famBase(){ return location.origin + location.pathname.replace(/[^/]*$/, '') + 'family.html'; }
function famRefresh(){
  FAM.cloud = (Share.okDb(FAM.db) && FAM.code) ? new Share.Cloud(FAM.db, FAM.code) : null;
  $('famLink').value = FAM.cloud ? Share.makeLink(famBase(), FAM.db, FAM.code) : '';
}
function famMake(fresh){
  const db = Share.cleanDb($('cloudDb').value); if (!Share.okDb(db)){ famStatus('The database address must look like https://something-default-rtdb.firebaseio.com. See FAMILY_SETUP.md.'); return false; }
  const changed = db !== FAM.db; FAM.db = db; if (!FAM.code || fresh || changed){ if (FAM.cloud) FAM.cloud.del('').catch(() => {}); FAM.code = Share.newCode(); }
  famSave(); famRefresh(); famStatus('Family link ready. Send it to your family (Copy link or Share link).'); return true;
}
$('btnMakeLink').onclick = () => famMake(false);
$('btnNewCode').onclick = () => { if (famMake(true)) famStatus('New secret link created. Old links no longer work. Send the new one to your family.'); };
$('btnCopyLink').onclick = async () => { const v = $('famLink').value; if (!v){ famStatus('Create the family link first.'); return; } try { await navigator.clipboard.writeText(v); famStatus('Link copied.'); } catch (e) { $('famLink').select(); famStatus('Select the link and copy it.'); } };
$('btnShareLink').onclick = async () => { const v = $('famLink').value; if (!v){ famStatus('Create the family link first.'); return; } try { if (navigator.share) await navigator.share({title:'Marg family link', text:'Open this to see where I am and to send me a destination.', url:v}); else { await navigator.clipboard.writeText(v); famStatus('Link copied.'); } } catch (e) {} };

/* spoken navigation: never talks over an obstacle warning */
function navSay(text){ FAM.q.push({text, t:performance.now()}); }
setInterval(() => {
  if (!FAM.q.length || !S.speak) { if (!S.speak) FAM.q.length = 0; return; }
  const now = performance.now(); FAM.q = FAM.q.filter(m => now - m.t < 12000); if (!FAM.q.length) return;
  const danger = FS.out && (FS.out.level === 'stop' || FS.out.level === 'caution'); if (danger || now - (A.lastSay || 0) < 2500 || speechSynthesis.speaking) return;
  const m = FAM.q.shift(); A.lastSay = now; $('announce').textContent = m.text; say(m.text);
}, 600);

async function wakeOn(){ try { if (navigator.wakeLock && !FAM.wake){ FAM.wake = await navigator.wakeLock.request('screen'); FAM.wake.addEventListener('release', () => { FAM.wake = null; }); } } catch (e) {} }
try { navigator.getBattery && navigator.getBattery().then(b => { FAM.bat = b; }); } catch (e) {}
function needWatch(){ return S.shareLoc || FAM.nav; }
function ensureWatch(){
  if (!needWatch()){ if (FAM.watch != null){ navigator.geolocation.clearWatch(FAM.watch); FAM.watch = null; } return; }
  if (FAM.watch != null || !('geolocation' in navigator)) return;
  wakeOn();
  FAM.watch = navigator.geolocation.watchPosition(onPos, e => { famStatus(e.code === 1 ? 'Location permission was refused. Allow location for this site in the browser.' : 'Cannot get a GPS fix yet. Go outside or near a window.'); if (FAM.nav) navSay('I cannot get your location.'); }, {enableHighAccuracy:true, maximumAge:1000, timeout:25000});
}
function onPos(p){
  const c = p.coords; FAM.pos = {lat:c.latitude, lng:c.longitude, acc:c.accuracy, heading:c.heading, speed:c.speed, t:Date.now()};
  if (FAM.nav){ const u = FAM.nav.update(FAM.pos, Date.now()); for (const m of u.say) navSay(m); FAM.navInfo = u; navUI();
    if (u.state === 'arrived') stopNav(true); else if (u.state === 'off' && performance.now() - FAM.rerouteT > 15000){ FAM.rerouteT = performance.now(); startNav(FAM.dest, true); } }
  if (S.shareLoc) pushLoc(false);
}
async function pushLoc(force){
  if (!FAM.cloud || !FAM.pos) return; const now = Date.now(), moving = (FAM.pos.speed || 0) > 0.5; if (!force && now - FAM.lastPush < (moving ? 5000 : 15000)) return; FAM.lastPush = now;
  const g = FS.out, nv = FAM.nav ? {active:true, name:FAM.dest && FAM.dest.name || '', remaining:FAM.navInfo && FAM.navInfo.remaining != null ? Math.round(FAM.navInfo.remaining) : null} : {active:false};
  const o = {lat:FAM.pos.lat, lng:FAM.pos.lng, acc:Math.round(FAM.pos.acc || 0), spd:FAM.pos.speed != null ? +FAM.pos.speed.toFixed(1) : null, hdg:FAM.pos.heading != null && !isNaN(FAM.pos.heading) ? Math.round(FAM.pos.heading) : null, t:now, bat:FAM.bat ? +FAM.bat.level.toFixed(2) : null, chg:FAM.bat ? !!FAM.bat.charging : null, guiding:!!A.running, msg:g ? g.short : '', level:g ? g.level : '', nav:nv};
  try { await FAM.cloud.put('loc', o); FAM.failN = 0; famStatus('Sharing location. Last sent ' + new Date().toLocaleTimeString() + '.'); } catch (e) { if (++FAM.failN >= 3) famStatus('Cannot reach the cloud. Check the database address and internet.'); }
}
async function famPoll(){
  if (!FAM.cloud || !S.shareLoc) return;
  try {
    const d = await FAM.cloud.get('') || {};
    if (d.say && d.say.id && d.say.id !== FAM.lastSayId && Date.now() - d.say.t < 120000){ FAM.lastSayId = d.say.id; famSave(); navSay('Message from your family: ' + String(d.say.text).slice(0, 140)); }
    if (d.cancel && d.cancel.t > FAM.lastCancelT){ FAM.lastCancelT = d.cancel.t; famSave(); if (FAM.nav){ stopNav(false); navSay('Your family cancelled the navigation.'); } }
    if (d.dest && d.dest.id && d.dest.id !== FAM.lastDestId && typeof d.dest.lat === 'number' && typeof d.dest.lng === 'number'){ FAM.lastDestId = d.dest.id; famSave(); navSay('Your family sent a destination: ' + String(d.dest.name || 'a place').slice(0, 80) + '. Starting navigation.'); startNav({name:String(d.dest.name || 'Destination'), lat:d.dest.lat, lng:d.dest.lng}, false); }
    if (d.sosAck && d.sosAck.t > FAM.sosAckT && d.sosAck.t > FAM.sosT){ FAM.sosAckT = d.sosAck.t; famSave(); clearInterval(FAM.sosRetry); navSay('Your family has seen your S O S.'); }
  } catch (e) {}
}
setInterval(famPoll, 5000);
$('shareLoc').addEventListener('change', async () => {
  S.shareLoc = $('shareLoc').checked; store.set('marg-settings', S);
  if (S.shareLoc){ if (!FAM.cloud && !famMake(false)){ $('shareLoc').checked = false; S.shareLoc = false; return; } famStatus('Getting your location…'); ensureWatch(); navSay('Sharing your location with your family.'); }
  else { ensureWatch(); if (FAM.cloud) FAM.cloud.del('loc').catch(() => {}); famStatus('Location sharing is off.'); }
});

/* navigation */
function navUI(){
  const u = FAM.navInfo, el = $('navStatus'); if (!FAM.nav){ el.textContent = ''; return; }
  el.textContent = 'Going to ' + (FAM.dest ? FAM.dest.name : '') + (u && u.remaining != null ? ' · ' + Nav.roundDist(u.remaining) + ' left' : '') + (u && u.next ? ' · next: ' + u.next : '');
}
async function startNav(dest, isReroute){
  if (!dest) return; FAM.dest = dest;
  const pos = FAM.pos || await new Promise(res => navigator.geolocation.getCurrentPosition(p => res({lat:p.coords.latitude, lng:p.coords.longitude, acc:p.coords.accuracy}), () => res(null), {enableHighAccuracy:true, timeout:20000}));
  if (!pos){ navSay('I cannot find your location, so I cannot start navigation.'); return; }
  try {
    const rt = await Nav.fetchRoute(pos, dest); if (!rt){ navSay('I could not find a walking route.'); return; }
    FAM.route = rt; FAM.nav = new Nav.Navigator(rt, dest); FAM.navInfo = null; ensureWatch(); wakeOn();
    if (isReroute) navSay('New route found. ' + Nav.roundDist(rt.dist) + ' to go.'); navUI();
  } catch (e) { navSay(isReroute ? 'I could not find a new route. Keep going carefully.' : 'Navigation failed: ' + (e.message || 'no connection') + '.'); }
}
function stopNav(arrived){ FAM.nav = null; FAM.route = null; FAM.navInfo = null; if (!arrived) FAM.dest = null; navUI(); ensureWatch(); if (S.shareLoc) pushLoc(true); }
$('btnStopNav').onclick = () => { if (FAM.nav){ stopNav(false); navSay('Navigation stopped.'); } else famStatus('No navigation is running.'); };
async function goTo(q){
  q = (q || '').trim(); if (!q){ navSay('Say or type where you want to go.'); return; }
  const box = $('destRes'); box.textContent = ''; navSay('Searching for ' + q + '.');
  let near = FAM.pos; if (!near) near = await new Promise(res => navigator.geolocation.getCurrentPosition(p => res({lat:p.coords.latitude, lng:p.coords.longitude}), () => res(null), {timeout:8000}));
  try {
    const r = await Nav.geocode(q, near); if (!r.length){ navSay('I could not find that place. Try adding the city name.'); return; }
    for (const p of r){ const b = document.createElement('button'); b.type = 'button'; b.className = 'rchip'; b.textContent = p.name; b.onclick = () => { navSay('Going to ' + p.name + '.'); startNav(p, false); }; box.appendChild(b); }
    navSay('Going to ' + r[0].name + '. Press Stop navigation to cancel.'); startNav(r[0], false);
  } catch (e) { navSay('Place search failed. Check the internet.'); }
}
$('btnGo').onclick = () => goTo($('destQ').value);
$('btnMic').onclick = () => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition; if (!SR){ navSay('Speaking a destination is not supported in this browser. Please type it.'); return; }
  const r = new SR(); r.lang = 'en-IN'; r.interimResults = false; r.maxAlternatives = 1; navSay('Say your destination after the beep.');
  r.onresult = e => { const t = e.results[0][0].transcript; $('destQ').value = t; goTo(t); }; r.onerror = () => navSay('I did not hear a destination.');
  setTimeout(() => { try { r.start(); } catch (e) {} }, 1800);
};

/* SOS: press and hold for 1.2 s so a pocket press cannot send it */
(function(){
  const b = $('btnSOS'); let timer = null;
  const fire = async () => {
    if (!FAM.cloud){ say('S O S is not set up. Create a family link in Settings first.'); return; }
    try { navigator.vibrate && navigator.vibrate([200, 100, 200]); } catch (e) {}
    const send = async () => { const p = FAM.pos; await FAM.cloud.put('sos', {t:FAM.sosT, lat:p ? p.lat : null, lng:p ? p.lng : null, acc:p ? Math.round(p.acc || 0) : null}); };
    FAM.sosT = Date.now(); say('S O S is being sent to your family.');
    try { await send(); say('S O S sent.'); } catch (e) { say('S O S could not be sent. Retrying.'); }
    clearInterval(FAM.sosRetry); let n = 0; FAM.sosRetry = setInterval(async () => { if (++n > 12 || FAM.sosAckT >= FAM.sosT){ clearInterval(FAM.sosRetry); return; } try { await send(); } catch (e) {} }, 5000);   // re-sent every 5 s with the newest position until family acknowledges
    if (S.shareLoc) pushLoc(true); else { S.shareLoc = true; $('shareLoc').checked = true; ensureWatch(); }
  };
  const down = e => { e.preventDefault(); b.classList.add('hold'); clearTimeout(timer); timer = setTimeout(() => { b.classList.remove('hold'); fire(); }, 1200); };
  const up = () => { b.classList.remove('hold'); clearTimeout(timer); };
  b.addEventListener('pointerdown', down); b.addEventListener('pointerup', up); b.addEventListener('pointerleave', up); b.addEventListener('pointercancel', up);
  b.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' '){ e.preventDefault(); fire(); } });
})();
famLoad(); if (S.shareLoc) { $('shareLoc').checked = true; }

window.__lab = {FAM, navSay, famPoll, goTo, startNav, Core:MargCore, FS, DP, depthStep, pipe:() => pipe, Q, S, A, addMember, addRunnerMember, fuseMembers, norm, loadInstalled, autoStartModels};
})();
