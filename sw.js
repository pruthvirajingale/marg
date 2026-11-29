/* Marg service worker: caches the app and downloaded model files so it works offline after first use. */
const VER = 'marg-v7';
const SHELL = ['./', 'index.html', 'styles.css', 'app.js', 'core.js', 'freespace.js', 'depth.js', 'share.js', 'nav.js', 'family.html', 'manifest.webmanifest', 'icons/icon.svg', 'icons/icon-192.png', 'icons/icon-512.png'];
const CDN = /(^|\.)(jsdelivr\.net|googleapis\.com|gstatic\.com)$/;

self.addEventListener('install', e => {
  e.waitUntil(caches.open(VER).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('marg-') && k !== VER).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});

async function put(req, res){ if (res && (res.ok || res.type === 'opaque')){ const c = await caches.open(VER); c.put(req, res.clone()).catch(() => {}); } return res; }
const networkFirst = async req => { try { return await put(req, await fetch(req)); } catch (e) { const m = await caches.match(req); if (m) return m; throw e; } };
const cacheFirst = async req => { const m = await caches.match(req); return m || put(req, await fetch(req)); };
const staleWhileRevalidate = async req => { const m = await caches.match(req); const n = fetch(req).then(r => put(req, r)).catch(() => m); return m || n; };

self.addEventListener('fetch', e => {
  const req = e.request; if (req.method !== 'GET' || req.headers.has('range')) return;
  const url = new URL(req.url);
  if (url.origin === location.origin){
    if (url.pathname.endsWith('/models/models.json') || url.pathname.endsWith('models.json')) e.respondWith(networkFirst(req));
    else if (url.pathname.includes('/models/')) e.respondWith(cacheFirst(req));
    else e.respondWith(staleWhileRevalidate(req));
  } else if (CDN.test(url.hostname) || url.hostname === 'storage.googleapis.com'){
    e.respondWith(staleWhileRevalidate(req));
  }
});
