/* Marg walking navigation: place search, walking route, spoken turn-by-turn.
   Free services, no keys: Nominatim (OpenStreetMap) for place search, the FOSSGIS OSRM foot server for routes.
   Both are shared community servers: they can be slow or down, and the route follows OpenStreetMap data, which in some
   Indian areas misses small lanes, shortcuts and construction. GPS on a phone is typically 5-15 m off and worse between tall
   buildings, so turn announcements are early on purpose and this must never be the only thing guiding a blind person. */
(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.Nav = factory(); })(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const R = 6371000, D2R = Math.PI / 180, R2D = 180 / Math.PI;
  const haversine = (a, b) => { const dLat = (b.lat - a.lat) * D2R, dLng = (b.lng - a.lng) * D2R, s = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * D2R) * Math.cos(b.lat * D2R) * Math.sin(dLng / 2) ** 2; return 2 * R * Math.asin(Math.min(1, Math.sqrt(s))); };
  const bearing = (a, b) => { const y = Math.sin((b.lng - a.lng) * D2R) * Math.cos(b.lat * D2R), x = Math.cos(a.lat * D2R) * Math.sin(b.lat * D2R) - Math.sin(a.lat * D2R) * Math.cos(b.lat * D2R) * Math.cos((b.lng - a.lng) * D2R); return (Math.atan2(y, x) * R2D + 360) % 360; };
  const relAngle = (from, to) => { let d = (to - from) % 360; if (d > 180) d -= 360; if (d <= -180) d += 360; return d; };
  /* nearest point on a polyline (local flat approximation, fine at walking scale). returns {dist, idx, t, along} (along = metres from start) */
  function project(p, pts, cum) {
    let best = { dist: 1e12, idx: 0, t: 0, along: 0 }; const k = Math.cos(p.lat * D2R);
    for (let i = 0; i < pts.length - 1; i++) {
      const ax = pts[i].lng * k * 111320, ay = pts[i].lat * 110540, bx = pts[i + 1].lng * k * 111320, by = pts[i + 1].lat * 110540, px = p.lng * k * 111320, py = p.lat * 110540;
      const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy; let t = L2 ? ((px - ax) * dx + (py - ay) * dy) / L2 : 0; t = Math.max(0, Math.min(1, t));
      const d = Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
      if (d < best.dist) best = { dist: d, idx: i, t, along: cum[i] + t * (cum[i + 1] - cum[i]) };
    }
    return best;
  }
  const roundDist = m => m >= 1000 ? (Math.round(m / 100) / 10) + ' kilometres' : m >= 100 ? Math.round(m / 10) * 10 + ' metres' : Math.max(5, Math.round(m / 5) * 5) + ' metres';

  function stepText(s) {
    const m = s.type, mod = s.modifier || '', on = s.name ? ' onto ' + s.name : '';
    const dir = { 'left': 'left', 'right': 'right', 'slight left': 'slightly left', 'slight right': 'slightly right', 'sharp left': 'sharp left', 'sharp right': 'sharp right', 'uturn': 'around' }[mod];
    if (m === 'depart') return 'Start walking' + (s.name ? ' along ' + s.name : '');
    if (m === 'arrive') return 'You will arrive at your destination' + (mod === 'left' ? ' on your left' : mod === 'right' ? ' on your right' : '');
    if (mod === 'uturn') return 'Turn around';
    if (m === 'roundabout' || m === 'rotary') return 'Go around the roundabout' + on;
    if (m === 'continue' || m === 'new name' || (m === 'turn' && mod === 'straight') || mod === 'straight') return 'Continue straight' + (s.name ? ' on ' + s.name : '');
    if (dir) return (/slight/.test(mod) ? 'Bear ' : 'Turn ') + dir + on;
    return 'Continue' + on;
  }

  /* OSRM json (geometries=geojson, steps=true) -> {dist, dur, pts:[{lat,lng}], cum:[m], steps:[{text, at(m along route), dist, loc, type, modifier, name}]} */
  function parseRoute(j) {
    const r = j && j.routes && j.routes[0]; if (!r) return null;
    const pts = r.geometry.coordinates.map(c => ({ lat: c[1], lng: c[0] })), cum = [0]; for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + haversine(pts[i - 1], pts[i]));
    const steps = []; let run = 0;
    for (const leg of r.legs || []) for (const s of leg.steps || []) {
      const man = s.maneuver || {}, loc = { lat: man.location[1], lng: man.location[0] };
      const pr = project(loc, pts, cum);
      steps.push({ text: stepText({ type: man.type, modifier: man.modifier, name: s.name }), at: pr.along, dist: s.distance, loc, type: man.type, modifier: man.modifier, name: s.name || '' }); run += s.distance;
    }
    return { dist: cum[cum.length - 1], dur: r.duration, pts, cum, steps };
  }

  class Navigator {
    constructor(route, dest) { this.route = route; this.dest = dest; this.said = new Set(); this.offN = 0; this.state = 'following'; this.startedT = 0; this.lastAlong = 0; this.lastSayT = 0; this.sawFirst = false; }
    /* pos: {lat,lng,acc,heading,speed}. returns {state, say:[strings], remaining, toNext, next, dev}  (say = new things to speak now) */
    update(pos, nowMs) {
      const rt = this.route, say = [], now = nowMs || Date.now(); if (this.state === 'arrived') return { state: 'arrived', say, remaining: 0 };
      const pr = project(pos, rt.pts, rt.cum), tol = Math.max(25, (pos.acc || 0) * 1.5);
      const toDest = haversine(pos, rt.pts[rt.pts.length - 1]), remaining = Math.max(0, rt.dist - pr.along);
      if (toDest <= Math.max(15, Math.min(25, (pos.acc || 0)))) { this.state = 'arrived'; say.push('You have arrived at your destination.'); return { state: 'arrived', say, remaining: 0 }; }
      if (pr.dist > tol) { this.offN++; if (this.offN >= 3) { this.state = 'off'; return { state: 'off', say: ['You have left the route. Finding a new way.'], remaining, dev: pr.dist }; } return { state: 'following', say, remaining, dev: pr.dist, uncertain: true }; }
      this.offN = 0; this.state = 'following'; this.lastAlong = Math.max(this.lastAlong, pr.along);
      // first message: which way to face
      if (!this.sawFirst) {
        this.sawFirst = true; const first = rt.pts[Math.min(rt.pts.length - 1, pr.idx + 1)], b = bearing(pos, first);
        say.push('Navigation started. ' + roundDist(rt.dist) + ' to go, about ' + Math.max(1, Math.round(rt.dur / 60)) + ' minutes.');
        if (pos.heading != null && (pos.speed || 0) > 0.8) { const d = relAngle(pos.heading, b); if (Math.abs(d) > 100) say.push('Your route goes behind you. Turn around.'); else if (Math.abs(d) > 45) say.push('Your route is to your ' + (d > 0 ? 'right' : 'left') + '.'); }
      }
      // next manoeuvre ahead of us
      const next = rt.steps.find(s => s.at > this.lastAlong + 3 && s.type !== 'depart'); let toNext = null;
      if (next) {
        toNext = next.at - pr.along; const key = next.at.toFixed(0);
        const marks = next.type === 'arrive' ? [60, 20] : [100, 40, 12];
        for (const m of marks) if (toNext <= m + 5 && !this.said.has(key + ':' + m)) {
          for (const mm of marks) if (mm >= m) this.said.add(key + ':' + mm);                 // never repeat a farther mark once a nearer one is spoken
          say.push(m <= 12 ? next.text + ' now.' : 'In ' + roundDist(Math.max(m, toNext)) + ', ' + next.text.charAt(0).toLowerCase() + next.text.slice(1) + '.'); break;
        }
      }
      return { state: 'following', say, remaining, toNext, next: next && next.text, dev: pr.dist };
    }
  }

  async function geocode(q, near, f) {
    f = f || fetch; const u = 'https://nominatim.openstreetmap.org/search?format=jsonv2&limit=6&addressdetails=0&countrycodes=in&q=' + encodeURIComponent(q) + (near ? '&viewbox=' + [near.lng - 0.3, near.lat + 0.3, near.lng + 0.3, near.lat - 0.3].join(',') : '');
    const r = await f(u, { headers: { 'Accept-Language': 'en' } }); if (!r.ok) throw new Error('Place search failed (' + r.status + ')');
    return (await r.json()).map(x => ({ name: x.display_name.split(',').slice(0, 3).join(','), lat: +x.lat, lng: +x.lon }));
  }
  async function fetchRoute(from, to, f) {
    f = f || fetch; const u = 'https://routing.openstreetmap.de/routed-foot/route/v1/driving/' + from.lng + ',' + from.lat + ';' + to.lng + ',' + to.lat + '?overview=full&geometries=geojson&steps=true';
    const r = await f(u); if (!r.ok) throw new Error('Route service failed (' + r.status + ')'); const j = await r.json(); if (j.code && j.code !== 'Ok') throw new Error('No walking route found'); return parseRoute(j);
  }
  return { haversine, bearing, relAngle, project, roundDist, stepText, parseRoute, Navigator, geocode, fetchRoute };
});
