/* Marg family link: tiny client for a Firebase Realtime Database (REST, no SDK, no account sign-in).
   Everything for one person lives under  pairs/<secret code>/  so anyone who has the code (the family link) can read and write it,
   and nobody can list the codes. See FAMILY_SETUP.md. Paths used:
     loc   {lat,lng,acc,spd,hdg,t,bat,chg,guiding,msg,level,nav}   written by the blind person's phone
     sos   {t,lat,lng}      written by the phone; sosAck {t} written by family
     dest  {id,name,lat,lng,t}   written by family, picked up by the phone (null = cancel)
     say   {id,text,t}      short message from family, spoken by the phone */
(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.Share = factory(); })(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const A32 = 'abcdefghijkmnpqrstuvwxyz23456789';
  function newCode(n) { n = n || 26; const a = new Uint8Array(n); (self.crypto || require('crypto').webcrypto).getRandomValues(a); let s = ''; for (const b of a) s += A32[b % 32]; return s; }
  const b64u = s => (typeof btoa === 'function' ? btoa(s) : Buffer.from(s).toString('base64')).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  const unb64u = s => { s = s.replace(/-/g, '+').replace(/_/g, '/'); while (s.length % 4) s += '='; return typeof atob === 'function' ? atob(s) : Buffer.from(s, 'base64').toString(); };
  const cleanDb = u => String(u || '').trim().replace(/\/+$/, '');
  const okDb = u => /^https:\/\/[a-z0-9.-]+\.(firebaseio\.com|firebasedatabase\.app)$/i.test(cleanDb(u));
  const makeLink = (base, db, code) => base + '#c=' + code + '&d=' + b64u(cleanDb(db));
  function parseHash(h) { const o = {}; String(h || '').replace(/^#/, '').split('&').forEach(p => { const i = p.indexOf('='); if (i > 0) o[p.slice(0, i)] = p.slice(i + 1); }); try { if (o.d) o.d = unb64u(o.d); } catch (e) { o.d = ''; } return { code: /^[a-z0-9]{20,64}$/.test(o.c || '') ? o.c : '', db: okDb(o.d) ? cleanDb(o.d) : '' }; }
  class Cloud {
    constructor(db, code, f) { this.db = cleanDb(db); this.code = code; this.f = f || ((...a) => fetch(...a)); }
    url(p) { return this.db + '/pairs/' + this.code + (p ? '/' + p : '') + '.json'; }
    async get(p) { const r = await this.f(this.url(p), { cache: 'no-store' }); if (!r.ok) throw new Error('cloud ' + r.status); return r.json(); }
    async put(p, v) { const r = await this.f(this.url(p), { method: 'PUT', body: JSON.stringify(v) }); if (!r.ok) throw new Error('cloud ' + r.status); return true; }
    async del(p) { const r = await this.f(this.url(p), { method: 'DELETE' }); return r.ok; }
  }
  const age = ms => { const s = Math.max(0, Math.round(ms / 1000)); return s < 60 ? s + ' s' : s < 3600 ? Math.round(s / 60) + ' min' : s < 86400 ? Math.round(s / 3600) + ' h' : Math.round(s / 86400) + ' d'; };
  return { newCode, makeLink, parseHash, Cloud, okDb, cleanDb, age };
});
