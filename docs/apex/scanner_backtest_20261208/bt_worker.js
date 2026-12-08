// Apex Opportunity Engine v1.1 — walk-forward backtest (runs in a Web Worker on app.hyperliquid.xyz).
// cmd 'load' downloads daily + 4H candles for every currently liquid Hyperliquid perp and keeps them in memory.
// cmd 'run' replays the live rules bar by bar with no look-ahead and returns a summary.
const S = {status: 'idle', progress: 0};
let D = null, UNI = null, BENCH = null;
const API = 'https://api.hyperliquid.xyz/info';
const post = async (b, tries = 5) => {
  for (let k = 0; k < tries; k++) {
    const r = await fetch(API, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)});
    if (r.status === 429) { await new Promise((s) => setTimeout(s, 5000 * (k + 1))); continue; }
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }
  throw new Error('rate limited');
};
const sleep = (ms) => new Promise((s) => setTimeout(s, ms));
const GATE = {vol: 2e6, oi: 2e6, bars: 150};
const COM = new Set(['GOLD', 'SILVER', 'CL', 'BRENTOIL', 'COPPER', 'NATGAS', 'PLATINUM', 'PALLADIUM', 'HO', 'URNM']);
const FX = new Set(['JPY', 'EUR', 'GBP']);
const IDX = new Set(['XYZ100', 'SP500', 'JP225', 'KR200', 'NIFTY', 'EWY', 'EWJ', 'EWZ', 'EWT', 'XLE', 'SMH', 'SOXL', 'SOXS', 'TQQQ', 'TLT', 'XBI', 'MAGS', 'KORU', 'MUU']);
const klass = (dex, name) => {
  if (!dex) return 'Crypto';
  const b = name.replace(/^[a-z]+:/, '');
  if (COM.has(b)) return 'Commodity';
  if (FX.has(b)) return 'FX';
  if (IDX.has(b)) return 'Index/ETF';
  return dex === 'xyz' ? 'Stock' : 'Other';
};
const ema = (a, n) => { const k = 2 / (n + 1); const o = []; let e = a[0]; a.forEach((v, i) => { e = i ? v * k + e * (1 - k) : v; o.push(e); }); return o; };
const atr = (h, l, c, n = 14) => { const o = []; let a = null; for (let i = 0; i < c.length; i++) { const tr = i ? Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1])) : h[i] - l[i]; a = a == null ? tr : (a * (n - 1) + tr) / n; o.push(a); } return o; };
const rsi = (c, n = 14) => { const o = [50]; let g = 0, d = 0; for (let i = 1; i < c.length; i++) { const ch = c[i] - c[i - 1]; const up = Math.max(ch, 0), dn = Math.max(-ch, 0); if (i <= n) { g += up / n; d += dn / n; } else { g = (g * (n - 1) + up) / n; d = (d * (n - 1) + dn) / n; } o.push(d === 0 ? 100 : 100 - 100 / (1 + g / d)); } return o; };
const zigzag = (h, l, A, k) => {
  const piv = []; let dir = 0, ei = 0, ex = h[0];
  for (let i = 1; i < h.length; i++) {
    const th = k * A[i];
    if (dir >= 0) { if (h[i] >= ex) { ex = h[i]; ei = i; } else if (ex - l[i] >= th) { piv.push({i: ei, p: ex, t: 'H'}); dir = -1; ex = l[i]; ei = i; } }
    if (dir < 0) { if (l[i] <= ex) { ex = l[i]; ei = i; } else if (h[i] - ex >= th) { piv.push({i: ei, p: ex, t: 'L'}); dir = 1; ex = h[i]; ei = i; } }
    if (dir === 0 && i === 1) dir = 1;
  }
  return {piv, run: {i: ei, p: ex, t: dir < 0 ? 'L' : 'H'}};
};
const med = (a) => { if (!a.length) return 0; const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const DAY = 864e5, H4 = 4 * 3600e3;

async function load() {
  S.status = 'loading'; S.progress = 0;
  const now = Date.now();
  const mk = [];
  for (const dex of ['', 'xyz', 'io']) {
    const [meta, ctx] = await post(dex ? {type: 'metaAndAssetCtxs', dex} : {type: 'metaAndAssetCtxs'});
    meta.universe.forEach((u, i) => {
      const c = ctx[i]; const px = +c.markPx, vol = +c.dayNtlVlm, oi = +c.openInterest * px;
      if (u.isDelisted || !(px > 0)) return;
      if (vol >= GATE.vol && oi >= GATE.oi) mk.push({coin: u.name, dex, cls: klass(dex, u.name)});
    });
  }
  // the two benchmarks are always loaded
  for (const b of ['BTC', 'xyz:SP500']) if (!mk.find((m) => m.coin === b)) mk.push({coin: b, dex: b.includes(':') ? 'xyz' : '', cls: 'bench'});
  UNI = mk; D = {};
  const cs = async (coin, iv, start) => {
    const j = await post({type: 'candleSnapshot', req: {coin, interval: iv, startTime: start, endTime: now}});
    return j.map((b) => ({t: b.t, o: +b.o, h: +b.h, l: +b.l, c: +b.c, v: +b.v * +b.c}));
  };
  for (let i = 0; i < mk.length; i++) {
    const m = mk[i];
    try {
      const d1 = await cs(m.coin, '1d', now - 1600 * DAY);
      if (d1.length && d1[d1.length - 1].t + DAY > now) d1.pop();
      await sleep(700);
      const h4 = await cs(m.coin, '4h', now - 4990 * H4);
      if (h4.length && h4[h4.length - 1].t + H4 > now) h4.pop();
      D[m.coin] = {d1, h4};
    } catch (e) { D[m.coin] = {err: String(e)}; }
    S.progress = Math.round((i + 1) / mk.length * 100);
    S.loaded = i + 1; S.total = mk.length;
    await sleep(700);
  }
  BENCH = {};
  for (const b of ['BTC', 'xyz:SP500']) {
    const x = D[b] && D[b].d1; const m = new Map();
    if (x) x.forEach((bar) => m.set(bar.t, bar.c));
    BENCH[b] = m;
  }
  S.status = 'loaded';
}

// ---- daily setup exactly as the live engine builds it, on the 300 closed bars ending at d ----
function setupAt(b, d, cls) {
  const lo = Math.max(0, d - 299);
  const w = b.slice(lo, d + 1);
  if (w.length < GATE.bars) return null;
  const h = w.map((x) => x.h), l = w.map((x) => x.l), c = w.map((x) => x.c), v = w.map((x) => x.v);
  const A = atr(h, l, c), e20 = ema(c, 20), e50 = ema(c, 50), e100 = ema(c, 100), e200 = ema(c, 200), R = rsi(c);
  const n = c.length - 1, a = A[n];
  const up = c[n] > e200[n] && e50[n] > e200[n] && e50[n] > e50[n - 10];
  const dn = c[n] < e200[n] && e50[n] < e200[n] && e50[n] < e50[n - 10];
  const upSoft = !up && c[n] > e100[n] && e50[n] > e50[n - 10] && e20[n] > e50[n];
  const dnSoft = !dn && c[n] < e100[n] && e50[n] < e50[n - 10] && e20[n] < e50[n];
  const side = up || upSoft ? 'LONG' : dn || dnSoft ? 'SHORT' : null;
  if (!side) return null;
  const L = side === 'LONG';
  const {piv, run} = zigzag(h, l, A, 2.5);
  const all = piv.concat([run]);
  let s0 = null, s1 = null;
  for (let k = all.length - 1; k >= 1; k--) {
    if (L && all[k].t === 'H' && all[k - 1].t === 'L') { s1 = all[k]; s0 = all[k - 1]; break; }
    if (!L && all[k].t === 'L' && all[k - 1].t === 'H') { s1 = all[k]; s0 = all[k - 1]; break; }
  }
  if (!s0 || Math.abs(s1.p - s0.p) < 4 * a || n - s1.i > 60) return null;
  const leg = Math.abs(s1.p - s0.p), dir = L ? 1 : -1;
  const fib = (r) => s1.p - dir * r * leg;
  const zA = fib(0.5), zB = fib(0.618);
  const zlo = Math.min(zA, zB), zhi = Math.max(zA, zB), mid = (zlo + zhi) / 2;
  const inv = fib(0.786), stop = inv - dir * 0.5 * a;
  const t1 = s1.p, t2 = mid + dir * 1.618 * leg;
  const risk = (mid - stop) * dir, rr1 = (t1 - mid) * dir / risk, rr2 = (t2 - mid) * dir / risk, rrb = (rr1 + rr2) / 2;
  if (!(rr1 >= 1.5 && rrb >= 2.5)) return null;
  let score = 0; const f = [];
  const add = (p, k) => { score += p; f.push(k); };
  if ((L && up) || (!L && dn)) add(1.5, 'stack'); else add(0.5, 'lean');
  if (L ? c[n] > e100[n] && e100[n] > e100[n - 20] : c[n] < e100[n] && e100[n] < e100[n - 20]) add(1, 'weekly');
  const tol = 0.35 * a;
  if (piv.some((p) => p.i < s0.i && p.p >= zlo - tol && p.p <= zhi + tol)) add(1.5, 'sr');
  if ([e50[n], e100[n], e200[n]].some((x) => x >= zlo - tol && x <= zhi + tol)) add(1, 'ema');
  if (L ? R[n] >= 35 && R[n] <= 55 : R[n] >= 45 && R[n] <= 65) add(1, 'rsi');
  const impV = med(v.slice(s0.i, s1.i + 1)), pbV = med(v.slice(s1.i + 1, n + 1));
  if (pbV && impV && pbV < 0.8 * impV) add(1, 'vol');
  if (rr1 >= 2) add(0.5, 'rr2');
  // relative strength vs the benchmark over 30 days, at the same date
  const bk = cls === 'Crypto' ? 'BTC' : 'xyz:SP500';
  if (n >= 30 && BENCH[bk]) {
    const t = w[n].t, t0 = w[n - 30].t, bn = BENCH[bk].get(t), b0 = BENCH[bk].get(t0);
    if (bn && b0) { const rs = c[n] / c[n - 30] - 1, bm = bn / b0 - 1; if (L ? rs > bm : rs < bm) add(0.5, 'rs'); }
  }
  return {L, dir, zlo, zhi, inv, stop, t1, t2, s0, s1, leg, base: score, f: f.join(','), legKey: w[s1.i].t};
}

function trigger(h4, k, L) {
  const w = h4.slice(Math.max(0, k - 119), k + 1);
  const H = w.map((x) => x.h), Lw = w.map((x) => x.l), C = w.map((x) => x.c);
  const A4 = atr(H, Lw, C), R4 = rsi(C);
  const {piv} = zigzag(H, Lw, A4, 1.5);
  const j = C.length - 1;
  if (L) {
    const lh = piv.filter((p) => p.t === 'H').slice(-1)[0];
    if (lh && C[j] > lh.p && lh.i > j - 30) return 'entry';
    const lows = piv.filter((p) => p.t === 'L').slice(-2);
    if (lows.length === 2 && lows[1].p < lows[0].p && R4[lows[1].i] > R4[lows[0].i]) return 'div';
  } else {
    const hl = piv.filter((p) => p.t === 'L').slice(-1)[0];
    if (hl && C[j] < hl.p && hl.i > j - 30) return 'entry';
    const highs = piv.filter((p) => p.t === 'H').slice(-2);
    if (highs.length === 2 && highs[1].p > highs[0].p && R4[highs[1].i] < R4[highs[0].i]) return 'div';
  }
  return '';
}

function simCoin(m, P, out) {
  const dd = D[m.coin]; if (!dd || dd.err) return;
  const b = dd.d1, h4 = dd.h4; if (!b || !h4 || b.length < GATE.bars || h4.length < 130) return;
  const cache = new Map(); const used = new Set();
  let d = -1;
  for (let k = 120; k < h4.length - 1; k++) {
    const t = h4[k].t;
    while (d + 1 < b.length && b[d + 1].t + DAY <= t) d++;
    if (d < GATE.bars - 1) continue;
    if (P.from && t < P.from) continue;
    if (!cache.has(d)) cache.set(d, setupAt(b, d, m.cls));
    const s = cache.get(d); if (!s) continue;
    if (used.has(s.legKey + (s.L ? 'L' : 'S'))) continue;
    const px = h4[k].c, dir = s.dir;
    if ((px - s.inv) * dir < 0) continue;               // past 0.786: setup gone
    if ((px - s.stop) * dir <= 0) continue;             // stopped
    const inZone = px >= s.zlo && px <= s.zhi;
    const through = s.L ? px < s.zlo : px > s.zhi;
    if (!inZone && !(through && Math.abs(px - (s.L ? s.zlo : s.zhi)) / px * 100 <= P.through)) continue;
    const tg = trigger(h4, k, s.L);
    const score = Math.min(10, s.base + (tg === 'entry' ? 1.5 : tg === 'div' ? 1 : 0) + P.fund);
    if (P.needTrigger && tg !== 'entry') continue;
    if (score < P.minScore || score >= (P.maxScore || 99)) continue;
    // entry at the next 4H open
    const nb = h4[k + 1];
    const entry = nb.o * (1 + dir * P.slip);
    const r = (entry - s.stop) * dir; if (!(r > 0)) continue;
    const rr1 = (s.t1 - entry) * dir / r, rr2 = (s.t2 - entry) * dir / r;
    if (P.rrGate && !(rr1 >= 1.5 && (rr1 + rr2) / 2 >= 2.5)) continue;
    used.add(s.legKey + (s.L ? 'L' : 'S'));
    // manage
    let stop = s.stop, half = false, R = 0, j = k + 1, exitT = null, why = '';
    const fee = P.fee;
    R -= fee * entry / r;
    const maxJ = Math.min(h4.length - 1, k + 1 + P.maxHoldBars);
    for (; j <= maxJ; j++) {
      const x = h4[j];
      const hitStop = s.L ? x.l <= stop : x.h >= stop;
      if (hitStop) {
        const gap = s.L ? x.o < stop : x.o > stop;
        const fill = (gap ? x.o : stop) * (1 - dir * P.slip);
        const q = half ? 0.5 : 1;
        R += q * ((fill - entry) * dir / r - fee * fill / r);
        exitT = x.t; why = half ? 'BE' : 'SL'; break;
      }
      if (!half && (s.L ? x.h >= s.t1 : x.l <= s.t1)) {
        R += 0.5 * ((s.t1 - entry) * dir / r - fee * s.t1 / r);
        half = true; stop = entry;
        if (s.L ? x.h >= s.t2 : x.l <= s.t2) { R += 0.5 * ((s.t2 - entry) * dir / r - fee * s.t2 / r); exitT = x.t; why = 'T2'; break; }
        continue;
      }
      if (half && (s.L ? x.h >= s.t2 : x.l <= s.t2)) { R += 0.5 * ((s.t2 - entry) * dir / r - fee * s.t2 / r); exitT = x.t; why = 'T2'; break; }
    }
    if (!exitT) {
      const x = h4[Math.min(j, h4.length - 1)];
      if (j > maxJ && maxJ < h4.length - 1) { const q = half ? 0.5 : 1; R += q * ((x.c - entry) * dir / r - fee * x.c / r); exitT = x.t; why = 'TIME'; }
      else { why = 'OPEN'; }
    }
    out.push({coin: m.coin, cls: m.cls, side: s.L ? 'L' : 'S', tIn: nb.t, tOut: exitT, R: Math.round(R * 1000) / 1000, sc: score, why, tg, f: s.f, rr1: Math.round(rr1 * 100) / 100});
    if (exitT) { while (k < h4.length - 1 && h4[k + 1].t <= exitT) k++; } else break;
  }
}

function stats(tr) {
  const n = tr.length; if (!n) return {n: 0};
  const w = tr.filter((x) => x.R > 0), sum = tr.reduce((a, x) => a + x.R, 0);
  const gw = w.reduce((a, x) => a + x.R, 0), gl = -tr.filter((x) => x.R <= 0).reduce((a, x) => a + x.R, 0);
  let cum = 0, pk = 0, dd = 0;
  tr.slice().sort((a, b) => a.tOut - b.tOut).forEach((x) => { cum += x.R; pk = Math.max(pk, cum); dd = Math.max(dd, pk - cum); });
  const exits = {}; tr.forEach((x) => { exits[x.why] = (exits[x.why] || 0) + 1; });
  return {n, win: Math.round(w.length / n * 1000) / 10, avgR: Math.round(sum / n * 1000) / 1000, sumR: Math.round(sum * 10) / 10,
    pf: gl ? Math.round(gw / gl * 100) / 100 : null, maxDDR: Math.round(dd * 10) / 10, exits};
}

function portfolio(tr, risk, maxPos) {
  const ev = tr.slice().sort((a, b) => a.tIn - b.tIn);
  let eq = 1, pk = 1, dd = 0; const open = []; let taken = 0, skipped = 0;
  const curve = [];
  const close = (until) => {
    open.sort((a, b) => a.tOut - b.tOut);
    while (open.length && open[0].tOut <= until) { const o = open.shift(); eq += o.stake * o.R; pk = Math.max(pk, eq); dd = Math.max(dd, (pk - eq) / pk); curve.push([o.tOut, eq]); }
  };
  for (const x of ev) {
    close(x.tIn);
    if (open.length >= maxPos) { skipped++; continue; }
    open.push({...x, stake: eq * risk}); taken++;
  }
  close(Infinity);
  const first = ev.length ? ev[0].tIn : 0, last = curve.length ? curve[curve.length - 1][0] : 0;
  const yrs = (last - first) / (365 * DAY);
  return {taken, skipped, endEq: Math.round(eq * 1000) / 1000, maxDD: Math.round(dd * 1000) / 10, years: Math.round(yrs * 100) / 100,
    cagr: yrs > 0 ? Math.round((Math.pow(eq, 1 / yrs) - 1) * 1000) / 10 : null};
}

function run(P) {
  P = Object.assign({minScore: 7, fund: 0.5, through: 2, slip: 0.0003, fee: 0.00045, maxHoldBars: 6 * 60, needTrigger: true, rrGate: true, risk: 0.01, maxPos: 6}, P || {});
  const tr = [];
  for (const m of UNI) if (m.cls !== 'bench') simCoin(m, P, tr);
  const closed = tr.filter((x) => x.why !== 'OPEN');
  const by = (key) => { const g = {}; closed.forEach((x) => { const k = key(x); (g[k] = g[k] || []).push(x); }); const o = {}; Object.keys(g).sort().forEach((k) => { o[k] = stats(g[k]); }); return o; };
  const half = (x) => new Date(x.tIn).toISOString().slice(0, 4) + (new Date(x.tIn).getUTCMonth() < 6 ? 'H1' : 'H2');
  return {P, all: stats(closed), open: tr.length - closed.length, byClass: by((x) => x.cls), bySide: by((x) => x.side), byHalf: by(half),
    byScore: by((x) => x.sc >= 8 ? 'A+ (8+)' : x.sc >= 7 ? 'A (7-8)' : x.sc >= 6 ? 'B (6-7)' : 'C (<6)'),
    book: portfolio(closed, P.risk, P.maxPos), trades: P.listTrades ? closed : undefined};
}

onmessage = async (e) => {
  const {cmd, P, id} = e.data || {};
  try {
    if (cmd === 'load') { await load(); postMessage({S}); }
    else if (cmd === 'run') { S.status = 'running'; postMessage({S}); const r = run(P); S.status = 'loaded'; postMessage({S, id, r}); }
    else if (cmd === 'export') { const o = {}; (P.coins || []).forEach((c) => { o[c] = D[c]; }); postMessage({S, id, r: o}); }
    else if (cmd === 'info') { postMessage({S, id, r: {uni: UNI && UNI.length, coins: UNI && UNI.map((m) => [m.coin, m.cls, D[m.coin] && D[m.coin].d1 ? D[m.coin].d1.length : 0, D[m.coin] && D[m.coin].h4 ? D[m.coin].h4.length : 0, D[m.coin] && D[m.coin].h4 && D[m.coin].h4[0] ? new Date(D[m.coin].h4[0].t).toISOString().slice(0, 10) : ''])}}); }
  } catch (err) { S.status = 'error'; S.error = String(err && err.stack || err); postMessage({S, id}); }
};
setInterval(() => postMessage({S}), 3000);
