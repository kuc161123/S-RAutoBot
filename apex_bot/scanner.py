"""Apex Opportunity Scanner: the desk's own signal source, run on Railway.

A Python port of the Opportunity Engine v1.1 that feeds the Apex Kapital
dashboard (it ran in a browser until 8 Dec 2026). Every 4 hours, just after a
4H candle closes, it:

1. reads every live Hyperliquid perp (main dex, xyz, io) and keeps the liquid
   ones (24h volume >= $2M and open interest >= $2M);
2. builds the daily setup per market: trend from the 20/50/100/200 EMAs, the
   last impulse leg from an ATR zigzag (k = 2.5, leg >= 4 ATR, <= 60 bars old),
   the 0.5-0.618 retracement zone, invalidation at 0.786, stop 0.5 ATR beyond,
   target 1 = leg end, target 2 = zone mid + 1.618 x leg; R:R from the zone mid
   must be >= 1.5 to target 1 and >= 2.5 blended;
3. scores confluence 0-10 (trend stack, weekly trend, old S/R in the zone, EMA in
   the zone, RSI reset, lighter pullback volume, R:R >= 2, funding, relative
   strength) and checks the 4H structure for an entry signal (+1.5);
4. emits a desk signal only when ALL hold - the rule tested walk-forward on
   Hyperliquid history on 8 Dec 2026:
     * the just-closed 4H candle is the entry signal (close beyond the last 4H
       lower high / higher low, that pivot at most 30 bars old);
     * that close is inside the zone, or through it by at most 2%, and not past
       the 0.786 invalidation;
     * score >= 7 (grade A or A+);
     * from the current price, R:R >= 1.5 to target 1 and >= 2.5 blended;
     * bid/ask spread <= 0.15%.

A signal is a limit entry at the current price, valid for one 4H candle. Its
id is fixed per impulse leg, so one leg is traded at most once. Management is
the desk's own: exchange stop, half at target 1 with the stop to entry, rest at
target 2.

Read-only: public Hyperliquid info endpoints only. refresh() never raises and
never blocks the desk tick; the scan runs as a background task.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time

LOG = logging.getLogger(__name__)

API = "https://api.hyperliquid.xyz/info"
PREFIX = "scanner:"
DAY_MS = 86_400_000
H4_MS = 4 * 3_600_000
GATE = {"vol": 2e6, "oi": 2e6, "bars": 150, "spread": 0.0015}
DEXES = ("", "xyz", "io")
MIN_SCORE = 7.0  # grade A or better
THROUGH_PCT = 2.0  # a close at most this far through the zone still counts
STALE_AFTER_S = 90 * 60  # a 4H close older than this is not acted on (e.g. after a restart)
REQUEST_GAP_S = 1.2  # pause between info requests (Railway's IP is shared)
COM = {"GOLD", "SILVER", "CL", "BRENTOIL", "COPPER", "NATGAS", "PLATINUM", "PALLADIUM", "HO", "URNM"}
FX = {"JPY", "EUR", "GBP"}
IDX = {
    "XYZ100", "SP500", "JP225", "KR200", "NIFTY", "EWY", "EWJ", "EWZ", "EWT", "XLE",
    "SMH", "SOXL", "SOXS", "TQQQ", "TLT", "XBI", "MAGS", "KORU", "MUU",
}


# ------------------------------------------------------------------ indicators
# Exact ports of the browser engine (same seeds, same Wilder smoothing).
def ema(a, n):
    k = 2.0 / (n + 1)
    out, e = [], a[0]
    for i, v in enumerate(a):
        e = v * k + e * (1 - k) if i else v
        out.append(e)
    return out


def atr(h, l, c, n=14):
    out, a = [], None
    for i in range(len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) if i else h[i] - l[i]
        a = tr if a is None else (a * (n - 1) + tr) / n
        out.append(a)
    return out


def rsi(c, n=14):
    out, g, d = [50.0], 0.0, 0.0
    for i in range(1, len(c)):
        ch = c[i] - c[i - 1]
        up, dn = max(ch, 0.0), max(-ch, 0.0)
        if i <= n:
            g += up / n
            d += dn / n
        else:
            g = (g * (n - 1) + up) / n
            d = (d * (n - 1) + dn) / n
        out.append(100.0 if d == 0 else 100 - 100 / (1 + g / d))
    return out


def zigzag(h, l, A, k):
    """Alternating swing highs/lows, reversal threshold k x ATR. Returns (pivots, running extreme)."""
    piv, direction, ei, ex = [], 0, 0, h[0]
    for i in range(1, len(h)):
        th = k * A[i]
        if direction >= 0:
            if h[i] >= ex:
                ex, ei = h[i], i
            elif ex - l[i] >= th:
                piv.append((ei, ex, "H"))
                direction, ex, ei = -1, l[i], i
        if direction < 0:
            if l[i] <= ex:
                ex, ei = l[i], i
            elif h[i] - ex >= th:
                piv.append((ei, ex, "L"))
                direction, ex, ei = 1, h[i], i
        if direction == 0 and i == 1:
            direction = 1
    return piv, (ei, ex, "L" if direction < 0 else "H")


def med(a):
    if not a:
        return 0.0
    s = sorted(a)
    return s[len(s) // 2]


def jround(x, places=0):
    """JavaScript Math.round(x * 10^p) / 10^p (halves round up)."""
    f = 10 ** places
    return math.floor(x * f + 0.5) / f


def sig(x):
    return float(f"{x:.6g}") if x is not None and math.isfinite(x) else x


def klass(dex: str, name: str) -> str:
    if not dex:
        return "Crypto"
    base = name.split(":", 1)[-1]
    if base in COM:
        return "Commodity"
    if base in FX:
        return "FX"
    if base in IDX:
        return "Index/ETF"
    return "Stock" if dex == "xyz" else "Other"


def ret30(closes):
    return closes[-1] / closes[-31] - 1 if len(closes) > 31 else None


# ---------------------------------------------------------------- daily setup
def daily_setup(bars, *, fund_h=0.0, bench_ret=None):
    """bars: closed daily candles [{t,o,h,l,c,v}] (v in USD), oldest first, at most
    the last 300 used. Returns the setup dict or None. Same rules as the engine."""
    b = bars[-300:]
    if len(b) < GATE["bars"]:
        return None
    h = [x["h"] for x in b]
    l = [x["l"] for x in b]
    c = [x["c"] for x in b]
    v = [x["v"] for x in b]
    A = atr(h, l, c)
    e20, e50, e100, e200 = ema(c, 20), ema(c, 50), ema(c, 100), ema(c, 200)
    R = rsi(c)
    n = len(c) - 1
    a = A[n]
    up = c[n] > e200[n] and e50[n] > e200[n] and e50[n] > e50[n - 10]
    dn = c[n] < e200[n] and e50[n] < e200[n] and e50[n] < e50[n - 10]
    up_soft = not up and c[n] > e100[n] and e50[n] > e50[n - 10] and e20[n] > e50[n]
    dn_soft = not dn and c[n] < e100[n] and e50[n] < e50[n - 10] and e20[n] < e50[n]
    if up or up_soft:
        long = True
    elif dn or dn_soft:
        long = False
    else:
        return None
    piv, run = zigzag(h, l, A, 2.5)
    allp = piv + [run]
    s0 = s1 = None
    for k in range(len(allp) - 1, 0, -1):
        if long and allp[k][2] == "H" and allp[k - 1][2] == "L":
            s1, s0 = allp[k], allp[k - 1]
            break
        if not long and allp[k][2] == "L" and allp[k - 1][2] == "H":
            s1, s0 = allp[k], allp[k - 1]
            break
    if s0 is None or abs(s1[1] - s0[1]) < 4 * a or n - s1[0] > 60:
        return None
    leg = abs(s1[1] - s0[1])
    d = 1 if long else -1

    def fib(r):
        return s1[1] - d * r * leg

    za, zb = fib(0.5), fib(0.618)
    zlo, zhi = min(za, zb), max(za, zb)
    mid = (zlo + zhi) / 2
    inv = fib(0.786)
    stop = inv - d * 0.5 * a
    t1, t2 = s1[1], mid + d * 1.618 * leg
    risk = (mid - stop) * d
    rr1 = (t1 - mid) * d / risk
    rr2 = (t2 - mid) * d / risk
    rrb = (rr1 + rr2) / 2
    if not (rr1 >= 1.5 and rrb >= 2.5):
        return None
    score, factors = 0.0, []

    def add(points, label):
        nonlocal score
        score += points
        factors.append(label)

    if (long and up) or (not long and dn):
        add(1.5, "Daily trend stacked (price, 50 and 200 EMA)")
    else:
        add(0.5, "Daily trend leaning")
    if (c[n] > e100[n] and e100[n] > e100[n - 20]) if long else (c[n] < e100[n] and e100[n] < e100[n - 20]):
        add(1, "Weekly trend agrees")
    tol = 0.35 * a
    sr = [p for p in piv if p[0] < s0[0] and zlo - tol <= p[1] <= zhi + tol]
    if sr:
        add(1.5, f"Old {'resistance' if sr[-1][2] == 'H' else 'support'} sits in the zone ({sig(sr[-1][1])})")
    ema_in = [label for x, label in ((e50[n], "50"), (e100[n], "100"), (e200[n], "200")) if zlo - tol <= x <= zhi + tol]
    if ema_in:
        add(1, "/".join(ema_in) + " EMA inside the zone")
    if (35 <= R[n] <= 55) if long else (45 <= R[n] <= 65):
        add(1, f"Momentum has reset (RSI {R[n]:.0f})")
    imp_v, pb_v = med(v[s0[0]: s1[0] + 1]), med(v[s1[0] + 1: n + 1])
    if pb_v and imp_v and pb_v < 0.8 * imp_v:
        add(1, "Pullback on lighter volume")
    if rr1 >= 2:
        add(0.5, "Reward to T1 at least 2x the risk")
    fund8 = fund_h * 8 * 100
    if fund8 <= 0.01 if long else fund8 >= -0.01:
        add(0.5, f"Funding not crowded on this side ({fund8:.3f}%/8h)")
    if fund8 <= -0.01 if long else fund8 >= 0.03:
        add(0.5, "Crowd leaning the other way")
    rs = ret30(c)
    if rs is not None and bench_ret is not None and (rs > bench_ret if long else rs < bench_ret):
        add(0.5, ("Stronger" if long else "Weaker") + " than its benchmark over 30 days")
    return {
        "long": long,
        "zone_lo": zlo,
        "zone_hi": zhi,
        "invalidation": inv,
        "stop": stop,
        "t1": t1,
        "t2": t2,
        "rr_t1": rr1,
        "rr_blend": rrb,
        "base_score": score,
        "factors": factors,
        "leg_from": s0[1],
        "leg_to": s1[1],
        "leg_t": b[s1[0]]["t"],  # identifies the impulse leg: one trade per leg
        "atr": a,
    }


def h4_trigger(bars, long: bool) -> str:
    """bars: the last 120 closed 4H candles. 'entry' = 4H close beyond the last
    lower high (long) / higher low (short) made within 30 bars; 'div' = RSI
    divergence at the last two lows/highs; '' = nothing yet."""
    w = bars[-120:]
    if len(w) < 20:
        return ""
    H = [x["h"] for x in w]
    L = [x["l"] for x in w]
    C = [x["c"] for x in w]
    A4, R4 = atr(H, L, C), rsi(C)
    piv, _ = zigzag(H, L, A4, 1.5)
    j = len(C) - 1
    if long:
        highs = [p for p in piv if p[2] == "H"]
        lh = highs[-1] if highs else None
        if lh and C[j] > lh[1] and lh[0] > j - 30:
            return "entry"
        lows = [p for p in piv if p[2] == "L"][-2:]
        if len(lows) == 2 and lows[1][1] < lows[0][1] and R4[lows[1][0]] > R4[lows[0][0]]:
            return "div"
    else:
        lows = [p for p in piv if p[2] == "L"]
        hl = lows[-1] if lows else None
        if hl and C[j] < hl[1] and hl[0] > j - 30:
            return "entry"
        highs = [p for p in piv if p[2] == "H"][-2:]
        if len(highs) == 2 and highs[1][1] > highs[0][1] and R4[highs[1][0]] < R4[highs[0][0]]:
            return "div"
    return ""


def zone_state(setup: dict, price: float) -> str:
    """'in' / 'through' (beyond the zone by <= THROUGH_PCT, not invalidated) / ''."""
    d = 1 if setup["long"] else -1
    if (price - setup["invalidation"]) * d < 0 or (price - setup["stop"]) * d <= 0:
        return ""
    if setup["zone_lo"] <= price <= setup["zone_hi"]:
        return "in"
    edge = setup["zone_lo"] if setup["long"] else setup["zone_hi"]
    beyond = price < setup["zone_lo"] if setup["long"] else price > setup["zone_hi"]
    if beyond and abs(price - edge) / price * 100 <= THROUGH_PCT:
        return "through"
    return ""


def rr_from(setup: dict, entry: float):
    d = 1 if setup["long"] else -1
    risk = (entry - setup["stop"]) * d
    if risk <= 0:
        return None, None
    rr1 = (setup["t1"] - entry) * d / risk
    rr2 = (setup["t2"] - entry) * d / risk
    return rr1, (rr1 + rr2) / 2


def decide(setup: dict, h4_bars, entry_price: float, spread_pct: float | None):
    """The live entry rule on one market. Returns (ok, details)."""
    close = h4_bars[-1]["c"]
    state = zone_state(setup, close)
    trig = h4_trigger(h4_bars, setup["long"])
    score = min(10.0, jround(setup["base_score"] + (1.5 if trig == "entry" else 1.0 if trig == "div" else 0.0), 1))
    rr1, rrb = rr_from(setup, entry_price)
    details = {"zone": state, "trigger": trig, "score": score, "rr1": rr1, "rrb": rrb, "spread_pct": spread_pct}
    ok = (
        trig == "entry"
        and state in ("in", "through")
        and score >= MIN_SCORE
        and rr1 is not None
        and rr1 >= 1.5
        and rrb >= 2.5
        and (spread_pct is None or spread_pct <= GATE["spread"] * 100)
        and zone_state(setup, entry_price) in ("in", "through")
    )
    return ok, details


def grade(score: float) -> str:
    return "A+" if score >= 8 else "A" if score >= 7 else "B" if score >= 6 else "C"


# --------------------------------------------------------------------- source
class ScannerSource:
    """Signal source for the desk. Same surface the desk uses on the Shadow Book
    source: .configured, .ok, .error, .signals, refresh()."""

    def __init__(self, session, *, api_url: str = API, clock=time.time, sleep=asyncio.sleep, enabled: bool = True):
        self.session = session
        self.api_url = api_url.rstrip("/") + ("" if api_url.rstrip("/").endswith("/info") else "/info")
        self.clock = clock
        self.sleep = sleep
        self.enabled = enabled
        self.signals: dict = {}
        self.ok = False
        self.error: str | None = "waiting for the first scan"
        self.ok_at = 0.0
        self.last_bar_ms = 0  # close time of the last 4H candle scanned
        self.last_scan: dict = {}  # summary for /status
        self.watch: list = []  # setups near their zone, for the Signals screen
        self._daily: dict = {}  # coin -> (utc day, closed daily bars)
        self._task: asyncio.Task | None = None

    @property
    def configured(self) -> bool:
        return self.enabled

    @property
    def mode(self) -> str:
        return "scanner"

    # -------------------------------------------------------------- scheduling
    def due_bar(self) -> int:
        """Close time (ms) of the newest 4H candle that has closed at least 60 s ago."""
        now_ms = int(self.clock() * 1000) - 60_000
        return now_ms - now_ms % H4_MS

    async def refresh(self, force: bool = False) -> bool:
        if not self.enabled:
            self.ok, self.error = False, "not configured"
            return False
        self._expire()
        bar = self.due_bar()
        busy = self._task is not None and not self._task.done()
        if not busy and (force or bar > self.last_bar_ms):
            self._task = asyncio.create_task(self._scan_safe(bar))
        return self.ok

    def _expire(self):
        now = self.clock()
        for sid, signal in list(self.signals.items()):
            if signal["expires_at"] <= now - 7 * 86400:
                self.signals.pop(sid, None)
            elif signal["status"] == "PENDING" and signal["expires_at"] <= now:
                signal["status"] = "EXPIRED"

    async def _scan_safe(self, bar_ms: int):
        try:
            await self.scan(bar_ms)
            self.ok, self.error, self.ok_at = True, None, self.clock()
            self.last_bar_ms = bar_ms
        except Exception as exc:  # noqa: BLE001 - the desk loop must keep running
            self.error = f"scan failed ({type(exc).__name__}: {str(exc)[:80]})"
            LOG.warning("Opportunity scan failed: %s", self.error)
            # retry this candle on a later tick, not in a tight loop
            await self.sleep(120)

    # ------------------------------------------------------------------ fetch
    async def _post(self, body: dict, tries: int = 4):
        import aiohttp

        for attempt in range(tries):
            async with self.session.post(
                self.api_url, json=body, timeout=aiohttp.ClientTimeout(total=20, connect=5)
            ) as response:
                if response.status == 429 or response.status >= 500:
                    await self.sleep(5 * (attempt + 1))
                    continue
                if response.status != 200:
                    raise RuntimeError(f"Hyperliquid info HTTP {response.status}")
                return await response.json(content_type=None)
        raise RuntimeError("Hyperliquid info rate limited")

    async def _candles(self, coin: str, interval: str, start_ms: int, end_ms: int, span_ms: int):
        rows = await self._post({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": end_ms}})
        out = []
        for b in rows if isinstance(rows, list) else []:
            try:
                out.append({"t": int(b["t"]), "o": float(b["o"]), "h": float(b["h"]), "l": float(b["l"]), "c": float(b["c"]), "v": float(b["v"]) * float(b["c"])})
            except (KeyError, TypeError, ValueError):
                continue
        out.sort(key=lambda x: x["t"])
        # drop a candle that has not closed by end_ms
        while out and out[-1]["t"] + span_ms > end_ms:
            out.pop()
        return out

    async def _markets(self):
        markets = []
        for dex in DEXES:
            body = {"type": "metaAndAssetCtxs", "dex": dex} if dex else {"type": "metaAndAssetCtxs"}
            try:
                meta, ctxs = await self._post(body)
            except Exception:  # noqa: BLE001 - a builder dex may be down; the rest still scan
                if not dex:
                    raise
                continue
            for u, ctx in zip(meta.get("universe", []), ctxs):
                try:
                    px = float(ctx.get("markPx") or 0)
                    vol = float(ctx.get("dayNtlVlm") or 0)
                    oi = float(ctx.get("openInterest") or 0) * px
                    fund = float(ctx.get("funding") or 0)
                except (TypeError, ValueError):
                    continue
                if u.get("isDelisted") or not px > 0:
                    continue
                markets.append({
                    "coin": u["name"], "dex": dex, "cls": klass(dex, u["name"]), "px": px, "vol": vol, "oi": oi,
                    "fund_h": fund, "max_lev": u.get("maxLeverage"),
                    "liquid": vol >= GATE["vol"] and oi >= GATE["oi"],
                })
            await self.sleep(REQUEST_GAP_S)
        return markets

    async def _daily_bars(self, coin: str, now_ms: int):
        day = now_ms // DAY_MS
        cached = self._daily.get(coin)
        if cached and cached[0] == day:
            return cached[1]
        bars = await self._candles(coin, "1d", now_ms - 302 * DAY_MS, now_ms, DAY_MS)
        self._daily[coin] = (day, bars)
        await self.sleep(REQUEST_GAP_S)
        return bars

    async def _spread(self, coin: str):
        book = await self._post({"type": "l2Book", "coin": coin})
        bid, ask = float(book["levels"][0][0]["px"]), float(book["levels"][1][0]["px"])
        return round((ask - bid) / ((ask + bid) / 2) * 100, 4)

    # ------------------------------------------------------------------- scan
    async def scan(self, bar_ms: int):
        now_ms = int(self.clock() * 1000)
        markets = await self._markets()
        liquid = [m for m in markets if m["liquid"]]
        by_coin = {m["coin"]: m for m in markets}
        bench = {}
        for key in ("BTC", "xyz:SP500"):
            if key in by_coin:
                try:
                    bench[key] = ret30([x["c"] for x in await self._daily_bars(key, now_ms)])
                except Exception:  # noqa: BLE001
                    bench[key] = None
        setups, near = 0, []
        for m in liquid:
            try:
                bars = await self._daily_bars(m["coin"], now_ms)
            except Exception as exc:  # noqa: BLE001 - one market must not stop the scan
                LOG.info("daily candles for %s unavailable: %s", m["coin"], type(exc).__name__)
                continue
            setup = daily_setup(
                bars, fund_h=m["fund_h"], bench_ret=bench.get("BTC" if m["cls"] == "Crypto" else "xyz:SP500")
            )
            if not setup:
                continue
            setups += 1
            d = 1 if setup["long"] else -1
            edge = setup["zone_hi"] if setup["long"] else setup["zone_lo"]
            dist = 0.0 if setup["zone_lo"] <= m["px"] <= setup["zone_hi"] else (m["px"] - edge) * d / m["px"] * 100
            if -THROUGH_PCT - 0.5 <= dist <= 8:
                near.append((m, setup, dist))
        fresh = now_ms - bar_ms <= STALE_AFTER_S * 1000
        watch, emitted = [], 0
        for m, setup, dist in near:
            try:
                h4 = await self._candles(m["coin"], "4h", bar_ms - 121 * H4_MS, bar_ms, H4_MS)
                await self.sleep(REQUEST_GAP_S)
                if not h4 or h4[-1]["t"] + H4_MS != bar_ms:
                    continue  # the scanned candle is missing: never act on an older one
                spread = await self._spread(m["coin"])
                await self.sleep(REQUEST_GAP_S)
            except Exception as exc:  # noqa: BLE001
                LOG.info("4H check for %s unavailable: %s", m["coin"], type(exc).__name__)
                continue
            ok, det = decide(setup, h4, m["px"], spread)
            row = {
                "coin": m["coin"], "cls": m["cls"], "side": "BUY" if setup["long"] else "SELL",
                "grade": grade(det["score"]), "score": det["score"], "zone": det["zone"], "trigger": det["trigger"],
                "dist_pct": round(dist, 2), "price": m["px"], "zone_lo": sig(setup["zone_lo"]), "zone_hi": sig(setup["zone_hi"]),
                "stop": sig(setup["stop"]), "t1": sig(setup["t1"]), "t2": sig(setup["t2"]),
                "rr1": None if det["rr1"] is None else round(det["rr1"], 2), "signal": ok and fresh,
            }
            watch.append(row)
            if ok and fresh:
                emitted += self._emit(m, setup, det, bar_ms)
        watch.sort(key=lambda r: (not r["signal"], -r["score"], abs(r["dist_pct"])))
        self.watch = watch[:20]
        self.last_scan = {
            "bar_ms": bar_ms, "at": self.clock(), "listed": len(markets), "liquid": len(liquid),
            "setups": setups, "near": len(near), "signals": emitted, "fresh": fresh,
        }
        LOG.info("Opportunity scan %s: %s", time.strftime("%Y-%m-%d %H:%M", time.gmtime(bar_ms / 1000)), self.last_scan)

    def _emit(self, m, setup, det, bar_ms) -> int:
        side = "Buy" if setup["long"] else "Sell"
        sid = f"{PREFIX}{m['coin']}:{'L' if setup['long'] else 'S'}:{setup['leg_t']}"
        if sid in self.signals:
            return 0
        g = grade(det["score"])
        self.signals[sid] = {
            "id": sid,
            "source_id": f"{m['coin']} {'LONG' if setup['long'] else 'SHORT'} {g}",
            "arm": "scanner",
            "source": "scanner",
            "coin": m["coin"],
            "symbol": m["coin"],
            "side": side,
            "setup": None,
            "setup_text": f"Scanner {g} {det['score']:g}/10 · {'in zone' if det['zone'] == 'in' else 'through zone'} · 4H entry signal",
            "setup_letter": "",
            "entry_type": "LIMIT",
            "entry_style": "confirmed",
            "status": "PENDING",
            "limit": float(m["px"]),
            "stop": float(sig(setup["stop"])),
            "target1": float(sig(setup["t1"])),
            "target2": float(sig(setup["t2"])),
            "tp1_share": 50.0,
            "created_at": self.clock(),
            "expires_at": bar_ms / 1000 + 4 * 3600,
            "tp1_done": False,
            "exit_reason": "",
            "price_exit": False,
            "layer": "SCANNER",
            "score": det["score"],
            "grade": g,
            "rr1": det["rr1"],
            "rr_blend": det["rrb"],
            "factors": list(setup["factors"]) + ["4H entry signal"],
            "class": m["cls"],
        }
        return 1
