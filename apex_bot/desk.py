"""Live Hyperliquid trading desk that mirrors the Apex shadow book.

Every new PENDING trade in the followed shadow book becomes a live order. Signal
levels (limit entry, stop, target 1, target 2) come unchanged from the Apex engine.
The desk owns only sizing, leverage and exchange mechanics:

* size = risk dollars / (stop distance + estimated round-trip fees), rounded down;
* leverage = min(user cap or per-symbol setting, exchange max, liquidation-safe cap),
  where the liquidation-safe cap keeps the liquidation price well beyond the stop;
* the stop-loss always lives on the exchange as a reduce-only stop-market trigger,
  sized to the full position, and is re-placed if it ever goes missing;
* target 1 closes half (one lot stays intact, odd lots round up, as in the shadow
  book) and moves the stop to the entry price; target 2 closes the rest;
* when the shadow book ratchets its stop, the live stop follows (tighten only);
  when the shadow book exits for a structural reason, the live position is closed.

State lives in the shared Apex state document under "desk" and is written right
after every exchange action, so a restart never forgets an order it placed.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from html import escape
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

from .hl_client import (
    MARKET_SLIPPAGE,
    MIN_NOTIONAL_USD,
    STOP_SLIPPAGE,
    HLError,
    cloid_for,
    map_coin,
    round_price,
    round_size,
    size_step,
)
from .shadow_book import active_rule_names, rule_for

LOG = logging.getLogger(__name__)

DEFAULT_SETTINGS = {
    "risk_mode": "usd",  # usd | pct
    "risk_usd": 50.0,
    "risk_pct": 1.0,
    # 50 = "Auto": the liquidation-safe level, capped by the exchange maximum. Leverage
    # only sets margin; dollars at risk come from the stop. In isolated margin a higher
    # (still liquidation-safe) leverage also caps the gap-through-stop loss at ~1.5R.
    "max_leverage": 50,
    "symbol_leverage": {},  # coin -> leverage
    "max_positions": 6,
    "daily_loss_usd": 200.0,  # 0 disables
    "direction": "both",  # both | long | short
    "blocked": [],  # coins
    "book": "shadow_book",
    "layer": "signal",  # signal | book | all (Shadow Book layer to trade)
    # True = place only setups active in the Shadow Book's BotRules tab (and nothing new
    # while that tab can't be read). Off since 20 Nov 2026 (Lual: trade everything).
    "rules_gate": False,
    "paused": False,
    "watchlist_alerts": "auto",  # auto | on | off (auto = on only while not live)
    "shadow_alerts": "auto",  # auto | on | off
    "notify_skips": True,  # message when a signal is not taken
    "fee_rate": 0.00045,
    "version": 2,  # 2 = max_leverage default moved from 10x to Auto
}
DESK_ONLY_BOOKS = ("shadow_book", "scanner")  # sources that need no Railway engine
AUTO_LEVERAGE = 50

LIMITS = {
    "risk_usd": (1.0, 100000.0),
    "risk_pct": (0.05, 10.0),
    "max_leverage": (1, 50),
    "max_positions": (1, 30),
    "daily_loss_usd": (0.0, 1000000.0),
}

BOOKS = {
    "shadow_book": "Apex Kapital Shadow Book",
    "scanner": "Apex Opportunity Scanner",
    "baseline_shadow": "Railway engine · rules book",
    "ai_shadow": "Railway engine · AI book",
}
ACTIVE = ("PLACING", "ORDERED", "OPEN")
# Hyperliquid's fill history lags a closed position by a moment: the result is
# reported once the closing fills are all there (re-read every FILLS_RETRY s, and
# reported as possibly incomplete after FILLS_SETTLE s).
FILLS_SETTLE = 60.0
FILLS_RETRY = 8.0
# A Shadow Book row must read CLOSED this long before the desk closes the live
# remainder: the desk fixes mis-aimed writes within the same minute.
SHADOW_CLOSE_CONFIRM = 180.0
HISTORY_WARN_EVERY = 60.0  # seconds between repeated "price history unavailable" logs
# Shadow exits the exchange orders already cover; anything else is structural.
PRICE_EXITS = {"STOP", "TP1", "TP2", "UNFILLED", "TARGET_BEFORE_ENTRY"}
LIQ_BUFFER = 1.5  # liquidation distance must be >= 1.5x the stop distance
PRICE_SANITY = 0.05  # skip if Hyperliquid mid differs >5% from the signal entry
TICK_SECONDS = 4


class Skip(Exception):
    """retry=True: not taken now, re-checked every tick while the signal is valid.
    key names the condition, so the user hears about it once per signal even when
    the numbers in the reason (free margin, prices) change from tick to tick."""

    def __init__(self, reason: str, *, retry: bool = False, key: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.retry = retry
        self.key = key or re.sub(r"\$?\d[\d.,]*[x%]?", "#", reason.split("(")[0]).strip().lower()


TRADED_LAYERS = ("SIGNAL", "BOOK")  # TEST rows (paper only) and anything else are never traded


def layer_wanted(setting: str, layer) -> bool:
    """settings['layer'] signal | book | all -> does a Shadow Book row's Layer qualify?
    'all' means SIGNAL + BOOK; a TEST row is never placed whatever the setting."""
    layer = str(layer or "").strip().upper()
    if setting == "all":
        return layer in TRADED_LAYERS
    return layer == str(setting or "").upper()


COPY_WINDOW = 3600.0  # rows opened this close together with identical numbers are one trade
COPY_REASON = "Same trade as "


def is_copy_skip(record) -> bool:
    """A row recorded only as the twin of another row; it decides nothing by itself."""
    return bool(record) and record.get("status") == "SKIPPED" and str(record.get("reason") or "").startswith(COPY_REASON)


def copy_key(signal: dict, coin):
    """The same trade written twice (the Shadow Book's BOOK twin of a SIGNAL row has its
    own ID but the same market, side, entry, stop and targets)."""
    if not coin or not signal:
        return None
    prices = []
    for field_name in ("limit", "stop", "target1", "target2"):
        value = signal.get(field_name)
        try:
            prices.append(None if value is None else round(float(value), 9))
        except (TypeError, ValueError):
            return None
    if prices[0] is None or prices[1] is None:
        return None
    return (coin, signal.get("side"), *prices)


def desk_state(state: dict) -> dict:
    desk = state.setdefault("desk", {})
    desk.setdefault("settings", {})
    desk.setdefault("trades", {})
    desk.setdefault("since", time.time())
    return desk


def normalize_settings(raw) -> dict:
    settings = dict(DEFAULT_SETTINGS)
    settings["symbol_leverage"] = {}
    settings["blocked"] = []
    if isinstance(raw, dict):
        for key, default in DEFAULT_SETTINGS.items():
            value = raw.get(key, default)
            if key in LIMITS:
                low, high = LIMITS[key]
                try:
                    value = type(default)(value)
                except (TypeError, ValueError):
                    value = default
                if not (isinstance(value, (int, float)) and math.isfinite(value)):
                    value = default
                value = min(max(value, low), high)
            elif key == "symbol_leverage":
                value = {
                    str(k): int(v)
                    for k, v in (value or {}).items()
                    if isinstance(v, (int, float)) and 1 <= int(v) <= 50
                }
            elif key == "blocked":
                value = sorted({str(x) for x in (value or []) if str(x)})
            elif key == "risk_mode" and value not in ("usd", "pct"):
                value = default
            elif key == "direction" and value not in ("both", "long", "short"):
                value = default
            elif key == "book" and value not in BOOKS:
                value = default
            elif key == "layer" and value not in ("signal", "book", "all"):
                value = default
            elif key in ("paused", "notify_skips", "rules_gate"):
                value = bool(value)
            elif key == "version":
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    value = 1
            elif key in ("watchlist_alerts", "shadow_alerts"):
                if value is True:
                    value = "on"
                elif value is False:
                    value = "off"
                if value not in ("auto", "on", "off"):
                    value = default
            elif key == "fee_rate":
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = default
                if not 0 <= value <= 0.005:
                    value = default
            settings[key] = value
    return settings


def leverage_label(value) -> str:
    return "Auto (safe max)" if int(value) >= AUTO_LEVERAGE else f"max {int(value)}x"


def risk_dollars(settings: dict, equity: float) -> float:
    if settings["risk_mode"] == "pct":
        return max(0.0, equity) * settings["risk_pct"] / 100.0
    return settings["risk_usd"]


def liquidation_safe_leverage(stop_fraction: float, exchange_max: int) -> int:
    """Highest isolated leverage whose liquidation sits >= LIQ_BUFFER x the stop.

    Isolated liquidation distance ~= 1/L - maintenance, where Hyperliquid's
    maintenance margin is half the initial margin at the asset's max leverage.
    """
    maintenance = 1.0 / (2.0 * max(1, exchange_max))
    bound = 1.0 / (LIQ_BUFFER * stop_fraction + maintenance)
    return max(1, int(math.floor(bound)))


LEGACY_TP1_SKIP = "Price already reached target 1"
LEGACY_TP1_CANCEL = "Price reached target 1 before the entry filled"
SKIP_RULE = 2  # skip records written with the entry-history rule
RULES_DOWN_NOTICE = 600.0  # tell the user once BotRules has been unreadable this long


def entry_history(is_buy: bool, entry: float, stop: float, target1: float, bars) -> tuple[bool, str | None]:
    """Replay price bars since a limit signal was written, like the Shadow Book does.

    bars: [(t_ms, high, low), …] oldest first. Returns (touched, outcome):
    touched = the entry price traded; outcome = "stop" / "target" when, from the
    touching bar on, the stop or target 1 traded too (same bar: stop first), i.e.
    the Shadow Book trade has already played out and the sheet just has not been
    updated yet (it updates 3× a day).
    """
    touched = False
    for _t, high, low in bars:
        if not touched and (low <= entry if is_buy else high >= entry):
            touched = True
        if touched:
            if low <= stop if is_buy else high >= stop:
                return True, "stop"
            if high >= target1 if is_buy else low <= target1:
                return True, "target"
    return touched, None


def plan_entry(
    signal: dict,
    settings: dict,
    asset: dict,
    coin: str,
    equity: float,
    available: float,
    mid: float | None,
    *,
    entry_untouched: bool = False,
) -> dict:
    """Pure sizing and leverage plan. Raises Skip with a readable reason.

    entry_untouched: price history shows the limit price has not traded since the
    signal was written, so price sitting beyond target 1 does not mean the move
    happened — the resting limit simply waits, exactly as the Shadow Book does.
    """
    side = signal.get("side")
    if side not in ("Buy", "Sell"):
        raise Skip("Unknown direction")
    long = side == "Buy"
    entry = float(signal["limit"])
    stop = float(signal["stop"])
    tp1 = float(signal["target1"])
    tp2 = float(signal["target2"])
    sign = 1 if long else -1
    if not (sign * (entry - stop) > 0 and sign * (tp1 - entry) > 0 and sign * (tp2 - tp1) >= 0):
        raise Skip("Signal levels are not in a valid order")
    if mid is None or not math.isfinite(mid) or mid <= 0:
        raise Skip("No Hyperliquid price for this coin", retry=True)
    if abs(mid / entry - 1) > PRICE_SANITY:
        raise Skip(f"Hyperliquid price {mid:g} is more than {PRICE_SANITY:.0%} from the signal entry")
    if sign * (mid - stop) <= 0:
        raise Skip("Price is already through the stop")
    if sign * (mid - tp1) >= 0 and not entry_untouched:
        raise Skip(LEGACY_TP1_SKIP)
    risk = risk_dollars(settings, equity)
    if risk <= 0:
        raise Skip("Risk amount is zero (check equity or risk setting)", retry=True)
    distance = abs(entry - stop)
    fees = settings["fee_rate"] * (entry + stop)
    szd = asset["sz_decimals"]
    size = round_size(risk / (distance + fees), szd)
    if size <= 0:
        raise Skip("Position size rounds to zero at this risk")
    notional = size * entry
    if size * min(entry, stop) < MIN_NOTIONAL_USD * 1.05:
        raise Skip(
            f"Order value ${notional:.2f} is too small for Hyperliquid's ${MIN_NOTIONAL_USD:.0f} minimum "
            "(raise the risk per trade)"
        )
    stop_fraction = distance / entry
    exchange_max = max(1, int(asset["max_leverage"]))
    wanted = int(settings["symbol_leverage"].get(coin, settings["max_leverage"]))
    safe = liquidation_safe_leverage(stop_fraction, exchange_max)
    leverage = max(1, min(wanted, exchange_max, safe))
    margin = notional / leverage
    if margin > available * 0.95:
        raise Skip(
            f"Not enough free margin: needs ${margin:,.2f} at {leverage}x, ${available:,.2f} available",
            retry=True,
            key="margin",
        )
    lots = int(round(size / size_step(szd)))
    share = float(signal.get("tp1_share") or 50.0)
    tp1_lots = min(lots - 1, max(1, math.ceil(lots * share / 100.0))) if lots > 1 else 0
    tp1_size = round_size(tp1_lots * size_step(szd), szd)
    if tp1_size * tp1 < MIN_NOTIONAL_USD * 1.05 or (size - tp1_size) * tp2 < MIN_NOTIONAL_USD * 1.05:
        tp1_size = 0.0  # too small to split; target 2 takes it all, stop still moves at target 1
    return {
        "coin": coin,
        "side": side,
        "is_buy": long,
        "entry": round_price(entry, szd),
        "stop": round_price(stop, szd),
        "target1": round_price(tp1, szd),
        "target2": round_price(tp2, szd),
        "size": size,
        "tp1_size": tp1_size,
        "sz_decimals": szd,
        "notional": notional,
        "risk_usd": size * (distance + fees),
        "leverage": leverage,
        "leverage_wanted": wanted,
        "leverage_capped_by": (
            "liquidation safety" if leverage == safe and safe < min(wanted, exchange_max)
            else "exchange maximum" if leverage == exchange_max and exchange_max < wanted
            else None
        ),
        "margin": margin,
    }


def _role(trade: dict, role: str) -> str:
    """Client-order-ID role; a re-placed trade (attempt 2+) gets fresh IDs."""
    attempt = int(trade.get("attempt") or 1)
    return role if attempt <= 1 else f"{role}#{attempt}"


def _tag(trade: dict) -> str:
    """Event-key suffix so a re-placed trade's messages are not de-duplicated away."""
    attempt = int(trade.get("attempt") or 1)
    return "" if attempt <= 1 else f":{attempt}"


def _stop_order(trade: dict, size: float, price: float, version: int) -> dict:
    long = trade["is_buy"]
    szd = trade["sz_decimals"]
    limit = price * (1 - STOP_SLIPPAGE) if long else price * (1 + STOP_SLIPPAGE)
    return {
        "coin": trade["coin"],
        "is_buy": not long,
        "size": round_size(size, szd),
        "limit_px": round_price(limit, szd),
        "trigger_px": round_price(price, szd),
        "kind": "sl",
        "reduce_only": True,
        "cloid": cloid_for(trade["id"], _role(trade, f"sl{version}")),
    }


def _target_order(trade: dict, size: float, price: float, role: str) -> dict:
    """A target rests on the book as a reduce-only limit (GTC) at the target price.

    Until 25 Nov 2026 targets were trigger orders: Hyperliquid fired them on the mark
    price and then sent a market order, so a target filled late, below the target
    (slippage plus the taker fee) or not at all when the traded price touched it and
    the mark did not. Resting at the price, a target fills at the target or better,
    as a maker, the moment the market trades there. Placed when the market is already
    beyond it, it fills at once.
    """
    szd = trade["sz_decimals"]
    return {
        "coin": trade["coin"],
        "is_buy": not trade["is_buy"],
        "size": round_size(size, szd),
        "limit_px": round_price(price, szd),
        "kind": "limit",
        "tif": "Gtc",
        "reduce_only": True,
        "cloid": cloid_for(trade["id"], _role(trade, role)),
    }


def _lots(sz_decimals: int, size: float, *minus: float) -> float:
    """size minus the others, exact to the asset's lot. Plain float subtraction
    (0.3 - 0.1 = 0.19999999999999998) rounded down would come out a lot short."""
    step = Decimal(1).scaleb(-int(sz_decimals))
    total = Decimal(repr(float(size))) - sum((Decimal(repr(float(m))) for m in minus), Decimal(0))
    lots = (total / step).to_integral_value(rounding=ROUND_HALF_UP)
    return float(max(lots, Decimal(0)) * step)


def short_id(trade_id: str) -> str:
    import hashlib

    return hashlib.sha256(trade_id.encode()).hexdigest()[:6].upper()


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


class Desk:
    """Owns the live Hyperliquid book. One instance per leader process."""

    def __init__(
        self,
        store,
        client,
        *,
        network: str = "mainnet",
        clock=time.time,
        source=None,
        scanner=None,
        engine_books: bool = True,
        announce: bool = True,
    ):
        self.store = store
        self.client = client
        self.source = source
        self.scanner = scanner  # ScannerSource: the Railway-run Opportunity Scanner
        self.network = network
        self.clock = clock
        # False = desk-only deployment: the Railway engine is off, so the only
        # signal source is the Shadow Book whatever the stored setting says.
        self.engine_books = engine_books
        self.announce = announce
        self.lock = asyncio.Lock()
        self.assets: dict = {}
        self.assets_at = 0.0
        self.snapshot: dict = {"status": "starting" if client else "no_keys"}
        self.announced = False
        self._online_sent = False
        self.last_error: dict | None = None
        self.error_count = 0  # failed Hyperliquid snapshots since this process started
        self._sl_failures: dict = {}
        self._deferred_notified: set = set()
        self._unmanaged_seen: set = set()  # unmanaged-position notices already sent
        self._be_retry: dict = {}  # trade id -> next stop-to-entry retry after target 1
        self._tp1_lag: dict = {}  # trade id -> when the Book took target 1 with ours still resting
        self._closing: dict = {}  # trade id -> when its position was first seen gone
        self._closing_next: dict = {}  # trade id -> next fill-history read
        self._reconciled = False  # recent results re-checked once per process
        self._shadow_closed: dict = {}  # trade id -> when the Sheet first said CLOSED
        self._history_warned: dict = {}  # coin -> last "price history unavailable" log
        self._rules_down_since: float | None = None  # BotRules unreadable since (this process)

    @property
    def configured(self) -> bool:
        return self.client is not None

    # ------------------------------------------------------------------ helpers
    def effective(self, raw) -> dict:
        settings = normalize_settings(raw)
        if not self.engine_books and settings["book"] not in DESK_ONLY_BOOKS:
            settings["book"] = "shadow_book"
        if settings["book"] == "scanner" and self.scanner is None:
            settings["book"] = "shadow_book"
        return settings

    async def settings(self) -> dict:
        state = await self.store.read()
        return self.effective(state.get("desk", {}).get("settings"))

    async def _migrate_settings(self, raw) -> bool:
        """One-time: the 10x leverage default became Auto (liquidation-safe max)."""
        if not isinstance(raw, dict) or not raw:
            return False
        try:
            version = int(raw.get("version") or 1)
        except (TypeError, ValueError):
            version = 1
        if version >= 2:
            return False

        def write(tx):
            stored = desk_state(tx.state)["settings"]
            if stored.get("max_leverage") in (10, 10.0):
                stored["max_leverage"] = AUTO_LEVERAGE
            stored["version"] = 2

        await self.store.update(write)
        return True

    async def _save(self, trade_id: str, changes: dict | None = None, event: tuple | None = None, new: dict | None = None):
        def write(tx):
            desk = desk_state(tx.state)
            if new is not None:
                desk["trades"][trade_id] = new
            elif changes:
                desk["trades"].setdefault(trade_id, {}).update(changes)
            if event:
                key, payload, text = event
                tx.event(key, "desk", payload, text)

        await self.store.update(write)

    async def _notify(self, key: str, text: str, payload: dict | None = None):
        def write(tx):
            tx.event(key, "desk", payload or {}, text)

        await self.store.update(write)

    async def _refresh_assets(self, force=False):
        if force or not self.assets or self.clock() - self.assets_at > 3600:
            self.assets = await self.client.assets()
            self.assets_at = self.clock()

    # --------------------------------------------------------------------- tick
    async def tick(self):
        if not self.client:
            self.snapshot = {"status": "no_keys", "at": self.clock()}
            return
        await self.store.assert_leader()
        async with self.lock:
            try:
                await self._refresh_assets()
                account = await self.client.account()
                orders = await self.client.open_orders()
                mids = await self.client.mids()
            except HLError as exc:
                # Shown on /status. Stops and targets keep working on the exchange
                # meanwhile; the next tick retries.
                self.last_error = {"at": self.clock(), "text": str(exc)}
                self.error_count += 1
                raise
            state = await self.store.read()
            if await self._migrate_settings(state.get("desk", {}).get("settings")):
                state = await self.store.read()
            desk = desk_state(state)
            settings = self.effective(desk.get("settings"))
            if self.source is not None and settings["book"] == "shadow_book":
                await self.source.refresh()
                await self._watch_rules(desk, settings)
            if self.scanner is not None and settings["book"] == "scanner":
                await self.scanner.refresh()
            self.snapshot = {
                "status": "live",
                "at": self.clock(),
                "equity": account["equity"],
                "available": account["available"],
                "margin_used": account["margin_used"],
                "mode": account.get("mode"),
                "positions": account["positions"],
                "orders": orders,
                "mids": mids,
            }
            if not self.announced:
                self.announced = True
            if self.announce and not self._online_sent:
                self._online_sent = True
                await self._notify(
                    f"desk:online:{int(self.clock() // 60)}",
                    "🏦 Apex Desk online · Hyperliquid LIVE\n"
                    f"Account {self.client.address[:6]}…{self.client.address[-4:]} · equity ${account['equity']:,.2f}\n"
                    f"Signals: {BOOKS[settings['book']]} · {escape(self.source_status(settings))}\n"
                    f"Risk {self._risk_label(settings)} · leverage {leverage_label(settings['max_leverage'])} · "
                    f"{'⏸ paused' if settings['paused'] else '▶️ taking signals'}\n"
                    + (
                        f"Markets: crypto + {', '.join(d for d in getattr(self.client, 'dexs', ()) if d)} "
                        f"(shared collateral {getattr(self.client, 'dex_abstraction', None) or 'n/a'})\n"
                        if len(getattr(self.client, "dexs", ())) > 1
                        else ""
                    )
                    + "Open /dashboard for controls.",
                )
            for trade in list(desk["trades"].values()):
                if trade.get("status") in ACTIVE:
                    try:
                        await self._manage(trade, state, account, orders, mids)
                    except Exception as exc:  # noqa: BLE001 - one trade must not block others
                        LOG.warning("manage %s failed: %s", trade.get("coin"), type(exc).__name__)
                        await self._notify(
                            f"desk:{trade['id']}:fault:{int(self.clock() // 1800)}",
                            f"⚠️ {escape(str(trade.get('coin')))} management retrying ({escape(str(exc)) if isinstance(exc, HLError) else type(exc).__name__}). "
                            "The exchange stop-loss stays in place.",
                        )
            if not self._reconciled:
                try:
                    await self._reconcile_closed(desk)
                    self._reconciled = True
                except HLError as exc:  # fill history unreadable: try again next tick
                    LOG.warning("Result re-check deferred: %s", exc)
            if not settings["paused"]:
                await self._intake(state, settings, account, orders, mids)
            await self._cleanup_orphans(state, orders, account)
            await self._watch_unmanaged(state, account, orders)
            if len(desk["trades"]) > 1200:
                await self._prune()

    async def _prune(self, keep: int = 1000):
        def write(tx):
            trades = desk_state(tx.state)["trades"]
            done = sorted(
                (t for t in trades.values() if t.get("status") not in ACTIVE),
                key=lambda t: t.get("closed_at") or t.get("created_at") or 0,
            )
            for t in done[: max(0, len(trades) - keep)]:
                trades.pop(t["id"], None)

        await self.store.update(write)

    def source_status(self, settings=None) -> str:
        if settings and settings.get("book") == "scanner":
            scan = self.scanner
            if scan is None:
                return "Opportunity Scanner not running"
            if scan.ok:
                last = scan.last_scan or {}
                return f"Opportunity Scanner OK ({last.get('liquid', 0)} liquid markets, {last.get('setups', 0)} setups)"
            return f"Opportunity Scanner: {scan.error or 'starting'}"
        if settings and settings.get("book") != "shadow_book":
            return "engine connected"
        if self.source is None or not self.source.configured:
            return "Shadow Book NOT connected (add APEX_SHADOW_BOOK_CSV_URL or a sheet ID + Google key)"
        if self.source.ok:
            return f"Shadow Book read OK ({len(self.source.signals)} rows)"
        return f"Shadow Book unavailable: {self.source.error or 'waiting for first read'}"

    def _shadow(self, state, shadow_id) -> dict:
        if str(shadow_id).startswith("scanner:"):
            # Scanner trades are managed by the exchange orders alone (stop, target 1
            # with stop to entry, target 2): the scanner never closes or moves them.
            return {}
        if str(shadow_id).startswith("shadowbook:"):
            if self.source is None or not self.source.ok:
                return {}
            return self.source.signals.get(shadow_id, {})
        return state.get("trades", {}).get(shadow_id, {})

    def _risk_label(self, settings):
        if settings["risk_mode"] == "pct":
            return f"{settings['risk_pct']:g}% of equity"
        return f"${settings['risk_usd']:,.2f} per trade"

    # -------------------------------------------------------------------- rules
    def rules_ready(self) -> bool:
        """BotRules read this cycle with at least one rule row. Otherwise nothing new is placed."""
        source = self.source
        return bool(source is not None and getattr(source, "rules_ok", False) and getattr(source, "rules", None))

    def rules_key(self) -> str:
        source = self.source
        version = str(getattr(source, "rules_version", "") or "")
        if version:
            return version
        # No "Rules version" filled in: fall back to the active list itself.
        return "unversioned:" + ",".join(sorted(active_rule_names(getattr(source, "rules", ()))))

    async def _watch_rules(self, desk: dict, settings: dict):
        """Telegram when the rules version changes (or BotRules stays unreadable).
        Silent while the rule check is off: the tab then decides nothing."""
        from .desk_panel import rules_down_text, rules_text

        now = self.clock()
        if not settings.get("rules_gate"):
            self._rules_down_since = None
            return
        if not self.rules_ready():
            if self._rules_down_since is None:
                self._rules_down_since = now
            elif now - self._rules_down_since >= RULES_DOWN_NOTICE:
                error = getattr(self.source, "rules_error", "") or "unreadable"
                await self._notify(f"desk:rules:down:{int(self._rules_down_since)}", rules_down_text(error))
            return
        self._rules_down_since = None
        key = self.rules_key()
        if desk.get("rules_seen") == key:
            return
        first = desk.get("rules_seen") is None
        text = rules_text(self.source.rules, getattr(self.source, "rules_version", ""), changed=not first)
        payload = {"version": key, "active": active_rule_names(self.source.rules)}

        def write(tx):
            desk_state(tx.state)["rules_seen"] = key
            tx.event(f"desk:rules:{short_id(key)}", "desk", payload, text)

        await self.store.update(write)
        desk["rules_seen"] = key

    def _rule_check(self, signal: dict):
        """Raise Skip (handled, not retried) unless an active BotRules row matches."""
        if not str(signal.get("id", "")).startswith("shadowbook:"):
            return None
        letter = signal.get("setup_letter") or ""
        rule = rule_for(getattr(self.source, "rules", ()), signal.get("side"), letter)
        if rule is None:
            side = "Long" if signal.get("side") == "Buy" else "Short"
            version = getattr(self.source, "rules_version", "") or "current"
            raise Skip(
                f"Setup {letter or '?'} {side} is not active in BotRules (rules {version}); "
                "the Shadow Desk keeps paper-trading it"
            )
        return rule

    # ------------------------------------------------------------------- intake
    @staticmethod
    def _open_to_intake(record) -> bool:
        """New signal, or one skipped by the old 'already past target 1' rule, which
        ignored whether the limit price had ever traded. Those get one re-check."""
        if record is None:
            return True
        if is_copy_skip(record):
            return True  # re-checked every tick: stays a copy only while its original is handled
        if record.get("rule"):
            return False
        return (record.get("status"), record.get("reason")) in (
            ("SKIPPED", LEGACY_TP1_SKIP),
            ("CANCELLED", LEGACY_TP1_CANCEL),
        )

    def _candidates(self, state: dict, settings: dict) -> list[dict]:
        now = self.clock()
        desk = desk_state(state)
        out = []
        if settings["book"] == "scanner":
            scan = self.scanner
            if scan is None:
                return []
            for signal in scan.signals.values():
                if (
                    signal["status"] == "PENDING"
                    and signal["id"] not in desk["trades"]
                    and signal["expires_at"] > now + 60
                ):
                    out.append(signal)
            out.sort(key=lambda t: (-(t.get("score") or 0), t.get("created_at", 0)))
            return out
        if settings["book"] == "shadow_book":
            if self.source is None or not self.source.ok:
                return []
            if settings.get("rules_gate") and not self.rules_ready():
                return []  # rule check on and BotRules unreadable or empty: place nothing new
            for signal in self.source.signals.values():
                if (
                    signal["status"] == "PENDING"
                    and signal.get("entry_type", "LIMIT") == "LIMIT"
                    and layer_wanted(settings["layer"], signal.get("layer"))
                    and self._open_to_intake(desk["trades"].get(signal["id"]))
                    and signal["expires_at"] > now + 60
                    and signal.get("created_at", 0) > now - 72 * 3600
                ):
                    out.append(signal)
            out.sort(key=lambda t: t.get("created_at", 0))
            return out
        for trade in state.get("trades", {}).values():
            if (
                trade.get("arm") == settings["book"]
                and trade.get("status") == "PENDING"
                and trade.get("entry_style", "confirmed") == "confirmed"
                and trade.get("id") not in desk["trades"]
                and float(trade.get("expires_at", 0)) > now + 60
            ):
                out.append(trade)
        out.sort(key=lambda t: t.get("created_at", 0))
        return out

    async def _intake(self, state, settings, account, orders, mids):
        desk = desk_state(state)
        active = [t for t in desk["trades"].values() if t.get("status") in ACTIVE]
        busy = {t["coin"] for t in active}
        today = _utc_day(self.clock())
        realized_today = sum(
            t.get("pnl", 0.0)
            for t in desk["trades"].values()
            if t.get("status") == "CLOSED" and _utc_day(t.get("closed_at", 0)) == today
        )
        # Rows already handled, by trade (placed, skipped or waiting), so a copy of one
        # (a BOOK twin of a SIGNAL row) is recorded as handled without a Telegram message.
        known = getattr(self.source, "signals", None) or {}
        handled: dict = {}
        for tid, record in desk["trades"].items():
            if is_copy_skip(record):
                continue  # only a row the desk really placed or skipped can make another a copy
            twin = known.get(tid)
            key = copy_key(twin, record.get("coin")) if twin else None
            if key:
                handled.setdefault(key, (tid, twin.get("created_at") or 0))
        for signal in self._candidates(state, settings):
            trade_id = signal["id"]
            direct = signal.get("coin")
            if direct and direct in self.assets and not self.assets[direct].get("delisted"):
                coin = direct
            else:
                coin = map_coin(signal.get("symbol", ""), self.assets)
            key = copy_key(signal, coin) if trade_id.startswith("shadowbook:") else None
            first = handled.get(key) if key else None
            if first and first[0] != trade_id and abs((signal.get("created_at") or 0) - first[1]) <= COPY_WINDOW:
                original = first[0].split(":", 1)[-1]
                reason = f"{COPY_REASON}{original} (its twin in the other layer)"
                if (desk["trades"].get(trade_id) or {}).get("reason") != reason:
                    await self._skip(signal, coin, Skip(reason), notify=False)
                continue
            if key and not first:
                handled[key] = (trade_id, signal.get("created_at") or 0)
            try:
                if settings.get("rules_gate"):
                    self._rule_check(signal)
                if coin is None:
                    raise Skip(f"{signal.get('symbol')} is not listed on Hyperliquid")
                if coin in settings["blocked"]:
                    raise Skip(f"{coin} is on your blocklist")
                long = signal.get("side") == "Buy"
                if settings["direction"] == "long" and not long:
                    raise Skip("Shorts are switched off")
                if settings["direction"] == "short" and long:
                    raise Skip("Longs are switched off")
                if coin in busy or coin in account["positions"]:
                    raise Skip(f"Already have a position or order on {coin}")
                if len(active) >= settings["max_positions"]:
                    raise Skip(f"Max open positions reached ({settings['max_positions']})", retry=True)
                if settings["daily_loss_usd"] > 0 and realized_today <= -settings["daily_loss_usd"]:
                    raise Skip(
                        f"Daily loss stop hit (${-realized_today:,.2f} lost today, limit ${settings['daily_loss_usd']:,.0f})",
                        retry=True,
                    )
                asset = self.assets[coin]
                untouched = False
                if str(trade_id).startswith("shadowbook:") and signal.get("created_at"):
                    try:
                        bars = await self.client.candles(
                            coin, "5m", int(float(signal["created_at"]) * 1000) - 300_000, int(self.clock() * 1000)
                        )
                    except HLError as exc:
                        # Retried every tick; one log line a minute is enough
                        # (13 Nov: 70 identical lines in 6 minutes of HTTP 500s).
                        if self.clock() - self._history_warned.get(coin, 0.0) >= HISTORY_WARN_EVERY:
                            self._history_warned[coin] = self.clock()
                            LOG.warning("Price history for %s unavailable (%s); retrying every tick", coin, exc)
                        continue
                    touched, outcome = entry_history(
                        long, float(signal["limit"]), float(signal["stop"]), float(signal["target1"]), bars
                    )
                    if outcome:
                        raise Skip(
                            f"Already played out on Hyperliquid: entry {float(signal['limit']):g} traded, then "
                            + ("the stop" if outcome == "stop" else "target 1")
                            + " (the Shadow Book updates at its next shift)"
                        )
                    untouched = not touched
                plan = plan_entry(
                    signal,
                    settings,
                    asset,
                    coin,
                    account["equity"],
                    account["available"],
                    mids.get(coin),
                    entry_untouched=untouched,
                )
            except Skip as skip:
                await self._skip(signal, coin, skip, notify=settings.get("notify_skips", True))
                continue
            prior = desk["trades"].get(trade_id)
            trade = await self._open(signal, plan, settings, attempt=int((prior or {}).get("attempt") or 1) + 1 if prior else 1)
            if trade and trade.get("status") in ACTIVE:
                active.append(trade)
                busy.add(coin)
                account["available"] -= plan["margin"]

    async def _skip(self, signal, coin, skip: Skip, notify: bool = True):
        from .desk_panel import skip_text, waiting_text

        trade_id = signal["id"]
        if skip.retry:
            # Once per signal and condition: free margin moves every tick, so the
            # reason text alone would page the chat every few seconds.
            marker = (trade_id, skip.key)
            if marker in self._deferred_notified:
                return
            self._deferred_notified.add(marker)
            await self._notify(f"desk:{trade_id}:defer:{short_id(skip.key)}", waiting_text(signal, coin, skip.reason))
            return
        text = skip_text(signal, coin, skip.reason)
        record = {
            "id": trade_id,
            "shadow_id": trade_id,
            "symbol": signal.get("symbol"),
            "coin": coin,
            "side": signal.get("side"),
            "status": "SKIPPED",
            "reason": skip.reason,
            "rule": SKIP_RULE,
            "created_at": self.clock(),
            "closed_at": self.clock(),
        }
        await self._save(
            trade_id,
            new=record,
            event=(
                f"desk:{trade_id}:skip{SKIP_RULE}",
                {"id": trade_id, "reason": skip.reason},
                text if notify else None,
            ),
        )

    async def _open(self, signal, plan, settings, attempt: int = 1):
        from .desk_panel import signal_card

        trade_id = signal["id"]
        tag = "" if attempt <= 1 else f":{attempt}"
        trade = {
            "id": trade_id,
            "attempt": attempt,
            "rule": SKIP_RULE,
            "shadow_id": trade_id,
            "symbol": signal.get("symbol"),
            "setup": signal.get("setup"),
            "setup_text": signal.get("setup_text"),
            "source_id": signal.get("source_id"),
            "layer": signal.get("layer"),
            "coin": plan["coin"],
            "side": plan["side"],
            "is_buy": plan["is_buy"],
            "status": "PLACING",
            "created_at": self.clock(),
            "expires_at": float(signal["expires_at"]),
            "entry": plan["entry"],
            "stop": plan["stop"],
            "original_stop": plan["stop"],
            "target1": plan["target1"],
            "target2": plan["target2"],
            "size": plan["size"],
            "tp1_size": plan["tp1_size"],
            "sz_decimals": plan["sz_decimals"],
            "risk_usd": plan["risk_usd"],
            "notional": plan["notional"],
            "leverage": plan["leverage"],
            "leverage_note": plan["leverage_capped_by"],
            "margin": plan["margin"],
            "entry_cloid": cloid_for(trade_id, "entry" if attempt <= 1 else f"entry#{attempt}"),
            "entry_oid": None,
            "sl_oid": None,
            "sl_version": 0,
            "tp1_oid": None,
            "tp2_oid": None,
            "tp1_done": False,
            "filled": 0.0,
            "avg_entry": None,
            "close_reason": None,
            "notes": [],
        }
        # The stop rides on the entry order itself: Hyperliquid places it the
        # moment the entry is completely filled, even if this process or the
        # connection is down at that moment. Partial fills are covered by
        # _ensure_stop as before (the attached stop waits for the full fill).
        attached = _stop_order(trade, plan["size"], plan["stop"], 1)
        trade["sl_attached"] = attached["cloid"]
        trade["sl_version"] = 1
        await self._save(trade_id, new=trade)
        entry_order = {
            "coin": plan["coin"],
            "is_buy": plan["is_buy"],
            "size": plan["size"],
            "limit_px": plan["entry"],
            "kind": "limit",
            "tif": "Gtc",
            "reduce_only": False,
            "cloid": trade["entry_cloid"],
        }
        try:
            await self.client.set_leverage(plan["coin"], plan["leverage"], isolated=True)
            try:
                statuses = await self.client.place([entry_order, attached], grouping="normalTpsl")
            except HLError as exc:
                if not str(exc).startswith("Exchange rejected the request"):
                    raise
                # The exchange refused the pair as a whole, so nothing was placed:
                # fall back to the entry alone; the stop then follows the fill.
                LOG.warning("Entry with attached stop refused (%s); placing the entry alone", exc)
                statuses = await self.client.place([entry_order])
                statuses = statuses[:1] + [{"ok": False, "error": "not attached"}]
        except HLError as exc:
            await self._save(
                trade_id,
                {"status": "ERROR", "reason": str(exc), "closed_at": self.clock()},
                (f"desk:{trade_id}:error{tag}", {"id": trade_id}, f"⚠️ {escape(plan['coin'])} order not placed: {escape(str(exc))}"),
            )
            return None
        status = statuses[0] if statuses else {"ok": False, "error": "No response"}
        if not status["ok"]:
            await self._save(
                trade_id,
                {"status": "ERROR", "reason": status["error"], "closed_at": self.clock()},
                (f"desk:{trade_id}:error{tag}", {"id": trade_id}, f"⚠️ {escape(plan['coin'])} order rejected: {escape(str(status['error']))}"),
            )
            return None
        changes = {"status": "ORDERED", "entry_oid": status["oid"], "placed_at": self.clock()}
        if len(statuses) < 2 or not statuses[1].get("ok"):
            changes["sl_attached"] = None  # no attached stop: _ensure_stop places one on the fill
        trade.update(changes)
        await self._save(
            trade_id, changes, (f"desk:{trade_id}:placed{tag}", {"id": trade_id, "plan": plan}, signal_card(trade, signal))
        )
        return trade

    # ------------------------------------------------------------------- manage
    async def _manage(self, trade, state, account, orders, mids):
        coin = trade["coin"]
        pos = account["positions"].get(coin)
        sign = 1 if trade["is_buy"] else -1
        held = abs(pos["size"]) if pos and pos["size"] * sign > 0 else 0.0
        open_oids = {o["oid"] for o in orders if o.get("coin") == coin}
        shadow = self._shadow(state, trade["shadow_id"])
        if trade["status"] == "PLACING":
            await self._resolve_placing(trade, held)
            return
        if trade["status"] == "ORDERED":
            await self._manage_ordered(trade, held, pos, open_oids, orders, shadow, mids.get(coin))
            return
        await self._manage_open(trade, held, pos, open_oids, orders, shadow, mids.get(coin))

    async def _resolve_placing(self, trade, held):
        # Crashed between saving and the exchange answer: ask by client order ID.
        try:
            result = await self.client.order_status(trade["entry_cloid"])
        except HLError:
            return
        order = result.get("order", {}).get("order") if isinstance(result, dict) else None
        if order and order.get("oid"):
            await self._save(trade["id"], {"status": "ORDERED", "entry_oid": order["oid"]})
        elif held > 0:
            await self._save(trade["id"], {"status": "ORDERED"})
        else:
            await self._save(
                trade["id"],
                {"status": "CANCELLED", "reason": "Order was never accepted", "closed_at": self.clock()},
            )

    async def _manage_ordered(self, trade, held, pos, open_oids, orders, shadow, mid):
        from .desk_panel import fill_text, cancel_text

        tid = trade["id"]
        if held > 0:
            await self._ensure_stop(trade, held, orders, mid)
        entry_open = trade.get("entry_oid") in open_oids
        sign = 1 if trade["is_buy"] else -1
        sheet_done = shadow.get("status") in ("EXPIRED", "CLOSED")
        if not sheet_done:
            self._shadow_closed.pop(tid, None)
        reason = None
        if self.clock() >= trade["expires_at"]:
            reason = "Entry window expired"
        elif sheet_done and self._sheet_confirmed(tid):
            reason = (
                "The Shadow Book closed this signal before the entry filled"
                if str(tid).startswith("shadowbook:")
                else "The engine closed this signal before the entry filled"
            )
        elif mid is not None and sign * (mid - trade["stop"]) <= 0:
            reason = "Price went through the stop before the entry filled"
        elif (
            mid is not None
            and held == 0
            and sign * (mid - trade["target1"]) >= 0
            and not str(tid).startswith("shadowbook:")
        ):
            # Engine signals only. A Shadow Book limit stays valid until its entry
            # trades or the sheet expires/closes it — price beyond target 1 with the
            # entry untouched is exactly a resting limit waiting for its pullback.
            reason = LEGACY_TP1_CANCEL
        if entry_open and reason:
            await self.client.cancel(trade["coin"], trade["entry_oid"])
            entry_open = False
        if entry_open:
            return
        if held <= 0 and trade.get("entry_cloid"):
            # The entry left the book and no position shows. An entry that filled
            # between this tick's position read and its order read looks exactly
            # like that: 21 Nov ETH was recorded as cancelled, its stop was then
            # removed as an orphan and the short ran 39 h with no stop. Ask the
            # exchange what happened to the entry before deciding anything.
            outcome = await self._entry_outcome(trade)
            if outcome is None:
                return  # could not tell: the next tick decides
            if outcome == "filled":
                fresh = await self.client.account()
                pos = fresh["positions"].get(trade["coin"])
                held = abs(pos["size"]) if pos and pos["size"] * sign > 0 else 0.0
                if held > 0:
                    return  # the next tick sees the position and the orders together
                # Filled and already closed again (its stop fired at once): settle it.
                changes = {"status": "OPEN", "filled": trade["size"], "avg_entry": trade["entry"], "opened_at": self.clock()}
                trade.update(changes)
                await self._save(tid, changes)
                return
        if held > 0:
            changes = {
                "status": "OPEN",
                "filled": held,
                "avg_entry": pos.get("entry_px") or trade["entry"],
                "opened_at": self.clock(),
            }
            trade.update(changes)
            await self._save(tid, changes)
            await self._ensure_targets(trade, held, orders)
            await self._notify(f"desk:{tid}:filled{_tag(trade)}", fill_text(trade, held, pos), {"id": tid})
        else:
            await self._save(
                tid,
                {"status": "CANCELLED", "reason": reason or "Entry order no longer on the book", "closed_at": self.clock()},
                (f"desk:{tid}:cancelled{_tag(trade)}", {"id": tid}, cancel_text(trade, reason or "Entry order no longer on the book")),
            )

    async def _entry_outcome(self, trade):
        """What the exchange says became of an entry no longer on the book:
        "filled", "gone" (cancelled, rejected, never known) or None (can't tell)."""
        try:
            result = await self.client.order_status(trade["entry_cloid"])
        except HLError:
            return None
        if not isinstance(result, dict):
            return None
        if result.get("status") == "unknownOid":
            return "gone"
        if result.get("status") != "order":
            return None
        status = str((result.get("order") or {}).get("status") or "")
        if status == "filled":
            return "filled"
        if status in ("open", "triggered", ""):
            return None
        return "gone"

    @staticmethod
    def _tp1_split(trade, held) -> float:
        """Size of a target-1 order still to be placed, else 0. Only before any of the
        position is sold, only while no target 1 has been on the book (one that was
        and is gone may have filled between this tick's position and order reads:
        putting it back would sell target 2's share), and only if both parts stay
        above the exchange minimum."""
        size = trade.get("tp1_size") or 0.0
        if not size or trade.get("tp1_done") or trade.get("tp1_oid") or size >= held:
            return 0.0
        if held < (trade.get("filled") or held) - size_step(trade["sz_decimals"]) / 2:
            return 0.0
        floor = MIN_NOTIONAL_USD * 1.05
        if size * trade["target1"] < floor or (held - size) * trade["target2"] < floor:
            return 0.0
        return size

    async def _ensure_targets(self, trade, held, orders):
        """Invariant: resting targets cover the position exactly once - target 1 its
        share while that is still to come, target 2 the rest. Resting reduce-only
        orders never add up past the position, so the exchange has nothing to trim,
        and target 2 grows back to the whole position if target 1 leaves unfilled."""
        if trade.get("close_reason"):
            return  # being closed at market: no targets wanted
        szd = trade["sz_decimals"]
        mine = {o.get("oid"): o for o in orders if o.get("coin") == trade["coin"]}
        tp1_order = mine.get(trade.get("tp1_oid")) if trade.get("tp1_oid") else None
        tp2_order = mine.get(trade.get("tp2_oid")) if trade.get("tp2_oid") else None
        new1 = 0.0 if tp1_order else self._tp1_split(trade, held)
        want2 = _lots(szd, held, tp1_order["size"] if tp1_order else 0.0, new1)
        fix2 = want2 > 0 and (tp2_order is None or abs(tp2_order["size"] - want2) > size_step(szd) / 2)
        changes = {}
        if not tp1_order and not new1 and trade.get("tp1_size") and not trade.get("tp1_oid") and not trade.get("tp1_done"):
            changes["tp1_size"] = 0.0  # too small to split: target 2 takes it all, the stop still moves at target 1
        roles, batch = [], []
        if new1:
            version = trade.get("tp1_version", 0) + 1
            roles.append("tp1_oid")
            batch.append(_target_order(trade, new1, trade["target1"], "tp1" if version == 1 else f"tp1v{version}"))
            changes["tp1_version"] = version
        if fix2:
            if tp2_order:
                # Cancel first: two target-2 orders resting at once would add up past
                # the position. A target already filled or gone refuses the cancel.
                try:
                    gone = await self.client.cancel(trade["coin"], tp2_order["oid"])
                except HLError:
                    gone = False
                if not gone:
                    fix2 = False
            if fix2:
                version = trade.get("tp2_version", 0) + 1
                roles.append("tp2_oid")
                batch.append(_target_order(trade, want2, trade["target2"], f"tp2v{version}"))
                changes["tp2_version"] = version
                changes["tp2_oid"] = None
        errors = []
        if batch:
            try:
                statuses = await self.client.place(batch)
            except HLError as exc:
                statuses = [{"ok": False, "error": str(exc), "oid": None}] * len(batch)
            for role, status in zip(roles, statuses):
                if status["ok"]:
                    changes[role] = status["oid"]
                else:
                    errors.append(status.get("error") or "rejected")
        if changes:
            trade.update(changes)
            await self._save(trade["id"], changes)
        if errors:
            await self._notify(
                f"desk:{trade['id']}:tp-error:{int(self.clock() // 900)}",
                f"⚠️ {escape(trade['coin'])} target order not placed ({escape(str(errors[0]))}). The stop-loss stays active; retrying.",
            )

    async def _match_book_tp1(self, trade, held, orders, shadow, mid):
        """The Shadow Book took target 1 but the resting order there has not filled:
        the price touched the target without trading through our place in the queue,
        or turned before it. Once the Book has said so for SHADOW_CLOSE_CONFIRM s the
        target-1 share is sold at market, so the account matches the Book - as the
        desk already does with the Book's stops and closes."""
        from .desk_panel import money, px

        tid = trade["id"]
        order = next((o for o in orders if trade.get("tp1_oid") and o.get("oid") == trade["tp1_oid"]), None)
        if not order or order.get("is_trigger") or not shadow.get("tp1_done"):
            self._tp1_lag.pop(tid, None)
            return
        now = self.clock()
        first = self._tp1_lag.setdefault(tid, now)
        if now - first < SHADOW_CLOSE_CONFIRM:
            return
        try:
            if not await self.client.cancel(trade["coin"], order["oid"]):
                return  # filled or gone meanwhile: the next tick sees which
            fresh = await self.client.account()
        except HLError:
            return
        self._tp1_lag.pop(tid, None)
        szd = trade["sz_decimals"]
        sign = 1 if trade["is_buy"] else -1
        pos = fresh["positions"].get(trade["coin"])
        now_held = abs(pos["size"]) if pos and pos["size"] * sign > 0 else 0.0
        sold = _lots(szd, trade.get("filled") or now_held, now_held)
        rest = min(_lots(szd, trade["tp1_size"], sold), now_held)
        if rest <= 0:
            return
        try:
            status = await self._market_reduce(trade, rest, "tp1m", mid)
        except HLError as exc:
            status = {"ok": False, "error": str(exc)}
        coin = escape(trade["coin"])
        if status and status.get("ok") and status.get("filled"):
            got = status["filled"]
            avg = status.get("avg_px") or mid or trade["target1"]
            pnl = sign * (avg - (trade.get("avg_entry") or trade["entry"])) * got
            changes = {"tp1_pnl": round((trade.get("tp1_pnl") or 0.0) + pnl, 2), "tp1_market_oid": status.get("oid")}
            trade.update(changes)
            await self._save(tid, changes)
            text = (
                f"🎯 {coin} target 1 — the Shadow Book took {px(trade['target1'])} but the resting order there "
                f"had not filled. Sold the target-1 share at market: {got:g} @ {px(avg)} ({money(pnl, signed=True)}). "
                "The rest keeps its stop and target 2."
            )
        else:
            text = (
                f"⚠️ {coin} target 1 — the Shadow Book took {px(trade['target1'])} but the resting order there had "
                f"not filled, and the market sale was refused ({escape(str((status or {}).get('error') or 'no price'))}). "
                "That share now goes to target 2 with the rest."
            )
        await self._notify(f"desk:{tid}:tp1-market{_tag(trade)}", text, {"id": tid})

    @staticmethod
    def _attached_stop(trade, orders):
        """The stop that rode on the entry order, once Hyperliquid has placed it."""
        cloid = str(trade.get("sl_attached") or "").lower()
        if not cloid:
            return None
        mine = [o for o in orders if o.get("coin") == trade["coin"]]
        found = next((o for o in mine if str(o.get("cloid") or "").lower() == cloid), None)
        if found:
            return found
        # Should the exchange not carry the client ID over to the placed stop:
        # the reduce-only stop at the original level, for the full entry size,
        # on the closing side, that is not one of this trade's known orders.
        known = {trade.get(k) for k in ("entry_oid", "sl_oid", "tp1_oid", "tp2_oid")}
        closing = "A" if trade["is_buy"] else "B"
        level = trade.get("original_stop") or trade["stop"]
        return next(
            (
                o for o in mine
                if o.get("is_trigger") and o.get("reduce_only") and o.get("side") == closing
                and o.get("oid") not in known and not o.get("cloid")
                and abs((o.get("trigger_px") or 0) - level) <= 1e-9 * max(1.0, abs(level))
                and abs((o.get("size") or 0) - trade["size"]) <= 1e-9 * max(1.0, trade["size"])
            ),
            None,
        )

    async def _ensure_stop(self, trade, held, orders, mid):
        """Invariant: a reduce-only stop covering the whole position is on the book."""
        current = next((o for o in orders if o.get("oid") == trade.get("sl_oid")), None)
        # Hyperliquid lists the attached stop as an open order from the start,
        # looking exactly like a live one, but it cannot fire until the entry is
        # COMPLETELY filled. While the entry order is still on the book (unfilled
        # or partly filled) it is ignored here and the filled part gets the
        # desk's own stop; it is taken over only once the entry has left the book.
        entry_resting = bool(trade.get("entry_oid")) and any(o.get("oid") == trade["entry_oid"] for o in orders)
        attached = None if entry_resting else self._attached_stop(trade, orders)
        if attached and attached.get("oid") != trade.get("sl_oid"):
            usable = attached["size"] + 1e-12 >= held and abs((attached.get("trigger_px") or 0) - trade["stop"]) <= 1e-9 * max(1.0, abs(trade["stop"]))
            if usable and not (current and current["size"] + 1e-12 >= held):
                # Adopt it: it becomes this trade's stop, so later moves replace it.
                changes = {"sl_oid": attached["oid"]}
                trade.update(changes)
                await self._save(trade["id"], changes)
                self._sl_failures.pop(trade["id"], None)
                if current:
                    await self.client.cancel(trade["coin"], current["oid"])
                return True
            # Surplus (our own stop already covers the position, or the stop has
            # since moved): keep exactly one stop on the book.
            changes = {"sl_attached": None}
            trade.update(changes)
            await self._save(trade["id"], changes)
            try:
                await self.client.cancel(trade["coin"], attached["oid"])
            except HLError:
                pass
        if current and current["size"] + 1e-12 >= held:
            self._sl_failures.pop(trade["id"], None)
            return True
        sign = 1 if trade["is_buy"] else -1
        if mid is not None and sign * (mid - trade["stop"]) <= 0:
            await self._close(trade, held, "Price is through the stop and no stop order was active")
            return False
        version = trade.get("sl_version", 0) + 1
        try:
            statuses = await self.client.place([_stop_order(trade, held, trade["stop"], version)])
            ok = statuses and statuses[0]["ok"]
        except HLError:
            ok = False
            statuses = []
        if not ok:
            failures = self._sl_failures.get(trade["id"], 0) + 1
            self._sl_failures[trade["id"]] = failures
            if failures >= 2:
                await self._close(trade, held, "Stop-loss could not be placed twice; closed for safety")
            return False
        self._sl_failures.pop(trade["id"], None)
        old = trade.get("sl_oid")
        changes = {"sl_oid": statuses[0]["oid"], "sl_version": version}
        trade.update(changes)
        await self._save(trade["id"], changes)
        if old and current:
            await self.client.cancel(trade["coin"], old)
        return True

    async def _move_stop(self, trade, held, new_stop, mid, why, tp1=None) -> str:
        """Tighten the stop. Returns "moved", "kept" (already as tight), "closing"
        (price is already beyond it) or "failed" (the exchange refused). tp1 = the
        target-1 sale this move follows, reported in the same message."""
        from .desk_panel import stop_text

        sign = 1 if trade["is_buy"] else -1
        new_stop = round_price(new_stop, trade["sz_decimals"])
        if sign * (new_stop - trade["stop"]) <= 0:
            return "kept"  # never loosen
        if mid is not None and sign * (mid - new_stop) <= 0:
            await self._close(trade, held, f"{why}: price already beyond the new stop")
            return "closing"
        version = trade.get("sl_version", 0) + 1
        statuses = await self.client.place([_stop_order(trade, held, new_stop, version)])
        if not statuses or not statuses[0]["ok"]:
            return "failed"
        old = trade.get("sl_oid")
        changes = {"sl_oid": statuses[0]["oid"], "sl_version": version, "stop": new_stop}
        previous = trade["stop"]
        trade.update(changes)
        await self._save(
            trade["id"],
            changes,
            (
                f"desk:{trade['id']}:stop:{new_stop}",
                {"id": trade["id"], "stop": new_stop},
                stop_text(trade, previous, new_stop, why, tp1=tp1),
            ),
        )
        if old:
            await self.client.cancel(trade["coin"], old)
        return "moved"

    async def _tp1_sale(self, trade, held) -> dict:
        """What the target-1 order sold: size, average price and net P&L. Falls back
        to an estimate at the target price if the fill history is not readable."""
        sold = max(0.0, (trade.get("filled") or 0.0) - held)
        start = int(float(trade.get("placed_at") or trade["created_at"]) * 1000) - 60000
        try:
            fills = [f for f in await self.client.fills_since(start) if f.get("oid") == trade.get("tp1_oid")]
        except HLError:
            fills = []
        size = sum(f["size"] for f in fills)
        if size > 0:
            return {
                "size": size,
                "px": sum(f["px"] * f["size"] for f in fills) / size,
                "pnl": sum(f["closed_pnl"] - f["fee"] for f in fills),
                "estimated": False,
            }
        sign = 1 if trade["is_buy"] else -1
        entry = trade.get("avg_entry") or trade["entry"]
        return {"size": sold, "px": trade["target1"], "pnl": sign * (trade["target1"] - entry) * sold, "estimated": True}

    async def _stop_to_entry(self, trade, held, mid, tp1=None):
        """After target 1 the stop goes to entry. Retried (at most every 30 s) until
        it is there: one refused or failed attempt must not leave the full stop."""
        from .desk_panel import tp1_text

        entry = round_price(trade.get("avg_entry") or trade["entry"], trade["sz_decimals"])
        sign = 1 if trade["is_buy"] else -1
        if tp1 is None and sign * (trade["stop"] - entry) >= 0:
            return
        now = self.clock()
        if tp1 is None and now < self._be_retry.get(trade["id"], 0):
            return
        self._be_retry[trade["id"]] = now + 30
        try:
            result = await self._move_stop(trade, held, entry, mid, "Target 1 hit — stop to entry", tp1=tp1)
        except HLError:
            result = "failed"
        if result == "moved":
            self._be_retry.pop(trade["id"], None)
        elif tp1 is not None:
            # The sale still gets its own message; the stop line says what happened.
            await self._notify(f"desk:{trade['id']}:tp1{_tag(trade)}", tp1_text(trade, tp1, result), {"id": trade["id"]})

    async def _manage_open(self, trade, held, pos, open_oids, orders, shadow, mid):
        tid = trade["id"]
        if held <= 0:
            await self._finalize(trade, open_oids, orders)
            return
        if not await self._ensure_stop(trade, held, orders, mid):
            return
        await self._ensure_targets(trade, held, orders)
        tp1_filled = (
            not trade.get("tp1_done")
            and (
                (trade.get("tp1_oid") and trade["tp1_oid"] not in open_oids and held < trade["filled"] - 1e-12)
                or shadow.get("tp1_done")
            )
        )
        if tp1_filled:
            ours = bool(trade.get("tp1_oid")) and trade["tp1_oid"] not in open_oids and held < trade["filled"] - 1e-12
            sale = await self._tp1_sale(trade, held) if ours else None
            changes = {"tp1_done": True, "filled_after_tp1": held}
            if sale:
                changes["tp1_pnl"] = round(sale["pnl"], 2)
            trade.update(changes)
            await self._save(tid, changes)
            await self._stop_to_entry(trade, held, mid, tp1=sale or {})
        elif trade.get("tp1_done"):
            await self._stop_to_entry(trade, held, mid)
        await self._match_book_tp1(trade, held, orders, shadow, mid)
        shadow_stop = shadow.get("stop")
        if isinstance(shadow_stop, (int, float)) and trade.get("tp1_done"):
            sign = 1 if trade["is_buy"] else -1
            if sign * (shadow_stop - trade["stop"]) > 0:
                await self._move_stop(trade, held, shadow_stop, mid, "Trailing stop moved by the engine")
        if shadow.get("source") == "shadow_book":
            await self._follow_shadow_close(trade, held, shadow)
            return
        price_exit = shadow.get("price_exit", shadow.get("exit_reason") in PRICE_EXITS)
        if shadow.get("status") == "CLOSED" and shadow.get("exit_reason") and not price_exit:
            from .notifications import describe_reason

            await self._close(trade, held, f"Engine exit: {describe_reason(shadow['exit_reason'])[:160]}")

    def _sheet_confirmed(self, trade_id) -> bool:
        """A Shadow Book row has read CLOSED/EXPIRED for SHADOW_CLOSE_CONFIRM s.
        Engine signals come from this process's own state: no wait."""
        if not str(trade_id).startswith("shadowbook:"):
            return True
        now = self.clock()
        first = self._shadow_closed.setdefault(trade_id, now)
        return now - first >= SHADOW_CLOSE_CONFIRM

    async def _follow_shadow_close(self, trade, held, shadow):
        """The Shadow Book row says CLOSED while a position is still open here.

        Its own reason (the desk closed it) always meant a market close. A price
        reason (stop, target 2, break-even) used to be left to the exchange orders,
        but Hyperliquid triggers those on the mark price and the Shadow Book on
        traded prices; on a thin book they part. 14 Nov: TSLA traded 383.21 under
        the 383.35 stop at 16:45 UTC, the Book closed the trade, the mark did not
        cross until 20:54 UTC - four hours holding a trade the system had closed.
        Now the desk follows the Book either way, once the row has said CLOSED for
        SHADOW_CLOSE_CONFIRM seconds (a mis-aimed write fixed within that is ignored).
        """
        from .notifications import describe_reason

        tid = trade["id"]
        status = shadow.get("status")
        # EXPIRED with a live position: the limit filled here on a touch but the
        # Book (which needs a candle to trade through it) never had the trade.
        if status not in ("CLOSED", "EXPIRED"):
            self._shadow_closed.pop(tid, None)
            return
        if not self._sheet_confirmed(tid):
            return
        reason = " ".join(str(shadow.get("exit_reason") or "").split())
        short = re.split(r"\s[(;]|\.\s", reason, maxsplit=1)[0][:90] if reason else status.lower()
        if status == "EXPIRED":
            why = f"Closed to match the Shadow Book: its entry never filled there ({short})"
        elif shadow.get("price_exit") or not reason:
            why = f"Closed to match the Shadow Book ({short}); the exchange order had not triggered on the mark price"
        else:
            why = f"Shadow Desk exit: {describe_reason(reason)[:160]}"
        await self._close(trade, held, why)

    async def _market_reduce(self, trade, size, role, mid=None):
        """Reduce-only IOC far through the market (Hyperliquid's market order).
        Returns the exchange status, or None when there is no price to send at."""
        if mid is None:
            mid = (self.snapshot.get("mids") or {}).get(trade["coin"])
        if mid is None:
            mid = (await self.client.mids()).get(trade["coin"])
        if mid is None:
            return None
        long = trade["is_buy"]
        statuses = await self.client.place(
            [
                {
                    "coin": trade["coin"],
                    "is_buy": not long,
                    "size": round_size(size, trade["sz_decimals"]),
                    "limit_px": round_price(mid * (1 - MARKET_SLIPPAGE) if long else mid * (1 + MARKET_SLIPPAGE), trade["sz_decimals"]),
                    "kind": "limit",
                    "tif": "Ioc",
                    "reduce_only": True,
                    "cloid": cloid_for(trade["id"], _role(trade, role)),
                }
            ]
        )
        return statuses[0] if statuses else None

    async def _close(self, trade, held, why):
        """Close the whole position at market."""
        attempt = trade.get("close_attempts", 0) + 1
        await self._save(trade["id"], {"close_reason": why, "close_attempts": attempt})
        trade["close_reason"] = why
        if attempt == 1:
            # The resting targets go first: they are not wanted once the desk closes,
            # and none of them can then compete with the closing order.
            for key in ("tp1_oid", "tp2_oid"):
                if trade.get(key):
                    try:
                        await self.client.cancel(trade["coin"], trade[key])
                    except HLError:
                        pass
        status = await self._market_reduce(trade, held, f"close{attempt}")
        return bool(status and status["ok"])

    @staticmethod
    def _tally(trade, fills, end_ms=None) -> dict:
        """This trade's fills: size opened and closed, P&L, fees, last closing order."""
        out = {"opened": 0.0, "closed": 0.0, "pnl": 0.0, "fees": 0.0, "last_oid": None}
        for f in fills:
            if f["coin"] != trade["coin"] or (end_ms is not None and f.get("time", 0) > end_ms):
                continue
            direction = f.get("dir") or ""
            if direction.startswith("Open"):
                out["opened"] += f["size"]
            elif direction.startswith("Close"):
                out["closed"] += f["size"]
            if f["closed_pnl"] != 0 or direction.startswith("Close"):
                out["last_oid"] = f["oid"]
            out["pnl"] += f["closed_pnl"]
            out["fees"] += f["fee"]
        lot = 10 ** -int(trade.get("sz_decimals") or 0)
        out["complete"] = out["opened"] > 0 and out["closed"] >= out["opened"] - lot / 2
        return out

    @staticmethod
    def _exit_reason(trade, last_oid) -> str:
        # The exchange's own stop or target can beat a market close the desk was
        # sending at the same moment: name what actually closed the position.
        if last_oid and last_oid == trade.get("tp2_oid"):
            return "Target 2 hit"
        if last_oid and last_oid == trade.get("sl_oid"):
            moved = trade["stop"] != trade.get("original_stop")
            return ("Stop hit at entry (break-even)" if trade.get("tp1_done") else "Trailing stop hit") if moved else "Stop-loss hit"
        if trade.get("close_reason"):
            return trade["close_reason"]
        return "Position closed on the exchange"

    async def _finalize(self, trade, open_oids, orders):
        """The position is gone: report the result once Hyperliquid's fill history
        shows every closing fill. It lags the position by a moment, and reading it
        too early missed the stop's own fills (ZEC 11 Nov: +$11.86 reported, +$9.18
        real). Re-read every FILLS_RETRY s, for at most FILLS_SETTLE s."""
        from .desk_panel import close_text

        tid = trade["id"]
        now = self.clock()
        if tid not in self._closing:
            self._closing[tid] = now
            for o in orders:
                if o.get("coin") == trade["coin"] and o.get("oid") in {trade.get("sl_oid"), trade.get("tp1_oid"), trade.get("tp2_oid"), trade.get("entry_oid")}:
                    try:
                        await self.client.cancel(trade["coin"], o["oid"])
                    except HLError:
                        pass
        if now < self._closing_next.get(tid, 0):
            return
        start = int(float(trade.get("placed_at") or trade["created_at"]) * 1000)
        try:
            fills = await self.client.fills_since(start - 60000)
        except HLError:
            fills = None
        tally = self._tally(trade, fills or [])
        complete = fills is not None and tally["complete"]
        if not complete and now - self._closing[tid] < FILLS_SETTLE:
            self._closing_next[tid] = now + FILLS_RETRY
            return
        self._closing.pop(tid, None)
        self._closing_next.pop(tid, None)
        self._tp1_lag.pop(tid, None)
        net = tally["pnl"] - tally["fees"]
        risk = trade.get("risk_usd") or 0
        changes = {
            "status": "CLOSED",
            "closed_at": now,
            "pnl": round(net, 2),
            "fees": round(tally["fees"], 4),
            "r": round(net / risk, 2) if risk else None,
            "exit": self._exit_reason(trade, tally["last_oid"]),
            "pnl_complete": complete,
            "reconciled": complete,
        }
        trade.update(changes)
        await self._save(tid, changes, (f"desk:{tid}:closed{_tag(trade)}", {"id": tid, "pnl": net}, close_text(trade)))

    async def _reconcile_closed(self, desk):
        """Once per process: re-check results recorded in the last 48 h before this
        fix (or while fill history was unreadable) and correct any that were short."""
        from .desk_panel import correction_text

        now = self.clock()
        todo = [
            t for t in desk["trades"].values()
            if t.get("status") == "CLOSED" and not t.get("reconciled") and now - float(t.get("closed_at") or 0) < 48 * 3600
            and t.get("placed_at")
        ]
        if not todo:
            return
        start = int(min(float(t["placed_at"]) for t in todo) * 1000) - 60000
        fills = await self.client.fills_since(start)
        for trade in todo:
            begin = int(float(trade["placed_at"]) * 1000) - 60000
            mine = [f for f in fills if f.get("time", 0) >= begin]
            tally = self._tally(trade, mine, end_ms=int((float(trade["closed_at"]) + 300) * 1000))
            changes = {"reconciled": True}
            note = None
            if tally["complete"]:
                net = round(tally["pnl"] - tally["fees"], 2)
                reason = trade.get("exit")
                if reason == "Position closed on the exchange":
                    reason = self._exit_reason(trade, tally["last_oid"])
                risk = trade.get("risk_usd") or 0
                if abs(net - (trade.get("pnl") or 0.0)) >= 0.01 or reason != trade.get("exit"):
                    previous = trade.get("pnl")
                    changes.update(
                        pnl=net, fees=round(tally["fees"], 4), r=round(net / risk, 2) if risk else None,
                        exit=reason, pnl_complete=True,
                    )
                    note = {"previous": previous}
            trade.update(changes)
            event = None
            if note is not None:
                event = (f"desk:{trade['id']}:corrected{_tag(trade)}", {"id": trade["id"], "pnl": trade["pnl"]}, correction_text(trade, note["previous"]))
            await self._save(trade["id"], changes, event)

    async def _watch_unmanaged(self, state, account, orders):
        """Tell the owner once about any position the desk is not managing, with
        whether a stop protects it. The desk never touches such a position."""
        desk = desk_state(state)
        mine = {t["coin"] for t in desk["trades"].values() if t.get("status") in ACTIVE}
        for coin, pos in (account.get("positions") or {}).items():
            size = float(pos.get("size") or 0)
            if coin in mine or not size:
                continue
            closing = "A" if size > 0 else "B"
            stop = next(
                (o for o in orders if o.get("coin") == coin and o.get("is_trigger") and o.get("reduce_only")
                 and o.get("side") == closing and "take" not in str(o.get("order_type") or "").lower()),
                None,
            )
            side = "long" if size > 0 else "short"
            protection = (
                f"A stop is on the exchange at {stop.get('trigger_px'):g}."
                if stop and stop.get("trigger_px") else
                "⚠️ It has NO stop-loss. Set one on Hyperliquid or close it."
            )
            key = f"desk:unmanaged:{coin}:{pos.get('entry_px')}:{size}:{bool(stop)}"
            if key in self._unmanaged_seen:
                continue
            self._unmanaged_seen.add(key)
            await self._notify(
                key,
                f"{'ℹ️' if stop else '🚨'} {escape(coin)} {side} {abs(size):g} @ {pos.get('entry_px')} is on the account "
                f"but the desk is not managing it (no targets, no break-even move). {protection}",
            )

    async def _cleanup_orphans(self, state, orders, account=None):
        """Cancel our own leftover orders whose trade is no longer active. A
        reduce-only exit order is kept while a position it can close is open:
        removing it could leave that position without a stop."""
        desk = desk_state(state)
        positions = (account or {}).get("positions") or {}
        known, attached = {}, {}
        for t in desk["trades"].values():
            for key in ("entry_oid", "sl_oid", "tp1_oid", "tp2_oid"):
                if t.get(key):
                    known[t[key]] = t
            if t.get("sl_attached"):
                attached[str(t["sl_attached"]).lower()] = t
        for o in orders:
            trade = known.get(o.get("oid")) or attached.get(str(o.get("cloid") or "").lower())
            if trade and trade.get("status") not in ACTIVE:
                pos = positions.get(o.get("coin"))
                if (
                    pos and o.get("reduce_only") and o.get("is_trigger")
                    and "take" not in str(o.get("order_type") or "").lower()
                    and o.get("side") == ("A" if float(pos.get("size") or 0) > 0 else "B")
                ):
                    continue  # a stop: a target of a finished trade would sell a new position
                try:
                    await self.client.cancel(o["coin"], o["oid"])
                except HLError:
                    pass

    # ----------------------------------------------------------- user actions
    async def close_trade(self, trade_id: str, why: str = "Closed from Telegram") -> str:
        if not self.client:
            return "Hyperliquid is not connected."
        async with self.lock:
            state = await self.store.read()
            trade = desk_state(state)["trades"].get(trade_id)
            if not trade or trade.get("status") not in ACTIVE:
                return "That trade is no longer active."
            account = await self.client.account()
            pos = account["positions"].get(trade["coin"])
            sign = 1 if trade["is_buy"] else -1
            held = abs(pos["size"]) if pos and pos["size"] * sign > 0 else 0.0
            if trade.get("entry_oid") and trade["status"] in ("ORDERED", "PLACING"):
                try:
                    await self.client.cancel(trade["coin"], trade["entry_oid"])
                except HLError:
                    pass
            if held > 0:
                if trade["status"] != "OPEN":
                    await self._save(trade_id, {"status": "OPEN", "filled": held, "avg_entry": pos.get("entry_px")})
                ok = await self._close(trade, held, why)
                return f"Closing {trade['coin']} ({held:g}) at market{'…' if ok else ' failed — check /positions'}."
            await self._save(
                trade_id,
                {"status": "CANCELLED", "reason": why, "closed_at": self.clock()},
            )
            return f"Cancelled the pending {trade['coin']} entry."

    async def breakeven(self, trade_id: str) -> str:
        """Move an open position's stop to its entry price (tighten only)."""
        if not self.client:
            return "Hyperliquid is not connected."
        async with self.lock:
            state = await self.store.read()
            trade = desk_state(state)["trades"].get(trade_id)
            if not trade or trade.get("status") != "OPEN":
                return "That position is no longer open."
            account = await self.client.account()
            pos = account["positions"].get(trade["coin"])
            sign = 1 if trade["is_buy"] else -1
            held = abs(pos["size"]) if pos and pos["size"] * sign > 0 else 0.0
            if held <= 0:
                return "That position is no longer open."
            entry = trade.get("avg_entry") or (pos or {}).get("entry_px") or trade["entry"]
            if sign * (trade["stop"] - entry) >= 0:
                return f"{trade['coin']} stop is already at or beyond entry."
            mid = (await self.client.mids()).get(trade["coin"])
            if mid is None or sign * (mid - entry) <= 0:
                return (
                    f"{trade['coin']} is not in profit, so a stop at entry would close it now. "
                    "Use Close instead if you want out."
                )
            before = trade["stop"]
            try:
                await self._move_stop(trade, held, entry, mid, "Moved to entry from Telegram")
            except HLError as exc:
                return f"{trade['coin']} stop not moved ({exc}); the old stop stays active."
            if trade["stop"] == before:
                return f"{trade['coin']} stop could not be moved; the old stop stays active."
            return f"{trade['coin']} stop moved to entry ({trade['stop']:g})."

    async def close_all(self) -> str:
        state = await self.store.read()
        ids = [t["id"] for t in desk_state(state)["trades"].values() if t.get("status") in ACTIVE]
        if not ids:
            return "No open bot positions or pending entries."
        results = [await self.close_trade(i, "Close-all from Telegram") for i in ids]
        return "\n".join(results)
