"""Independent cloud loops: data, decisions, reconciliation, reporting, controls."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import time
from dataclasses import replace
from copy import deepcopy
from datetime import datetime, timezone

from .accounting import loss_metrics
from .ai import AIReviewer
from .bybit import BybitClient
from .cache import MarketCache
from .context import ContextService
from .desk import Desk
from .desk_panel import PIN_IDLE_SECONDS, DeskPanel, shadow_alerts_enabled, watchlist_alerts_enabled
from .engine import analyze
from .evidence import review_context, context_fingerprint, candidate_fingerprint
from .execution import ExecutionManager, number, client_id
from .hl_client import HLError, HyperliquidClient
from .scanner import ScannerSource
from .shadow_book import ShadowBookSource
from .models import Opportunity
from .notifications import opportunity_alert, review_alert, sanitize_text, shadow_alert
from .references import ReferenceReader, load_context
from .risk import PROFILES, assess
from .service import Service
from .shadow_observer import ShadowObserver
from .simulation import advance, apply_funding, create_trade
from .storage import NotLeader
from .telegram import TelegramController, TelegramError
from .universe import entry_symbols, refresh_universe

LOG = logging.getLogger(__name__)
# Desk-only: a component must fail this long before Telegram hears about it, so a
# single Hyperliquid blip (retried 4 s later) never pages the owner.
DESK_ALERT_AFTER = 120
# Components that talk only to Telegram. A warning about them cannot reach the owner
# while they fail, and they never block trading, so they get no "failing" page: one
# note after the link is back says how long it was down. Flapping links (back for a
# few minutes, then down again) produce at most one note per TELEGRAM_NOTE_EVERY.
TELEGRAM_COMPONENTS = ("telegram", "dashboard")
TELEGRAM_NOTE_EVERY = 1800
TELEGRAM_RETRY_INIT = 30  # seconds between startup identity checks while Telegram is down


def _failure_text(exc) -> str:
    """Log text for a failed loop. HLError and TelegramError messages are written
    by this bot and already sanitized; anything else logs only its type, since
    library errors can carry URLs with credentials."""
    if isinstance(exc, HLError):
        return str(exc)
    if type(exc).__name__ == "TelegramError":
        status = getattr(exc, "status", None)
        return f"{exc}" + (f" (HTTP {status})" if isinstance(status, int) else "")
    return type(exc).__name__


def _issue_time(value, now):
    """Legacy missing, malformed and future timestamps are not evidence of time."""
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(value) and 0 < value <= now:
                return value
    except OverflowError:
        pass
    return None


def _health_history(health, name, error, now):
    """Add observational metadata; only the existing *_error fields are active.

    issues retains each component's latest failure and first subsequent success;
    last_issue identifies the latest global failure. Neither is a policy input.
    Legacy health.error and the durable health_issue events remain untouched.
    """
    if not isinstance(health.get("issues"), dict):
        health["issues"] = {}
    issues = health["issues"]

    def legacy_issue(component, error_type, *, active):
        # Never copy exception messages/URLs into metadata from a legacy record.
        safe_type = (
            error_type
            if isinstance(error_type, str)
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", error_type)
            else "UnknownError"
        )
        return {
            "component": component,
            "error_type": safe_type,
            "occurred_at": (
                _issue_time(health.get(component + "_attempt_at"), now)
                if active
                else None
            ),
            "recovered_at": None,
            "legacy": True,
        }

    latest = health.get("last_issue")
    if not isinstance(latest, dict) or not isinstance(latest.get("component"), str):
        old = health.get("error")
        match = (
            re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*): ([A-Za-z][A-Za-z0-9_]*)", old)
            if isinstance(old, str)
            else None
        )
        if match:
            component, error_type = match.groups()
            issue = issues.get(component)
            if not isinstance(issue, dict) or issue.get("component") != component:
                issue = legacy_issue(
                    component,
                    error_type,
                    active=health.get(component + "_error") == error_type,
                )
                issues[component] = issue
            health["last_issue"] = dict(issue)

    active = health.get(name + "_error")
    issue = issues.get(name)
    if active and (
        not isinstance(issue, dict)
        or issue.get("error_type") != active
        or issue.get("recovered_at") is not None
    ):
        issue = issues[name] = legacy_issue(name, active, active=True)
        if not isinstance(health.get("last_issue"), dict):
            health["last_issue"] = dict(issue)
    if error:
        issue = {
            "component": name,
            "error_type": type(error).__name__,
            "occurred_at": now,
            "recovered_at": None,
        }
        issues[name] = issue
        health["last_issue"] = dict(issue)
    elif (
        error is None and isinstance(issue, dict) and issue.get("recovered_at") is None
    ):
        # Record recovery only on an actual success for this component. A clear
        # legacy *_error alone cannot date recovery, and another loop can't heal it.
        issue["recovered_at"] = now
        latest = health.get("last_issue")
        if isinstance(latest, dict) and latest.get("component") == name:
            health["last_issue"] = dict(issue)


class Runtime:
    def __init__(self, config, store, session):
        self.config, self.store, self.session = config, store, session
        self.service = Service(config, store)
        self._notification_secrets = tuple(
            getattr(config, field, "")
            for field in (
                "telegram_token",
                "bybit_key",
                "bybit_secret",
                "openai_key",
                "drive_credentials_json",
                "hl_private_key",
            )
        )
        self.client = BybitClient(
            session,
            base_url=config.bybit_url,
            api_key=config.bybit_key,
            api_secret=config.bybit_secret,
        )
        self.cache = MarketCache(config.redis_url)
        self.observer = ShadowObserver(store, self.client, self.cache)
        self.service.observer = self.observer
        self.ai = AIReviewer(
            session,
            store,
            api_key=config.openai_key,
            model=config.openai_model,
            daily_calls=config.ai_daily_calls,
            max_output_tokens=config.ai_max_output_tokens,
        )
        self.execution = ExecutionManager(self.client, store, config.mode)
        hl_key = getattr(config, "hl_private_key", "")
        hl_address = getattr(config, "hl_account_address", "")
        sheet_id = getattr(config, "shadow_book_sheet_id", "")
        csv_url = getattr(config, "shadow_book_csv_url", "")
        source = (
            ShadowBookSource(
                session,
                sheet_id=sheet_id,
                credentials_json=getattr(config, "drive_credentials_json", "") if sheet_id else "",
                csv_url="" if sheet_id else csv_url,
                **(
                    {"rules_gid": getattr(config, "shadow_book_rules_gid", "")}
                    if getattr(config, "shadow_book_rules_gid", "")
                    else {}
                ),
            )
            if sheet_id or csv_url
            else None
        )
        hl_client = (
            HyperliquidClient(
                hl_address,
                hl_key,
                base_url=getattr(config, "hl_api_url", "https://api.hyperliquid.xyz"),
                perp_dexs=getattr(config, "hl_perp_dexs", ("xyz",)),
            )
            if hl_key and hl_address
            else None
        )
        # Desk-only: Telegram is the Hyperliquid desk and nothing else; the Bybit
        # signal engine (scans, AI reviews, shadow books, alerts) does not run.
        # Never in testnet/live engine modes, whose Bybit orders need reconciling.
        setting = getattr(config, "desk_only", "auto")
        self.desk_only = config.mode == "shadow" and (
            setting == "on" or (setting == "auto" and hl_client is not None)
        )
        self.ready_loop = "desk" if self.desk_only else "scan"
        scanner = (
            ScannerSource(session, api_url=getattr(config, "hl_api_url", "https://api.hyperliquid.xyz"))
            if hl_client is not None and getattr(config, "scanner_enabled", True)
            else None
        )
        self.desk = Desk(
            store,
            hl_client,
            source=source,
            scanner=scanner,
            engine_books=not self.desk_only,
            announce=not self.desk_only,
        )
        self.panel = DeskPanel(store, self.desk)
        self.telegram = (
            TelegramController(
                session,
                config.telegram_token,
                config.telegram_chat_id,
                set(config.telegram_user_ids),
                self.service,
                bot_username=config.telegram_username,
            )
            if config.telegram_token
            else None
        )
        if self.telegram is not None and hasattr(self.telegram, "attach_desk"):
            if self.desk_only:
                self.telegram.attach_desk(self.panel, exclusive=True)
            else:
                self.telegram.attach_desk(self.panel)
        self.references = ReferenceReader(
            session, store, config.drive_credentials_json, config.drive_file_ids
        )
        self.context = ContextService(session)
        self.instruments = {}
        self.stopping = asyncio.Event()
        self._lease_failed = False
        self.started = False
        self.last_loop = {}
        self._failing_since: dict = {}
        self._telegram_init_at = float("-inf")
        self.worker_tasks = []
        self.decision_lock = asyncio.Lock()
        self.universe_lock = asyncio.Lock()
        self.ai_queue = asyncio.Queue(maxsize=200)
        self.queued = set()

    async def initialize(self):
        await self.store.initialize()
        if not await self.store.lease():
            raise RuntimeError("Another Apex worker holds the database lease")
        if self.desk_only:
            self.started = True
            return
        await self.observer.initialize()

        def venue(tx):
            recorded = tx.state.get("execution_venue")
            if tx.state["orders"] and recorded != self.config.mode:
                raise RuntimeError(
                    "Existing execution ledger belongs to another mode; use a separate database"
                )
            if self.config.mode != "shadow":
                tx.state["execution_venue"] = self.config.mode
            tx.state["universe_mode"] = self.config.universe_mode
            tx.state["universe_policy"] = self._universe_policy()

        await self.store.update(venue)
        await self.refresh_instruments()
        # Dynamic selection can take >90 seconds during an outage. Start it in
        # the supervised run loop, where the independent lease heartbeat runs.
        if self.config.universe_mode == "static":
            await self.refresh_universe()
        if self.config.mode != "shadow":
            await self.execution.reconcile(self.instruments)
        await self.refresh_risk()

        def started(tx):
            tx.state["instrument_symbols"] = sorted(self.instruments)
            tx.event(
                "boot:" + self.store.owner,
                "startup",
                {"mode": self.config.mode},
                f"🌊 Apex started · signal engine {self.config.mode.upper()}\nDaily Elliott structure → closed 4H confirmation.\n"
                + (
                    "Hyperliquid desk: connecting for LIVE trading. Use /dashboard."
                    if self.desk.configured
                    else "Hyperliquid desk: not connected (add HL keys in Railway). Use /dashboard."
                ),
            )

        await self.store.update(started)
        self.started = True

    async def _health(self, name, error=None):
        now = time.time()
        if error is None:
            self.last_loop[name] = now
        if self.desk_only:
            if error is None:
                self._failing_since.pop(name, None)
            else:
                since = self._failing_since.setdefault(name, now)
        # HLError text is sanitized by construction (type + HTTP status).
        detail = str(error) if isinstance(error, HLError) else type(error).__name__ if error else ""

        def write(tx):
            # Outstanding pages live in the saved state, so a warning sent just before
            # a restart still gets its "back to normal" (and is not sent twice).
            paged = tx.state["health"].setdefault("paged", {})
            page = recovered = None
            telegram_part = name in TELEGRAM_COMPONENTS
            if self.desk_only and error is None and name in paged:
                began = float(paged.pop(name) or now)
                minutes = max(1, round((now - began) / 60))
                if not telegram_part:
                    recovered = f"✅ {name} is back to normal (it was failing for about {minutes} min)."
                elif name == "telegram":
                    last = float(tx.state["health"].get("telegram_note_at") or 0)
                    if now - last >= TELEGRAM_NOTE_EVERY:
                        tx.state["health"]["telegram_note_at"] = now
                        recovered = (
                            f"📶 The connection to Telegram was down for about {minutes} min "
                            f"(from {time.strftime('%H:%M', time.gmtime(began))} UTC). "
                            "Trading carried on as normal; messages from that time arrived late, above this one."
                        )
            elif self.desk_only and error is not None and telegram_part and now - since >= DESK_ALERT_AFTER:
                paged.setdefault(name, since)  # remembered for the one note on recovery; nothing sent now
            elif self.desk_only and error is not None and now - since >= DESK_ALERT_AFTER and name not in paged:
                paged[name] = since
                page = (
                    f"issue:{name}:down:{int(since)}",
                    f"⚠️ {name} has been failing for {round((now - since) / 60)} min ({detail}).\n"
                    "Stops and targets already on Hyperliquid stay active"
                    + ("; new entries wait. " if name in ("desk", "lease") else "; trading continues. ")
                    + "Retrying every few seconds — you will get a message when it recovers.",
                )
            _health_history(tx.state["health"], name, error, now)
            tx.state["health"][name + "_attempt_at"] = now
            if error is None:
                tx.state["health"][name + "_at"] = now
                tx.state["health"].pop(name + "_error", None)
            tx.state["health"]["redis"] = self.cache.status
            if error:
                # Exception type only: clients can embed URLs/tokens in messages.
                text = f"{name}: {type(error).__name__}"
                tx.state["health"]["error"] = text
                tx.state["health"][name + "_error"] = type(error).__name__
                key = "issue:" + name + ":" + str(int(now // 900))
                tx.event(
                    key,
                    "health_issue",
                    {"component": name, "error_type": type(error).__name__},
                    None
                    if self.desk_only
                    else f"⚠️ {name} unavailable ({type(error).__name__}).\nNew decisions needing this component wait; retries continue.",
                )
            if page:
                tx.event(page[0], "health_issue", {"component": name, "error_type": type(error).__name__}, page[1])
            if recovered:
                tx.event(f"issue:{name}:up:{int(now)}", "health_recovered", {"component": name}, recovered)

        await self.store.update(write)

    async def _loop(self, name, callback, seconds):
        while not self.stopping.is_set():
            started = time.monotonic()
            try:
                await callback()
                await self._health(name)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("%s unavailable: %s", name, _failure_text(exc))
                try:
                    await self._health(name, exc)
                except Exception:
                    LOG.warning("Cannot persist health; new entries remain blocked")
            delay = max(1, seconds - (time.monotonic() - started))
            try:
                await asyncio.wait_for(self.stopping.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def renew(self):
        if self.stopping.is_set():
            return
        try:
            leased = await self.store.lease()
        except Exception:
            if not self.stopping.is_set():
                self._lease_failed = True
            self.stopping.set()
            raise
        if not leased and not self.stopping.is_set():
            self._lease_failed = True
            self.stopping.set()
            raise RuntimeError("Cloud lease lost")

    async def refresh_instruments(self):
        if self.desk_only:
            return  # Bybit market data is only needed by the engine
        current = await self.client.instruments()
        # Retain current metadata for draining symbols as well as new candidates.
        self.instruments = current
        if self.started:
            await self.store.update(
                lambda tx: tx.state.update(instrument_symbols=sorted(current))
            )
        if (
            self.config.universe_mode == "static"
            and set(self.config.symbols) - current.keys()
        ):
            raise RuntimeError("Some configured instruments are unavailable")

    def _universe_policy(self):
        return {
            "target": self.config.universe_size,
            "min_turnover_usdt": self.config.universe_min_turnover,
            "max_spread_bps": self.config.universe_max_spread_bps,
            "min_depth_usdt": self.config.universe_min_depth,
        }

    def _entry_symbols(self, state, now):
        if self.config.universe_mode == "static":
            return [s for s in self.config.symbols if s in self.instruments]
        return [
            s
            for s in entry_symbols(
                state.get("universe", {}), now, required_policy=self._universe_policy()
            )
            if s in self.instruments
        ]

    @staticmethod
    def _managed_symbols(state):
        symbols = {
            t["symbol"]
            for t in state.get("trades", {}).values()
            if t.get("status") in {"PENDING", "OPEN"}
        }
        symbols.update(
            o["symbol"]
            for o in state.get("orders", {}).values()
            if o.get("status") not in {"CLOSED", "CANCELLED", "REJECTED"}
        )
        return symbols

    @staticmethod
    def _retire_pending(tx, allowed, at):
        """Stop future entry while preserving fills that occurred before removal."""
        for trade in tx.state.get("trades", {}).values():
            if trade.get("status") != "PENDING" or trade["symbol"] in allowed:
                continue
            cutoff = min(trade["expires_at"], at)
            trade.setdefault("original_expires_at", trade["expires_at"])
            trade.setdefault("universe_retired_at", at)
            if cutoff <= trade["created_at"]:
                trade.update(
                    status="EXPIRED", closed_at=at, exit_reason="UNIVERSE_RETIRED"
                )
            else:
                # Replay still resolves any evidenced pre-cutoff fills on recovery.
                trade["expires_at"] = cutoff
        for order in tx.state.get("orders", {}).values():
            if (
                order.get("status") not in {"CLOSED", "CANCELLED", "REJECTED"}
                and order["symbol"] not in allowed
            ):
                # Execution reconciles actual fills and cancels only the remainder.
                order.setdefault("entry_retired_at", at)

    async def refresh_universe(self):
        async with self.universe_lock:
            state = await self.store.read()
            now = time.time()
            previous = state.get("universe", {})
            if self.config.universe_mode == "static":
                selection = {
                    "mode": "static",
                    "as_of": now,
                    "status": "ready",
                    "target": len(self.config.symbols),
                    "active_symbols": list(self.config.symbols),
                }
                allowed = set(self.config.symbols)
            else:
                if (
                    previous.get("mode") == "dynamic"
                    and previous.get("target") == self.config.universe_size
                    and previous.get("policy", {}).get("min_turnover_usdt")
                    == self.config.universe_min_turnover
                    and previous.get("policy", {}).get("max_spread_bps")
                    == self.config.universe_max_spread_bps
                    and previous.get("policy", {}).get("min_depth_usdt")
                    == self.config.universe_min_depth
                    and 0
                    <= now - previous.get("as_of", 0)
                    < self.config.universe_review_seconds
                ):
                    return
                await self.refresh_instruments()
                metadata = dict(self.client.instrument_metadata)
                snapshot = await self.client.tickers()
                # The all-linear endpoint also contains non-USDT contracts.
                tickers = [r for r in snapshot["list"] if r["symbol"] in metadata]
                prior = previous if previous.get("mode") == "dynamic" else {}
                if len(prior.get("active_symbols", [])) > self.config.universe_size:
                    # Explicit config resize: retain strongest ranked members.
                    # History survives and retired positions continue management.
                    prior = deepcopy(prior)
                    prior["active_symbols"] = prior["active_symbols"][
                        : self.config.universe_size
                    ]
                    prior["members"] = {
                        s: prior["members"][s] for s in prior["active_symbols"]
                    }
                policy = dict(
                    target=self.config.universe_size,
                    snapshot_as_of=snapshot["as_of"],
                    min_turnover_usdt=self.config.universe_min_turnover,
                    max_spread_bps=self.config.universe_max_spread_bps,
                    min_depth_usdt=self.config.universe_min_depth,
                )
                # Pure preview screens status, age, turnover and spread BEFORE
                # allocating book requests. It commits neither observations nor
                # replacement streaks. Final selection uses the original state.
                preview = refresh_universe(
                    prior, metadata, tickers, {}, time.time(), **policy
                )
                ranked = sorted(
                    (
                        s
                        for s, d in preview["eligibility"].items()
                        if d["status"] == "blocked_pending_fresh"
                    ),
                    key=lambda s: (-preview["eligibility"][s]["score"], s),
                )
                candidates = set(ranked[: min(150, self.config.universe_size * 3)])
                candidates.update(
                    s for s in previous.get("active_symbols", []) if s in ranked
                )
                semaphore = asyncio.Semaphore(4)

                async def book(symbol):
                    async with semaphore:
                        try:
                            return symbol, await self.client.liquidity_book(symbol)
                        except Exception:
                            return symbol, None

                results = await asyncio.wait_for(
                    asyncio.gather(*(book(s) for s in sorted(candidates))), timeout=90
                )
                books = {s: b for s, b in results if b is not None}
                if candidates and not books:
                    raise RuntimeError("No fresh order books available for selection")
                now = time.time()
                selection = refresh_universe(
                    prior,
                    metadata,
                    tickers,
                    books,
                    now,
                    **policy,
                )
                selection["mode"] = "dynamic"
                selection["added"] = [
                    s
                    for s in selection["active_symbols"]
                    if s not in previous.get("active_symbols", [])
                ]
                selection["removed"] = sorted(
                    set(previous.get("active_symbols", []))
                    - set(selection["active_symbols"])
                )
                selection["candidate_count"] = len(tickers)
                selection["book_checked"] = len(books)
                selection["snapshot_time"] = snapshot["as_of"]
                allowed = set(entry_symbols(selection, now))

            async with self.decision_lock:

                def save(tx):
                    old = tx.state.get("universe", {})
                    tx.state["universe"] = selection
                    tx.state["universe_mode"] = self.config.universe_mode
                    tx.state["universe_policy"] = self._universe_policy()
                    self._retire_pending(tx, allowed, now)
                    for rec in tx.state.get("opportunities", {}).values():
                        op = rec.get("opportunity", {})
                        rec["universe_blocked"] = op.get("symbol") not in allowed
                        if rec["universe_blocked"] and op.get("state") in {
                            "READY",
                            "WAIT",
                        }:
                            rec["decision"] = (
                                "WAIT: symbol is outside the eligible liquidity universe"
                            )
                    changed = (
                        old.get("active_symbols") != selection["active_symbols"]
                        or old.get("status") != selection["status"]
                        or set(old.get("blocked", {}))
                        & set(old.get("active_symbols", []))
                        != set(selection.get("blocked", {}))
                        & set(selection["active_symbols"])
                    )
                    if changed:
                        added = sorted(
                            set(selection["active_symbols"])
                            - set(old.get("active_symbols", []))
                        )
                        removed = sorted(
                            set(old.get("active_symbols", []))
                            - set(selection["active_symbols"])
                        )
                        text = (
                            f"🌐 Liquidity universe · {len(allowed)}/{selection['target']} eligible\n"
                            f"Status: {selection['status']}\n"
                        )
                        if added:
                            text += "Added: " + ", ".join(added) + "\n"
                        if removed:
                            text += (
                                "Retired from new entries: " + ", ".join(removed) + "\n"
                            )
                        text += "Existing trades keep their protection and exit management. /universe"
                        tx.event(
                            "universe:" + str(selection["as_of"]),
                            "universe",
                            {
                                "added": added,
                                "removed": removed,
                                "eligible": sorted(allowed),
                                "status": selection["status"],
                            },
                            (
                                text
                                if watchlist_alerts_enabled(tx.state, self.desk.configured)
                                else None
                            ),
                        )

                await self.store.update(save)

    async def refresh_context(self):
        btc = await self.cache.candles(self.client, "BTCUSDT", "D", 500)
        now = time.time()
        context = await self.context.build(btc, now)
        if self.config.macro_feed_url:
            context["external_advisory"] = await load_context(
                self.session, self.config.macro_feed_url, now
            )

        def save(tx):
            previous = tx.state.get("context", {})
            tx.state["context"] = context
            change = (
                previous.get("risk_state"),
                previous.get("event_blackout"),
                previous.get("data_complete"),
            ) != (
                context.get("risk_state"),
                context.get("event_blackout"),
                context.get("data_complete"),
            )
            if change:
                tx.event(
                    "context:" + str(int(now)),
                    "context",
                    context,
                    "🌍 Market context\n"
                    + sanitize_text(
                        self.service._safe(
                            str(context.get("reason", "Context updated"))
                        )
                    )[:1500],
                )

        await self.store.update(save)

    async def scan(self):
        await self.store.assert_leader()
        succeeded = 0
        state = await self.store.read()
        eligible = set(self._entry_symbols(state, time.time()))
        symbols = sorted(eligible | self._managed_symbols(state))
        for symbol in symbols:
            if self.stopping.is_set():
                return
            try:
                now = time.time()
                daily, execution = await asyncio.gather(
                    self.cache.candles(self.client, symbol, "D", 500, now),
                    self.cache.candles(self.client, symbol, "240", 500, now),
                )
                daily = await self.store.candle_history(symbol, "D", daily)
                execution = await self.store.candle_history(symbol, "240", execution)
                if self.config.mode != "shadow":
                    async with self.decision_lock:
                        await self.execution.manage_structure(symbol, daily, execution)
                if symbol not in self._entry_symbols(
                    await self.store.read(), time.time()
                ):
                    # Retired positions continue to receive structure/exit updates.
                    succeeded += 1
                    await self._health("market_" + symbol)
                    continue
                opportunities = await asyncio.to_thread(
                    analyze,
                    symbol,
                    daily,
                    execution,
                    now,
                    tier=(
                        1
                        if symbol
                        in {
                            "BTCUSDT",
                            "ETHUSDT",
                            "SOLUSDT",
                            "BNBUSDT",
                            "LINKUSDT",
                            "HYPEUSDT",
                        }
                        else 2
                    ),
                    bucket="majors" if symbol in {"BTCUSDT", "ETHUSDT"} else "alts",
                )
                observed = set()
                for op in opportunities:
                    observed.add(op.id)

                    def save(tx):
                        if op.symbol not in self._entry_symbols(tx.state, time.time()):
                            return False
                        previous = tx.state["opportunities"].get(op.id)
                        record = {
                            "opportunity": op.to_dict(),
                            "updated_at": now,
                            "decision": (
                                previous.get("decision", op.reason)
                                if previous
                                and previous["opportunity"]["state"] == op.state
                                else op.reason
                            ),
                            "ai": previous.get("ai", {}) if previous else {},
                            "last_risk_review": (
                                previous.get("last_risk_review") if previous else None
                            ),
                            "per_arm_decisions": (
                                previous.get("per_arm_decisions", {})
                                if previous
                                else {}
                            ),
                        }
                        tx.state["opportunities"][op.id] = record
                        if not previous or previous["opportunity"]["state"] != op.state:
                            notify = (
                                previous is not None or op.state in {"WAIT", "READY"}
                            ) and watchlist_alerts_enabled(tx.state, self.desk.configured)
                            message = self.service._safe(
                                opportunity_alert(
                                    op, secrets=self._notification_secrets
                                )
                            )
                            tx.event(
                                "op:" + op.id + ":" + op.state,
                                "opportunity",
                                op.to_dict(),
                                message if notify else None,
                            )
                        return True

                    if not await self.store.update(save):
                        continue
                    if op.state == "READY":
                        await self.consider(op, None)
                        current = await self.store.read()
                        consumed = (
                            "ai_shadow:" + op.id in current["trades"]
                            if self.config.mode == "shadow"
                            else client_id(op.id) in current["orders"]
                        )
                        if (
                            not consumed
                            and op.id not in self.queued
                            and not self.ai_queue.full()
                        ):
                            self.queued.add(op.id)
                            self.ai_queue.put_nowait((op, daily, execution))

                # Expire old views; retain the event history for every transition.
                def expire(tx):
                    for key, rec in tx.state["opportunities"].items():
                        old = rec["opportunity"]
                        if (
                            old["symbol"] == symbol
                            and key not in observed
                            and old["expires_at"] < now
                            and old["state"] != "EXPIRED"
                        ):
                            old["state"] = "EXPIRED"
                            rec["decision"] = (
                                "Candidate expired without a new confirmed entry."
                            )
                            tx.event(
                                "op:" + key + ":EXPIRED",
                                "opportunity_expired",
                                {"id": key},
                            )
                    tx.state["health"]["last_symbol"] = symbol

                await self.store.update(expire)
                await self._health("market_" + symbol)
                succeeded += 1
            except Exception as exc:
                await self._health("market_" + symbol, exc)
        if not succeeded:
            raise RuntimeError("No market scan completed successfully")

    async def review_worker(self):
        while not self.stopping.is_set():
            op, daily, execution = await self.ai_queue.get()
            try:
                state = await self.store.read()
                latest = state["opportunities"].get(op.id, {}).get("opportunity", {})
                if (
                    latest.get("state") != "READY"
                    or time.time() >= op.expires_at
                    or op.symbol not in self._entry_symbols(state, time.time())
                ):
                    continue
                context = review_context(state, op.symbol, time.time())
                review = await self.ai.review(op, daily, execution, context)
                review["context_fingerprint"] = context_fingerprint(
                    state, op.symbol, time.time()
                )
                review["candidate_fingerprint"] = candidate_fingerprint(op)
                fresh = await self.store.read()
                latest = fresh["opportunities"].get(op.id, {}).get("opportunity", {})
                # Reject a review if inputs changed while the external model ran.
                price_fields = (
                    "state",
                    "side",
                    "entry",
                    "stop",
                    "target1",
                    "target2",
                    "invalidation",
                    "expires_at",
                )
                changed = any(
                    latest.get(k) != op.to_dict().get(k) for k in price_fields
                )
                for key in (
                    "evidence_id",
                    "trigger_evidence_id",
                    "trigger_closed_at",
                    "structural_valid",
                    "data_valid",
                ):
                    changed = changed or latest.get("evidence", {}).get(
                        key
                    ) != op.evidence.get(key)
                if (
                    changed
                    or op.symbol not in self._entry_symbols(fresh, time.time())
                    or review_context(fresh, op.symbol, time.time()) != context
                    or time.time() >= op.expires_at
                ):
                    review = {
                        **review,
                        "verdict": "WAIT",
                        "reason": "Market structure or context changed during review; fresh review required.",
                    }

                def save(tx):
                    if op.id in tx.state["opportunities"]:
                        tx.state["opportunities"][op.id]["ai"] = review
                    tx.event(
                        "review:"
                        + op.id
                        + ":"
                        + str(review.get("evidence_hash", review.get("verdict"))),
                        "candidate_review",
                        review,
                        (
                            self.service._safe(
                                review_alert(op, review, secrets=self._notification_secrets)
                            )
                            if watchlist_alerts_enabled(tx.state, self.desk.configured)
                            else None
                        ),
                    )

                await self.store.update(save)
                await self.consider(op, review)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._health("ai", exc)
            finally:
                self.queued.discard(op.id)
                self.ai_queue.task_done()

    def _losses(self, state, equity, arm):
        return loss_metrics(state, equity, arm, time.time(), self.config.mode)

    async def _risk_snapshot(self, state, equity, arm):
        key = arm or self.config.mode
        base = self.config.shadow_equity if arm else equity
        if key not in state.get("risk_reference_equities", {}):
            await self.store.update(
                lambda tx: tx.state.setdefault(
                    "risk_reference_equities", {}
                ).setdefault(key, base)
            )
            state = await self.store.read()
        details = loss_metrics(
            state, equity, arm, time.time(), self.config.mode, include_state=True
        )
        metrics = {
            k: details[k] for k in ("daily_loss_pct", "weekly_loss_pct", "drawdown_pct")
        }
        snapshot = {**details, "as_of": time.time()}

        def save(tx):
            circuits = tx.state.setdefault("risk_circuits", {})
            previous = circuits.get(key, {})
            snapshot["strategy_peak"] = max(
                snapshot["strategy_peak"], previous.get("strategy_peak", base)
            )
            snapshot["drawdown_pct"] = max(
                0,
                (snapshot["strategy_peak"] - snapshot["strategy_value"])
                / snapshot["strategy_peak"]
                * 100,
            )
            snapshot["halted"] = (
                snapshot["daily_loss_pct"] >= 2
                or snapshot["weekly_loss_pct"] >= 4
                or snapshot["drawdown_pct"] >= 12
            )
            circuits[key] = snapshot
            if snapshot["halted"] != previous.get("halted", False):
                tx.event(
                    "risk:" + key + ":" + str(int(snapshot["as_of"])),
                    "risk_circuit",
                    snapshot,
                    f"🛡️ {key} · {'new entries halted' if snapshot['halted'] else 'loss circuit cleared'}\n"
                    f"Daily {snapshot['daily_loss_pct']:.2f}% · weekly {snapshot['weekly_loss_pct']:.2f}% · drawdown {snapshot['drawdown_pct']:.2f}%\n"
                    "Existing protection continues. Other entry checks still apply.",
                )
            return {k: snapshot[k] for k in metrics}

        return await self.store.update(save)

    async def refresh_risk(self):
        state = await self.store.read()
        arms = ["baseline_shadow", "ai_shadow"]
        if self.config.mode != "shadow":
            arms.append(None)
        for arm in arms:
            equity = (
                (
                    self.config.shadow_equity
                    + sum(
                        t.get("net_pnl", 0)
                        for t in state["trades"].values()
                        if t.get("arm") == arm and t.get("status") == "CLOSED"
                    )
                )
                if arm
                else state.get("account", {}).get("equity")
            )
            try:
                await self._risk_snapshot(state, equity, arm)
            except (ValueError, TypeError, KeyError):
                key = arm or self.config.mode

                def unavailable(tx):
                    old = tx.state.setdefault("risk_circuits", {}).setdefault(key, {})
                    old.update(
                        as_of=0, error="Valuation evidence incomplete; new entries wait"
                    )

                await self.store.update(unavailable)

    async def consider(self, op, review):
        async with self.decision_lock:
            now = time.time()
            state = await self.store.read()
            if (
                state["settings"]["paused"]
                or op.state != "READY"
                or now >= op.expires_at
                or op.symbol not in self._entry_symbols(state, now)
            ):
                return
            persisted = state["opportunities"].get(op.id, {}).get("opportunity", {})
            if any(
                persisted.get(k) != op.to_dict().get(k)
                for k in (
                    "state",
                    "side",
                    "entry",
                    "stop",
                    "target1",
                    "target2",
                    "expires_at",
                )
            ):
                return
            if review and review.get("context_fingerprint") != context_fingerprint(
                state, op.symbol, now
            ):
                return
            if review and review.get("candidate_fingerprint") != candidate_fingerprint(
                op
            ):
                return
            ticker = await self.client.ticker(op.symbol)
            ask, bid = number(ticker.get("ask1Price")), number(ticker.get("bid1Price"))
            funding = number(ticker.get("fundingRate"))
            inst = self.instruments[op.symbol]
            funding_8h = (
                funding * 480 / inst.funding_interval_minutes
                if funding is not None
                else None
            )
            spread = (
                (ask - bid) / ((ask + bid) / 2) * 100
                if ask and bid and ask >= bid
                else None
            )
            context = state.get("context", {})
            context_current = bool(
                context.get("data_complete")
                and context.get("expires_at", 0) > now
                and now - context.get("as_of", 0) <= 21600
            )
            settings = state["settings"]
            arm = "baseline_shadow" if review is None else "ai_shadow"
            if review is not None and review.get("verdict") != "APPROVE":
                return
            trade_id = arm + ":" + op.id
            decision = "Existing simulated candidate; monitoring fills and exits"
            risk_review = None
            if trade_id not in state["trades"]:
                equity = self.config.shadow_equity + sum(
                    t.get("net_pnl", 0)
                    for t in state["trades"].values()
                    if t["arm"] == arm and t["status"] == "CLOSED"
                )
                exposures = [
                    t
                    for t in state["trades"].values()
                    if t["arm"] == arm and t["status"] in {"OPEN", "PENDING"}
                ]
                losses = await self._risk_snapshot(state, equity, arm)
                sizing = assess(
                    op,
                    inst,
                    equity,
                    profile=settings["profile"],
                    risk_pct=settings["risk_pct"],
                    exposures=exposures,
                    funding_rate_8h=funding_8h,
                    spread_pct=spread,
                    now=now,
                    **losses,
                )
                risk_review = {"arm": arm, "assessed_at": now, "assessment": sizing}
                decision = (
                    "; ".join(sizing["reasons"])
                    if not sizing["allowed"]
                    else "Risk checks passed"
                )
                if review is None and not sizing["allowed"]:
                    try:
                        await self.observer.consider(
                            op,
                            inst,
                            equity,
                            settings["profile"],
                            settings["risk_pct"],
                            losses,
                            funding_8h,
                            spread,
                            now,
                            sizing,
                        )
                    except NotLeader:
                        raise
                    except Exception as exc:
                        # This independent research ledger cannot admit an order
                        # or interrupt the regular strategy's decision pipeline.
                        LOG.warning(
                            "Shadow observer unavailable: %s", type(exc).__name__
                        )
                        try:
                            await self._health("shadow_observer", exc)
                        except NotLeader:
                            raise
                        except Exception as health_error:
                            LOG.warning(
                                "Observer health write unavailable: %s",
                                type(health_error).__name__,
                            )
                if sizing["allowed"]:
                    sizing["qty_step"] = inst.qty_step

                    def create(tx):
                        if (
                            tx.state["settings_version"] != state["settings_version"]
                            or tx.state["settings"]["paused"]
                        ):
                            return False
                        committed_at = time.time()
                        current = (
                            tx.state["opportunities"]
                            .get(op.id, {})
                            .get("opportunity", {})
                        )
                        if (
                            current.get("state") != "READY"
                            or committed_at >= op.expires_at
                            or committed_at - op.evidence.get("as_of", 0) > 300
                            or op.symbol
                            not in self._entry_symbols(tx.state, committed_at)
                        ):
                            return False
                        if any(
                            current.get(k) != op.to_dict().get(k)
                            for k in (
                                "side",
                                "entry",
                                "stop",
                                "target1",
                                "target2",
                                "expires_at",
                            )
                        ):
                            return False
                        if review and review.get(
                            "context_fingerprint"
                        ) != context_fingerprint(tx.state, op.symbol, committed_at):
                            return False
                        trade = create_trade(op, sizing, arm, committed_at)
                        if trade["id"] not in tx.state["trades"]:
                            tx.state["trades"][trade["id"]] = trade
                            tx.event(
                                trade["id"] + ":pending",
                                "shadow_order",
                                trade,
                                (
                                    self.service._safe(
                                        shadow_alert(
                                            trade, secrets=self._notification_secrets
                                        )
                                    )
                                    if shadow_alerts_enabled(tx.state, self.desk.configured)
                                    else None
                                ),
                            )
                        return True

                    await self.store.update(create)
            # Additive observations keep each arm's result even when the legacy
            # shared decision below is overwritten by another arm/execution path.
            arm_decisions = {arm: (decision, risk_review)}
            if self.config.mode != "shadow" and review is not None:
                state = await self.store.read()
                account = state.get("account", {})
                outbox = await self.store.outbox_health()
                reasons = list(account.get("blockers", []))
                if (
                    not context_current
                    or context.get("live_blocked") is True
                    or context.get("policy_authority") is False
                ):
                    reasons.append("Required macro context is missing or stale")
                if context.get("event_blackout") is not False:
                    reasons.append("Official macro event blackout")
                if now - account.get("as_of", 0) > 30:
                    reasons.append("Exchange account snapshot is stale")
                if outbox["oldest_age"] > 300:
                    reasons.append("Telegram delivery delayed over 5 minutes")
                if (
                    not bid
                    or not ask
                    or (op.side == "Buy" and not op.stop < bid < op.target1)
                    or (op.side == "Sell" and not op.target1 < ask < op.stop)
                ):
                    reasons.append(
                        "Current quote has crossed the plan stop/first target or is unavailable"
                    )
                if not reasons:
                    positions = await self.client.position_info(op.symbol)
                    zeros = [p for p in positions if int(p.get("positionIdx", -1)) == 0]
                    leverage = number(zeros[0].get("leverage")) if zeros else None
                    if not leverage or leverage > 5 or leverage > inst.max_leverage:
                        reasons.append(
                            "Configured one-way leverage not verified within 5×"
                        )
                    if any(number(p.get("size"), 0) > 0 for p in positions):
                        reasons.append("Symbol already has an exchange position")
                if not reasons:
                    equity = account["equity"]
                    exposures = [
                        o
                        for o in state["orders"].values()
                        if o["status"] not in {"CLOSED", "CANCELLED", "REJECTED"}
                    ]
                    losses = await self._risk_snapshot(state, equity, None)
                    factor = context.get(
                        "long_multiplier" if op.side == "Buy" else "short_multiplier", 0
                    )
                    sizing = assess(
                        op,
                        inst,
                        equity,
                        profile=settings["profile"],
                        risk_pct=settings["risk_pct"],
                        exposures=exposures,
                        funding_rate_8h=funding_8h,
                        spread_pct=spread,
                        now=now,
                        regime_multiplier=factor,
                        **losses,
                    )
                    risk_review = {
                        "arm": self.config.mode,
                        "assessed_at": now,
                        "assessment": sizing,
                    }
                    reasons.extend(sizing["reasons"] if not sizing["allowed"] else [])
                if not reasons:
                    tiers = await self.client.risk_limits(op.symbol)
                    tier = next(
                        (
                            r
                            for r in sorted(
                                tiers, key=lambda r: float(r["riskLimitValue"])
                            )
                            if float(r["riskLimitValue"]) >= sizing["notional"]
                        ),
                        None,
                    )
                    mm = number(tier.get("maintenanceMargin")) if tier else None
                    # Conservative isolated estimate: omit maintenance deduction,
                    # reserve close fees, and require twice the stop distance.
                    if mm is None:
                        reasons.append("Maintenance-margin tier unavailable")
                    else:
                        buffer = sizing["entry"] * (1 / leverage - mm - 0.002)
                        if buffer < 2 * abs(sizing["entry"] - sizing["stop"]):
                            reasons.append("Estimated liquidation buffer insufficient")
                if not reasons:
                    sizing["qty_step"] = inst.qty_step
                    submitted = await self.execution.submit(
                        op, sizing, state["settings_version"]
                    )
                    decision = (
                        "Exchange intent recorded; awaiting confirmed fills"
                        if submitted
                        else "WAIT: candidate already submitted or risk state changed before reservation"
                    )
                else:
                    decision = "WAIT: " + "; ".join(reasons)
                arm_decisions[self.config.mode] = (
                    decision,
                    (
                        risk_review
                        if risk_review and risk_review["arm"] == self.config.mode
                        else None
                    ),
                )

            def record(tx):
                rec = tx.state["opportunities"].get(op.id)
                if rec:
                    if not isinstance(rec.get("per_arm_decisions"), dict):
                        rec["per_arm_decisions"] = {}
                    for label, (arm_decision, arm_review) in arm_decisions.items():
                        previous = rec["per_arm_decisions"].get(label)
                        rec["per_arm_decisions"][label] = {
                            "decision": arm_decision,
                            "updated_at": now,
                            "last_risk_review": (
                                arm_review
                                if arm_review is not None
                                else (
                                    previous.get("last_risk_review")
                                    if isinstance(previous, dict)
                                    else None
                                )
                            ),
                        }
                    old = rec.get("decision")
                    rec["decision"] = decision
                    if risk_review is not None:
                        rec["last_risk_review"] = risk_review
                    if old != decision:
                        key = (
                            "decision:"
                            + op.id
                            + ":"
                            + hashlib.sha256(decision.encode()).hexdigest()
                        )
                        tx.event(
                            key,
                            "decision",
                            {"id": op.id, "reason": decision},
                            sanitize_text(
                                self.service._safe(f"🎯 {op.symbol}\n{decision}")
                            ),
                        )

            await self.store.update(record)

    async def _update_shadow_symbols(self, component, symbols, update_symbol):
        """Keep one unavailable symbol from starving the rest of a recovery pass."""
        failed = 0
        for symbol in symbols:
            if self.stopping.is_set():
                return
            name = component + "_" + symbol
            try:
                await update_symbol(symbol)
                await self._health(name)
            except asyncio.CancelledError:
                raise
            except NotLeader:
                # Losing write authority is a worker failure, not a symbol fault.
                raise
            except Exception as exc:
                failed += 1
                LOG.warning("%s unavailable: %s", name, type(exc).__name__)
                try:
                    await self._health(name, exc)
                except NotLeader:
                    raise
                except Exception:
                    LOG.warning("Cannot persist %s health; recovery will retry", name)
        if failed:
            # The supervisor must not mark a partially completed pass healthy.
            # Successful symbols are committed; failed cursors remain retryable.
            raise RuntimeError(f"{component}: {failed} symbol updates failed")

    async def simulate(self):
        now = time.time()

        def retire(tx):
            allowed = set(self._entry_symbols(tx.state, now))
            selection = tx.state.get("universe", {})
            at = now
            if self.config.universe_mode == "dynamic" and selection.get("as_of"):
                at = min(now, selection["as_of"] + 86400)
            self._retire_pending(tx, allowed, at)

        await self.store.update(retire)
        state = await self.store.read()

        async def simulate_symbol(symbol):
            now = time.time()
            active = [
                t
                for t in state["trades"].values()
                if t["symbol"] == symbol and t["status"] in {"PENDING", "OPEN"}
            ]
            first = min(
                (
                    t["last_bar"] + 180000
                    if t.get("last_bar") is not None
                    else math.ceil(t["created_at"] / 180) * 180000
                )
                for t in active
            )
            end = int(now // 180) * 180000
            if first >= end:
                return
            # Bound each recovery pass; no missing candles are silently skipped.
            end = min(end, first + 10000 * 180000)
            bars = await self.client.candle_range(symbol, "3", first, end)
            daily, execution = await asyncio.gather(
                self.cache.candles(self.client, symbol, "D", 500, now),
                self.cache.candles(self.client, symbol, "240", 500, now),
            )
            daily = await self.store.candle_history(symbol, "D", daily)
            execution = await self.store.candle_history(symbol, "240", execution)

            def resolve(tx):
                for key, t in list(tx.state["trades"].items()):
                    if t["symbol"] != symbol or t["status"] not in {"OPEN", "PENDING"}:
                        continue
                    updated = advance(
                        t, bars, end / 1000, daily=daily, execution=execution
                    )
                    if bars and updated.get("last_bar") == bars[-1].open_time:
                        updated.update(mark_price=bars[-1].close, mark_at=end / 1000)
                    tx.state["trades"][key] = updated
                    if t["status"] != updated["status"]:
                        tx.event(
                            key + ":" + updated["status"],
                            "shadow_state",
                            updated,
                            (
                                self.service._safe(
                                    shadow_alert(
                                        updated, secrets=self._notification_secrets
                                    )
                                )
                                if shadow_alerts_enabled(tx.state, self.desk.configured)
                                else None
                            ),
                        )
                    if updated.get("data_error") or updated.get("data_gap"):
                        tx.event(
                            key + ":data:" + str(int(now // 900)),
                            "shadow_data_issue",
                            {"id": key},
                            (
                                f"⚠️ Shadow replay waiting for complete {symbol} candle history; P&L is not final."
                                if shadow_alerts_enabled(tx.state, self.desk.configured)
                                else None
                            ),
                        )

            await self.store.update(resolve)

        await self._update_shadow_symbols(
            "simulation",
            sorted(
                {
                    t["symbol"]
                    for t in state["trades"].values()
                    if t["status"] in {"PENDING", "OPEN"}
                }
            ),
            simulate_symbol,
        )

    async def funding(self):
        state = await self.store.read()
        pending = [
            t
            for t in state["trades"].values()
            if t["opened_at"] and not t["funding_complete"]
        ]

        async def fund_symbol(symbol):
            selected = [t for t in pending if t["symbol"] == symbol]
            start = min(t["opened_at"] for t in selected)
            end = time.time()
            rates = await self.client.funding_history(
                symbol, int(start * 1000), int(end * 1000)
            )

            def update(tx):
                for t in selected:
                    current = tx.state["trades"][t["id"]]
                    tx.state["trades"][t["id"]] = apply_funding(
                        current, rates, end, covered_from=start, history_complete=True
                    )

            await self.store.update(update)

        await self._update_shadow_symbols(
            "funding", sorted({t["symbol"] for t in pending}), fund_symbol
        )

    async def reconcile(self):
        if self.config.mode != "shadow":
            async with self.decision_lock:
                await self.execution.reconcile(self.instruments)

    async def poll(self):
        if not self.telegram:
            return
        await self.store.assert_leader()
        if not getattr(self.telegram, "ready", True):
            # Started while Telegram was unreachable: finish the identity check and
            # command menu now. Failures surface as this loop's errors and are retried.
            now = time.monotonic()
            if now - self._telegram_init_at < TELEGRAM_RETRY_INIT:
                return
            self._telegram_init_at = now
            await self.telegram.initialize()
            LOG.info("Telegram connected")
        state = await self.store.read()
        try:
            offset = await self.telegram.poll_once(state["telegram_offset"])
        except TelegramError as exc:
            offset = getattr(exc, "next_offset", None)
            if offset is not None:
                await self.store.update(
                    lambda tx: tx.state.update(
                        telegram_offset=max(tx.state["telegram_offset"], offset)
                    )
                )
            raise
        await self.store.update(lambda tx: tx.state.update(telegram_offset=offset))

    async def deliver(self):
        if not self.telegram:
            return
        for item in await self.store.pending_notifications():
            desk_message = item["key"].startswith("desk:")
            if self.desk_only and not (desk_message or item["key"].startswith("issue:")):
                # Queued by the engine before this deployment: never shown.
                await self.store.notification_result(item["key"], message_id="suppressed")
                continue
            try:
                text = sanitize_text(self.service._safe(item["text"]))
                if desk_message:
                    message = await self.telegram.send(text, html=True)
                else:
                    message = await self.telegram.send(text)
                await self.store.notification_result(item["key"], message_id=message)
            except Exception as exc:
                retry = getattr(exc, "retry_after", None) or min(
                    300, 2 ** min(item["attempts"] + 1, 8)
                )
                await self.store.notification_result(item["key"], retry_after=retry)
                break

    async def research(self):
        symbols = self._entry_symbols(await self.store.read(), time.time())
        if not symbols:
            return
        result = await self.ai.research(symbols)
        await self.store.update(lambda tx: tx.state.update(research=result))

    async def observe_shadows(self):
        await self.observer.resolve(time.time())

    async def refresh_dashboard(self):
        """Desk-only: keep one live dashboard pinned at the top of the chat.

        Each boot posts a fresh dashboard and pins it. Afterwards it is edited in
        place every 30 s while it shows the home screen; if the owner opened another
        screen on it, it returns home after PIN_IDLE_SECONDS without a tap.
        """
        if not self.telegram or not self.desk_only:
            return
        if self.desk.snapshot.get("status") != "live":
            return
        await self.store.assert_leader()
        state = await self.store.read()
        pin = dict(state.get("desk", {}).get("pin") or {})
        now = time.time()
        text, keyboard = await self.panel.home()
        if pin.get("boot") == self.store.owner and pin.get("message_id"):
            if pin.get("view") != "home" and now - float(pin.get("touched") or 0) < PIN_IDLE_SECONDS:
                return
            latest = (await self.store.read()).get("desk", {}).get("pin") or {}
            if latest.get("touched") != pin.get("touched"):
                return  # the owner tapped a button meanwhile
            if await self.telegram.edit(pin["message_id"], text, keyboard, html=True):
                if pin.get("view") != "home":
                    await self._save_pin({**pin, "view": "home"})
                return
        message_id = int(await self.telegram.send(text, keyboard, html=True))
        try:
            await self.telegram.pin(message_id, previous=pin.get("message_id"))
        except TelegramError:
            LOG.warning("Dashboard could not be pinned")
        await self._save_pin(
            {"message_id": message_id, "boot": self.store.owner, "view": "home", "touched": now, "sent_at": now}
        )

    async def _save_pin(self, pin):
        def write(tx):
            tx.state.setdefault("desk", {})["pin"] = pin

        await self.store.update(write)

    async def run(self):
        # All exceptions are supervised. Slow model requests never block stops,
        # Telegram polling, heartbeat or exchange reconciliation.
        if self.desk_only:
            loops = [
                ("lease", self.renew, 20),
                ("telegram", self.poll, 1),
                ("desk", self.desk.tick, 4),
                ("dashboard", self.refresh_dashboard, 30),
                ("outbox", self.deliver, 2),
            ]
            self.worker_tasks = [
                asyncio.create_task(self._loop(name, fn, seconds), name=name)
                for name, fn, seconds in loops
            ]
            try:
                await self.stopping.wait()
            finally:
                for task in self.worker_tasks:
                    task.cancel()
                await asyncio.gather(*self.worker_tasks, return_exceptions=True)
                try:
                    await self.cache.close()
                finally:
                    await self.store.close()
            if self._lease_failed:
                raise RuntimeError("Cloud lease failed; worker restart required")
            return
        loops = [
            ("lease", self.renew, 20),
            ("context", self.refresh_context, 900),
            ("risk", self.refresh_risk, 30),
            ("instruments", self.refresh_instruments, 3600),
            ("universe", self.refresh_universe, 300),
            ("scan", self.scan, self.config.scan_seconds),
            ("simulation", self.simulate, 30),
            ("shadow_observer", self.observe_shadows, 30),
            ("funding", self.funding, 900),
            ("reconcile", self.reconcile, 10),
            ("telegram", self.poll, 1),
            ("desk", self.desk.tick, 4),
            ("outbox", self.deliver, 2),
            ("references", self.references.refresh, 1800),
            ("research", self.research, 21600),
        ]
        self.worker_tasks = [
            asyncio.create_task(self._loop(name, fn, seconds), name=name)
            for name, fn, seconds in loops
        ]
        self.worker_tasks.append(
            asyncio.create_task(self.review_worker(), name="ai_reviews")
        )
        try:
            await self.stopping.wait()
        finally:
            for task in self.worker_tasks:
                task.cancel()
            await asyncio.gather(*self.worker_tasks, return_exceptions=True)
            try:
                await self.cache.close()
            finally:
                await self.store.close()
        if self._lease_failed:
            # __main__.main already maps runtime exceptions to exit status 1.
            # A normal SIGTERM still drains successfully without this exception.
            raise RuntimeError("Cloud lease failed; worker restart required")
