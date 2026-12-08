import asyncio
import math

from apex_bot import scanner
from apex_bot.desk import Desk, normalize_settings


def _bars(closes, span=scanner.DAY_MS, start=1_700_000_000_000, vols=None):
    out = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i else c
        out.append(
            {
                "t": start + i * span,
                "o": prev,
                "h": max(prev, c) * 1.004,
                "l": min(prev, c) * 0.996,
                "c": c,
                "v": (vols[i] if vols else 1e6),
            }
        )
    return out


def test_indicators_match_engine_conventions():
    assert scanner.ema([1, 2, 3], 2)[0] == 1
    assert scanner.rsi([1, 1, 1])[0] == 50
    assert scanner.rsi([1, 2, 3])[-1] == 100.0
    assert scanner.jround(2.25, 1) == 2.3  # JS Math.round rounds halves up
    assert scanner.med([3, 1, 2, 4]) == 3  # sorted[floor(n/2)]
    assert scanner.klass("", "BTC") == "Crypto"
    assert scanner.klass("xyz", "xyz:GOLD") == "Commodity"
    assert scanner.klass("xyz", "xyz:TSLA") == "Stock"


def test_daily_setup_finds_pullback_in_uptrend():
    # long rise, a sharp impulse, then a pullback towards the 0.5-0.618 zone
    closes = [100 + i * 0.3 for i in range(220)]
    peak = closes[-1]
    closes += [peak - i * 1.5 for i in range(1, 11)]  # a swing low first
    low = closes[-1]
    closes += [low + i * 3.0 for i in range(1, 16)]  # impulse
    top = closes[-1]
    closes += [top - i * 2.0 for i in range(1, 12)]  # pullback on lighter volume
    vols = [1e6] * (len(closes) - 11) + [5e5] * 11
    setup = scanner.daily_setup(_bars(closes, vols=vols))
    assert setup is not None
    assert setup["long"] is True
    assert setup["zone_lo"] < setup["zone_hi"] < setup["t1"]
    assert setup["stop"] < setup["invalidation"] < setup["zone_lo"]
    assert setup["rr_t1"] >= 1.5 and setup["rr_blend"] >= 2.5
    assert 0 < setup["base_score"] <= 10


def test_no_setup_without_trend_or_history():
    assert scanner.daily_setup(_bars([100.0] * 100)) is None
    assert scanner.daily_setup(_bars([100 + math.sin(i / 3) for i in range(260)])) is None


def test_zone_state_and_rr():
    setup = {"long": True, "zone_lo": 90.0, "zone_hi": 95.0, "invalidation": 86.0, "stop": 84.0, "t1": 110.0, "t2": 130.0}
    assert scanner.zone_state(setup, 92) == "in"
    assert scanner.zone_state(setup, 89) == "through"  # 1.1% through
    assert scanner.zone_state(setup, 87) == ""  # >2% through
    assert scanner.zone_state(setup, 85) == ""  # past invalidation
    assert scanner.zone_state(setup, 100) == ""
    rr1, rrb = scanner.rr_from(setup, 92)
    assert round(rr1, 2) == 2.25 and rrb > rr1


def test_decide_needs_entry_trigger_and_score():
    setup = {
        "long": True, "zone_lo": 90.0, "zone_hi": 95.0, "invalidation": 86.0, "stop": 84.0,
        "t1": 110.0, "t2": 130.0, "base_score": 6.0,
    }
    # 4H: a drop into the zone making a lower high, then a close above it
    closes = [100 - i * 0.1 for i in range(80)] + [94 - i * 0.3 for i in range(15)] + [90 + i * 0.6 for i in range(8)]
    h4 = _bars(closes, span=scanner.H4_MS)
    ok, det = scanner.decide(setup, h4, h4[-1]["c"], 0.05)
    assert det["zone"] in ("in", "through", "")
    if det["trigger"] == "entry" and det["zone"]:
        assert ok and det["score"] >= 7
    low = dict(setup, base_score=4.0)
    ok_low, _ = scanner.decide(low, h4, h4[-1]["c"], 0.05)
    assert not ok_low  # 4 + 1.5 < 7


def test_desk_offers_scanner_only_when_running():
    class Store:
        pass

    with_scan = Desk(Store(), None, scanner=object(), engine_books=False)
    without = Desk(Store(), None, engine_books=False)
    raw = {"book": "scanner"}
    assert with_scan.effective(raw)["book"] == "scanner"
    assert without.effective(raw)["book"] == "shadow_book"
    assert normalize_settings({"book": "scanner"})["book"] == "scanner"


def test_scanner_signals_expire_and_never_repeat_a_leg():
    now = [1_800_000_000.0]
    src = scanner.ScannerSource(None, clock=lambda: now[0])
    m = {"coin": "BTC", "cls": "Crypto", "px": 92.0}
    setup = {"long": True, "stop": 84.0, "t1": 110.0, "t2": 130.0, "leg_t": 123, "factors": ["x"]}
    det = {"score": 7.5, "zone": "in", "rr1": 2.2, "rrb": 3.5}
    bar = int(now[0] * 1000)
    assert src._emit(m, setup, det, bar) == 1
    assert src._emit(m, setup, det, bar) == 0  # same leg: once
    sig = next(iter(src.signals.values()))
    assert sig["status"] == "PENDING" and sig["side"] == "Buy" and sig["limit"] == 92.0
    now[0] += 5 * 3600
    src._expire()
    assert sig["status"] == "EXPIRED"


def test_refresh_disabled_is_harmless():
    src = scanner.ScannerSource(None, enabled=False)
    assert asyncio.run(src.refresh()) is False
    assert src.error == "not configured"
