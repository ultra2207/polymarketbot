"""Queue-aware quote placement and the worst-case fill tail.

The 2026-12-10 paper gate bought YES 215.19 @ 0.76 against a 0.73 best bid
(mid 0.765): the quote improved the bid by 3c, rested at ``queue_ahead == 0``
and was filled by the first seller print, then unwound at a 10.5c cross. The
fill model had priced CVaR95 2.53c. These tests pin the two corrections:

* a quote that would improve the touch joins the touch instead (rests behind
  the existing size) unless the measured **worst-case** tail - high quantile,
  never CVaR95 - is inside the quote's measured budget;
* the worst-case estimator reads p99/max and refuses to invent a bound when the
  cell carries neither.
"""

from __future__ import annotations

import json

import pytest

from polymarketbot.live import quoting as quoting_mod
from polymarketbot.live.quoting import QuotingMixin
from polymarketbot.strategy.reward import fill_measurement
from polymarketbot.strategy.reward import measurement as measurement_mod

TICK = 0.01
BEST_BID = 0.73
BEST_ASK = 0.80
MID = 0.765
MAX_SPREAD = 6.5
SIZE = 215.19
DAILY_REWARD = 42.0


class _BookEngine(QuotingMixin):
    """Minimal engine surface the placement gate reads."""

    condition_id = "0x02da7a29f23d9698cae982f0e2ca60f7fb008000000000000000000000000000"

    def __init__(self, bid: float, ask: float) -> None:
        self._best_bids = {"YES": bid, "NO": 1.0 - ask}
        self._best_asks = {"YES": ask, "NO": 1.0 - bid}
        self.tick_size = TICK
        self.quote_size = SIZE
        self.rewards_max_spread = MAX_SPREAD
        self.daily_reward_rate = DAILY_REWARD

    def get_best_bid_ask(self, token_side):
        tok = str(token_side).upper()
        return self._best_bids.get(tok), self._best_asks.get(tok)

    def round_quote_price(self, price, token_side):
        tick = float(self.tick_size)
        return round(round(float(price) / tick) * tick, 6)


@pytest.fixture
def engine():
    return _BookEngine(BEST_BID, BEST_ASK)


def _clear_caches() -> None:
    fill_measurement._MARKOUT_WORST_CACHE.clear()
    fill_measurement._MARKOUT_WORST_LOGGED.clear()
    fill_measurement._MARKOUT_TAIL_CACHE.clear()
    fill_measurement._MARKOUT_TAIL_LOGGED.clear()


# ---------------------------------------------------------------------------
# Placement: the failure that cost the fill
# ---------------------------------------------------------------------------

def test_front_quote_joins_the_touch_when_worst_case_tail_is_above_budget(
    monkeypatch, engine
):
    # Measured worst case 10.5c (the realised cross). The quote captures 0.5c
    # at entry plus a negligible reward over the priced horizon.
    monkeypatch.setattr(quoting_mod, "markout_worst_case_cents", lambda *a, **k: 10.5)
    price = engine._queue_aware_quote_price(
        "YES", "BUY", 0.76, mid=MID, size=SIZE
    )
    # The 0.76 front quote is never produced: the order joins the 0.73 bid.
    assert price == pytest.approx(BEST_BID)
    assert price < 0.76


def test_cvar95_alone_does_not_authorize_the_front(monkeypatch, engine):
    # No p99/max in the tape: the worst-case estimator returns None even though
    # CVaR95 is measured at 2.53c. The front must still be refused.
    monkeypatch.setattr(quoting_mod, "markout_worst_case_cents", lambda *a, **k: None)
    price = engine._queue_aware_quote_price(
        "YES", "BUY", 0.76, mid=MID, size=SIZE
    )
    assert price == pytest.approx(BEST_BID)


def test_front_allowed_only_when_worst_case_fits_the_measured_budget(
    monkeypatch, engine
):
    # Worst case 0.40c is inside the 0.50c entry edge + the reward over the
    # priced horizon; the front is then authorized with its basis.
    monkeypatch.setattr(quoting_mod, "markout_worst_case_cents", lambda *a, **k: 0.40)
    allowed, basis = engine._front_queue_authorized(
        tok="YES",
        side="BUY",
        price=0.76,
        size=SIZE,
        mid=MID,
        best_bid=BEST_BID,
        best_ask=BEST_ASK,
    )
    assert allowed is True
    assert basis["worst_case_cents"] == pytest.approx(0.40)
    assert basis["cross_cents"] == pytest.approx(3.5)
    assert basis["budget_cents"] >= basis["cross_cents"]
    assert basis["edge_cents"] == pytest.approx(0.5)
    assert basis["horizon_s"] is None  # unmeasured cadence is not invented
    assert engine._queue_aware_quote_price(
        "YES", "BUY", 0.76, mid=MID, size=SIZE
    ) == pytest.approx(0.76)


def test_quote_already_at_or_behind_the_touch_is_unchanged(monkeypatch, engine):
    monkeypatch.setattr(quoting_mod, "markout_worst_case_cents", lambda *a, **k: 10.5)
    # At the touch, and behind it: no improvement, so no front exposure.
    assert engine._queue_aware_quote_price(
        "YES", "BUY", 0.73, mid=MID, size=SIZE
    ) == pytest.approx(0.73)
    assert engine._queue_aware_quote_price(
        "YES", "BUY", 0.72, mid=MID, size=SIZE
    ) == pytest.approx(0.72)


def test_back_of_queue_outside_the_band_refuses_the_quote(monkeypatch):
    # A 0.60 best bid is 16.5c from the 0.765 mid, beyond the 6.5c band: join
    # it and the quote cannot score. The measured worst case (20c) also exceeds
    # the 16.5c unwind cost, so the front is refused too and the placement is
    # refused, not rested out of band.
    monkeypatch.setattr(quoting_mod, "markout_worst_case_cents", lambda *a, **k: 20.0)
    engine = _BookEngine(0.60, 0.80)
    assert engine._queue_aware_quote_price(
        "YES", "BUY", 0.76, mid=MID, size=SIZE
    ) is None


# ---------------------------------------------------------------------------
# Worst-case estimator: high quantile, never CVaR95
# ---------------------------------------------------------------------------

def _write_markout(tmp_path, cells):
    path = tmp_path / "ctf_maker_markout.json"
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return path


def test_worst_case_uses_p99_before_max_and_ignores_cvar95(tmp_path, monkeypatch):
    _clear_caches()
    path = _write_markout(
        tmp_path,
        [
            {
                "tick": TICK,
                "horizon_s": 30.0,
                "fills": 40,
                "cvar95_markout_usd_per_share": 0.0253,
                "p99_markout_usd_per_share": 0.105,
                "max_markout_usd_per_share": 0.20,
            }
        ],
    )
    monkeypatch.setattr(measurement_mod, "DEFAULT_MAKER_MARKOUT_PATH", path)
    # CVaR95 is 2.53c; the high quantile the front gate must use is 10.5c.
    assert fill_measurement.markout_tail_cents(TICK, 30.0) == pytest.approx(2.53)
    assert fill_measurement.markout_worst_case_cents(TICK, 30.0) == pytest.approx(10.5)
    _clear_caches()


def test_worst_case_falls_back_to_max_when_p99_is_absent(tmp_path, monkeypatch):
    _clear_caches()
    path = _write_markout(
        tmp_path,
        [
            {
                "tick": TICK,
                "horizon_s": 30.0,
                "fills": 40,
                "cvar95_markout_usd_per_share": 0.0253,
                "max_markout_usd_per_share": 0.14,
            }
        ],
    )
    monkeypatch.setattr(measurement_mod, "DEFAULT_MAKER_MARKOUT_PATH", path)
    assert fill_measurement.markout_worst_case_cents(TICK, 30.0) == pytest.approx(14.0)
    _clear_caches()


def test_worst_case_is_unmeasured_when_only_cvar95_exists(tmp_path, monkeypatch):
    _clear_caches()
    path = _write_markout(
        tmp_path,
        [
            {
                "tick": TICK,
                "horizon_s": 30.0,
                "fills": 40,
                "cvar95_markout_usd_per_share": 0.0253,
            }
        ],
    )
    monkeypatch.setattr(measurement_mod, "DEFAULT_MAKER_MARKOUT_PATH", path)
    assert fill_measurement.markout_worst_case_cents(TICK, 30.0) is None
    _clear_caches()
