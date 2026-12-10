"""Shutdown inventory flattening against the deterministic paper venue."""

from __future__ import annotations

import time

import pytest

from polymarketbot.fees import schedule_for_market
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.paper_venue import (
    PaperClobClient,
    PaperCtfClient,
    PaperVenueState,
)

CID = "0xpaper_shutdown_cid"
YES_TOKEN = "90001"
NO_TOKEN = "90002"


def _zero_fee():
    return schedule_for_market({"conditionId": CID, "feesEnabled": False})


def _build(tmp_path, *, cash: float = 3000.0, min_order_usd: float | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    state = PaperVenueState(initial_cash=cash, uses_relayer=True, _injected_rtt_ms=1.0)
    state.register_market(
        CID, YES_TOKEN, NO_TOKEN, tick_size=0.01, fee_schedule=_zero_fee()
    )
    clob = PaperClobClient(state)
    # The paper client would otherwise probe the live taker-delay endpoint.
    clob.get_taker_delay_s = lambda _condition_id: (False, None)
    ctf = PaperCtfClient(state, uses_relayer=True)
    engine = RealMoneyTradingEngine(
        condition_id=CID,
        asset_id_yes=YES_TOKEN,
        asset_id_no=NO_TOKEN,
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=cash,
        quote_size=10.0,
        spread_offset_cents=1.0,
        auto_merge_threshold=1.0,
        min_order_usd=min_order_usd,
        fee_schedule=_zero_fee(),
        db_path=str(tmp_path / "shutdown_flatten.db"),
        ledger_path=str(tmp_path / "shutdown_flatten.ledger.json"),
        dry_run=False,
        book_stale_seconds=5.0,
    )
    return state, clob, engine


def _seed_inventory(engine, state, *, yes: float, no: float, yes_cost: float = 0.0, no_cost: float = 0.0) -> None:
    with state._lock:
        state.erc1155_balances[YES_TOKEN] = float(yes)
        state.erc1155_balances[NO_TOKEN] = float(no)
    engine.shares_yes = float(yes)
    engine.shares_no = float(no)
    engine.avg_cost_yes = float(yes_cost)
    engine.avg_cost_no = float(no_cost)


def _seed_book(engine, state, *, bid: float, ask: float, bid_size: float = 1000.0) -> None:
    now = time.time()
    levels = {"bids": [(bid, bid_size)], "asks": [(ask, bid_size)]}
    state.on_book(YES_TOKEN, bids=levels["bids"], asks=levels["asks"], ts=now)
    engine.on_book_update("YES", levels["bids"], levels["asks"], timestamp=now)


@pytest.fixture(autouse=True)
def _paper_merge_flight(monkeypatch):
    monkeypatch.setattr(
        "polymarketbot.live.paper_venue.load_measured_block_interval_s", lambda: 0.0
    )


@pytest.mark.parametrize("shares,price", [(190.0, 0.26), (133.0, 0.44)])
def test_flatten_one_sided_exits_at_displayed_depth(tmp_path, shares, price) -> None:
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=shares, no=0.0, yes_cost=price)
        _seed_book(engine, state, bid=price, ask=round(price + 0.02, 2))
        cash_before = engine.cash

        report = engine.flatten_inventory()

        assert engine.shares_yes == pytest.approx(0.0, abs=1e-9)
        assert engine.shares_no == pytest.approx(0.0, abs=1e-9)
        assert report["flat"] is True
        assert report["filled_yes"] == pytest.approx(shares)
        assert report["residual_yes"] == pytest.approx(0.0)
        # A marketable exit pays the displayed spread and nothing is inferred.
        assert report["spread_cost_usd"] == pytest.approx(0.01 * shares)
        assert report["proceeds_usd"] == pytest.approx(shares * price)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
        assert engine.cash == pytest.approx(cash_before + shares * price)
    finally:
        engine.close()


def _deskew_rows(db_path) -> list[tuple]:
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute(
            "SELECT pathway, urgency, target_token, action_side, price, size, reason "
            "FROM deskew_events ORDER BY id"
        )
        try:
            return list(cur.fetchall())
        finally:
            cur.close()
    finally:
        conn.close()


def test_the_flatten_cross_is_recorded_in_deskew_events(tmp_path) -> None:
    """The shutdown exit is a Tier-2 cross and belongs in the audit table.

    Run 2 (2026-12-10 02:51:14) and run 4 both flattened through this path; the
    flight was logged as a Tier-2 cross and ``deskew_events`` stayed empty.
    """
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=133.0, no=0.0, yes_cost=0.44)
        _seed_book(engine, state, bid=0.44, ask=0.46)

        report = engine.flatten_inventory()

        assert report["flat"] is True
        rows = _deskew_rows(tmp_path / "shutdown_flatten.db")
        assert len(rows) == 1
        pathway, urgency, token, side, price, size, reason = rows[0]
        assert (pathway, token, side) == ("DIRECT_CROSS", "YES", "SELL")
        assert urgency == "CRITICAL_PANIC"
        assert size == pytest.approx(133.0)
        assert price == pytest.approx(0.44)
        assert reason.startswith("shutdown flatten approved")
        assert "shutdown flatten: the residual inventory" in reason
    finally:
        engine.close()


def test_a_flat_engine_flattens_nothing_and_writes_nothing(tmp_path) -> None:
    """Run 4 (04:29-05:33): zero fills, zero positions, so zero crosses.

    Nothing to flatten is not an attempt: no order, no flight, no row. The
    audit must read the empty table as "the engine was flat", not as a missing
    recorder.
    """
    _state, _clob, engine = _build(tmp_path)
    try:
        assert engine.shares_yes == 0.0 and engine.shares_no == 0.0

        report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["filled_yes"] == 0.0 and report["filled_no"] == 0.0
        assert _deskew_rows(tmp_path / "shutdown_flatten.db") == []
    finally:
        engine.close()


def test_shutdown_sequence_flattens_two_one_sided_markets(tmp_path) -> None:
    """Cancel-all then flatten, per engine, for both G3k one-sided positions."""
    for index, (shares, price) in enumerate(((190.0, 0.26), (133.0, 0.44))):
        state, _clob, engine = _build(tmp_path / str(index))
        try:
            _seed_inventory(engine, state, yes=shares, no=0.0, yes_cost=price)
            _seed_book(engine, state, bid=price, ask=round(price + 0.02, 2))
            engine.halt_trading("shutdown", False)
            assert engine.cancel_all_quotes() is True

            report = engine.flatten_inventory()

            assert report["flat"] is True
            assert report["filled_yes"] == pytest.approx(shares)
            assert engine.shares_yes == pytest.approx(0.0)
            assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
        finally:
            engine.close()


def test_flatten_retries_until_the_displayed_depth_is_exhausted(tmp_path) -> None:
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28, bid_size=40.0)
        original_execute = engine._execute_flatten_exit

        def _consume_and_clear(tok, size, limit_price, report):
            result = original_execute(tok, size, limit_price, report)
            # The sweep consumed the only displayed level; the next REST read
            # sees an empty book, so the loop must stop rather than invent
            # depth for the residual.
            engine._book_ts["YES"] = 0.0
            engine._book_ts["NO"] = 0.0
            clob.get_order_book = lambda _token_id: {"bids": [], "asks": []}
            return result

        engine._execute_flatten_exit = _consume_and_clear
        report = engine.flatten_inventory()

        # Only the 40 displayed shares may fill; the rest stays as a residual
        # with a depth refusal instead of a bounded-attempt message.
        assert engine.shares_yes == pytest.approx(150.0)
        assert report["filled_yes"] == pytest.approx(40.0)
        assert report["residual_yes"] == pytest.approx(150.0)
        assert report["flat"] is False
        reason = next(r for r in report["reasons"] if "exit refused" in r)
        assert reason.startswith("YES exit refused:")
        assert "150.00 shares left" in reason
        assert "bid" in reason
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(150.0)
    finally:
        engine.close()


def test_flatten_stale_book_without_rest_reader_leaves_residual(tmp_path) -> None:
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)
        engine._book_ts["YES"] = time.time() - 60.0
        # The paper client now exposes the venue's own REST book read; this
        # case is the client that has no book-read path at all.
        _clob.get_order_book = None
        cash_before = engine.cash

        report = engine.flatten_inventory()

        assert engine.shares_yes == pytest.approx(190.0)
        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(190.0)
        # Stale alone is no longer the refusal: the REST read was unavailable.
        assert any(
            "book refresh unavailable" in reason for reason in report["reasons"]
        )
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(190.0)
        assert engine.cash == pytest.approx(cash_before)
    finally:
        engine.close()


def test_flatten_refreshes_stale_book_over_rest_and_exits(tmp_path) -> None:
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)
        engine._book_ts["YES"] = time.time() - 60.0
        calls: list[str] = []

        def _rest_book(token_id: str) -> dict:
            calls.append(str(token_id))
            if str(token_id) == YES_TOKEN:
                return {
                    "bids": [{"price": "0.26", "size": "500"}],
                    "asks": [{"price": "0.28", "size": "500"}],
                }
            return {
                "bids": [{"price": "0.72", "size": "500"}],
                "asks": [{"price": "0.74", "size": "500"}],
            }

        clob.get_order_book = _rest_book

        report = engine.flatten_inventory()

        assert set(calls) == {YES_TOKEN, NO_TOKEN}
        assert report["flat"] is True
        assert report["filled_yes"] == pytest.approx(190.0)
        assert engine.shares_yes == pytest.approx(0.0)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
        # The REST refresh and the exit each paid the measured 1 ms flight.
        assert float(report["budget_s"]) >= 0.002 - 1e-9
    finally:
        engine.close()


def test_flatten_rest_failure_documents_residual(tmp_path) -> None:
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)
        engine._book_ts["YES"] = time.time() - 60.0

        def _rest_failure(_token_id: str):
            raise RuntimeError("REST book read unavailable")

        clob.get_order_book = _rest_failure

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(190.0)
        assert engine.shares_yes == pytest.approx(190.0)
        assert any(
            "book refresh failed" in reason
            and "REST book read unavailable" in reason
            for reason in report["reasons"]
        )
        # The measured flight was paid before the read was attempted.
        assert float(report["budget_s"]) >= 0.001 - 1e-9
    finally:
        engine.close()


def test_flatten_books_no_fill_when_venue_rejects_exit(tmp_path) -> None:
    state, _clob, engine = _build(tmp_path)
    try:
        # The venue holds no shares for this token, so a SELL must be rejected
        # and the engine must not book the requested size as a fill.
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        state.erc1155_balances[YES_TOKEN] = 0.0
        _seed_book(engine, state, bid=0.26, ask=0.28)
        cash_before = engine.cash

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert engine.shares_yes == pytest.approx(190.0)
        assert engine.cash == pytest.approx(cash_before)
        assert any("filled nothing" in reason for reason in report["reasons"])
    finally:
        engine.close()


def test_flatten_merges_complete_sets(tmp_path) -> None:
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(
            engine, state, yes=100.0, no=100.0, yes_cost=0.40, no_cost=0.40
        )
        cash_before = engine.cash

        report = engine.flatten_inventory()

        assert report["merged_sets"] == pytest.approx(100.0)
        assert report["flat"] is True
        assert report["residual_yes"] == pytest.approx(0.0)
        assert report["residual_no"] == pytest.approx(0.0)
        assert not any("complete sets left" in reason for reason in report["reasons"])
        assert engine.shares_yes == pytest.approx(0.0)
        assert engine.shares_no == pytest.approx(0.0)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
        assert state.erc1155_balances[NO_TOKEN] == pytest.approx(0.0)
        assert engine.cash == pytest.approx(cash_before + 100.0)
    finally:
        engine.close()


def test_flatten_refuses_exit_below_min_order_notional(tmp_path) -> None:
    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=80.0, no=0.0, yes_cost=0.20)
        # Only 2 displayed shares: $0.40 at the plan price is below the venue's
        # $5 minimum, so the plan must refuse before any order is submitted.
        _seed_book(engine, state, bid=0.20, ask=0.22, bid_size=2.0)

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(80.0)
        assert engine.shares_yes == pytest.approx(80.0)
        assert state.orders == {}
        assert any(
            "notional is below min_order_usd $5.00" in reason
            for reason in report["reasons"]
        )
        assert not any("filled nothing" in reason for reason in report["reasons"])
    finally:
        engine.close()


def test_flatten_exits_through_a_wide_displayed_spread(tmp_path) -> None:
    """Run 2026-12-09 09:57:57: a 24.7c-wide book refused a shutdown exit.

    Two YES positions (73 + 20 shares) stayed open because the displayed spread
    exceeded the market's reward band. The band bounds how far down the book the
    exit may walk, not whether an exit-level position may be sold: the exit now
    sells into the displayed bid and reports the spread it paid.
    """
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=1024.0, no=0.0, yes_cost=0.50)
        # 20.0c bid / 29.4c ask = 9.4c spread.
        _seed_book(engine, state, bid=0.20, ask=0.294, bid_size=2000.0)

        report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["filled_yes"] == pytest.approx(1024.0)
        assert engine.shares_yes == pytest.approx(0.0)
        # Sold into the displayed bid, not below it.
        assert report["proceeds_usd"] == pytest.approx(1024.0 * 0.20)
        # Half the displayed spread is the realized cost against mid.
        assert report["spread_cost_usd"] == pytest.approx(1024.0 * (0.247 - 0.20))
        assert any(
            "displayed spread $0.094" in reason for reason in report["reasons"]
        )
    finally:
        engine.close()


def test_flatten_reports_the_book_that_blocks_an_empty_band(tmp_path) -> None:
    """A refusal must carry the venue book, not just a threshold."""
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        # Best bid 0.26 but every displayed level sits below the depth band.
        now = time.time()
        bids = [{"price": 0.10, "size": 500.0}]
        asks = [{"price": 0.30, "size": 500.0}]
        state.on_book(YES_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("YES", bids, asks, timestamp=now)
        engine._best_bids["YES"] = 0.26

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(190.0)
        reason = next(
            r for r in report["reasons"] if "no displayed bid depth" in r
        )
        assert "bid $0.260" in reason and "ask $0.300" in reason
    finally:
        engine.close()


def test_shutdown_flatten_books_one_refused_and_one_accepted_exit(tmp_path) -> None:
    """One venue refusal leaves a reported residual; the other exit fills."""
    from types import SimpleNamespace

    state_a, clob_a, engine_a = _build(tmp_path / "refused")
    state_b, _clob_b, engine_b = _build(tmp_path / "accepted")
    try:
        _seed_inventory(engine_a, state_a, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine_a, state_a, bid=0.26, ask=0.28)
        clob_a.place_order = lambda **_kwargs: SimpleNamespace(
            success=False, order_id="", error_message="venue refused the exit"
        )
        report_a = engine_a.flatten_inventory()

        _seed_inventory(engine_b, state_b, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine_b, state_b, bid=0.26, ask=0.28)
        report_b = engine_b.flatten_inventory()

        # Refused: no phantom fill, the residual is reported, nothing booked.
        assert report_a["flat"] is False
        assert report_a["filled_yes"] == pytest.approx(0.0)
        assert report_a["residual_yes"] == pytest.approx(190.0)
        assert engine_a.shares_yes == pytest.approx(190.0)
        assert state_a.erc1155_balances[YES_TOKEN] == pytest.approx(190.0)
        assert any("filled nothing" in r for r in report_a["reasons"])

        # Accepted: flat, with the venue-reported proceeds.
        assert report_b["flat"] is True
        assert engine_b.shares_yes == pytest.approx(0.0)
        assert report_b["proceeds_usd"] == pytest.approx(190.0 * 0.26)
    finally:
        engine_a.close()
        engine_b.close()


def test_flatten_deadline_already_passed_starts_no_exit(tmp_path) -> None:
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)

        report = engine.flatten_inventory(deadline_ts=time.monotonic())

        assert report["filled_yes"] == pytest.approx(0.0)
        assert engine.shares_yes == pytest.approx(190.0)
        assert state.orders == {}
        assert any(
            "exit refused: flatten deadline reached" in reason
            for reason in report["reasons"]
        )
    finally:
        engine.close()


def test_flatten_submits_when_the_deadline_passes_during_read_plan(tmp_path) -> None:
    """Run 2026-12-09 11:16:02: 13.59 sellable YES were left unsubmitted.

    ``deadline_ts`` bounds *starting* work. Once the read/plan phase has
    produced a plan (two refreshes and a measured flight already paid), the
    order is submitted immediately and the supervisor lets it land — refusing
    there can only strand a sellable position.
    """
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)
        engine._book_ts["YES"] = time.time() - 60.0

        def _slow_rest_book(token_id: str) -> dict:
            time.sleep(0.03)
            if str(token_id) == YES_TOKEN:
                return {
                    "bids": [{"price": "0.26", "size": "500"}],
                    "asks": [{"price": "0.28", "size": "500"}],
                }
            return {
                "bids": [{"price": "0.72", "size": "500"}],
                "asks": [{"price": "0.74", "size": "500"}],
            }

        clob.get_order_book = _slow_rest_book
        deadline_ts = time.monotonic() + 0.02

        report = engine.flatten_inventory(deadline_ts=deadline_ts)

        assert report["filled_yes"] == pytest.approx(190.0)
        assert engine.shares_yes == pytest.approx(0.0)
        assert report["flat"] is True
        assert not any("not submitted" in reason for reason in report["reasons"])
    finally:
        engine.close()


def test_flatten_exit_submitted_before_deadline_still_lands(tmp_path) -> None:
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)

        original_place = clob.place_order

        def _slow_landing(*args, **kwargs):
            result = original_place(*args, **kwargs)
            # The venue record lands after the phase deadline; the submitted
            # exit must still be reconciled and counted.
            time.sleep(0.08)
            return result

        clob.place_order = _slow_landing

        report = engine.flatten_inventory(deadline_ts=time.monotonic() + 0.05)

        assert report["filled_yes"] == pytest.approx(190.0)
        assert engine.shares_yes == pytest.approx(0.0)
        assert report["flat"] is True
        assert not any("filled nothing" in reason for reason in report["reasons"])
    finally:
        engine.close()


def test_audit_parser_documents_only_venue_bound_exit_refusals(tmp_path) -> None:
    """A residual is excused only by a book-refusal reason, never by the deadline.

    Run 2026-12-09 11:16:02's residual reason was the supervisor's own deadline
    ("YES exit not submitted: flatten deadline reached during read/plan"). That
    is not a venue bound, so the audit must keep flagging such a market while
    accepting a refusal that names the book (depth, min order, crossed book).
    """
    from polymarketbot.tools.paper_run_audit import _shutdown_exit_refusals

    log = tmp_path / "app.log"
    log.write_text(
        "2026-12-09 11:16:02 IST | WARNING | real_money_engine | lifecycle.py:263 | "
        "[SHUTDOWN] Flatten 0x8488ccf93e: YES exit refused: flatten deadline "
        "reached; 13.59 shares left\n"
        "2026-12-09 11:16:02 IST | WARNING | real_money_engine | lifecycle.py:263 | "
        "[SHUTDOWN] Flatten 0x025b744b6c: YES exit refused: no displayed bid depth "
        "at/above $0.110 (book: bid $0.160 / ask $0.200, 1 displayed bid level(s), "
        "0 shares inside the band); 20.00 shares left\n"
        "2026-12-09 11:16:03 IST | WARNING | real_money_engine | lifecycle.py:263 | "
        "[SHUTDOWN] Flatten 0x0a2b9c4d11: YES exit refused: the venue "
        "filled nothing at $0.420; 13.59 shares left\n"
        "2026-12-09 11:16:04 IST | WARNING | real_money_engine | lifecycle.py:263 | "
        "[SHUTDOWN] Flatten 0x0b3c1d5e22: YES exit refused: no measured flight; "
        "8.00 shares left\n",
        encoding="utf-8",
    )

    documented = _shutdown_exit_refusals(
        log, "2026-12-09 10:00:00", "2026-12-09 12:00:00"
    )

    # The deadline refusal and the missing measurement are the engine's own
    # bounds, so they document nothing; a submitted exit that the displayed
    # book did not fill does.
    assert documented == {"0x025b744b6c", "0x0a2b9c4d11"}


def test_flatten_sells_into_a_complement_mirrored_bid(tmp_path) -> None:
    """Run 2026-12-09 13:56:32: a $0.210 YES bid with 0 parsed levels.

    Only the NO book had arrived. A YES bid at $0.210 *is* a NO ask at $0.790,
    so the exit must mirror that displayed depth (1330 shares, ~$279) instead
    of refusing a sellable position because the YES side had no snapshot.
    """
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=1330.0, no=0.0, yes_cost=0.30)
        now = time.time()
        no_bids = [(0.29, 1500.0)]
        no_asks = [(0.79, 1500.0)]
        state.on_book(NO_TOKEN, bids=no_bids, asks=no_asks, ts=now)
        engine.on_book_update("NO", no_bids, no_asks, timestamp=now)
        cash_before = engine.cash

        report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["filled_yes"] == pytest.approx(1330.0)
        assert report["residual_yes"] == pytest.approx(0.0)
        assert report["proceeds_usd"] == pytest.approx(1330.0 * 0.21)
        assert engine.cash == pytest.approx(cash_before + 1330.0 * 0.21)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
    finally:
        engine.close()


def test_flatten_refuses_a_genuinely_empty_book_with_its_evidence(tmp_path) -> None:
    """No displayed bid at all refuses, naming the book it priced."""
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        now = time.time()
        engine.on_book_update("YES", [], [], timestamp=now)
        engine.on_book_update("NO", [], [], timestamp=now)
        engine._best_bids["YES"] = 0.21
        engine._best_asks["YES"] = 0.71

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(190.0)
        assert engine.shares_yes == pytest.approx(190.0)
        reason = next(r for r in report["reasons"] if "no displayed bid depth" in r)
        assert "bid $0.210" in reason and "ask $0.710" in reason
        assert "0 displayed bid level(s)" in reason
        assert "0.00 shares inside the band" in reason
    finally:
        engine.close()


def test_flatten_clears_the_run_1711_shape_beyond_two_attempts(tmp_path) -> None:
    """Run 2026-12-09 17:51: 1711 YES, displayed 782.56 per sweep.

    Two sweeps left 145.88 shares (~$72.94 at $0.50) because the old loop
    stopped at a hard attempt count even though the book still displayed depth.
    Terminating on the residual/depth/deadline conditions must take the third
    sweep and end flat.
    """
    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=1711.0, no=0.0, yes_cost=0.50)
        _seed_book(engine, state, bid=0.50, ask=0.52, bid_size=782.56)

        report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["exit_attempts"] == 3
        assert report["filled_yes"] == pytest.approx(1711.0, abs=0.01)
        assert report["residual_yes"] == pytest.approx(0.0, abs=1e-9)
        assert engine.shares_yes == pytest.approx(0.0, abs=1e-9)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0, abs=1e-9)
        assert not any("bounded exit attempt" in r for r in report["reasons"])
    finally:
        engine.close()


def test_flatten_sub_min_residual_is_a_documented_refusal(tmp_path) -> None:
    """A residual worth less than $5 cannot be placed and must say so.

    The reason carries the displayed bid, the residual notional and the venue
    minimum, so the shutdown audit attributes the leftover shares to the venue
    bound instead of treating them as an undocumented refusal.
    """
    from polymarketbot.tools.paper_run_audit import _shutdown_exit_refusals

    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=20.0, no=0.0, yes_cost=0.20)
        # 20 shares @ $0.20 = $4.00, below the $5 venue minimum.
        _seed_book(engine, state, bid=0.20, ask=0.22, bid_size=20.0)

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(20.0)
        assert engine.shares_yes == pytest.approx(20.0)
        assert state.orders == {}
        assert float(report["budget_s"]) == pytest.approx(0.0)
        reason = next(r for r in report["reasons"] if "exit refused" in r)
        assert reason.startswith("YES exit refused:")
        assert "residual notional $4.0000" in reason
        assert "displayed bid $0.200" in reason
        assert "min_order_usd $5.00" in reason
        assert "20.00 shares left" in reason

        log = tmp_path / "sub_min.log"
        log.write_text(
            "2026-12-09 17:51:20 IST | WARNING | real_money_engine | "
            "lifecycle.py:357 | [SHUTDOWN] Flatten 0x56e2c0c52c: "
            f"{reason}\n",
            encoding="utf-8",
        )
        documented = _shutdown_exit_refusals(
            log, "2026-12-09 17:00:00", "2026-12-09 18:00:00"
        )
        assert documented == {"0x56e2c0c52c"}
    finally:
        engine.close()
