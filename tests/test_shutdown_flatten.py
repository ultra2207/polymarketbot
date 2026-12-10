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


def _build(
    tmp_path,
    *,
    cash: float = 3000.0,
    min_order_usd: float | None = None,
    auto_merge_threshold: float = 1.0,
):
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
        auto_merge_threshold=auto_merge_threshold,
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


def test_flatten_refuses_exit_below_the_venue_share_floor(tmp_path) -> None:
    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=80.0, no=0.0, yes_cost=0.20)
        # Only 2 displayed shares: below the venue's 5-share orderMinSize, so
        # the plan must refuse before any order is submitted. orderMinSize is a
        # SHARE count - comparing it as dollars refused sellable residuals.
        _seed_book(engine, state, bid=0.20, ask=0.22, bid_size=2.0)

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(80.0)
        assert engine.shares_yes == pytest.approx(80.0)
        assert state.orders == {}
        assert any(
            "below the venue minimum min_order_usd 5.00 shares" in reason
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


def test_flatten_exits_when_the_deadline_already_passed(tmp_path) -> None:
    """A sellable residual is exited even with no flatten budget left.

    The deadline bounds the wait for the displayed book to come inside the
    measured markout tail; it must never bound the exit itself. Refusing here
    carried 190 shares to resolution, where the loss is bounded only by 100c.
    """
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)

        report = engine.flatten_inventory(deadline_ts=time.monotonic())

        assert report["filled_yes"] == pytest.approx(190.0)
        assert engine.shares_yes == pytest.approx(0.0)
        assert report["flat"] is True
        assert not any(
            "flatten deadline reached" in reason for reason in report["reasons"]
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


def test_flatten_sells_into_a_complement_mirrored_bid(tmp_path, monkeypatch) -> None:
    """Run 2026-12-09 13:56:32: a $0.210 YES bid with 0 parsed levels.

    Only the NO book had arrived. A YES bid at $0.210 *is* a NO ask at $0.790,
    so the exit must mirror that displayed depth (1330 shares, ~$279) instead
    of refusing a sellable position because the YES side had no snapshot.

    The measured-tail cross bound is patched out here: this test pins the
    mirrored-depth path, and its wide 50c spread is exactly what
    ``test_flatten_crosses_above_the_measured_tail_once_the_deadline_passes``
    covers.
    """
    import polymarketbot.live.engine.lifecycle as lifecycle_mod

    monkeypatch.setattr(lifecycle_mod, "markout_tail_cents", lambda *a, **k: 30.0)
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


def test_flatten_crosses_above_the_measured_tail_once_the_deadline_passes(
    tmp_path, monkeypatch
) -> None:
    """A 25c cross against a 9c measured worst markout waits, then exits.

    Run 2026-12-10 17:09: the flatten sold 232.88 NO at 0.5917 against a 0.69
    mid; the old check refused the cross and left the shares to resolution.
    The cross is a bounded cost (<=100c by construction, 2-9c measured), so the
    residual must leave once the flatten's wait budget is spent.
    """
    import polymarketbot.live.engine.lifecycle as lifecycle_mod

    horizons: list[float | None] = []
    measured_hold = lifecycle_mod.measured_hold_horizon_s()

    def _tail(_tick: float, horizon_s: float | None = None) -> float:
        horizons.append(horizon_s)
        return 1.0

    monkeypatch.setattr(lifecycle_mod, "markout_tail_cents", _tail)
    state, _clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=1330.0, no=0.0, yes_cost=0.30)
        now = time.time()
        no_bids = [(0.29, 1500.0)]
        no_asks = [(0.79, 1500.0)]
        state.on_book(NO_TOKEN, bids=no_bids, asks=no_asks, ts=now)
        engine.on_book_update("NO", no_bids, no_asks, timestamp=now)

        report = engine.flatten_inventory(deadline_ts=time.monotonic() + 0.02)

        assert report["flat"] is True
        assert report["filled_yes"] == pytest.approx(1330.0)
        assert engine.shares_yes == pytest.approx(0.0)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
        # The bound is priced at the inventory's measured holding horizon (the
        # de-skew fit's median round trip), not at the flatten's own wait budget
        # and not pooled over shorter cells.
        assert measured_hold is not None
        assert horizons and all(h == measured_hold for h in horizons)
        assert any(
            "exceeds the measured CVaR95 markout" in r for r in report["reasons"]
        )
        assert any("flatten budget is spent" in r for r in report["reasons"])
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


def test_flatten_clears_the_run_1711_shape_across_the_displayed_levels(tmp_path) -> None:
    """Run 2026-12-09 17:51: 1711 YES across three displayed bid levels.

    The exit plans one measured sweep across every displayed level the
    residual needs - a limit at the deepest one matches all of them - so the
    whole position leaves in one flight instead of one level per flight, and
    the sweep is reported level by level.
    """
    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=1711.0, no=0.0, yes_cost=0.50)
        now = time.time()
        bids = [(0.50, 782.56), (0.49, 782.56), (0.48, 145.88)]
        asks = [(0.52, 2000.0)]
        state.on_book(YES_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("YES", bids, asks, timestamp=now)

        report = engine.flatten_inventory()

        expected = 782.56 * 0.50 + 782.56 * 0.49 + 145.88 * 0.48
        assert report["exit_attempts"] == 1
        assert report["proceeds_usd"] == pytest.approx(expected)
        assert report["flat"] is True
        assert engine.shares_yes == pytest.approx(0.0, abs=1e-9)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0, abs=1e-9)
        assert not any("bounded exit attempt" in r for r in report["reasons"])
        # The measured sweep is auditable level by level.
        assert len(report["levels_walked"]) == 1
        assert "$0.500x782.56" in report["levels_walked"][0]
        assert "$0.480x145.88" in report["levels_walked"][0]
    finally:
        engine.close()


def test_flatten_sub_min_residual_is_a_documented_refusal(tmp_path) -> None:
    """A residual below the venue's share floor cannot be placed and must say so.

    ``orderMinSize`` is a SHARE count (5), so 3 shares can never be sold however
    valuable they are; a $4.00 / 20-share residual can. The reason carries the
    displayed bid, the residual size and the venue minimum, so the shutdown
    audit attributes the leftover shares to the venue bound instead of treating
    them as an undocumented refusal.
    """
    from polymarketbot.tools.paper_run_audit import _shutdown_exit_refusals

    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=3.0, no=0.0, yes_cost=0.20)
        # 3 shares is under the venue's 5-share orderMinSize.
        _seed_book(engine, state, bid=0.20, ask=0.22, bid_size=3.0)

        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert report["residual_yes"] == pytest.approx(3.0)
        assert engine.shares_yes == pytest.approx(3.0)
        assert state.orders == {}
        assert float(report["budget_s"]) == pytest.approx(0.0)
        reason = next(r for r in report["reasons"] if "exit refused" in r)
        assert reason.startswith("YES exit refused:")
        assert "residual 3.00 shares" in reason
        assert "$0.6000 at displayed bid $0.200" in reason
        assert "min_order_usd 5.00 shares" in reason
        assert "3.00 shares left" in reason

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


def _shutdown_telemetry(report: dict) -> dict:
    """The ``final_telemetry`` shape ``supervisor.loop`` hands the summary."""
    return {
        "equity": 0.0,
        "free_cash": 0.0,
        "locked_cash": 0.0,
        "cash": 0.0,
        "shares_yes": report["residual_yes"],
        "shares_no": report["residual_no"],
        "complete_sets": report["complete_sets_left"],
        "net_exposure": report["residual_yes"] - report["residual_no"],
        "flatten": {
            "flat": report["flat"],
            "residuals": [
                {
                    "condition_id": report["condition_id"],
                    "residual_yes": report["residual_yes"],
                    "residual_no": report["residual_no"],
                    "carried": report["carried"],
                    "carried_usd": report["carried_usd"],
                    "carried_resolution": report["carried_resolution"],
                    "reasons": report["reasons"],
                }
            ]
            if not report["flat"]
            else [],
        },
    }


@pytest.mark.parametrize(
    "bid,no_balance,sold",
    [
        # data/paper_engine.db rows for run 5 (2026-12-10 05:51-06:56): the
        # 0xa55a market held NO 76.5999999999999 and the 0xf084 market held
        # NO 152.91999999999999 after their synthetic-merge hedges landed.
        (0.557, 76.5999999999999, 76.60),
        (0.518, 152.91999999999999, 152.92),
    ],
)
def test_flatten_sells_the_whole_venue_lot_and_leaves_no_run_5_dust(
    tmp_path, bid, no_balance, sold, capsys
) -> None:
    """Run 5: ``152.92 * 100`` is ``15291.999999999998``.

    The bare ``floor(size * 100) / 100`` emitted one lot fewer than the
    holding, so shutdown sold 152.91 of 152.92 and left 0.01 NO the venue
    refuses at $0.0052 (``min_order_usd`` $5.00): the run ended with
    "OPEN INVENTORY REMAINS". The lot grid must absorb float representation
    and sell the whole protocol balance.
    """
    from polymarketbot.live.runner_ui import write_final_summary

    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=0.0, no=no_balance, no_cost=0.64)
        now = time.time()
        bids = [(bid, 1000.0)]
        asks = [(round(bid + 0.02, 2), 1000.0)]
        state.on_book(NO_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("NO", bids, asks, timestamp=now)

        report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["residual_no"] == 0.0
        assert report["filled_no"] == pytest.approx(sold)
        assert report["carried"] is False
        assert engine.shares_no == 0.0
        assert state.erc1155_balances[NO_TOKEN] == pytest.approx(0.0, abs=1e-9)
        rows = _deskew_rows(tmp_path / "shutdown_flatten.db")
        assert len(rows) == 1
        _pathway, _urgency, token, side, _price, size, reason = rows[0]
        assert (token, side) == ("NO", "SELL")
        assert size == pytest.approx(sold)
        assert reason.startswith("shutdown flatten approved")

        write_final_summary(_shutdown_telemetry(report))
        out = capsys.readouterr().out
        assert "OPEN INVENTORY" not in out
        assert "SUB-MINIMUM RESIDUAL" not in out
    finally:
        engine.close()


def test_the_shutdown_merge_retires_a_pair_below_the_running_threshold(tmp_path) -> None:
    """A last complete set is merged at par at shutdown, whatever its size.

    The routine merge threshold and cooldown gate ordinary merges; a pair left
    at shutdown has no next routine merge to wait for. Merging it is what keeps
    a retirable leg off the "OPEN INVENTORY" path. The merged amount is the
    protocol resolution of the noisiest leg (76.6, not 76.5999999999999), so
    neither leg strands sub-protocol dust.
    """
    state, _clob, engine = _build(tmp_path, auto_merge_threshold=50.0)
    try:
        _seed_inventory(
            engine, state, yes=76.6, no=76.5999999999999, yes_cost=0.30, no_cost=0.70
        )

        report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["merged_sets"] == pytest.approx(76.6)
        assert report["exit_attempts"] == 0
        assert engine.shares_yes == 0.0
        assert engine.shares_no == 0.0
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0, abs=1e-9)
        assert state.erc1155_balances[NO_TOKEN] == pytest.approx(0.0, abs=1e-9)
        assert state.orders == {}
        assert not any("merge not confirmed" in r for r in report["reasons"])
    finally:
        engine.close()


def test_sub_minimum_residual_is_carried_with_a_resolution_path(tmp_path, capsys) -> None:
    """A leg the venue can never place is carried, recorded, and explained.

    NO 0.01 is below the venue's 5-share ``orderMinSize`` (and its $0.0052 is
    under the $1.00 per-leg notional), and with no YES leg there is no complete
    set to merge. It must be written to ``deskew_events`` (no silent refusal)
    and printed as a carried sub-minimum residual with its protocol resolution
    path, not as unhandled open inventory.
    """
    from polymarketbot.live.runner_ui import write_final_summary

    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=0.0, no=0.01, no_cost=0.5)
        now = time.time()
        bids = [(0.518, 1000.0)]
        asks = [(0.538, 1000.0)]
        state.on_book(NO_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("NO", bids, asks, timestamp=now)

        report = engine.flatten_inventory()

        assert report["flat"] is False
        assert report["carried"] is True
        assert report["carried_usd"] == pytest.approx(0.00518)
        assert report["carried_resolution"].startswith("redeem it through the CTF")
        assert engine.shares_no == pytest.approx(0.01)
        assert state.orders == {}
        assert any(
            "0.01 shares" in r
            and "min_order_usd 5.00 shares" in r
            for r in report["reasons"]
        )

        rows = _deskew_rows(tmp_path / "shutdown_flatten.db")
        assert len(rows) == 1
        _pathway, _urgency, token, side, _price, size, reason = rows[0]
        assert (token, side) == ("NO", "SELL")
        assert size == pytest.approx(0.01)
        assert "carried it below the venue minimum" in reason
        assert "resolution: redeem it through the CTF" in reason

        write_final_summary(_shutdown_telemetry(report))
        out = capsys.readouterr().out
        assert "OPEN INVENTORY" not in out
        assert "SUB-MINIMUM RESIDUAL CARRIED" in out
        assert "resolution: redeem it through the CTF" in out
    finally:
        engine.close()


#: Run 5 (2026-12-10 05:51-06:56) per market, from ``fills``/``ctf_merges`` in
#: ``data/paper_engine.db``: the NO the maker bot ended up holding, the YES
#: hedge chunks the synthetic de-skew bought (each followed by a merge of the
#: complete sets), and the displayed bid the market showed at shutdown.
_RUN5_MARKETS = [
    {
        "no_shares": 1083.0,
        "no_cost": 0.708,
        "yes_chunks": [186.0, 77.68, 51.95, 51.95, 187.5, 187.5, 187.5],
        "bid": 0.518,
        "remainder": 152.92,
    },
    {
        "no_shares": 1348.0,
        "no_cost": 0.664,
        "yes_chunks": [
            116.98, 116.98, 158.5, 158.5, 150.3, 85.1, 85.1, 105.0,
            28.86, 28.86, 28.86, 208.36,
        ],
        "bid": 0.557,
        "remainder": 76.6,
    },
]


def test_run_5_synthetic_merge_then_shutdown_ends_flat(tmp_path, capsys) -> None:
    """The whole run-5 shape: hedge, merge, shutdown, zero residual.

    2,451 NO bought across the run leaves 2,201.50 after the 249.5 sold; the
    de-skew's YES hedges total 2,201.48 and every complete set is merged, so
    the two markets carry NO 76.60 and NO 152.92 into shutdown. Selling each
    remainder on the CLOB must leave exactly zero: the old 2 dp floor sold
    76.59 and 152.91, stranded 0.01 per market, and the run ended with
    "OPEN INVENTORY REMAINS ON THE VENUE".
    """
    from polymarketbot.live.runner_ui import write_final_summary

    for index, market in enumerate(_RUN5_MARKETS):
        state, _clob, engine = _build(tmp_path / str(index), min_order_usd=5.0)
        try:
            _seed_inventory(
                engine,
                state,
                yes=0.0,
                no=market["no_shares"],
                no_cost=market["no_cost"],
            )
            merged = 0.0
            for chunk in market["yes_chunks"]:
                engine._apply_fill(
                    "YES", "BUY", chunk, 0.398, ts=time.time(), is_taker=True
                )
                # The paper CTF settles against its own ledger, so the venue
                # balance mirrors the engine's after every booked fill.
                with state._lock:
                    state.erc1155_balances[YES_TOKEN] = float(engine.shares_yes)
                    state.erc1155_balances[NO_TOKEN] = float(engine.shares_no)
                result = engine.trigger_ctf_merge(force=True)
                assert result is not None and result.success
                merged += float(result.complete_sets_merged)
            assert merged == pytest.approx(sum(market["yes_chunks"]))

            now = time.time()
            bids = [(market["bid"], 1000.0)]
            asks = [(round(market["bid"] + 0.02, 2), 1000.0)]
            state.on_book(NO_TOKEN, bids=bids, asks=asks, ts=now)
            engine.on_book_update("NO", bids, asks, timestamp=now)

            report = engine.flatten_inventory()

            assert report["flat"] is True
            assert report["filled_no"] == pytest.approx(market["remainder"])
            assert report["residual_no"] == 0.0
            assert report["carried"] is False
            assert engine.shares_yes == 0.0 and engine.shares_no == 0.0
            assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0, abs=1e-9)
            assert state.erc1155_balances[NO_TOKEN] == pytest.approx(0.0, abs=1e-9)

            write_final_summary(_shutdown_telemetry(report))
            out = capsys.readouterr().out
            assert "OPEN INVENTORY" not in out
            assert f"NO {report['residual_no']:.2f}" in out
        finally:
            engine.close()


# ---------------------------------------------------------------------------
# Tier-2 cross sweep against the venue minimum
# ---------------------------------------------------------------------------


def _tier2_sell_decision(size: float, price: float):
    from polymarketbot.strategy.reward.deskew import DeSkewDecision, DeSkewPathway

    return DeSkewDecision(
        pathway=DeSkewPathway.DIRECT_CROSS,
        urgency_level="CRITICAL_PANIC",
        target_token="YES",
        action_side="SELL",
        order_type="MARKET_TAKER",
        target_price=float(price),
        target_size=float(size),
        expected_cost_bps=0.0,
        synthetic_savings_cents=0.25,
        reason="run 6 displayed-depth sweep",
    )


def _deskew_engine(tmp_path):
    """The paper venue plus an engine ready to take one Tier-2 cross."""
    state, clob, engine = _build(tmp_path, min_order_usd=5.0)
    # The run's fitted share cap admitted its 1306-share inventory exit; the
    # harness quote size (10) would clamp every cross to 10 shares first.
    engine.risk_manager.config.max_quote_size_shares = 5_000.0
    engine.trading_enabled = True
    engine._last_clob_rtt_ms = 0.001
    engine._deskew_order = None
    engine._last_deskew_attempt_ts = -1e9
    return state, clob, engine


def _seed_deskew_book(engine, state, *, bids, asks) -> None:
    """The same L2 book on the venue and in the engine's snapshot."""
    now = time.time()
    state.on_book(YES_TOKEN, bids=bids, asks=asks, ts=now)
    engine._book_depth = {"YES": (list(bids), list(asks))}
    engine._best_bids = {"YES": float(bids[0][0])}
    engine._best_asks = {"YES": float(asks[0][0])}
    engine._book_ts = {"YES": now}


def test_tier2_cross_sweeps_the_displayed_bids_past_a_thin_touch(tmp_path) -> None:
    """Run 6 (2026-12-10 12:07-12:11): 5 shares at the touch, 1,295 below it.

    The cross was capped at the size resting *at* the best bid - 5 shares, $1.58
    at $0.315 - so the venue rejected it "below min_order_usd" on three
    flights. A taker SELL is a sweep: one order at the deepest level the
    residual needs sells the whole 1,300 through the successive levels.
    """
    from loguru import logger

    state, _clob, engine = _deskew_engine(tmp_path)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        _seed_inventory(engine, state, yes=1_300.0, no=0.0, yes_cost=0.315)
        cash_before = state.free_usdc
        _seed_deskew_book(
            engine,
            state,
            bids=[(0.315, 5.0), (0.31, 1_295.0)],
            asks=[(0.325, 5_000.0)],
        )

        decision = _tier2_sell_decision(1_300.0, 0.315)
        assert engine._execute_tier2_taker_deskew(decision, time.time()) is True
    finally:
        logger.remove(sink)

    # One order for the whole residual, limited at the deepest level it needs.
    assert engine._deskew_order is not None
    assert float(engine._deskew_order["size"]) == pytest.approx(1_300.0)
    assert float(engine._deskew_order["price"]) == pytest.approx(0.31)
    assert len([q for q in engine.active_quotes.values() if q.get("is_taker")]) == 1

    # The venue matched it against both displayed levels, not a 5-share slice:
    # 5 @ 0.315 + 1,295 @ 0.31, and the inventory left the venue in one order.
    assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
    assert state.free_usdc == pytest.approx(
        cash_before + 5.0 * 0.315 + 1_295.0 * 0.31
    )
    assert not any("min_order_usd" in line for line in messages)
    assert not any("taker order rejected" in line for line in messages)


def test_tier2_cross_refuses_when_the_whole_book_cannot_clear_the_minimum(tmp_path) -> None:
    """4 displayed shares cannot clear the venue's 5-share order floor.

    Nothing is sent: no sub-minimum order, no flight, and the refusal names the
    displayed depth and the share minimum that bound it.
    """
    from loguru import logger

    state, _clob, engine = _deskew_engine(tmp_path)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        _seed_inventory(engine, state, yes=1_300.0, no=0.0, yes_cost=0.315)
        cash_before = state.free_usdc
        _seed_deskew_book(
            engine,
            state,
            bids=[(0.315, 4.0)],
            asks=[(0.325, 5_000.0)],
        )

        decision = _tier2_sell_decision(1_300.0, 0.315)
        assert engine._execute_tier2_taker_deskew(decision, time.time()) is True
    finally:
        logger.remove(sink)

    assert engine._deskew_order is None
    assert [q for q in engine.active_quotes.values() if q.get("is_taker")] == []
    # The venue never saw the order: balances, cash and the order history are
    # untouched, so no flight was paid into a rejection.
    assert state.erc1155_balances[YES_TOKEN] == pytest.approx(1_300.0)
    assert state.free_usdc == pytest.approx(cash_before)
    assert list(state.terminal_orders.values()) == []

    refusal = next(line for line in messages if "below the venue minimum" in line)
    assert "displayed depth 4.00" in refusal
    assert "5.00 shares" in refusal


def _tier2_buy_decision(size: float, price: float):
    from polymarketbot.strategy.reward.deskew import DeSkewDecision, DeSkewPathway

    return DeSkewDecision(
        pathway=DeSkewPathway.SYNTHETIC_MERGE,
        urgency_level="HIGH",
        target_token="YES",
        action_side="BUY",
        order_type="MARKET_TAKER",
        target_price=float(price),
        target_size=float(size),
        expected_cost_bps=0.0,
        synthetic_savings_cents=0.4,
        reason="run 7 stale bid after the hedge",
    )


def test_a_tier2_buy_cross_cancels_its_resting_bids_even_when_cash_covers_it(tmp_path) -> None:
    """Run 7 (2026-12-10 12:47): the hedge left the same-token bid resting.

    The synthetic-merge hedge bought YES 1,302 @ 0.2272 to pair the NO
    inventory. The engine's own YES bid stayed live because the cross was
    affordable, filled 1,262 @ 0.233 six seconds later as a *new* one-sided
    position, and the forced exit at 0.222 cost ~$15. A Tier-2 BUY cross
    replaces this engine's bids by design, so they must be cancelled whether
    or not the cross needs their collateral.
    """
    state, clob, engine = _deskew_engine(tmp_path)
    try:
        _seed_inventory(engine, state, no=1_302.0, yes=0.0, no_cost=0.786)
        _seed_deskew_book(
            engine,
            state,
            bids=[(0.202, 500.0)],
            asks=[(0.244, 5_000.0)],
        )
        placed = clob.place_order(
            token_id=YES_TOKEN,
            side="BUY",
            price=0.233,
            size=1_262.0,
            tick_size=0.01,
            neg_risk=False,
            fee_rate_bps=0.0,
            min_order_usd=5.0,
            post_only=True,
        )
        assert placed.success
        engine.active_quotes["resting_yes"] = {
            "quote_id": "resting_yes",
            "order_id": placed.order_id,
            "side": "BUY",
            "token_side": "YES",
            "price": 0.233,
            "size": 1_262.0,
            "market": engine.condition_id,
            "is_taker": False,
        }

        # The book moves so the hedge crosses a deeper ask.
        _seed_deskew_book(
            engine,
            state,
            bids=[(0.202, 500.0)],
            asks=[(0.228, 5_000.0)],
        )

        decision = _tier2_buy_decision(1_302.0, 0.228)
        assert engine._execute_tier2_taker_deskew(decision, time.time()) is True
        assert "resting_yes" not in engine.active_quotes
    finally:
        engine.close()


def test_flatten_tracks_a_timed_out_exit_instead_of_dropping_it(tmp_path) -> None:
    """A POST that never answered may be resting at the venue; it is tracked.

    Previously a timed-out shutdown SELL was booked as a clean refusal: no
    pending record, no reserved collateral, and nothing to adopt when the venue
    later listed (or filled) the order.
    """
    from types import SimpleNamespace

    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=190.0, no=0.0, yes_cost=0.26)
        _seed_book(engine, state, bid=0.26, ask=0.28)
        clob.place_order = lambda **_kwargs: SimpleNamespace(
            success=False,
            order_id="",
            error_message="request timed out",
            status="NETWORK_ERROR",
        )

        report = engine.flatten_inventory()

        pending = engine._pending_orders()
        assert len(pending) == 1
        record = next(iter(pending.values()))
        assert record["quote_id"].startswith("SHUTDOWN_FLAT_YES_")
        assert record["token_side"] == "YES"
        assert record["side"] == "SELL"
        assert record["size"] == pytest.approx(190.0)
        assert record["price"] == pytest.approx(0.26)
        assert record["status"] == "UNKNOWN"
        # The inventory is still on the books: the exit's outcome is unknown,
        # not filled and not proven absent.
        assert engine.shares_yes == pytest.approx(190.0)
        assert any("outcome unknown" in r for r in report["reasons"])
    finally:
        engine.close()


def test_cancel_all_refuses_when_the_cancel_flight_is_unmeasured(tmp_path) -> None:
    """A cancel cannot be timed without a measured round trip, so it is refused."""
    state, clob, engine = _build(tmp_path)
    try:
        engine.dry_run = False
        engine._last_clob_rtt_ms = None
        placed = clob.place_order(
            token_id=YES_TOKEN,
            side="BUY",
            price=0.24,
            size=10.0,
            tick_size=0.01,
            neg_risk=False,
            fee_rate_bps=0.0,
            min_order_usd=1.0,
            post_only=True,
        )
        assert placed.success
        engine.active_quotes["resting_yes"] = {
            "quote_id": "resting_yes",
            "order_id": placed.order_id,
            "side": "BUY",
            "token_side": "YES",
            "price": 0.24,
            "size": 10.0,
            "market": engine.condition_id,
            "is_taker": False,
        }
        # The engine's own flight measurement says nothing is measured.
        engine._venue_rtt_s = lambda: None  # type: ignore[method-assign]

        assert engine.cancel_all_quotes() is False
        assert engine.active_quotes["resting_yes"]["status"] == "CANCELLING"
        # The order is still live at the venue: nothing was cancelled blindly.
        assert placed.order_id in state.orders
    finally:
        engine.close()


class _ShutdownFeed:
    def __init__(self) -> None:
        self.stopped = 0

    async def stop(self) -> None:
        self.stopped += 1


def _shutdown_context(engine, clob):
    """The supervisor's shutdown surface for one market."""
    from types import SimpleNamespace

    return SimpleNamespace(
        slots=[SimpleNamespace(engine=engine)],
        engine=None,
        feed=_ShutdownFeed(),
        clob_client=clob,
        market={"condition_id": CID},
        deps=SimpleNamespace(cancel_attempts=1, cancel_backoff=0.0),
        exit_code=0,
        settlement_available=False,
        flatten_reports=[],
    )


def _shutdown(engine, clob):
    import asyncio

    from polymarketbot.live.supervisor import loop as supervisor_loop

    ctx = _shutdown_context(engine, clob)
    asyncio.run(supervisor_loop.shutdown_trading_and_flatten(ctx, [engine]))
    return ctx


def _capture_messages(fn):
    from loguru import logger as _loguru

    messages: list[str] = []
    sink = _loguru.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        result = fn()
    finally:
        _loguru.remove(sink)
    return result, messages


def test_shutdown_walks_every_displayed_bid_level_and_exits_zero(tmp_path) -> None:
    """The whole displayed book leaves in one measured sweep, exit code 0.

    Book: 180 @ $0.61 and 35.19 @ $0.60, position 215.19 YES. Run 2026-12-10
    20:37 priced the touch only, sold 180, and repeated the exhausted level
    until the phase cancelled it with 35.19 left. The sweep must take 180 at
    $0.61 and the residual at $0.60, and the venue - not this process's
    counter - must confirm zero inventory and no open order.
    """
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=215.19, no=0.0, yes_cost=0.76)
        now = time.time()
        bids = [(0.61, 180.0), (0.60, 35.19)]
        asks = [(0.80, 500.0)]
        state.on_book(YES_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("YES", bids, asks, timestamp=now)

        ctx = _shutdown(engine, clob)

        assert ctx.exit_code == 0
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0)
        assert state.erc1155_balances[NO_TOKEN] == pytest.approx(0.0)
        assert clob.get_open_orders() == []
        assert engine.shares_yes == pytest.approx(0.0, abs=1e-9)
        report = ctx.flatten_reports[0]
        assert report["flat"] is True
        assert report["proceeds_usd"] == pytest.approx(
            180.0 * 0.61 + 35.19 * 0.60
        )
        assert report["levels_walked"] == [
            "$0.610x180.00 $0.600x35.19 @ limit $0.600"
        ]
    finally:
        engine.close()


def test_shutdown_never_reprices_an_exhausted_level_and_exits_three(tmp_path) -> None:
    """Book depth 180 @ $0.61 only: the residual is reported, never claimed safe.

    The first sweep sold the whole displayed level, so a SELL limit at $0.61 or
    above is exhausted and must not be submitted again. The residual (35.19)
    stays, the report is not flat, and the supervisor exits 3 with the exact
    residual and the levels it walked.
    """
    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=215.19, no=0.0, yes_cost=0.76)
        now = time.time()
        bids = [(0.61, 180.0)]
        asks = [(0.80, 500.0)]
        state.on_book(YES_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("YES", bids, asks, timestamp=now)

        ctx, messages = _capture_messages(lambda: _shutdown(engine, clob))

        assert ctx.exit_code == 3
        assert engine.shares_yes == pytest.approx(35.19)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(35.19)
        report = ctx.flatten_reports[0]
        assert report["flat"] is False
        assert report["residual_yes"] == pytest.approx(35.19)
        assert report["levels_walked"] == ["$0.610x180.00 @ limit $0.610"]
        # Without a supervisor deadline the stop is the book itself: every
        # displayed level at or above $0.61 was consumed by the one sweep.
        plan, walked, reason = engine._displayed_exit_plan(
            "YES", 35.19, report, below_price=0.61
        )
        assert plan is None and walked == []
        assert reason.startswith("YES exit refused: no displayed bid depth")
        assert "35.19 shares left" in next(
            r for r in report["reasons"] if "shares left" in r
        )
        crit = next(m for m in messages if "NOT confirmed safe" in m)
        assert "residual YES 35.19 NO 0.00" in crit
        assert "levels walked: $0.610x180.00 @ limit $0.610" in crit
        # Exactly one exit was submitted at the exhausted level.
        approved = [
            row
            for row in _deskew_rows(tmp_path / "shutdown_flatten.db")
            if "approved" in row[6]
        ]
        assert len(approved) == 1
        assert float(approved[0][4]) == pytest.approx(0.61)
        assert float(approved[0][5]) == pytest.approx(180.0)
    finally:
        engine.close()


def test_a_rejected_place_does_not_become_the_measured_flight(tmp_path) -> None:
    """A place the venue refuses is not a round trip.

    Run 2026-12-10 20:37 logged 5909 "0.000s measured landing time" flights in
    six seconds because a rejected POST wrote its own sub-millisecond local
    time into the engine's flight sample. The paper venue publishes its
    simulated flight (1 ms here); a rejection must leave that measurement
    intact, and a zero measurement must refuse the cross.
    """
    from types import SimpleNamespace

    state, clob, engine = _build(tmp_path)
    try:
        _seed_inventory(engine, state, yes=100.0, no=0.0, yes_cost=0.60)
        now = time.time()
        bids = [(0.60, 50.0)]
        asks = [(0.80, 500.0)]
        state.on_book(YES_TOKEN, bids=bids, asks=asks, ts=now)
        engine.on_book_update("YES", bids, asks, timestamp=now)

        measured = engine._measured_clob_rtt_s()
        assert measured == pytest.approx(0.001)

        clob.place_order = lambda **_kwargs: SimpleNamespace(
            success=False, order_id="", status="REJECTED", error_message="venue refused"
        )
        report = engine.flatten_inventory()

        assert report["filled_yes"] == pytest.approx(0.0)
        assert engine.shares_yes == pytest.approx(100.0)
        # The refused placement did not replace the venue's measured flight.
        assert engine._measured_clob_rtt_s() == pytest.approx(measured)

        # And a venue that publishes no flight at all refuses the cross: a
        # 0.000s sample (from a poisoned counter) is not a landing time.
        from polymarketbot.strategy.reward.deskew import DeSkewPathway

        state._injected_rtt_ms = None
        state.rtt_probe = None
        engine._last_clob_rtt_ms = 0.0
        assert engine._measured_clob_rtt_s() is None
        assert engine._await_tier2_landing(DeSkewPathway.DIRECT_CROSS) is None
    finally:
        engine.close()
