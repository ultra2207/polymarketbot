"""Opportunity scanning: score measured candidates and rank them by net yield."""

from __future__ import annotations

import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import requests

from polymarketbot.fees import FeeSchedule, era_schedule, maker_fee_rebate
from polymarketbot.logs import get_logger
from polymarketbot.market import TokenConfig
from polymarketbot.net import install_doh_fallback, invalidate_host
from polymarketbot.strategy.reward.market_end import resolve_market_end
from polymarketbot.strategy.reward.regime import MarketRegime, measure_regimes_cached

from . import state
from .candidates import MarketOpportunity, infer_market_category
from .payload import _coerce_float, _extract_daily_pool, _extract_market_metadata
from .pricing import calculate_expected_yield
from .venue import (
    compute_pair_competing_score,
    estimate_pair_bid_queue_exposure,
    fetch_book_spread_cents,
    fetch_tick_size,
    get_real_l2_score,
)

logger = get_logger("rewards_scanner")


class OpportunityScanner:
    """Scans Polymarket CLOB head reward pools dynamically and scores net yield."""

    def __init__(
        self,
        rest_url: str = state.CLOB_REST_URL,
        session: requests.Session | None = None,
    ) -> None:
        self.rest_url = rest_url
        self._owns_session = session is None
        if session is None:
            from polymarketbot.net import configure_http_pool

            session = configure_http_pool(requests.Session(), pool_size=64)
        self.session = session
        self.session.headers.update({"User-Agent": "polymarketbot/rewards-scanner"})
        install_doh_fallback()

    def fetch_raw_reward_pools(self, limit: int = 50) -> list[dict[str, Any]]:
        """Query all available head reward pools dynamically without hardcoded filters."""
        url = f"{self.rest_url}/rewards/markets/multi"
        params = {
            "order_by": "rate_per_day",
            "position": "DESC",
            "page_size": max(limit, 20),
        }
        logger.info(f"Scanning CLOB REST for reward pools: {url} (limit={limit})")
        resp = None
        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=15.0)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if self._owns_session:
                    try:
                        self.session.close()
                    except Exception:  # noqa: BLE001, S110 - best-effort reset
                        pass
                    from polymarketbot.net import configure_http_pool

                    self.session = configure_http_pool(requests.Session(), pool_size=64)
                    self.session.headers.update({"User-Agent": "polymarketbot/rewards-scanner"})
                if attempt >= 2:
                    raise
                if attempt >= 1:
                    host = urlsplit(self.rest_url).hostname
                    if host:
                        invalidate_host(host)
                time.sleep(0.2 * (attempt + 1))
        assert resp is not None
        data = resp.json().get("data", [])
        logger.info(f"Retrieved {len(data)} raw reward market candidates.")
        return data

    def score_market_candidate(
        self,
        raw_mkt: dict[str, Any],
        *,
        allocated_capital_usd: float,
        quote_horizon_s: float,
        spread_cents: float | None = None,
        competing_score: float | None = None,
        regime: MarketRegime | None = None,
    ) -> MarketOpportunity | None:
        """Parse a raw payload and score net yield from measured inputs.

        Every number this method prices comes from the payload, the venue's L2
        book, or a measured tape artifact: the daily pool (summed over the
        market's campaigns), the published maximum spread, minimum size and
        tick, the **measured** competing score of both outcome-token books
        inside the band, the measured horizon fill probability for
        ``(tick, min size, quote_horizon_s)``, the measured markout for that
        cell, and the market's own prints over the trailing tape window.

        ``allocated_capital_usd`` is the capital the **caller** allocates to
        this market and is required: the old ``bankroll_usd=300 *
        concentration_pct=0.75`` pair had the scanner deploy three quarters of a
        hard-coded bankroll into every market it looked at. Sizing belongs to
        ``allocator.py``; a missing allocation refuses the market.

        ``quote_horizon_s`` is the lifetime a quote rests before it is replaced
        - the horizon the measured fill table is keyed on. It has no default: a
        fill probability without the lifetime it was measured over is not a
        probability.

        ``regime`` is the market's tape regime
        (``polymarketbot.strategy.reward.regime``); ``scan_and_rank_markets``
        measures it once per scan and passes it in. When it is ``None`` the
        market has no measured tape statistics and is refused with
        ``unmeasured: <reason>``.

        The old ``max(1000.0, rate * 40.0)`` competing-depth estimate made the
        denominator a function of the market's own reward rate, so every pool
        looked equally contested no matter what depth actually rested in it.
        """
        cid = str(raw_mkt.get("condition_id") or "")
        if not cid:
            logger.warning("reward market without condition_id; not scoreable")
            return None
        if allocated_capital_usd is None or float(allocated_capital_usd) <= 0.0:
            logger.warning(
                f"no allocated capital for {cid!r} "
                f"(allocated_capital_usd={allocated_capital_usd!r}); "
                "unmeasured: caller allocated no capital. Sizing belongs to allocator.py"
            )
            return None
        if quote_horizon_s is None or float(quote_horizon_s) <= 0.0:
            logger.warning(
                f"no quote horizon for {cid!r} (quote_horizon_s={quote_horizon_s!r}); "
                "unmeasured: fill probability needs the quote lifetime"
            )
            return None
        q = raw_mkt.get("question") or "Unknown"
        daily_pool = _extract_daily_pool(raw_mkt)
        if daily_pool is None:
            logger.warning(f"no published daily pool for {cid!r}; not scoreable")
            return None
        min_size = _coerce_float(raw_mkt.get("rewards_min_size"))
        max_spread = _coerce_float(raw_mkt.get("rewards_max_spread"))
        if min_size is None or min_size <= 0.0 or max_spread is None or max_spread <= 0.0:
            logger.warning(
                f"reward campaign parameters unmeasured for {cid!r} "
                f"(min_size={raw_mkt.get('rewards_min_size')!r}, "
                f"max_spread={raw_mkt.get('rewards_max_spread')!r}); not scoreable"
            )
            return None
        tick_size = _extract_market_metadata(raw_mkt)["tick_size"]
        if tick_size is None:
            # The campaign payload publishes no tick; read the venue's own.
            token_for_tick = next(
                (
                    str(t.get("token_id"))
                    for t in (raw_mkt.get("tokens") or [])
                    if str(t.get("outcome", "")).upper() == "YES" and t.get("token_id")
                ),
                None,
            )
            if token_for_tick is None:
                logger.warning(f"no YES token for {cid!r}; tick unmeasurable")
                return None
            tick_size = fetch_tick_size(self.session, token_for_tick)
        if tick_size is None:
            logger.warning(f"no published tick for {cid!r}; not scoreable")
            return None
        tokens: list[TokenConfig] = []
        mid: float | None = None
        yes_token: str | None = None
        no_token: str | None = None
        for tok in raw_mkt.get("tokens", []):
            t_id = tok.get("token_id")
            outcome = tok.get("outcome", "unknown")
            price = _coerce_float(tok.get("price"))
            if not t_id or price is None or not 0.0 < price < 1.0:
                logger.warning(
                    f"token {outcome!r} of {cid!r} publishes no price; not scoreable"
                )
                return None
            tokens.append(TokenConfig(token_id=t_id, outcome=outcome, price=price))
            if str(outcome).upper() == "YES":
                yes_token = str(t_id)
                mid = price
            elif str(outcome).upper() == "NO":
                no_token = str(t_id)
        if mid is None or not 0.0 < mid < 1.0:
            logger.warning(f"no measured YES mid for {cid!r}; not scoreable")
            return None

        if spread_cents is None:
            # A maker captures the half-spread it actually quotes into, so the
            # spread is read from the live book. This used to fall back to
            # ``tick_size * 100 / 2`` - an invented half-tick that priced every
            # candidate in the universe with a quote distance nobody measured.
            spread_cents = (
                fetch_book_spread_cents(self.session, yes_token)
                if yes_token is not None
                else None
            )
        if spread_cents is None:
            logger.warning(f"live book spread unmeasured for {cid!r}; not scoreable")
            return None

        measured_competing = competing_score
        if measured_competing is None:
            if yes_token is None or no_token is None:
                logger.warning(
                    f"reward market {cid!r} does not publish both tokens; "
                    "competing depth unmeasurable"
                )
                return None
            score_yes, qual_yes, mid_y = get_real_l2_score(
                session=self.session,
                token_id=yes_token,
                max_spread_cents=max_spread,
            )
            if score_yes is None:
                logger.warning(
                    f"competing depth unmeasurable for {cid!r} "
                    f"(token {yes_token[:14]}); not scoreable"
                )
                return None
            score_no, qual_no, _mid_n = get_real_l2_score(
                session=self.session,
                token_id=no_token,
                max_spread_cents=max_spread,
            )
            if score_no is None:
                logger.warning(
                    f"competing depth unmeasurable for {cid!r} "
                    f"(token {no_token[:14]}); not scoreable"
                )
                return None
            measured_competing, _ = compute_pair_competing_score(
                yes_token=yes_token,
                no_token=no_token,
                score_yes=float(score_yes),
                qual_yes=float(qual_yes or 0.0),
                score_no=float(score_no),
                qual_no=float(qual_no or 0.0),
                mid_yes=mid_y if mid_y is not None else mid,
            )
        if measured_competing <= 0.0:
            logger.debug(
                f"measured competing score for {cid!r} is {measured_competing}; "
                "a zero denominator prices the whole pool"
            )
            return None

        # Inputs the de-skew loss model prices: the venue's declared fee, the
        # maker rebate per share it pays, the market's own resolution boundary
        # and its measured mean print. A missing gamma fee is bounded from
        # the schedule below (worst-case taker fee); an unresolved boundary
        # stays missing (tau=None) and the hold pathway prices worst-case.
        category = infer_market_category(q)
        fee_bps = _coerce_float(raw_mkt.get("fee_rate_bps"))
        if fee_bps is None:
            fee_bps = _coerce_float(raw_mkt.get("taker_base_fee"))
        fee_payload = raw_mkt.get("feeSchedule") or raw_mkt.get("fee_schedule")
        fee_schedule = (
            FeeSchedule.from_gamma(fee_payload)
            if isinstance(fee_payload, dict)
            else era_schedule(category, datetime.now(UTC))
        )
        if fee_bps is None:
            # Gamma omitted the taker base fee: bound it at the schedule's
            # worst-case per-share fee (rate x [p(1-p)]^exponent maximised
            # at p=0.5), expressed in the bps algebra the deskew taker
            # pathway consumes. Conservative by construction; a genuinely
            # zero-rate schedule prices at 0.0 bps.
            fee_bps = fee_schedule.rate * (0.25 ** fee_schedule.exponent) * 10000.0
        maker_rebate_per_share = maker_fee_rebate(float(mid), 1.0, fee_schedule)
        now_ts = time.time()
        boundary = resolve_market_end(q, raw_mkt, now_ts)
        tau_hours = (
            max(0.0, (float(boundary.ts) - now_ts) / 3600.0)
            if boundary.ts is not None
            else None
        )

        est_quote_size = max(min_size, float(allocated_capital_usd) / (2.0 * float(mid)))
        q_ratio, lvl_size = estimate_pair_bid_queue_exposure(
            yes_token=yes_token,
            no_token=no_token,
            mid_yes=mid,
            spread_cents=spread_cents,
            quote_size=est_quote_size,
            tick_size=float(tick_size),
        )
        yield_metrics = calculate_expected_yield(
            daily_rate=daily_pool,
            max_spread_cents=max_spread,
            min_size=min_size,
            allocated_capital_usd=float(allocated_capital_usd),
            tick_size=float(tick_size),
            quote_horizon_s=float(quote_horizon_s),
            spread_cents=spread_cents,
            mid_price=mid,
            competing_score=measured_competing,
            regime=regime,
            queue_ratio=q_ratio,
            level_size_shares=lvl_size,
            condition_id=cid,
            fee_rate_bps=fee_bps,
            maker_rebate_usd_per_share=maker_rebate_per_share,
            tau_hours=tau_hours,
            category=category,
            mean_print_size=(
                float(regime.mean_trade_size_shares)
                if regime is not None and regime.mean_trade_size_shares is not None
                else None
            ),
        )
        if yield_metrics["daily_reward_payout"] is None:
            logger.warning(
                f"market {cid!r} refused - "
                f"{yield_metrics.get('unmeasured_reason') or 'no measurable payout'}"
            )
            return None

        return MarketOpportunity(
            condition_id=cid,
            question=q,
            rate_per_day=daily_pool,
            rewards_min_size=min_size,
            rewards_max_spread=max_spread,
            mid_price=mid,
            category=category,
            competing_depth=measured_competing,
            competing_score=measured_competing,
            tokens=tokens,
            event_id=str(raw_mkt.get("event_id")) if raw_mkt.get("event_id") is not None else None,
            maker_score=yield_metrics["maker_score"],
            gross_reward_payout=yield_metrics["gross_reward_payout"],
            daily_reward_payout=yield_metrics["daily_reward_payout"],
            expected_spread_capture=yield_metrics["expected_spread_capture"],
            expected_adverse_selection=yield_metrics["expected_adverse_selection"],
            net_expected_yield=yield_metrics["net_expected_yield"],
            net_yield_per_dollar=yield_metrics["net_yield_per_dollar"],
            passed_payout_floor=yield_metrics["passed_payout_floor"],
            allocated_capital_usd=float(allocated_capital_usd),
            quote_horizon_s=float(quote_horizon_s),
            tick_size=float(tick_size),
            level_size_shares=lvl_size,
            measured_inputs={
                "p_fill": yield_metrics["p_fill"],
                "priced_horizon_s": yield_metrics["priced_horizon_s"],
                "required_flow_shares": float(min_size),
                "deskew_loss_per_share": yield_metrics["deskew_loss_per_share"],
                "deskew_hold_cost_usd_per_share": yield_metrics["deskew_hold_cost_usd_per_share"],
                "quote_size_shares": yield_metrics["quote_size_shares"],
                "expected_fills_per_day": yield_metrics["expected_fills_per_day"],
                "regime": regime.to_dict() if regime is not None else None,
            },
        )

    def scan_and_rank_markets(
        self,
        *,
        allocated_capital_usd: float,
        quote_horizon_s: float,
        limit: int = 50,
        raw_markets: list[dict[str, Any]] | None = None,
    ) -> list[MarketOpportunity]:
        """Rank the rate universe by net yield per dollar on allocated capital.

        ``allocated_capital_usd`` is the capital the caller is prepared to put
        into **one** of these markets, and it is required: every candidate is
        priced at that deployment, which makes the ranking a per-dollar marginal
        comparison (the same capital in each market, so the best per-dollar
        yield ranks first). Sizing the winners - the actual split of a bankroll
        across markets - is ``allocator.py``'s job, not the scanner's.
        ``quote_horizon_s`` is the quote lifetime the fill table is read at.

        Markets are measured, not assumed: one tape pass over the trailing
        ``tape_regime.TAPE_WINDOW_HOURS`` supplies every candidate's regime, and
        each candidate that cannot be priced is refused with
        ``unmeasured: <reason>``. The refusal reasons are counted and logged, so
        a thin scan is distinguishable from a bad one.
        """
        if raw_markets is None:
            raw_markets = self.fetch_raw_reward_pools(limit=limit)

        # One tape pass for the whole scan: bands are the market's own published
        # reward spreads, the jump threshold the regime measures against.
        bands: dict[str, float] = {}
        for m in raw_markets:
            cid = str(m.get("condition_id") or "")
            band = _coerce_float(m.get("rewards_max_spread"))
            if cid and band is not None and band > 0.0:
                bands[cid] = band
        measured = measure_regimes_cached(bands) if bands else None
        regimes = measured.regimes if measured is not None else {}

        scored: list[MarketOpportunity] = []
        refusals: Counter[str] = Counter()
        for m in raw_markets:
            cid = str(m.get("condition_id") or "")
            regime = regimes.get(cid)
            if regime is None:
                reason = (
                    measured.reason_for(cid)
                    if measured is not None
                    else "unmeasured: no tape measurement"
                )
                refusals[reason] += 1
                logger.info(f"market {cid!r} refused - {reason}")
                continue
            opp = self.score_market_candidate(
                m,
                allocated_capital_usd=allocated_capital_usd,
                quote_horizon_s=quote_horizon_s,
                regime=regime,
            )
            # Only consider active pools with a positive daily rate and a
            # measured net yield.
            if opp is not None and opp.rate_per_day > 0.0:
                scored.append(opp)
            else:
                refusals["unmeasured: pool rate or net yield"] += 1

        refusal_summary = (
            "; ".join(f"{count}x {reason}" for reason, count in refusals.most_common())
            or "none"
        )
        logger.info(
            f"scan refusals: {sum(refusals.values())}/{len(raw_markets)} markets "
            f"not priced ({refusal_summary})"
        )

        # Rank descending by net yield per dollar (and net yield)
        scored.sort(key=lambda o: (o.net_yield_per_dollar, o.net_expected_yield), reverse=True)
        logger.info(
            f"Ranked {len(scored)} active reward markets. Top market: "
            f"'{scored[0].question[:40]}' with net yield ${scored[0].net_expected_yield:.2f}/day "
            f"({scored[0].net_yield_per_dollar * 100:.2f}%/day per dollar)"
            if scored else "No active markets found."
        )
        return scored
