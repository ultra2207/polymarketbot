"""Redemption gate: only a *resolved* market may be redeemed, and shutdown redeems.

``closed`` is the trading state and ``uma_resolution_status`` is the outcome
state. Redeeming on ``closed`` alone retries a reverting ``redeemPositions``
every minute and, at shutdown, leaves resolved inventory uncollected.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from polymarketbot.live.supervisor.lifecycle import (
    _market_resolved,
    _resolution_status,
    redeem_resolved_positions_on_shutdown,
)


class _Clob:
    def __init__(self, status):
        self._status = status
        self.asked: list[str] = []

    def get_market(self, condition_id: str):
        self.asked.append(condition_id)
        return self._status


class _Ctf:
    def __init__(self):
        self.calls: list[tuple[str, bool]] = []
        self.success = True

    def redeem_positions(self, condition_id, index_sets=None, neg_risk=False):
        self.calls.append((condition_id, bool(neg_risk)))
        return SimpleNamespace(
            success=self.success,
            tx_hash="0xdead" if self.success else "",
            error=None if self.success else "reverted",
        )


def _ctx(status, *, settlement: bool = True):
    ctf = _Ctf()
    return SimpleNamespace(
        settlement_available=settlement,
        clob_client=_Clob(status),
        ctf_client=ctf,
    ), ctf


def _engine(shares_yes: float, shares_no: float, neg_risk: bool = False):
    return SimpleNamespace(
        condition_id="0xabc",
        shares_yes=shares_yes,
        shares_no=shares_no,
        neg_risk=neg_risk,
    )


def test_resolution_status_reads_clob_and_gamma_shapes() -> None:
    assert _market_resolved({"raw": {"uma_resolution_status": "resolved"}}) is True
    assert _market_resolved({"raw": {"umaResolutionStatuses": '["resolved"]'}}) is True
    assert _market_resolved({"raw": {"umaResolutionStatuses": ["proposed", "resolved"]}}) is True
    # Closed without a final outcome is not resolved.
    assert _market_resolved({"closed": True, "raw": {}}) is False
    assert _market_resolved({"raw": {"uma_resolution_status": "proposed"}}) is False
    assert _market_resolved(None) is False
    assert _resolution_status({"raw": {"uma_resolution_status": "Resolved"}}) == "resolved"


def test_closed_but_unresolved_market_is_not_redeemed() -> None:
    ctx, ctf = _ctx({"closed": True, "accepting_orders": False, "raw": {}})
    engine = _engine(4.0, 0.0)

    records = asyncio.run(redeem_resolved_positions_on_shutdown(ctx, [engine]))

    assert ctf.calls == []
    assert records[0]["attempted"] is False
    assert records[0]["redeemed"] is False
    assert "not resolved" in records[0]["reason"]


def test_resolved_market_is_redeemed_at_shutdown_with_its_neg_risk_route() -> None:
    ctx, ctf = _ctx({"closed": True, "raw": {"uma_resolution_status": "resolved"}})
    engine = _engine(4.0, 0.0, neg_risk=True)

    records = asyncio.run(redeem_resolved_positions_on_shutdown(ctx, [engine]))

    # The client is told the condition is neg-risk so it refuses the CTF call
    # instead of broadcasting one that cannot pay a neg-risk question.
    assert ctf.calls == [("0xabc", True)]
    assert records[0]["attempted"] is True
    assert records[0]["redeemed"] is True
    # A confirmed redemption burns both outcome balances, so the engine's local
    # counters must not keep describing inventory that no longer exists.
    assert records[0]["settled_yes"] == 4.0
    assert records[0]["settled_no"] == 0.0
    assert engine.shares_yes == 0.0
    assert engine.shares_no == 0.0
    assert engine.avg_cost_yes == 0.0
    assert engine.avg_cost_no == 0.0


def test_flat_engine_is_not_redeemed_and_unavailable_settlement_is_reported() -> None:
    ctx, ctf = _ctx({"closed": True, "raw": {"uma_resolution_status": "resolved"}})
    records = asyncio.run(redeem_resolved_positions_on_shutdown(ctx, [_engine(0.0, 0.0)]))
    assert ctf.calls == []
    assert records[0]["reason"] == ""

    ctx, ctf = _ctx({"closed": True, "raw": {"uma_resolution_status": "resolved"}}, settlement=False)
    records = asyncio.run(redeem_resolved_positions_on_shutdown(ctx, [_engine(4.0, 0.0)]))
    assert ctf.calls == []
    assert "settlement is unavailable" in records[0]["reason"]


def test_neg_risk_redeem_is_refused_by_the_ctf_client_without_broadcasting() -> None:
    from polymarketbot.strategy.onchain.ctf import PolygonCtfClient

    client = PolygonCtfClient(private_key="0x" + "11" * 32, dry_run=False, chain_client=object())
    res = client.redeem_positions("0x" + "ab" * 32, index_sets=[1, 2], neg_risk=True)

    assert res.success is False
    assert "NegRiskAdapter" in (res.error or "")
    assert res.tx_hash == ""


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
