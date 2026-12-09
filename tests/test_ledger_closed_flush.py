"""Regression: the shutdown flush must tolerate an engine closed mid-run."""

from __future__ import annotations

from polymarketbot.live.engine.ledger import LedgerMixin


def test_flush_ledger_skips_closed_store() -> None:
    """A slot closed by rotation/drain has _conn=None; the final flush must no-op."""
    engine = LedgerMixin()
    engine._conn = None  # type: ignore[attr-defined]
    engine.flush_ledger()  # must not raise AttributeError on a closed store
