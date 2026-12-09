"""Outcome records returned by the CTF settlement client."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MergeExecutionResult:
    """Outcome of on-chain CTF complete-set merge."""

    success: bool
    tx_hash: str
    condition_id: str
    complete_sets_merged: float
    usdc_unlocked: float
    is_dry_run: bool = False
    error: str | None = None
    # "success" | "pending" | "failed". `pending` is not a failure: the signed
    # transaction is stored and will be resolved by its hash, so the caller must
    # not retry the merge.
    status: str = "failed"


@dataclass
class RedeemExecutionResult:
    """Outcome of on-chain CTF position redemption."""

    success: bool
    tx_hash: str
    condition_id: str
    index_sets: list[int]
    is_dry_run: bool = False
    error: str | None = None
    status: str = "failed"


@dataclass
class SettlementOutcome:
    """Result of signing, persisting and broadcasting one settlement payload."""

    status: str
    tx_hash: str = ""
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.status == "success"
