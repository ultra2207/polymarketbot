"""Resolved-market position redemption."""

from __future__ import annotations

import uuid

from polymarketbot.logs import get_logger
from polymarketbot.strategy.relayer import CTF_COLLATERAL_ADAPTER

from .constants import ZERO_BYTES32
from .results import RedeemExecutionResult

logger = get_logger("ctf_client")


class CtfRedeemMixin:
    """Live/dry-run redeemPositions."""

    def _relayer_redeem(
        self,
        *,
        calldata: str,
        condition_id: str,
        index_sets: list[int],
    ) -> RedeemExecutionResult:
        """Submit a redemption as a sponsored Deposit Wallet batch."""
        try:
            batch = self.relayer.build_batch(
                [
                    {
                        "target": CTF_COLLATERAL_ADAPTER,
                        "value": "0",
                        "data": calldata,
                    }
                ],
                nonce=self.relayer.next_nonce(),
            )
            submitted = self.relayer.submit(batch, metadata="Redeem position")
        except Exception as exc:  # noqa: BLE001 - a failed submit is a refusal
            logger.error(f"Relayer redeem submit failed for {condition_id[:14]}: {exc}")
            return RedeemExecutionResult(
                success=False,
                tx_hash="",
                condition_id=condition_id,
                index_sets=index_sets,
                error=f"relayer submit failed: {exc}",
                is_dry_run=False,
                status="failed",
            )

        try:
            self.settlement_store.record(
                tx_hash=submitted.transaction_id,
                raw_tx="relayer",
                nonce=batch.nonce,
                condition_id=condition_id,
                kind="redeem",
                amount=0.0,
            )
        except Exception as exc:  # noqa: BLE001 - competing settlement is a refusal
            logger.error(
                f"Relayer redeem refused for {condition_id[:14]}: could not persist "
                f"transaction {submitted.transaction_id}: {exc}"
            )
            return RedeemExecutionResult(
                success=False,
                tx_hash=submitted.transaction_id,
                condition_id=condition_id,
                index_sets=index_sets,
                error=f"relayer transaction could not be persisted: {exc}",
                is_dry_run=False,
                status="failed",
            )

        final = self.relayer.wait(submitted.transaction_id)
        state = final.state.upper()
        if final.confirmed:
            try:
                self.settlement_store.resolve(
                    submitted.transaction_id,
                    "SUCCESS",
                    {"transaction_hash": final.transaction_hash, "state": final.state},
                )
            except Exception as exc:  # noqa: BLE001 - resolved action is not undone
                logger.warning(
                    f"Relayer redeem {submitted.transaction_id} confirmed but its local "
                    f"settlement row could not be resolved: {exc}"
                )
            return RedeemExecutionResult(
                success=True,
                tx_hash=final.transaction_hash or submitted.transaction_id,
                condition_id=condition_id,
                index_sets=index_sets,
                is_dry_run=False,
                status="success",
            )

        terminal = state in {"STATE_FAILED", "STATE_INVALID"}
        try:
            if terminal:
                self.settlement_store.resolve(
                    submitted.transaction_id,
                    "REVERTED",
                    {"state": final.state, "error": final.error},
                )
            else:
                logger.warning(
                    f"Relayer redeem {submitted.transaction_id} state {final.state} "
                    "is not terminal; keeping the settlement row PENDING"
                )
        except Exception as exc:  # noqa: BLE001 - keep unknown as pending
            logger.warning(
                f"Relayer redeem {submitted.transaction_id} state {final.state} could not "
                f"be persisted: {exc}"
            )
        return RedeemExecutionResult(
            success=False,
            tx_hash=final.transaction_hash or submitted.transaction_id,
            condition_id=condition_id,
            index_sets=index_sets,
            error=final.error or f"relayer state {final.state or 'unknown'}",
            is_dry_run=False,
            status="failed" if terminal else "pending",
        )

    def redeem_positions(
        self,
        condition_id: str,
        index_sets: list[int] | None = None,
        collateral_token: str | None = None,
        parent_collection_id: str = ZERO_BYTES32,
        neg_risk: bool = False,
    ) -> RedeemExecutionResult:
        """Execute or simulate on-chain CTF position redemption for resolved markets.

        ``neg_risk`` must be True for a neg-risk question. Those positions are
        redeemed by ``NegRiskAdapter.redeemPositions(conditionId, amounts)``,
        not by the CTF's own call: the adapter holds the question's position
        ledger, so a CTF ``redeemPositions`` on a neg-risk condition pays
        nothing and reverts. This client implements only the CTF path, so it
        refuses instead of burning gas on a call that cannot succeed.
        """
        indices = list(index_sets or [1, 2])
        if neg_risk:
            message = (
                "neg-risk positions redeem through "
                "NegRiskAdapter.redeemPositions(conditionId, amounts); this client "
                "implements only the CTF redeemPositions path, which cannot pay a "
                "neg-risk condition. Sell the positions on the CLOB instead."
            )
            logger.error(
                f"CTF redeemPositions refused for neg-risk condition "
                f"{condition_id[:14]}: {message}"
            )
            return RedeemExecutionResult(
                success=False,
                tx_hash="",
                condition_id=condition_id,
                index_sets=indices,
                error=message,
                is_dry_run=bool(self.dry_run),
            )
        try:
            calldata = self.encode_redeem_positions(
                condition_id=condition_id,
                index_sets=indices,
                collateral_token=collateral_token,
                parent_collection_id=parent_collection_id,
            )
        except ValueError as exc:
            logger.error(
                f"CTF redeemPositions refused for condition {condition_id[:14]}: {exc}"
            )
            return RedeemExecutionResult(
                success=False,
                tx_hash="",
                condition_id=condition_id,
                index_sets=indices,
                error=f"invalid redeem calldata: {exc}",
                is_dry_run=bool(self.dry_run),
            )

        live_key_error = self._live_without_key_reason()
        if live_key_error is not None:
            logger.error(f"Live CTF redeemPositions refused for condition {condition_id[:14]}: {live_key_error}")
            return RedeemExecutionResult(
                success=False,
                tx_hash="",
                condition_id=condition_id,
                index_sets=indices,
                error=live_key_error,
                is_dry_run=False,
            )

        if self.dry_run:
            mock_hash = f"0xmock_redeem_tx_{uuid.uuid4().hex}"
            logger.info(
                f"[DRY-RUN CTF] Simulated redeemPositions on condition {condition_id[:14]}... | "
                f"TxHash: {mock_hash[:16]}..."
            )
            return RedeemExecutionResult(
                success=True,
                tx_hash=mock_hash,
                condition_id=condition_id,
                index_sets=indices,
                is_dry_run=True,
                status="dry_run",
            )

        refusal = self._settlement_refusal_reason()
        if refusal is not None:
            logger.error(f"Live CTF redeemPositions refused for condition {condition_id[:14]}: {refusal}")
            return RedeemExecutionResult(
                success=False,
                tx_hash="",
                condition_id=condition_id,
                index_sets=indices,
                error=refusal,
                is_dry_run=False,
            )

        if self.uses_relayer:
            return self._relayer_redeem(
                calldata=calldata,
                condition_id=condition_id,
                index_sets=indices,
            )

        logger.info(
            f"Broadcasting live CTF redeemPositions on Polygon PoS for condition {condition_id[:14]}..."
        )
        outcome = self._broadcast_settlement(
            calldata,
            condition_id=condition_id,
            kind="redeem",
            amount=0.0,
        )
        if outcome.status == "pending":
            logger.warning(
                f"CTF redeemPositions pending for {condition_id[:14]}: {outcome.error}"
            )
            return RedeemExecutionResult(
                success=False,
                tx_hash=outcome.tx_hash,
                condition_id=condition_id,
                index_sets=indices,
                error=outcome.error or "CTF redeemPositions is pending confirmation",
                is_dry_run=False,
                status="pending",
            )
        if not outcome.success:
            return RedeemExecutionResult(
                success=False,
                tx_hash=outcome.tx_hash,
                condition_id=condition_id,
                index_sets=indices,
                error=outcome.error or "CTF redeemPositions failed",
                is_dry_run=False,
                status="failed",
            )

        logger.info(
            f"CTF redeemPositions confirmed: condition {condition_id[:14]}, "
            f"tx={outcome.tx_hash}"
        )
        return RedeemExecutionResult(
            success=True,
            tx_hash=outcome.tx_hash,
            condition_id=condition_id,
            index_sets=indices,
            is_dry_run=False,
            status="success",
        )


