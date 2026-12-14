"""Three-phase CTF merge: claim, unlocked settlement I/O, and apply."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from polymarketbot.logs import get_logger
from polymarketbot.strategy.onchain.ctf import MergeExecutionResult
from polymarketbot.strategy.onchain.settlement import (
    CTF,
    NEGRISK_ADAPTER,
    ROUTER,
    SettlementRoute,
    _is_approved_for_all,
    amount_to_6dp,
    build_ctf_merge,
    build_negrisk_merge,
    build_router_merge,
    verify_route,
)
from polymarketbot.strategy.relayer import NEGRISK_CTF_COLLATERAL_ADAPTER

logger = get_logger("real_money_engine")


@dataclass
class _CtfMergePreflight:
    """Merge state snapshotted under the engine lock before settlement I/O."""

    available_sets: float
    sets_to_merge: float
    now: float
    addr: str
    dry_run: bool


@dataclass
class _CtfMergeOutcome:
    """Receipt plus post-merge chain re-read produced by the unlocked I/O phase."""

    result: MergeExecutionResult
    apply: bool
    chain_yes: float | None = None
    chain_no: float | None = None
    balance_read_error: BaseException | None = None


class MergeMixin:
    """Single-flight CTF complete-set merges."""

    def trigger_ctf_merge(
        self, amount_sets: float | None = None, *, force: bool = False
    ) -> MergeExecutionResult | None:
        """Merge complete sets only when real on-chain settlement is possible.

        The inventory and cash mutation is driven exclusively by a confirmed
        merge receipt. Every refusal path leaves state
        untouched.

        ``force`` skips the routine min-set threshold and the merge cooldown,
        and is used only by the shutdown flatten: a pair left at shutdown has no
        next routine merge to wait for, so it is retired at par instead of
        being carried as open inventory.

        Three phases keep ``self._lock`` off every I/O call: claim (snapshot
        state and the per-condition single-flight marker, lock held), execute
        (pending-settlement DB read, route lookup, chain preflight, broadcast
        and receipt parsing, lock released), apply (re-acquire the lock, mutate,
        persist, drop the marker).
        """
        preflight = self._claim_ctf_merge(amount_sets, force=force)
        if preflight is None:
            return None
        try:
            outcome = self._execute_ctf_merge(preflight)
        except BaseException:
            self._release_ctf_merge_marker()
            raise
        if outcome is None:
            self._release_ctf_merge_marker()
            return None
        return self._apply_ctf_merge(preflight, outcome)

    def _release_ctf_merge_marker(self) -> None:
        """Drop this condition's in-flight marker (idempotent, lock-safe)."""
        with self._lock:
            self._settlement_inflight.discard(self.condition_id)

    def _negrisk_merge_token_ids(self, meta: dict | None) -> list[str]:
        """The CLOB outcome token ids a neg-risk pair merge is backed by.

        ``clob_token_ids`` are authoritative when Gamma supplies both; the
        engine's own ``asset_id_*`` are the fallback. Every other derived id is
        wrong here: the adapter wraps CTF tokens under its own question id.
        """
        clob_ids = (meta or {}).get("clob_token_ids")
        if clob_ids:
            ids = [str(token) for token in clob_ids][:2]
            if len(ids) == 2:
                return ids
        return [str(self.asset_id_yes), str(self.asset_id_no)]

    def run_pending_ctf_merge(self) -> MergeExecutionResult | None:
        """Run a merge a fill requested, with the engine lock released.

        ``_apply_fill`` books fills under ``self._lock`` and cannot itself
        broadcast: phase 2 waits on an RPC round trip and a block. The flag it
        sets is consumed here, after the caller's lock scope ends.
        """
        if not getattr(self, "_merge_requested", False):
            return None
        self._merge_requested = False
        return self.trigger_ctf_merge()

    def _claim_ctf_merge(
        self, amount_sets: float | None, *, force: bool = False
    ) -> _CtfMergePreflight | None:
        """Phase 1: under the lock, snapshot merge state and claim the marker.

        Nothing here touches SQLite, the chain or the venue: every blocking call
        runs in :meth:`_execute_ctf_merge` with the lock released. The marker is
        claimed last, so a local refusal never has to release it.
        """
        with self._lock:
            if self.condition_id in self._settlement_inflight:
                logger.debug(
                    f"CTF merge skipped: a settlement for {self.condition_id[:14]} "
                    "is already in flight"
                )
                return None

            if not self.dry_run and not bool(
                getattr(self.ctf_client, "is_settlement_enabled", False)
            ):
                logger.error(
                    "CTF merge refused: live on-chain settlement is disabled for this client"
                )
                return None

            pos = self.get_position(self.condition_id)
            # The CTF holds shares at 6 dp. Local float arithmetic leaves a
            # whole balance a hair below itself (76.5999999999999), and merging
            # the raw float would strand sub-protocol dust on both legs; snapping
            # to the protocol resolution merges the exact remainder.
            available_sets = round(min(pos.shares_yes, pos.shares_no), 6)
            if available_sets <= 0.0:
                logger.debug(
                    f"CTF merge skipped: no complete sets held "
                    f"(YES: {pos.shares_yes:.2f}, NO: {pos.shares_no:.2f})"
                )
                return None

            if amount_sets is not None:
                sets_to_merge = min(float(amount_sets), available_sets)
                if float(amount_sets) > available_sets:
                    logger.warning(
                        f"Requested CTF merge amount ({amount_sets:.2f}) exceeds available complete sets "
                        f"({available_sets:.2f}). Clamping to {available_sets:.2f}."
                    )
            else:
                sets_to_merge = available_sets

            now = time.time()
            if not force:
                cfg = self.risk_manager.config
                risk_min_notional = float(getattr(cfg, "min_merge_notional_usd", 0.0) or 0.0)
                min_sets = max(float(self.auto_merge_threshold), risk_min_notional)
                if sets_to_merge < min_sets:
                    logger.debug(
                        f"CTF merge skipped: {sets_to_merge:.2f} sets below min threshold {min_sets:.2f}"
                    )
                    return None

                if (now - self._last_merge_ts) < self.merge_cooldown_seconds:
                    logger.debug(
                        f"CTF merge skipped: cooldown {self.merge_cooldown_seconds:.0f}s not elapsed"
                    )
                    return None

            self._settlement_inflight.add(self.condition_id)
            return _CtfMergePreflight(
                available_sets=available_sets,
                sets_to_merge=sets_to_merge,
                now=now,
                addr=str(getattr(self.clob_client, "maker_address", "") or ""),
                dry_run=bool(self.dry_run),
            )

    def _schedule_merge_balance_retry(self) -> None:
        """Retry a balance-lag merge abort once settlement catches up.

        A CLOB complement fill lands in the trading ledger instantly but the
        on-chain ERC-1155 balance lags it (measured 2026-12-13: neg-risk
        chain balances read YES=21.44 / NO=0.000000 seconds after the NO buy
        filled, aborting a valid merge and stranding the paired sets until
        the next startup). One delayed retry clears the lag without a
        spin loop; single-flight via the scheduled flag + settlement marker.
        """
        if getattr(self, "_merge_retry_scheduled", False):
            return
        self._merge_retry_scheduled = True

        def _retry() -> None:
            self._merge_retry_scheduled = False
            try:
                self.trigger_ctf_merge()
            except Exception as exc:  # noqa: BLE001 - retry is best-effort
                logger.debug(f"CTF merge balance-lag retry failed: {exc}")

        timer = threading.Timer(30.0, _retry)
        timer.daemon = True
        timer.start()

    def _execute_ctf_merge(
        self, preflight: _CtfMergePreflight
    ) -> _CtfMergeOutcome | None:
        """Phase 2: every settlement I/O call, with no engine lock held.

        Returns None for a refusal (already logged), otherwise the receipt plus
        any post-merge chain re-read for phase 3 to apply under the lock.
        """
        # One settlement in flight per condition. A PENDING row means a signed
        # transaction exists whose outcome is unknown; merging again would
        # spend the same complete sets twice.
        pending_rows = self._pending_settlement_rows()
        if pending_rows is None:
            logger.error(
                "CTF merge refused: cannot prove that no settlement is already pending"
            )
            return None
        if pending_rows:
            oldest = pending_rows[0]
            logger.error(
                f"CTF merge refused: settlement tx {oldest.get('tx_hash')} "
                f"({oldest.get('kind')} {oldest.get('amount')}) for {self.condition_id[:14]} "
                f"is still PENDING; resolve it by hash before merging again"
            )
            return None

        addr = preflight.addr
        sets_to_merge = preflight.sets_to_merge
        route = SettlementRoute.CTF_MERGE
        meta: dict | None = None
        # The paper venue simulates settlement against its own ledger; there is
        # no chain position to read, so its funded preflight is skipped. A real
        # client without a readable balance still refuses below. Only a literal
        # declaration counts: a mock's auto-attribute is not a paper client.
        paper_venue = getattr(self.ctf_client, "is_simulated", False) is True
        if not preflight.dry_run:
            if not addr:
                logger.error(
                    "Settlement aborted: maker address is unknown, cannot verify the ledger"
                )
                return None
            route, meta = self._resolve_settlement_route()
            if route is SettlementRoute.UNSUPPORTED:
                logger.error(
                    "Settlement refused: market has no supported merge route "
                    "(version/neg-risk metadata missing); refusing to broadcast blind"
                )
                return None
            if route is SettlementRoute.CTF_MERGE and not paper_venue:
                try:
                    chain_yes = float(self.ctf_client.get_position_balance(self.asset_id_yes, addr))
                    chain_no = float(self.ctf_client.get_position_balance(self.asset_id_no, addr))
                except (RuntimeError, ValueError, KeyError, TypeError, OSError) as e:
                    logger.error(f"Settlement aborted: on-chain token balances are unverifiable: {e}")
                    return None
                if chain_yes + 1e-9 < sets_to_merge or chain_no + 1e-9 < sets_to_merge:
                    logger.error(
                        f"Settlement aborted: chain balances YES={chain_yes:.6f} NO={chain_no:.6f} "
                        f"cannot back {sets_to_merge:.6f} sets"
                    )
                    self._schedule_merge_balance_retry()
                    return None
            elif route is SettlementRoute.NEGRISK_MERGE and not paper_venue:
                # The adapter pulls the holder's CTF outcome tokens; approval is
                # not solvency. Read the CLOB token ids (never derived from the
                # condition id, whose adapter question id differs) before any
                # broadcast, on both the EOA and relayer paths.
                token_ids = self._negrisk_merge_token_ids(meta)
                try:
                    balances = [
                        float(self.ctf_client.get_position_balance(token_id, addr))
                        for token_id in token_ids
                    ]
                except (RuntimeError, ValueError, KeyError, TypeError, OSError) as e:
                    logger.error(
                        "Settlement aborted: neg-risk token balances are unverifiable: "
                        f"{e}"
                    )
                    return None
                if min(balances) + 1e-9 < sets_to_merge:
                    logger.error(
                        f"Settlement aborted: neg-risk chain balances "
                        f"{token_ids[0][:16]}={balances[0]:.6f} "
                        f"{token_ids[1][:16]}={balances[1]:.6f} "
                        f"cannot back {sets_to_merge:.6f} sets"
                    )
                    self._schedule_merge_balance_retry()
                    return None

        if route is SettlementRoute.CTF_MERGE:
            merge_kwargs = {}
            if getattr(self.ctf_client, "is_simulated", False) is not True:
                # Defense in depth: the client refuses a neg-risk condition on
                # this call, so a route misclassified from stale Gamma metadata
                # cannot sign a plain CTF merge on an adapter-owned question.
                # The paper venue settles against its own ledger - it has no
                # contract route to confuse and its call takes no such flag.
                merge_kwargs["neg_risk"] = bool(getattr(self, "neg_risk", False))
            res = self.ctf_client.merge_positions(
                condition_id=self.condition_id,
                amount_shares=sets_to_merge,
                token_ids=(self.asset_id_yes, self.asset_id_no),
                **merge_kwargs,
            )
        else:
            uses_relayer = bool(getattr(self.ctf_client, "uses_relayer", False))
            simulated = bool(getattr(self.ctf_client, "is_simulated", False))
            if not uses_relayer and not simulated:
                ok, reason = verify_route(
                    route,
                    self.condition_id,
                    addr,
                    self.ctf_client.chain_client,
                    meta=meta,
                )
                if not ok:
                    logger.error(f"Settlement refused ({route.value}): {reason}")
                    return None
            try:
                amount_6dp = amount_to_6dp(sets_to_merge)
            except ValueError as e:
                logger.error(f"Settlement aborted: invalid amount {sets_to_merge!r}: {e}")
                return None
            try:
                if route is SettlementRoute.ROUTER_MERGE:
                    if uses_relayer and not simulated:
                        # The relayer path skips the generic verify_route()
                        # above; a Router merge without PositionManager
                        # approval broadcasts blind and reverts at submit
                        # (HTTP 400 batch would revert, measured 2026-12-13).
                        # Verify approval before building the batch.
                        _ok_r, _reason_r = verify_route(
                            route,
                            self.condition_id,
                            addr,
                            self.ctf_client.chain_client,
                            meta=meta,
                        )
                        if not _ok_r:
                            logger.error(
                                f"Settlement refused ({route.value}): {_reason_r}"
                            )
                            return None
                    calldata = build_router_merge(self.condition_id, amount_6dp)
                    target = ROUTER
                elif route is SettlementRoute.NEGRISK_MERGE:
                    if uses_relayer:
                        # The relayer executes against the CTF collateral
                        # adapter, so the direct-route verify_route() check
                        # (NEGRISK_ADAPTER) does not cover it. Verify the
                        # holder's CTF operator approval for the adapter that
                        # will actually pull the tokens before broadcasting.
                        try:
                            approved = _is_approved_for_all(
                                self.ctf_client.chain_client,
                                CTF,
                                addr,
                                NEGRISK_CTF_COLLATERAL_ADAPTER,
                            )
                        except Exception as exc:  # noqa: BLE001 - an unverified approval is not an approval
                            logger.error(
                                "Settlement aborted: CTF isApprovedForAll for the "
                                f"relayer adapter is unreadable: {exc}"
                            )
                            return None
                        if not approved:
                            logger.error(
                                "Settlement aborted: the holder has not approved "
                                f"{NEGRISK_CTF_COLLATERAL_ADAPTER} on CTF "
                                f"(CTF.setApprovalForAll({NEGRISK_CTF_COLLATERAL_ADAPTER}, true) "
                                "is required for the gasless merge)"
                            )
                            return None
                        # The gasless adapter exposes the CTF merge signature
                        # with pUSD; the legacy NegRiskAdapter call is different.
                        calldata = build_ctf_merge(
                            self.condition_id,
                            amount_6dp,
                            collateral_token=self.ctf_client.collateral_address,
                        )
                        target = NEGRISK_CTF_COLLATERAL_ADAPTER
                    else:
                        calldata = build_negrisk_merge(self.condition_id, amount_6dp)
                        target = NEGRISK_ADAPTER
                else:
                    logger.error(f"Settlement aborted: unhandled route {route}")
                    return None
            except ValueError as e:
                logger.error(
                    f"Settlement aborted: cannot encode {route.value} calldata "
                    f"for {self.condition_id}: {e}"
                )
                return None
            logger.log("NOTIFY", 
                f"[{route.value}] Broadcasting merge of {sets_to_merge:.6f} sets "
                f"({amount_6dp} base units) to {target[:10]}..."
            )
            res = self.ctf_client.execute_settlement(
                calldata,
                to_address=target,
                condition_id=self.condition_id,
                amount_shares=sets_to_merge,
            )
        if not res.success:
            if getattr(res, "status", "failed") == "pending":
                logger.warning(
                    f"CTF mergePositions pending for {self.condition_id[:14]}: "
                    f"{res.error or 'no receipt yet'}; the signed tx {res.tx_hash} is stored "
                    "and will be resolved by hash. No retry, no state change."
                )
            else:
                logger.critical(
                    f"CTF mergePositions failed for {self.condition_id[:14]}: {res.error or 'unknown error'}; "
                    "no inventory or cash change applied"
                )
                _err_txt = str(res.error or "")
                if any(
                    marker in _err_txt
                    for marker in (
                        "Failed to resolve",
                        "NameResolutionError",
                        "Max retries exceeded",
                        "getaddrinfo",
                        "ConnectionError",
                        "batch would revert",
                        "execution reverted",
                    )
                ):
                    # Transient failure (router DNS flap on the relayer host
                    # at shutdown, or a batch revert because a just-filled
                    # complement had not reached on-chain balances yet —
                    # both measured 2026-12-13): retry once transport /
                    # settlement catches up instead of stranding complete
                    # sets until the next restart.
                    self._schedule_merge_balance_retry()
            return _CtfMergeOutcome(result=res, apply=False)

        # Post-merge chain re-read stays in the unlocked phase; phase 3 applies
        # whatever it returned and falls back to the local decrement on failure.
        chain_yes: float | None = None
        chain_no: float | None = None
        balance_read_error: BaseException | None = None
        if not preflight.dry_run and route is SettlementRoute.CTF_MERGE:
            try:
                chain_yes = float(
                    self.ctf_client.get_position_balance(self.asset_id_yes, addr)
                )
                chain_no = float(
                    self.ctf_client.get_position_balance(self.asset_id_no, addr)
                )
            except (RuntimeError, ValueError, KeyError, TypeError, OSError) as e:
                balance_read_error = e
        return _CtfMergeOutcome(
            result=res,
            apply=True,
            chain_yes=chain_yes,
            chain_no=chain_no,
            balance_read_error=balance_read_error,
        )
