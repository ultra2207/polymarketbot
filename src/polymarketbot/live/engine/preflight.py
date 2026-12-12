"""Pre-flight readiness validation and balance synchronization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.sizing import (
    CLOB_MIN_ORDER_NOTIONAL_USD,
    CLOB_MIN_ORDER_SHARES,
)
from polymarketbot.strategy.venue.clob import ClobAPIError
from polymarketbot.strategy.venue.clob.common import (
    NEG_RISK_CTF_EXCHANGE,
    NEG_RISK_CTF_EXCHANGE_V2,
)
from polymarketbot.strategy.venue.clob.ticks import rounding_config

logger = get_logger("real_money_engine")

#: What one matched binary pair redeems for, per share: the two legs pay $1.00
#: together at resolution, so a pair's cost is at most $1.00 per share. Used as
#: the affordability bound for the venue order floor and the reward lot.
PAIR_REDEMPTION_USD = 1.0

#: Spenders a neg-risk position can move through. A ``neg_risk`` market needs
#: an approved allowance on one of them, not just on the main exchange.
_NEG_RISK_SPENDERS = frozenset(
    str(address).lower() for address in (NEG_RISK_CTF_EXCHANGE, NEG_RISK_CTF_EXCHANGE_V2)
)


def _positive_amount(value: Any) -> bool:
    """True when a raw allowance amount is readable and strictly positive."""
    try:
        return float(value) > 0.0
    except (TypeError, ValueError):
        return False


def _neg_risk_allowance_approved(allowances: dict[str, Any]) -> bool | None:
    """Whether an approved spender can settle a neg-risk position.

    Returns ``None`` when the payload cannot answer - no per-spender map and no
    explicit ``neg_risk_approved`` flag. An unverifiable allowance is not an
    approval: the caller must treat ``None`` as not ready.
    """
    declared = allowances.get("neg_risk_approved")
    if declared is not None:
        return bool(declared)
    raw = allowances.get("raw")
    raw = raw if isinstance(raw, dict) else {}
    spenders = raw.get("allowances")
    if not isinstance(spenders, dict):
        return None
    return any(
        str(spender).lower() in _NEG_RISK_SPENDERS and _positive_amount(amount)
        for spender, amount in spenders.items()
    )


@dataclass
class PreflightReport:
    """Diagnostic report assessing trading readiness."""

    ready_for_live: bool
    api_key_configured: bool
    rpc_connected: bool
    wallet_address: str
    usdc_balance: float
    pol_balance: float | None
    allowances_approved: bool
    dry_run_mode: bool
    recommendations: list[str] = field(default_factory=list)
    free_cash: float = 0.0
    locked_cash: float = 0.0
    order_version: int = 0

    def summary(self) -> str:
        total = self.free_cash + self.locked_cash
        lines = [
            f"Preflight Check: {'READY FOR LIVE' if self.ready_for_live else 'DRY-RUN / ACTION REQUIRED'}",
            f"  - Free Cash: ${self.free_cash:.2f} | Locked: ${self.locked_cash:.2f} | Total: ${total:.2f} (USDC Balance: ${self.usdc_balance:.2f})",
        ]
        if not self.ready_for_live and self.recommendations:
            lines.append("  Recommendations:")
            for rec in self.recommendations:
                lines.append(f"    * {rec}")
        return "\n".join(lines)


class PreflightMixin:
    """Pre-flight and balance-sync methods for the live engine."""

    def preflight_check(
        self, *, cash_basis_override: float | None = None
    ) -> PreflightReport:
        """Inspect credentials, RPC connection, wallet balances, and contract allowances.

        Never mutates ``dry_run``: a preflight failure must surface as a report,
        not silently downgrade a live engine. Never reads the CTF signing key;
        the maker wallet is the only address that belongs in a report.
        """
        recs: list[str] = []
        ready = True

        try:
            api_ok = bool(self.clob_client.credentials.is_configured)
            format_errors = list(self.clob_client.credentials.validate_formatting())
            has_key = bool(self.clob_client.credentials.has_signing_key)
        except Exception as e:  # noqa: BLE001 - a preflight report must never raise
            api_ok = False
            format_errors = [str(e)]
            has_key = False

        addr = str(getattr(self.clob_client, "maker_address", "") or "")
        uses_relayer = bool(getattr(self.ctf_client, "uses_relayer", False))
        relayer_configured = getattr(self.ctf_client, "relayer", None) is not None
        gasless_relayer = uses_relayer or (self.dry_run and relayer_configured)

        rpc_ok = False
        rpc_reason = "Polygon RPC connection failed. Check POLYGON_RPC_URL or network connection."
        try:
            health = getattr(self.ctf_client.chain_client, "health_check", None)
            if callable(health):
                rpc_ok, detail = health()
                rpc_reason = f"Polygon RPC health check failed: {detail}"
            else:
                rpc_ok = self.ctf_client.chain_client.block_number() > 0
        except Exception as exc:  # noqa: BLE001 - a preflight report must never raise
            rpc_ok = False
            rpc_reason = f"Polygon RPC health check failed: {exc}"

        free_cash = float(self.cash)
        locked_cash = float(self._compute_locked_cash())
        # In a multi-market portfolio the engine's free cash is its slice
        # remainder after every slice was reserved; readiness must be judged on
        # the wallet the slices came from, not on one slice's leftover. The
        # per-market lot was already enforced at sizing.
        basis_cash = (
            float(cash_basis_override)
            if cash_basis_override is not None and float(cash_basis_override) > free_cash
            else free_cash
        )
        allowance_error: str | None = None
        approved = False
        allowances_payload: dict[str, Any] = {}
        balance_error: str | None = None
        try:
            balance = self.clob_client.get_balance()
            self.cash = float(balance["available"])
            self.locked_cash = self._compute_locked_cash()
            free_cash = self.get_cash()
            locked_cash = self.get_locked_cash()
        except ClobAPIError as e:
            balance_error = str(e)
        try:
            allowances_payload = dict(self.clob_client.get_allowances() or {})
            approved = bool(allowances_payload.get("approved", False))
        except ClobAPIError as e:
            allowance_error = str(e)

        try:
            order_version = int(self._order_version_safe())
        except ClobAPIError as e:
            order_version = 0
            recs.append(f"CLOB order version could not be resolved: {e}")

        if not api_ok or not has_key:
            ready = False
            recs.append(
                "CLOB API credentials (POLY_API_KEY, POLY_API_SECRET, POLY_PASSPHRASE, POLY_PRIVATE_KEY) "
                "missing or incomplete. Provide them in .env to place live orders."
            )
        for fe in format_errors:
            ready = False
            recs.append(f"Credential formatting error: {fe}")
        if balance_error is not None:
            ready = False
            recs.append(f"CLOB collateral balance query failed: {balance_error}")
        if allowance_error is not None:
            ready = False
            recs.append(f"CLOB allowance query failed: {allowance_error}")
        if not rpc_ok and not gasless_relayer:
            ready = False
            recs.append(rpc_reason)
        elif not rpc_ok:
            recs.append(
                "Polygon RPC is unavailable; relayer settlement is unaffected, but "
                "direct chain balance/receipt reads may be degraded."
            )
        if basis_cash <= 0.0:
            ready = False
            recs.append(
                f"CLOB free collateral is $0.00. Fund the maker wallet ({addr}) on Polymarket to begin quoting."
            )
        if not approved:
            ready = False
            recs.append(
                "CTF Exchange allowances have not been approved. Submit approvals before trading real funds."
            )
        if bool(getattr(self, "neg_risk", False)) and allowance_error is None:
            neg_risk_ok = _neg_risk_allowance_approved(allowances_payload)
            if neg_risk_ok is False:
                ready = False
                recs.append(
                    "Neg-risk market: no NegRiskAdapter spender has an approved USDC "
                    f"allowance (checked {', '.join(sorted(_NEG_RISK_SPENDERS))}). "
                    "Approve the neg-risk exchange or quote a non-neg-risk market."
                )
            elif neg_risk_ok is None:
                ready = False
                recs.append(
                    "Neg-risk market: the allowance response carries no per-spender "
                    "map, so the NegRiskAdapter allowance cannot be verified. An "
                    "unverified allowance is not an approval."
                )
        raw_tick = getattr(self, "tick_size", None)
        if raw_tick is None:
            # A mixin host that carries no tick size has nothing to verify here;
            # a real engine always sets one, so this is not a silent default.
            logger.debug("Preflight: engine carries no tick size; tick support not checked")
        else:
            try:
                rounding_config(float(raw_tick))
            except (TypeError, ValueError) as exc:
                ready = False
                recs.append(
                    f"Engine tick size {raw_tick!r} has no CLOB rounding table ({exc}); "
                    "every price would be submitted at the wrong precision."
                )
        # Both floors are checked in the units the venue uses: shares for the
        # 5-share lot (the published orderMinSize is a share count), dollars for
        # the $1.00 per-leg notional. A matched pair redeems for exactly $1.00,
        # so its cost is at most $1.00 per share.
        published_order_min = float(getattr(self, "min_order_usd", 0.0) or 0.0)
        order_floor_shares = max(CLOB_MIN_ORDER_SHARES, published_order_min)
        order_floor_cost = order_floor_shares * PAIR_REDEMPTION_USD
        if 0.0 < basis_cash < order_floor_cost:
            ready = False
            recs.append(
                f"Free collateral ${free_cash:.2f} cannot fund the venue order floor: "
                f"{order_floor_shares:.0f} shares (>= {CLOB_MIN_ORDER_SHARES:.0f}sh and "
                f"${CLOB_MIN_ORDER_NOTIONAL_USD:.2f} notional per leg) x "
                f"${PAIR_REDEMPTION_USD:.2f} complete-set redemption = "
                f"${order_floor_cost:.2f} per matched pair."
            )
        reward_lot = float(getattr(self, "rewards_min_size", 0.0) or 0.0)
        reward_lot_cost = reward_lot * PAIR_REDEMPTION_USD
        if reward_lot > 0.0 and 0.0 < basis_cash < reward_lot_cost:
            ready = False
            recs.append(
                f"Free collateral ${free_cash:.2f} cannot fund the reward-scoring lot: "
                f"{reward_lot:.0f} shares x ${PAIR_REDEMPTION_USD:.2f} = "
                f"${reward_lot_cost:.2f}. A sub-lot order earns no reward, so quoting "
                "it would take fill risk for an unpaid pair."
            )
        if order_version not in (1, 2):
            ready = False
            recs.append(
                f"CLOB order version {order_version or 'unknown'} is not supported; expected 1 or 2."
            )
        if not self.dry_run:
            credentials = getattr(self.clob_client, "credentials", None)
            signature_type = int(getattr(credentials, "signature_type", 0) or 0)
            if signature_type not in (0, 3):
                ready = False
                recs.append(
                    f"signature_type={signature_type} has no settlement implementation: "
                    "only a direct EOA (0) or a Deposit Wallet relayer (3) can merge or "
                    "redeem, so complete sets could not be exited on chain."
                )
            elif signature_type == 3 and not relayer_configured:
                ready = False
                recs.append(
                    "signature_type=3 (Deposit Wallet) has no Polymarket Relayer: set "
                    "POLYMARKET_RELAYER_API_KEY, POLYMARKET_RELAYER_API_KEY_ADDRESS and "
                    "POLYMARKET_WALLET_ADDRESS. The relayer sponsors gas (no POL "
                    "balance is required); without it settlement cannot broadcast."
                )
        if self.dry_run and relayer_configured:
            recs.append(
                "Dry-run preview mode: Polymarket Relayer is configured for --live CTF merges; "
                "on-chain settlement is simulated only."
            )
        elif not bool(getattr(self.ctf_client, "is_settlement_enabled", False)):
            recs.append(
                "Settlement is disabled (dry-run, missing signer, or no relayer for a "
                "smart wallet): complete-set merges will be refused; quoting is unaffected."
            )
        if gasless_relayer:
            recs.append(
                "Polymarket Relayer sponsors settlement gas; no POL balance is required."
            )

        return PreflightReport(
            ready_for_live=ready and not self.dry_run,
            api_key_configured=api_ok and has_key and not format_errors,
            rpc_connected=rpc_ok,
            wallet_address=addr,
            # Report the wallet basis, not this engine's slice remainder:
            # in a portfolio get_cash() is slice-scoped ($23.49 of a $43.38
            # wallet) and printing it as wallet free cash reads as a second,
            # smaller wallet next to the banner's CLOB wallet line.
            usdc_balance=basis_cash,
            pol_balance=self.pol_balance,
            allowances_approved=approved,
            dry_run_mode=self.dry_run,
            recommendations=recs,
            free_cash=basis_cash,
            locked_cash=locked_cash,
            order_version=order_version,
        )

    def sync_live_balances(
        self,
        *,
        balance_data: dict[str, Any] | None = None,
        skip_rewards: bool = False,
    ) -> dict[str, float]:
        """Synchronize CLOB free collateral, locked notional, POL, and token shares.

        ``cash`` is the CLOB available collateral only. ``budget_pct`` and
        ``max_budget`` are sizing caps and never rewrite cash or equity. A
        failed balance call leaves every figure untouched.
        """
        balances: dict[str, float] = {
            "cash": self.cash,
            "locked": self.locked_cash,
            "pol": self.pol_balance,
        }
        if not self.dry_run:
            try:
                bal_data = (
                    balance_data
                    if balance_data is not None
                    else self.clob_client.get_balance()
                )
                self.cash = float(bal_data["available"])
            except ClobAPIError as e:
                logger.error(
                    f"Failed to read CLOB collateral balance ({e}); cash unchanged at ${self.cash:.2f}"
                )
                if not skip_rewards:
                    self.sync_rewards()
                return balances
            except (KeyError, TypeError, ValueError) as e:
                logger.error(
                    f"CLOB balance response was not a usable collateral figure ({e}); cash unchanged"
                )
                if not skip_rewards:
                    self.sync_rewards()
                return balances

        self.locked_cash = self._compute_locked_cash()
        if not self.dry_run:
            # An authoritative balance read is the only place external capital
            # can enter equity. Reservation state never does.
            self.settle_venue_balance(self.cash)
        self.total_wallet_balance = (
            self.get_cash() + self.get_locked_cash() + self._inventory_value()
        )
        balances["cash"] = self.cash
        balances["locked"] = self.locked_cash
        balances["pol"] = self.pol_balance
        if not skip_rewards:
            self.sync_rewards()
        return balances

    def sync_balances(self) -> None:
        """Alias for sync_live_balances()."""
        self.sync_live_balances()
