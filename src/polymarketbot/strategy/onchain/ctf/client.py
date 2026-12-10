"""``PolygonCtfClient``: identity, mode gating and method composition.

The behaviour lives in the mixins; this module owns the constructor, the
safety gates and the public class the rest of the bot imports.
"""

from __future__ import annotations

import os
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.risk.fast_signer import private_key_to_address
from polymarketbot.strategy.onchain.core import ChainClient
from polymarketbot.strategy.onchain.pending import PendingSettlementStore
from polymarketbot.strategy.relayer import RelayerClient

from .balances import CtfBalanceMixin
from .calldata import CtfCalldataMixin
from .constants import (
    CTF_CONTRACT_POLYGON,
    DEFAULT_COLLATERAL_PUSD,
    DEFAULT_COLLATERAL_USDC,
    RECEIPT_POLL_INTERVAL_S,
    RECEIPT_REBROADCAST_WAIT_S,
    RECEIPT_TIMEOUT_S,
)
from .merge import CtfMergeMixin
from .receipts import CtfReceiptMixin
from .redeem import CtfRedeemMixin
from .rlp import _parse_private_key
from .submission import CtfSubmissionMixin

logger = get_logger("ctf_client")

# Signature types this client has a settlement broadcast path for.
# ``0`` is the legacy EOA path: the signer owns the positions and pays POL.
# ``3`` is the Deposit Wallet path: the wallet owns the positions, the signer
# authorises the batch, and the Polymarket Relayer sponsors it. Every other
# type (1 proxy, 2 Gnosis Safe, ...) needs a wallet-specific payload this
# client does not build, so merge/redeem refuse instead of broadcasting a
# reverting call. Neg-risk pairs use exactly the same two paths through the
# adapter's ``mergePositions``, so a neg-risk market may only be traded when
# one of these is live.
SUPPORTED_SETTLEMENT_SIGNATURE_TYPES = (0, 3)


class PolygonCtfClient(
    CtfCalldataMixin,
    CtfBalanceMixin,
    CtfReceiptMixin,
    CtfSubmissionMixin,
    CtfMergeMixin,
    CtfRedeemMixin,
):
    """Direct on-chain client for Polymarket Conditional Tokens Framework on Polygon."""

    def __init__(
        self,
        rpc_url: str | None = None,
        private_key: str | None = None,
        ctf_address: str = CTF_CONTRACT_POLYGON,
        collateral_address: str | None = None,
        chain_client: ChainClient | None = None,
        dry_run: bool = False,
        signature_type: int = 0,
        settlement_store: PendingSettlementStore | None = None,
        relayer_api_key: str | None = None,
        relayer_api_key_address: str | None = None,
        wallet_address: str | None = None,
        relayer_url: str | None = None,
        relayer_session: object | None = None,
    ) -> None:
        self.ctf_address = ctf_address.lower()
        self.private_key = private_key or os.environ.get("POLY_PRIVATE_KEY", "")
        self.signature_type = int(signature_type)
        self.wallet_address = (
            wallet_address
            or os.environ.get("POLYMARKET_WALLET_ADDRESS")
            or os.environ.get("POLY_ADDRESS")
            or os.environ.get("PROXY_WALLET_ADDRESS")
            or ""
        )
        # pUSD is the collateral of the Polymarket wallet.  The legacy EOA path
        # still uses USDC.e unless a caller explicitly overrides it.
        if collateral_address is None:
            collateral_address = (
                DEFAULT_COLLATERAL_PUSD
                if self.signature_type != 0
                else DEFAULT_COLLATERAL_USDC
            )
        self.collateral_address = collateral_address.lower()
        self.chain_client = chain_client or ChainClient(url=rpc_url)
        # `dry_run` may be False while the key is absent: the client then stays
        # safe/dry internally, but settlement calls must refuse rather than
        # report a simulated success for a live-mode request.
        self._dry_run_requested = bool(dry_run)
        self.dry_run = dry_run or not bool(self.private_key)

        self._private_key_bytes: bytes | None = None
        self.signer_address: str = ""
        if self.private_key:
            try:
                self._private_key_bytes = _parse_private_key(self.private_key)
            except ValueError as exc:
                logger.error(f"Invalid POLY_PRIVATE_KEY supplied; settlement disabled: {exc}")
            if self._private_key_bytes is not None:
                self.signer_address = private_key_to_address(self._private_key_bytes)

        # A Deposit Wallet is the owner of the positions; the signer EOA only
        # authorizes the batch.  Direct EOA settlement uses the signer address.
        self.settlement_address = (
            self.wallet_address
            if self.signature_type != 0 and self.wallet_address
            else self.signer_address
        )

        self.relayer: RelayerClient | None = None
        relayer_key = relayer_api_key or os.environ.get("POLYMARKET_RELAYER_API_KEY", "")
        relayer_key_address = (
            relayer_api_key_address
            or os.environ.get("POLYMARKET_RELAYER_API_KEY_ADDRESS", "")
        )
        if self.signature_type == 3:
            if relayer_key and relayer_key_address and self.wallet_address and self.private_key:
                try:
                    self.relayer = RelayerClient(
                        api_key=relayer_key,
                        api_key_address=relayer_key_address,
                        wallet_address=self.wallet_address,
                        signer_private_key=self.private_key,
                        **(
                            {"base_url": relayer_url}
                            if relayer_url
                            else {}
                        ),
                        **(
                            {"session": relayer_session}
                            if relayer_session is not None
                            else {}
                        ),
                    )
                except (ValueError, TypeError) as exc:
                    logger.error(
                        "Polymarket relayer configuration is invalid; gasless "
                        f"settlement disabled: {exc}"
                    )
            else:
                logger.warning(
                    "Polymarket wallet settlement needs POLYMARKET_WALLET_ADDRESS, "
                    "POLYMARKET_RELAYER_API_KEY and POLYMARKET_RELAYER_API_KEY_ADDRESS; "
                    "merge/redeem will be refused."
                )

        # Every live settlement is written here before it is broadcast. The
        # engine replaces this with a store bound to the engine database so the
        # record outlives the process; a standalone client still gets the
        # in-process guarantee.
        self.settlement_store = settlement_store or PendingSettlementStore()
        self.receipt_timeout_s = RECEIPT_TIMEOUT_S
        self.receipt_poll_interval_s = RECEIPT_POLL_INTERVAL_S
        self.receipt_rebroadcast_wait_s = RECEIPT_REBROADCAST_WAIT_S
        # Filled by :meth:`measure_settlement_flight` before a live broadcast.
        self.last_settlement_flight: Any = None

        if self.dry_run:
            logger.info(
                f"[DRY-RUN CTF] PolygonCtfClient operating in safe dry-run mode "
                f"(has_key={bool(self.private_key)}). Real on-chain transactions will be simulated."
            )
        elif not self.is_settlement_enabled:
            logger.warning(
                "PolygonCtfClient is not in dry-run mode but cannot settle on-chain "
                f"(valid_key={self._private_key_bytes is not None}, signature_type={self.signature_type}, "
                f"relayer={'configured' if self.relayer else 'missing'}). "
                "merge_positions/redeem_positions will refuse to broadcast."
            )

    @property
    def uses_relayer(self) -> bool:
        """True when settlement is submitted through the gasless relayer."""
        return bool(self.relayer is not None and not self.dry_run)

    @property
    def settlement_signature_supported(self) -> bool:
        """True when ``signature_type`` has a settlement broadcast path here."""
        return self.signature_type in SUPPORTED_SETTLEMENT_SIGNATURE_TYPES

    @property
    def neg_risk_settlement_available(self) -> bool:
        """True when this account can close a neg-risk pair on-chain.

        A neg-risk pair merges through ``NegRiskAdapter.mergePositions`` on the
        direct EOA path and through the gasless CTF adapter batch on the Deposit
        Wallet path - both of which are the *same* two broadcast paths a plain
        pair uses. The only additional gate is the signature type: an account
        this client cannot sign for has no neg-risk settlement either. Callers
        that admit a market on a looser test (any configured relayer, or any
        credential) let a neg-risk market trade and then refuse at merge time.
        """
        return self.settlement_signature_supported and self.is_settlement_enabled

    @property
    def is_settlement_enabled(self) -> bool:
        """True when live settlement has a real broadcast path.

        The legacy EOA path is kept for direct-EOA accounts.  Smart wallets
        (Deposit/Proxy/Safe) settle through the relayer: the wallet owns the
        positions, the signer authorizes the batch, and the relayer pays POL.
        """
        legacy_eoa = (
            not self.dry_run
            and self._private_key_bytes is not None
            and self.signature_type == 0
        )
        return legacy_eoa or bool(
            self.relayer is not None and not self.dry_run and self.signature_type == 3
        )

    def _settlement_refusal_reason(self) -> str | None:
        if self.dry_run:
            return "client is in dry-run mode"
        if self._private_key_bytes is None:
            return "no valid POLY_PRIVATE_KEY available for signing"
        if not self.settlement_signature_supported:
            return (
                f"signature_type={self.signature_type} settlement requires a "
                "wallet-specific relayer payload; this client implements the "
                "Deposit Wallet batch (signature_type=3) and the direct EOA path (0)"
            )
        if self.signature_type == 3 and self.relayer is None:
            return (
                "signature_type=3 smart-wallet settlement requires "
                "the Polymarket Relayer (POLYMARKET_RELAYER_API_KEY, "
                "POLYMARKET_RELAYER_API_KEY_ADDRESS and POLYMARKET_WALLET_ADDRESS)"
            )
        return None

    def _live_without_key_reason(self) -> str | None:
        """Refuse a live-mode request that has no usable signing key.

        Without this, `dry_run=False` plus an absent key silently degrades to a
        simulated success, which is exactly the accounting failure C1 describes.
        An explicit `dry_run=True` still simulates.
        """
        if self._dry_run_requested or self._private_key_bytes is not None:
            return None
        return (
            "live settlement requested (dry_run=False) but no valid "
            "POLY_PRIVATE_KEY is configured; refusing to simulate"
        )

    def measure_settlement_flight(self) -> Any:
        """Measured latency a settlement call pays before it can land.

        A merge or redeem cannot change state before one RPC round trip is
        spent and before the next Polygon block is produced. Both components
        are measured from the endpoint the write is sent to and stored on
        ``last_settlement_flight``; a component that cannot be measured is
        reported as a gap and contributes no time, so the caller reads the gap
        instead of assuming the latency away.

        Before this existed, settlement timing was asserted rather than
        measured: the receipt poll was the only clock, and nothing recorded how
        long the broadcast itself needed.
        """
        from polymarketbot.strategy.onchain.settlement import measure_onchain_flight

        flight = measure_onchain_flight(self.chain_client)
        if not flight.measured:
            logger.warning(
                "Settlement flight unmeasured: " + "; ".join(flight.gaps)
                + " (the broadcast still runs; a pending receipt is resolved by hash)"
            )
        else:
            logger.info(
                f"Measured settlement flight {flight.total_s:.3f}s "
                f"(rpc {flight.rpc_rtt_s:.3f}s + block {flight.block_interval_s:.3f}s)"
            )
        self.last_settlement_flight = flight
        return flight

