"""Polymarket Relayer API: gasless smart-wallet calls.

The Polymarket account wallet (Deposit Wallet, ``signature_type=3``) holds pUSD
and outcome tokens.  It cannot broadcast its own transactions: the owner signer
authorizes a batch and Polymarket's relayer submits it and pays the POL gas.
This module implements that path so the bot never needs a POL-funded EOA.
"""

from __future__ import annotations

from .client import (
    CALL_TARGET_DEPOSIT_WALLET,
    CTF_COLLATERAL_ADAPTER,
    NEGRISK_CTF_COLLATERAL_ADAPTER,
    POSITION_ROUTER,
    RelayerAPIError,
    RelayerBatch,
    RelayerClient,
    RelayerSubmission,
)

__all__ = [
    "CALL_TARGET_DEPOSIT_WALLET",
    "CTF_COLLATERAL_ADAPTER",
    "NEGRISK_CTF_COLLATERAL_ADAPTER",
    "POSITION_ROUTER",
    "RelayerAPIError",
    "RelayerBatch",
    "RelayerClient",
    "RelayerSubmission",
]
