"""Production Polygon PoS Conditional Token Framework (CTF) Settlement Client.

Interacts with the Polymarket CTF contract on Polygon PoS:
- Contract: 0x4D97DCd97eC945f40cF65F87097ACe5EA0476045
- Collateral: pUSD (0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB) for the
  Polymarket-wallet relayer path; USDC.e for the legacy EOA path.
- Function: mergePositions(collateralToken, parentCollectionId, conditionId, indexSets, amount)

Provides:
1. Direct ABI calldata packing for mergePositions / redeemPositions and ERC-20 /
   ERC-1155 balanceOf without heavy web3 dependencies.
2. pUSD / USDC.e collateral and CTF position balance auditing.
3. Real EIP-1559 transaction signing + broadcasting for EOA accounts, and
   gasless Deposit Wallet batches submitted through the Polymarket Relayer.
   Smart-wallet settlement is sponsored by Polymarket; no POL is required.

Package layout (every body was moved verbatim from the former ``ctf.py``):

- ``rlp``        RLP + EIP-1559 type-2 transaction encoding.
- ``measure``    Measured block cadence and RPC round-trip probes.
- ``calldata``   ERC-1155 split / merge / redeem calldata builders.
- ``balances``   Wallet/position balance reads and merge preflight.
- ``receipts``   Receipt polling and settlement finalisation.
- ``submission`` Sign, persist and broadcast one settlement payload.
- ``merge`` / ``redeem``  Public settlement entry points.
- ``client``     ``PolygonCtfClient``: identity and mode gating.
"""

# ruff: noqa: F401  -- this module is a facade over the submodules.

from __future__ import annotations

# Submodules first, in dependency order.
from . import (
    balances,
    calldata,
    constants,
    measure,
    merge,
    receipts,
    redeem,
    results,
    rlp,
    submission,
)
from .client import PolygonCtfClient
from .constants import (
    CTF_CONTRACT_POLYGON,
    CTF_POSITION_BALANCE_SELECTOR,
    CTF_SHARE_DECIMALS,
    DEFAULT_COLLATERAL_PUSD,
    DEFAULT_COLLATERAL_USDC,
    ERC20_BALANCE_OF_SELECTOR,
    MERGE_POSITIONS_SELECTOR,
    POLYGON_CHAIN_ID,
    RECEIPT_POLL_INTERVAL_S,
    RECEIPT_REBROADCAST_WAIT_S,
    RECEIPT_TIMEOUT_S,
    REDEEM_POSITIONS_SELECTOR,
    SPLIT_POSITIONS_SELECTOR,
    ZERO_BYTES32,
)
from .measure import (
    DEFAULT_POLYGON_BLOCK_TAPE,
    load_measured_block_interval_s,
    load_persisted_rpc_rtt_s,
)
from .results import MergeExecutionResult, RedeemExecutionResult, SettlementOutcome
from .rlp import (
    SignedEip1559Transaction,
    eip1559_signing_hash,
    rlp_encode,
    sign_eip1559_transaction,
)

__all__ = [
    "CTF_CONTRACT_POLYGON",
    "CTF_POSITION_BALANCE_SELECTOR",
    "DEFAULT_COLLATERAL_PUSD",
    "DEFAULT_COLLATERAL_USDC",
    "ERC20_BALANCE_OF_SELECTOR",
    "MERGE_POSITIONS_SELECTOR",
    "POLYGON_CHAIN_ID",
    "REDEEM_POSITIONS_SELECTOR",
    "ZERO_BYTES32",
    "MergeExecutionResult",
    "PolygonCtfClient",
    "RedeemExecutionResult",
    "SettlementOutcome",
    "SignedEip1559Transaction",
    "eip1559_signing_hash",
    "rlp_encode",
    "sign_eip1559_transaction",
]
