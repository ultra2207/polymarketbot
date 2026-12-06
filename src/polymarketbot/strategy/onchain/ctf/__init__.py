"""Production Polygon PoS Conditional Token Framework (CTF) Settlement Client.

Interacts with the Polymarket CTF contract on Polygon PoS:
- Contract: 0x4D97DCd97eC945f40cF65F87097ACe5EA0476045
- Collateral: pUSD (0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB) for the
  Polymarket-wallet relayer path; USDC.e for the legacy EOA path.
- Function: mergePositions(collateralToken, parentCollectionId, conditionId, indexSets, amount)

Provides:
1. Dynamic Polygon PoS EIP-1559 gas fee estimation for the direct EOA path.
2. Direct ABI calldata packing for mergePositions / redeemPositions and ERC-20 /
   ERC-1155 balanceOf without heavy web3 dependencies.
3. pUSD / USDC.e collateral and CTF position balance auditing.
4. Real EIP-1559 transaction signing + broadcasting for EOA accounts, and
   gasless Deposit Wallet batches submitted through the Polymarket Relayer.
   Smart-wallet settlement is sponsored by Polymarket; no POL is required.

Package layout (every body was moved verbatim from the former ``ctf.py``):

- ``rlp``        RLP + EIP-1559 type-2 transaction encoding.
- ``gas``        EIP-1559 gas pricing, POL/USD and merge-cost sizing.
- ``measure``    Measured block cadence and RPC round-trip probes.
- ``calldata``   ERC-1155 split / merge / redeem calldata builders.
- ``balances``   Wallet/position balance reads and merge preflight.
- ``fees``       Gas estimates and the signed fee caps.
- ``receipts``   Receipt polling and settlement finalisation.
- ``submission`` Sign, persist and broadcast one settlement payload.
- ``merge`` / ``redeem``  Public settlement entry points.
- ``client``     ``PolygonCtfClient``: identity and mode gating.
"""

# ruff: noqa: F401  -- this module is a facade over the submodules.

from __future__ import annotations

# Submodules first, dependency order, so monkeypatch targets such as
# ``polymarketbot.strategy.onchain.ctf.gas.get_dynamic_pol_usd_price`` exist.
from . import (
    balances,
    calldata,
    constants,
    fees,
    gas,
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
from .gas import (
    GasReading,
    GasUnmeasured,
    PolReading,
    calculate_optimal_merge_threshold,
    estimate_merge_cost_usd,
    get_dynamic_gas_price_gwei,
    get_dynamic_pol_usd_price,
    measure_gas,
    measure_pol_usd,
)
from .measure import (
    DEFAULT_POLYGON_GAS_TAPE,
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
    "GasReading",
    "GasUnmeasured",
    "MergeExecutionResult",
    "PolReading",
    "PolygonCtfClient",
    "RedeemExecutionResult",
    "SettlementOutcome",
    "SignedEip1559Transaction",
    "calculate_optimal_merge_threshold",
    "eip1559_signing_hash",
    "estimate_merge_cost_usd",
    "get_dynamic_gas_price_gwei",
    "get_dynamic_pol_usd_price",
    "measure_gas",
    "measure_pol_usd",
    "rlp_encode",
    "sign_eip1559_transaction",
]
