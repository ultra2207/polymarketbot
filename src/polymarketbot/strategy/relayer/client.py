"""Minimal Polymarket Relayer client for gasless Deposit Wallet batches.

Protocol facts encoded here (Polymarket docs, 2026-11):

* every state-changing smart-wallet action is a signed ``Batch``;
* the signer is the EOA that controls the wallet and owns the CLOB API key;
* the relayer API key is scoped to that signer address;
* the relayer, not the bot, pays POL gas, so the bot must not require POL;
* pUSD is the collateral and the position-call target is selected by the
  market's position system (CTF adapter, NegRisk CTF adapter, or V2 Router).

Only the two relayer-API headers (``RELAYER_API_KEY`` and
``RELAYER_API_KEY_ADDRESS``) are used.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import requests

from polymarketbot.logs import get_logger
from polymarketbot.risk.fast_signer import (
    compute_domain_separator,
    ecdsa_sign_digest,
    encode_address,
    keccak256,
    private_key_to_address,
)

log = get_logger("relayer")

# Relayer routing constants, from Polymarket's "Manage Positions" API docs.
DEPOSIT_WALLET_EXECUTOR = "0x00000000000Fb5C9ADea0298D729A0CB3823Cc07"
CALL_TARGET_DEPOSIT_WALLET = DEPOSIT_WALLET_EXECUTOR
CTF_COLLATERAL_ADAPTER = "0xAdA100Db00Ca00073811820692005400218FcE1f"
NEGRISK_CTF_COLLATERAL_ADAPTER = "0xadA2005600Dec949baf300f4C6120000bDB6eAab"
POSITION_ROUTER = "0x12121212006e4CD160D18e3f00711DA5c3372600"

DEFAULT_RELAYER_URL = "https://relayer-v2.polymarket.com"
CALL_TYPE = "Call(address target,uint256 value,bytes data)"
BATCH_TYPE = (
    "Batch(address wallet,uint256 nonce,uint256 deadline,Call[] calls)"
    + CALL_TYPE
)
CALL_TYPEHASH = keccak256(CALL_TYPE.encode("utf-8"))
BATCH_TYPEHASH = keccak256(BATCH_TYPE.encode("utf-8"))
CHAIN_ID = 137
DOMAIN_NAME = "DepositWallet"
DOMAIN_VERSION = "1"


class RelayerAPIError(RuntimeError):
    """A relayer request failed, or the relayer reported a terminal failure."""


@dataclass(frozen=True)
class RelayerBatch:
    """One signed Deposit Wallet batch, ready to submit."""

    wallet: str
    signer: str
    nonce: int
    deadline: int
    calls: tuple[dict[str, str], ...]
    signature: str

    def payload(self, *, metadata: str) -> dict[str, Any]:
        return {
            "type": "WALLET",
            "from": self.signer,
            "to": DEPOSIT_WALLET_EXECUTOR,
            "nonce": str(self.nonce),
            "signature": self.signature,
            "metadata": metadata,
            "depositWalletParams": {
                "depositWallet": self.wallet,
                "deadline": str(self.deadline),
                "calls": list(self.calls),
            },
        }


@dataclass(frozen=True)
class RelayerSubmission:
    """Relayer transaction handle and eventual state."""

    transaction_id: str
    state: str
    transaction_hash: str = ""
    error: str | None = None

    @property
    def confirmed(self) -> bool:
        return self.state.upper() == "STATE_CONFIRMED" and bool(self.transaction_hash)


def _word_uint(value: int) -> bytes:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"uint256 word requires int, got {type(value).__name__}")
    if value < 0 or value >= 2**256:
        raise ValueError(f"uint256 out of range: {value}")
    return value.to_bytes(32, "big")


def _word_bytes(data: bytes) -> bytes:
    return keccak256(data)


def _call_struct_hash(call: dict[str, str]) -> bytes:
    target = str(call.get("target") or "")
    value = int(str(call.get("value") or "0"), 0)
    data = str(call.get("data") or "0x")
    raw = bytes.fromhex(data[2:] if data.startswith(("0x", "0X")) else data)
    return keccak256(
        CALL_TYPEHASH + encode_address(target) + _word_uint(value) + _word_bytes(raw)
    )


def _batch_struct_hash(
    wallet: str, nonce: int, deadline: int, calls: Sequence[dict[str, str]]
) -> bytes:
    calls_hash = keccak256(b"".join(_call_struct_hash(call) for call in calls))
    return keccak256(
        BATCH_TYPEHASH
        + encode_address(wallet)
        + _word_uint(nonce)
        + _word_uint(deadline)
        + calls_hash
    )


class RelayerClient:
    """Sign and submit gasless Deposit Wallet batches through Polymarket."""

    def __init__(
        self,
        *,
        api_key: str,
        api_key_address: str,
        wallet_address: str,
        signer_private_key: str,
        base_url: str = DEFAULT_RELAYER_URL,
        timeout: float = 20.0,
        confirmation_timeout: float = 120.0,
        poll_interval: float = 1.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("relayer API key is empty")
        if not api_key_address.strip():
            raise ValueError("relayer API key address is empty")
        if not wallet_address.strip():
            raise ValueError("Polymarket wallet address is empty")

        clean_key = signer_private_key.removeprefix("0x").removeprefix("0X")
        if len(clean_key) != 64:
            raise ValueError("signer private key must be 32 bytes")
        try:
            self._private_key = bytes.fromhex(clean_key)
        except ValueError as exc:
            raise ValueError("signer private key is not hex") from exc

        self.signer_address = private_key_to_address(self._private_key)
        if self.signer_address.lower() != api_key_address.lower():
            raise ValueError(
                "RELAYER_API_KEY_ADDRESS must be the signer address derived from "
                f"the private key ({self.signer_address}), got {api_key_address}"
            )

        self.api_key = api_key.strip()
        self.api_key_address = api_key_address.strip()
        self.wallet_address = wallet_address.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.confirmation_timeout = float(confirmation_timeout)
        self.poll_interval = float(poll_interval)
        if session is None:
            from polymarketbot.net import configure_http_pool

            session = configure_http_pool(requests.Session(), pool_size=64)
        self._session = session
        self._domain_separator = compute_domain_separator(
            DOMAIN_NAME, DOMAIN_VERSION, CHAIN_ID, self.wallet_address
        )

    # ------------------------------------------------------------------
    # EIP-712
    # ------------------------------------------------------------------
    def build_batch(
        self,
        calls: Sequence[dict[str, str]],
        *,
        nonce: int,
        deadline: int | None = None,
        now: float | None = None,
    ) -> RelayerBatch:
        """Build and sign one Deposit Wallet ``Batch``.

        ``deadline`` is part of the signed payload, not a policy parameter.  The
        relayer requires it to be in the future; 10 minutes matches the public
        examples and leaves room for a retry after a transient HTTP failure.
        """
        if not calls:
            raise ValueError("a relayer batch requires at least one call")
        for call in calls:
            if not call.get("target"):
                raise ValueError("relayer call target is empty")
            if not str(call.get("data") or "").startswith("0x"):
                raise ValueError("relayer call data must be 0x-prefixed hex")
        current = time.time() if now is None else float(now)
        expiry = int(current) + 600 if deadline is None else int(deadline)
        struct_hash = _batch_struct_hash(self.wallet_address, int(nonce), expiry, calls)
        digest = keccak256(b"\x19\x01" + self._domain_separator + struct_hash)
        r, s, v = ecdsa_sign_digest(digest, self._private_key)
        signature = "0x" + (
            r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([v])
        ).hex()
        return RelayerBatch(
            wallet=self.wallet_address,
            signer=self.signer_address,
            nonce=int(nonce),
            deadline=expiry,
            calls=tuple(
                {
                    "target": str(call["target"]),
                    "value": str(call.get("value") or "0"),
                    "data": str(call["data"]),
                }
                for call in calls
            ),
            signature=signature,
        )

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------
    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "RELAYER_API_KEY": self.api_key,
            "RELAYER_API_KEY_ADDRESS": self.api_key_address,
        }

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            response = self._session.request(
                method, url, headers=self._headers, timeout=self.timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise RelayerAPIError(
                f"relayer {method} {path} transport failed: {exc}"
            ) from exc
        if response.status_code < 200 or response.status_code >= 300:
            detail = (response.text or "").strip()[:300]
            raise RelayerAPIError(
                f"relayer {method} {path} returned HTTP {response.status_code}: {detail}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise RelayerAPIError(
                f"relayer {method} {path} returned a non-JSON body"
            ) from exc

    def next_nonce(self) -> int:
        """Fetch the next ``WALLET`` nonce for the signer (never cached)."""
        payload = self._request(
            "GET",
            "/v1/account/transactions/params",
            params={"address": self.signer_address, "type": "WALLET"},
        )
        if not isinstance(payload, dict) or payload.get("nonce") is None:
            raise RelayerAPIError("relayer nonce response is missing 'nonce'")
        try:
            return int(str(payload["nonce"]), 0)
        except (TypeError, ValueError) as exc:
            raise RelayerAPIError(
                f"relayer nonce is not an integer: {payload.get('nonce')!r}"
            ) from exc

    def submit(self, batch: RelayerBatch, *, metadata: str) -> RelayerSubmission:
        payload = self._request("POST", "/submit", json=batch.payload(metadata=metadata))
        if not isinstance(payload, dict):
            raise RelayerAPIError("relayer /submit returned a non-object body")
        tx_id = str(payload.get("transactionID") or payload.get("transaction_id") or "")
        if not tx_id:
            raise RelayerAPIError("relayer /submit response is missing transactionID")
        return RelayerSubmission(
            transaction_id=tx_id,
            state=str(payload.get("state") or ""),
            error=payload.get("error_msg"),
        )

    def get(self, transaction_id: str) -> RelayerSubmission:
        """Read one relayer transaction without polling."""
        payload = self._request(
            "GET", f"/v1/account/transactions/{transaction_id}"
        )
        row = payload[0] if isinstance(payload, list) and payload else payload
        if not isinstance(row, dict):
            raise RelayerAPIError("relayer transaction response is not an object")
        return RelayerSubmission(
            transaction_id=str(row.get("transaction_id") or transaction_id),
            state=str(row.get("state") or ""),
            transaction_hash=str(row.get("transaction_hash") or ""),
            error=row.get("error_msg"),
        )

    def wait(self, transaction_id: str) -> RelayerSubmission:
        """Poll until terminal state; timeout is reported as ``STATE_PENDING``."""
        deadline = time.monotonic() + self.confirmation_timeout
        last: RelayerSubmission | None = None
        while time.monotonic() < deadline:
            payload = self._request(
                "GET", f"/v1/account/transactions/{transaction_id}"
            )
            row = payload[0] if isinstance(payload, list) and payload else payload
            if not isinstance(row, dict):
                raise RelayerAPIError("relayer transaction response is not an object")
            last = RelayerSubmission(
                transaction_id=str(row.get("transaction_id") or transaction_id),
                state=str(row.get("state") or ""),
                transaction_hash=str(row.get("transaction_hash") or ""),
                error=row.get("error_msg"),
            )
            state = last.state.upper()
            if state in {"STATE_CONFIRMED", "STATE_FAILED", "STATE_INVALID"}:
                return last
            time.sleep(self.poll_interval)
        return last or RelayerSubmission(
            transaction_id=transaction_id,
            state="STATE_PENDING",
            error="confirmation timeout",
        )

    def execute(
        self,
        calls: Sequence[dict[str, str]],
        *,
        metadata: str,
        nonce: int | None = None,
        deadline: int | None = None,
    ) -> RelayerSubmission:
        """Submit one batch and wait for its terminal state."""
        batch = self.build_batch(
            calls,
            nonce=self.next_nonce() if nonce is None else int(nonce),
            deadline=deadline,
        )
        submitted = self.submit(batch, metadata=metadata)
        return self.wait(submitted.transaction_id)
