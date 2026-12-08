"""Gasless Polymarket-wallet settlement tests (Deposit Wallet relayer path)."""

from __future__ import annotations

import json

from polymarketbot.paper.deskew import (
    load_measured_merge_gas_usd,
    polymarket_wallet_gasless,
)
from polymarketbot.risk.fast_signer import private_key_to_address
from polymarketbot.strategy.onchain.ctf import PolygonCtfClient
from polymarketbot.strategy.relayer import (
    CTF_COLLATERAL_ADAPTER,
    RelayerClient,
)

SIGNER_KEY = "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d"
WALLET = "0x2e234dae75c793f67a35089c9d99245e1c58470b"
CONDITION = "0x" + "12" * 32


class _Response:
    def __init__(self, status: int, payload: object) -> None:
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> object:
        return self._payload


class _Session:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, object]] = []

    def request(self, method, url, headers=None, timeout=None, **kwargs):
        self.calls.append((method, url, kwargs.get("json")))
        if method == "GET" and url.endswith("/v1/account/transactions/params"):
            return _Response(200, {"address": private_key_to_address(bytes.fromhex(SIGNER_KEY[2:])), "nonce": "7"})
        if method == "POST" and url.endswith("/submit"):
            return _Response(200, {"transactionID": "relay-1", "state": "STATE_NEW"})
        if method == "GET" and url.endswith("/v1/account/transactions/relay-1"):
            return _Response(
                200,
                {
                    "transaction_id": "relay-1",
                    "transaction_hash": "0x" + "ab" * 32,
                    "state": "STATE_CONFIRMED",
                    "error_msg": None,
                },
            )
        return _Response(404, {"error": "not found"})


def _relayer(session: _Session) -> RelayerClient:
    return RelayerClient(
        api_key="relay-key",
        api_key_address=private_key_to_address(bytes.fromhex(SIGNER_KEY[2:])),
        wallet_address=WALLET,
        signer_private_key=SIGNER_KEY,
        session=session,
        poll_interval=0.0,
        confirmation_timeout=1.0,
    )


def test_relayer_batch_signs_deposit_wallet_payload():
    session = _Session()
    client = _relayer(session)
    batch = client.build_batch(
        [{"target": CTF_COLLATERAL_ADAPTER, "value": "0", "data": "0x1234"}],
        nonce=7,
        deadline=1_900_000_000,
    )
    assert batch.wallet == WALLET
    assert batch.signer == private_key_to_address(bytes.fromhex(SIGNER_KEY[2:]))
    assert batch.nonce == 7
    assert len(batch.signature) == 132
    assert batch.signature.startswith("0x")
    payload = batch.payload(metadata="Merge position")
    assert payload["type"] == "WALLET"
    assert payload["depositWalletParams"]["depositWallet"] == WALLET
    assert payload["depositWalletParams"]["calls"][0]["target"] == CTF_COLLATERAL_ADAPTER


def test_relayer_execute_fetches_nonce_submits_and_confirms():
    session = _Session()
    result = _relayer(session).execute(
        [{"target": CTF_COLLATERAL_ADAPTER, "value": "0", "data": "0x1234"}],
        metadata="Merge position",
    )
    assert result.confirmed
    assert result.transaction_hash == "0x" + "ab" * 32
    assert [method for method, _, _ in session.calls] == ["GET", "POST", "GET"]
    submitted = session.calls[1][2]
    assert submitted["nonce"] == "7"
    assert submitted["depositWalletParams"]["deadline"].isdigit()


def test_deposit_wallet_merge_uses_relayer_and_zero_gas():
    session = _Session()
    ctf = PolygonCtfClient(
        private_key=SIGNER_KEY,
        wallet_address=WALLET,
        signature_type=3,
        dry_run=False,
        relayer_api_key="relay-key",
        relayer_api_key_address=private_key_to_address(bytes.fromhex(SIGNER_KEY[2:])),
        relayer_session=session,
        chain_client=object(),
    )
    assert ctf.uses_relayer
    assert ctf.estimate_merge_cost_usd() == 0.0

    result = ctf.merge_positions(CONDITION, 10.0)
    assert result.success
    assert result.complete_sets_merged == 10.0
    assert result.gas_fee_usd == 0.0
    assert result.gas_units_used == 0
    assert result.tx_hash == "0x" + "ab" * 32
    # The relayer call is the CTF adapter with pUSD, not the legacy CTF contract.
    assert ctf.collateral_address.lower() == "0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb"
    submitted = session.calls[1][2]
    assert submitted["depositWalletParams"]["calls"][0]["target"] == CTF_COLLATERAL_ADAPTER


def test_paper_is_gasless_only_with_deposit_wallet_and_relayer(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POLY_SIGNATURE_TYPE", "3")
    monkeypatch.setenv("POLYMARKET_WALLET_ADDRESS", WALLET)
    monkeypatch.setenv("POLYMARKET_RELAYER_API_KEY", "relay-key")
    assert polymarket_wallet_gasless()
    assert load_measured_merge_gas_usd() == 0.0

    monkeypatch.delenv("POLYMARKET_RELAYER_API_KEY")
    assert not polymarket_wallet_gasless()


class _Creds:
    is_configured = True
    has_signing_key = True

    @staticmethod
    def validate_formatting():
        return []


class _Clob:
    credentials = _Creds()
    maker_address = WALLET

    @staticmethod
    def get_balance():
        return {"available": 100.0, "locked": 0.0}

    @staticmethod
    def get_allowances():
        return {"approved": True}


class _Chain:
    @staticmethod
    def health_check():
        return False, "rpc down"


class _RelayerCtf:
    uses_relayer = True
    is_settlement_enabled = True
    chain_client = _Chain()

    @staticmethod
    def get_pol_balance(_address):
        raise AssertionError("POL must not be read for a sponsored wallet")


class _Preflight:
    def __init__(self) -> None:
        self.clob_client = _Clob()
        self.ctf_client = _RelayerCtf()
        self.cash = 100.0
        self.locked_cash = 0.0
        self.dry_run = False
        self.pol_balance = None

    def _compute_locked_cash(self):
        return 0.0

    def get_cash(self):
        return self.cash

    def get_locked_cash(self):
        return self.locked_cash

    def _order_version_safe(self):
        return 2

    def preflight_check(self):
        from polymarketbot.live.engine.preflight import PreflightMixin

        return PreflightMixin.preflight_check(self)


def test_preflight_does_not_require_rpc_or_pol_for_relayer_wallet():
    report = _Preflight().preflight_check()
    assert report.ready_for_live is True
    assert any("Relayer sponsors settlement gas" in rec for rec in report.recommendations)
    assert not any("Deposit at least 1-2 POL" in rec for rec in report.recommendations)

