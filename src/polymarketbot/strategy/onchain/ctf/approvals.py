"""One-time CTF operator approvals, submitted by the bot itself.

Polymarket never signs an approval for the holder: ``CTF.setApprovalForAll``
must be a call from the holder's wallet. The bot therefore checks the operator
approval at startup and submits it when it is missing, through the same
transaction path it uses for merges (the gasless relayer when configured, a
signed EOA transaction otherwise). Nothing is claimed approved until a re-read
of the on-chain state confirms it.
"""

from __future__ import annotations

from polymarketbot.logs import get_logger
from polymarketbot.strategy.onchain.settlement import (
    CTF,
    _is_approved_for_all,
    _word_address,
)

log = get_logger("ctf_client")

SET_APPROVAL_FOR_ALL_SELECTOR = "a22cb465"
"""``setApprovalForAll(address,bool)``."""


def set_approval_for_all_calldata(operator: str, approved: bool = True) -> str:
    """Calldata for ``setApprovalForAll(operator, approved)`` on the CTF."""
    operator_word = _word_address(operator, "operator").hex()
    value_word = ("%064x" % (1 if approved else 0))
    return "0x" + SET_APPROVAL_FOR_ALL_SELECTOR + operator_word + value_word


def ensure_operator_approval(
    ctf_client: object,
    *,
    holder: str,
    operator: str,
) -> tuple[bool, str]:
    """Ensure ``holder`` has approved ``operator`` on the CTF; submit if not.

    Returns ``(approved, note)``. ``approved`` is only True when the on-chain
    read says so after the transaction (or the read already said so); a
    confirmed transaction whose state cannot be re-read is not reported as an
    approval.
    """
    if not holder:
        return False, "no holder address"
    chain = getattr(ctf_client, "chain_client", None)
    if chain is None:
        return False, "no chain client"
    try:
        if _is_approved_for_all(chain, CTF, holder, operator):
            return True, "already approved"
    except Exception as exc:  # noqa: BLE001 - an unread approval is not an approval
        return False, f"approval read failed: {exc}"
    if getattr(ctf_client, "is_simulated", False):
        return False, "simulated venue has no CTF approvals"
    calldata = set_approval_for_all_calldata(operator)
    try:
        result = ctf_client.execute_settlement(
            calldata,
            to_address=CTF,
            condition_id="",
            amount_shares=0.0,
            kind="approval",
        )
    except Exception as exc:  # noqa: BLE001 - the caller reports the refusal
        return False, f"approval broadcast failed: {exc}"
    if not getattr(result, "success", False):
        return False, getattr(result, "error", None) or getattr(result, "status", "failed")
    try:
        if _is_approved_for_all(chain, CTF, holder, operator):
            return True, f"approved in {getattr(result, 'tx_hash', '') or 'tx'}"
    except Exception as exc:  # noqa: BLE001 - confirmed but unverifiable stays unverified
        return False, f"tx confirmed but the approval is unreadable: {exc}"
    return False, "tx confirmed but the operator is still not approved"
