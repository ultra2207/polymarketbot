"""Tests for the catalyst classifier used by exit-calibration discovery."""

from __future__ import annotations

from polymarketbot.tools.exit_calibration import classify_category


def test_eps_substring_is_not_earnings() -> None:
    # "DeepSeek" contains "eps"; a substring match filed AI-release markets
    # under earnings and left the earnings cohort with no real catalyst.
    assert classify_category("Next DeepSeek Pro released by November 30, 2026?") == "other"


def test_earnings_catalyst_keywords() -> None:
    assert classify_category("Will Apple (AAPL) beat quarterly earnings?") == "earnings"
    assert classify_category("Will NVIDIA pull guidance by November 17?") == "earnings"
    assert classify_category("Will NVIDIA (NVDA) Q3 revenue be above $115B?") == "earnings"
    assert classify_category("Will Microsoft say \"Azure\" during earnings call?") == "earnings"


def test_crypto_requires_a_price_level() -> None:
    assert classify_category("Will the price of Solana be above $90 on December 31?") == "crypto"
    assert classify_category("Will Solana Sierra win the match?") == "sports"
