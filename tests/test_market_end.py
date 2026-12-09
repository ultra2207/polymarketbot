"""Deterministic end-of-market resolution tests.

The questions below are copied from the 850-row cached catalyst corpus
(``data/catalyst_analyses.db``) and paired with the Gamma ``endDate`` values
observed for the same condition ids on 2026-12-09.  No network or model calls.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from polymarketbot.strategy.reward.market_end import EndEstimate, resolve_market_end

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def _ts(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _gamma(end: str) -> dict[str, str]:
    return {"endDate": end}


def test_explicit_question_deadline_beats_padded_gamma() -> None:
    decision = resolve_market_end(
        "Will Kai Cenat finish his Marvel movie marathon by December 12?",
        _gamma("2026-12-13T04:59:00Z"),
        NOW,
    )

    assert decision.source == "question_date"
    assert decision.ts == _ts("2026-12-12T23:59:59Z")
    assert decision.confidence >= 0.9


def test_week_of_window_ends_on_sunday() -> None:
    decision = resolve_market_end(
        "Will 7+ ships transit the Strait of Hormuz on any day week of December 7?",
        _gamma("2026-12-14T04:59:00Z"),
        NOW,
    )

    assert decision.source == "question_date"
    assert decision.ts == _ts("2026-12-13T23:59:59Z")


def test_month_only_reference_is_stale_so_gamma_wins() -> None:
    decision = resolve_market_end(
        "Will China's monthly inflation increase by ≤0.0% in November?",
        _gamma("2026-12-09T01:30:00Z"),
        NOW,
    )

    assert decision.source == "gamma_end_date_question_stale"
    assert decision.ts == _ts("2026-12-09T01:30:00Z")


def test_month_with_year_is_not_misread_as_the_20th() -> None:
    decision = resolve_market_end(
        "Will OpenAI’s valuation be between $1.15T and $1.30T at the end of December 2026?",
        _gamma("2027-01-01T04:59:00Z"),
        NOW,
    )

    assert decision.source == "question_month"
    assert decision.ts == _ts("2026-12-31T23:59:59Z")


def test_month_reference_in_future_is_capped_by_gamma() -> None:
    decision = resolve_market_end(
        "Will UMich Consumer Sentiment be between 53.0 and 55.9 in December?",
        _gamma("2026-12-18T06:00:00Z"),
        NOW,
    )

    # Month-end (Dec 31) is later than the release date; Gamma is the bound.
    assert decision.source == "gamma_end_date_question_later"
    assert decision.ts == _ts("2026-12-18T06:00:00Z")


def test_quarter_end_is_flagged_against_later_gamma() -> None:
    decision = resolve_market_end(
        "Will Germany GDP growth in Q4 2026 be between 1.3% and 1.5%?",
        _gamma("2027-01-31T04:59:00Z"),
        NOW,
    )

    assert decision.source == "question_quarter_conflict"
    assert decision.ts == _ts("2026-12-31T23:59:59Z")
    assert decision.confidence <= 0.80


def test_before_year_uses_previous_year_end() -> None:
    decision = resolve_market_end(
        "Will the 5-year Treasury yield hit 5.00% before 2027?",
        _gamma("2027-01-01T04:59:00Z"),
        NOW,
    )

    assert decision.source == "question_year"
    assert decision.ts == _ts("2026-12-31T23:59:59Z")


def test_year_only_never_overrides_earlier_gamma_bound() -> None:
    decision = resolve_market_end(
        "Will the Democrats win the Georgia Senate race in 2028?",
        _gamma("2028-11-08T04:59:00Z"),
        NOW,
    )

    assert decision.source == "gamma_end_date_question_later"
    assert decision.ts == _ts("2028-11-08T04:59:00Z")
    assert decision.confidence <= 0.75


def test_relative_this_year_is_flagged_against_later_gamma() -> None:
    decision = resolve_market_end(
        "Will Erling Haaland be the #1 searched person on Google this year?",
        _gamma("2027-04-01T03:59:00Z"),
        NOW,
    )

    assert decision.source == "question_relative_conflict"
    assert decision.ts == _ts("2026-12-31T23:59:59Z")


def test_start_phrase_is_not_a_deadline() -> None:
    decision = resolve_market_end(
        "Will TIME release its 2026 Person of the Year shortlist on or after December 10, 2026?",
        _gamma("2027-01-01T04:59:00Z"),
        NOW,
    )

    assert decision.source == "gamma_end_date"
    assert decision.ts == _ts("2027-01-01T04:59:00Z")


def test_range_uses_latest_date() -> None:
    decision = resolve_market_end(
        "Will Trump post 100-119 Truth Social posts from December 4 to December 11, 2026?",
        _gamma("2026-12-11T23:59:00Z"),
        NOW,
    )

    assert decision.source == "question_date"
    assert decision.ts == _ts("2026-12-11T23:59:59Z")


def test_season_span_uses_later_year_and_gamma_bound() -> None:
    decision = resolve_market_end(
        "Will the Sacramento Kings finish with the worst record in the NBA in 2026-27?",
        _gamma("2027-04-26T03:59:00Z"),
        NOW,
    )

    assert decision.source == "gamma_end_date_question_later"
    assert decision.ts == _ts("2027-04-26T03:59:00Z")


def test_gamma_date_only_is_end_of_day() -> None:
    decision = resolve_market_end(
        "Will an unnamed market resolve?",
        {"endDateIso": "2027-01-01"},
        NOW,
    )

    assert decision.source == "gamma_end_date"
    assert decision.ts == _ts("2027-01-01T23:59:59Z")


def test_missing_everything_returns_none_not_a_fabricated_date() -> None:
    decision = resolve_market_end("Will Adobe (ADBE) beat quarterly earnings?", {}, NOW)

    assert decision == EndEstimate(ts=None, source="none", confidence=0.0)


def test_epoch_timestamp_now_matches_datetime_now() -> None:
    by_dt = resolve_market_end(
        "Will Kai Cenat finish his Marvel movie marathon by December 12?",
        _gamma("2026-12-13T04:59:00Z"),
        NOW,
    )
    by_ts = resolve_market_end(
        "Will Kai Cenat finish his Marvel movie marathon by December 12?",
        _gamma("2026-12-13T04:59:00Z"),
        NOW.timestamp(),
    )
    assert by_dt == by_ts


def test_naive_datetime_is_treated_as_utc() -> None:
    aware = resolve_market_end("answer by December 12", {}, NOW)
    naive = resolve_market_end("answer by December 12", {}, NOW.replace(tzinfo=None))
    assert aware == naive


def test_invalid_now_raises() -> None:
    with pytest.raises(TypeError):
        resolve_market_end("answer by December 12", {}, "2026-12-09")  # type: ignore[arg-type]


# (question, gamma endDate, expected source, expected exact UTC timestamp)
# All question strings and endDate values are real cached rows.
REAL_CASES = [
    (
        "Will Adobe (ADBE) beat quarterly earnings?",
        "2026-12-09T22:00:00Z",
        "gamma_end_date",
        "2026-12-09T22:00:00Z",
    ),
    (
        "Will Broadcom (AVGO) beat quarterly earnings?",
        "2026-12-09T22:00:00Z",
        "gamma_end_date",
        "2026-12-09T22:00:00Z",
    ),
    (
        "Will Casey's (CASY) beat quarterly earnings?",
        "2026-12-08T22:00:00Z",
        "gamma_end_date",
        "2026-12-08T22:00:00Z",
    ),
    (
        'Will Warsh say "Dollar" during December Press Conference?',
        "2026-12-09T19:35:00Z",
        "gamma_end_date_question_later",
        "2026-12-09T19:35:00Z",
    ),
    (
        "Will Costco (COST) Q1 membership fees be above $1,415M?",
        "2027-02-01T04:59:00Z",
        "gamma_end_date_question_later",
        "2027-02-01T04:59:00Z",
    ),
    (
        "Will the Reserve Bank of New Zealand make no change to the official cash rate "
        "at the February meeting?",
        "2027-02-10T23:59:00Z",
        "gamma_end_date_question_later",
        "2027-02-10T23:59:00Z",
    ),
    (
        "Will the Bank of England make no change to the Bank Rate at the April meeting?",
        "2027-04-29T23:59:00Z",
        "gamma_end_date_question_later",
        "2027-04-29T23:59:00Z",
    ),
    (
        "Will David Lisnard win the most votes in the first round of the 2027 French "
        "presidential election from Provence-Alpes-Côte d'Azur?",
        "2027-04-19T03:59:00Z",
        "gamma_end_date_question_later",
        "2027-04-19T03:59:00Z",
    ),
    (
        "Will Bridgerton rank in Google’s Top 5 Most Searched TV Shows of 2026?",
        "2026-12-10T04:59:00Z",
        "gamma_end_date_question_later",
        "2026-12-10T04:59:00Z",
    ),
    (
        "Will the median home value in the US be less than $403,000 on December 31?",
        "2027-01-11T04:59:00Z",
        "question_date_conflict",
        "2026-12-31T23:59:59Z",
    ),
    (
        "Will the highest temperature in Seoul (Incheon) be 8°C on December 9?",
        "2026-12-09T12:00:00Z",
        "gamma_end_date_question_later",
        "2026-12-09T12:00:00Z",
    ),
    (
        "Will the Democrats win the Georgia Senate race in 2028?",
        "2028-11-08T04:59:00Z",
        "gamma_end_date_question_later",
        "2028-11-08T04:59:00Z",
    ),
]


@pytest.mark.parametrize(
    ("question", "gamma_end", "source", "expected_ts"), REAL_CASES
)
def test_real_cached_question_cases(
    question: str, gamma_end: str, source: str, expected_ts: str
) -> None:
    decision = resolve_market_end(question, _gamma(gamma_end), NOW)
    assert decision.source == source
    assert decision.ts == _ts(expected_ts)
