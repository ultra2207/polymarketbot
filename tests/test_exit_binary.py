"""Binary-bucket tests: cash-or-nothing digital sensitivity and its edges."""

from __future__ import annotations

import math

import pytest

from polymarketbot.strategy.reward.exit_model.binary import (
    HOURS_PER_YEAR,
    expected_hourly_adverse_usd,
)

SPOT = 100.0
IV = 0.65
TAU_HOURS = 48.0
NOTIONAL = 1_000.0


def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d2(spot: float, strike: float, iv: float, tau_hours: float) -> float:
    tau_years = tau_hours / HOURS_PER_YEAR
    return (math.log(spot / strike) - 0.5 * iv * iv * tau_years) / (
        iv * math.sqrt(tau_years)
    )


def _closed_form(
    *,
    spot: float,
    strike: float,
    iv: float,
    tau_hours: float,
    notional: float = NOTIONAL,
) -> float:
    """Independent restatement of the documented formula."""
    return (
        notional
        * math.sqrt(2.0 / math.pi)
        * _phi(_d2(spot, strike, iv, tau_hours))
        / math.sqrt(tau_hours)
    )


def _loss(
    *,
    mid: float = 0.5,
    tau_hours: float = TAU_HOURS,
    spot: float = SPOT,
    strike: float = SPOT,
    iv: float = IV,
    notional: float = NOTIONAL,
):
    return expected_hourly_adverse_usd(
        mid=mid,
        tau_hours=tau_hours,
        spot=spot,
        strike=strike,
        iv=iv,
        position_notional_usd=notional,
    )


def _strike_for_probability(target: float, *, tau_hours: float = TAU_HOURS) -> float:
    """Strike at which the digital's model-implied probability equals ``target``."""
    from statistics import NormalDist

    tau_years = tau_hours / HOURS_PER_YEAR
    d2 = NormalDist().inv_cdf(target)
    return SPOT * math.exp(-(d2 * IV * math.sqrt(tau_years) + 0.5 * IV * IV * tau_years))


def test_matches_the_derived_digital_closed_form():
    loss = _loss(spot=100.0, strike=105.0, mid=0.4, notional=1_000.0)
    assert loss == pytest.approx(
        _closed_form(spot=100.0, strike=105.0, iv=IV, tau_hours=TAU_HOURS),
        rel=1e-12,
    )
    assert loss > 0.0


def test_atm_carries_more_hourly_risk_than_deep_otm_or_itm():
    targets = (0.5, 0.02, 0.98)
    strikes = {p: _strike_for_probability(p) for p in targets}
    losses = {p: _loss(mid=p, strike=strikes[p]) for p in targets}

    for p in targets:
        assert losses[p] is not None

    atm = losses[0.5]
    assert atm > losses[0.02] > 0.0
    assert atm > losses[0.98] > 0.0
    # Zero carry makes the two tails exact mirror images of one another.
    assert losses[0.02] == pytest.approx(losses[0.98], rel=1e-12)
    assert losses[0.98] / atm < 0.5


def test_tau_halving_raises_the_hourly_sensitivity_by_root_two():
    near = _loss(tau_hours=12.0)
    far = _loss(tau_hours=24.0)
    assert near is not None and far is not None
    # sigma_contract_per_hour = phi(d2)/sqrt(tau_hours); at the money phi is
    # essentially unchanged over this horizon, so the loss scales as 1/sqrt(tau).
    assert near / far == pytest.approx(math.sqrt(2.0), rel=1e-3)
    assert near == pytest.approx(_closed_form(spot=SPOT, strike=SPOT, iv=IV, tau_hours=12.0))


def test_risk_peaks_at_the_money_and_decays_in_both_tails_like_bernoulli_variance():
    probabilities = (0.01, 0.1, 0.5, 0.9, 0.99)
    losses = {
        p: _loss(mid=p, strike=_strike_for_probability(p)) for p in probabilities
    }
    assert all(value is not None for value in losses.values())

    peak = losses[0.5]
    tail_ratio = losses[0.9] / peak
    assert tail_ratio == pytest.approx(losses[0.1] / peak, rel=1e-12)
    assert tail_ratio == pytest.approx(_phi(1.2815515655446004) / _phi(0.0), rel=1e-12)
    assert 0.0 < losses[0.99] < losses[0.9] < peak
    assert 0.0 < losses[0.01] < losses[0.1] < peak

    # The ranking is the Bernoulli-variance ranking 4P(1-P): at equal tau the
    # model orders contracts exactly as the terminal variance does.  Distance
    # from 0.50 is the rank key (4P(1-P) is a monotone function of it).
    for a in probabilities:
        for b in probabilities:
            distance_a = abs(a - 0.5)
            distance_b = abs(b - 0.5)
            if distance_a == distance_b:
                assert losses[a] == pytest.approx(losses[b], rel=1e-12)
            else:
                assert (losses[a] < losses[b]) == (distance_a > distance_b)


def test_mid_only_validates_a_live_market_and_does_not_rescale_the_loss():
    low = _loss(mid=0.3, strike=105.0)
    high = _loss(mid=0.7, strike=105.0)
    assert low is not None and high is not None
    assert low == pytest.approx(high, rel=1e-12)


def test_moneyness_extremes():
    # A nearly decided digital has vanishing sensitivity: phi(d2) underflows.
    deep_itm = _loss(spot=100.0, strike=1e-6)
    deep_otm = _loss(spot=100.0, strike=1e9)
    assert deep_itm == 0.0
    assert deep_otm == 0.0

    # Close to resolution an at-the-money digital is explosive while a spot
    # away from the strike is calm: the contract vol, not the underlying vol.
    near_expiry_atm = _loss(tau_hours=1e-6)
    one_hour_atm = _loss(tau_hours=1.0)
    near_expiry_away = _loss(tau_hours=1e-6, strike=1.5 * SPOT)
    assert near_expiry_atm is not None and one_hour_atm is not None
    assert near_expiry_atm > one_hour_atm
    assert near_expiry_away == 0.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mid", None),
        ("mid", 0.0),
        ("mid", 1.0),
        ("mid", -0.1),
        ("mid", 1.1),
        ("mid", math.nan),
        ("tau_hours", None),
        ("tau_hours", 0.0),
        ("tau_hours", -3.0),
        ("tau_hours", math.nan),
        ("tau_hours", math.inf),
        ("spot", None),
        ("spot", 0.0),
        ("spot", -5.0),
        ("spot", math.nan),
        ("spot", math.inf),
        ("strike", None),
        ("strike", 0.0),
        ("strike", -5.0),
        ("strike", math.nan),
        ("iv", None),
        ("iv", 0.0),
        ("iv", -0.25),
        ("iv", math.nan),
        ("iv", math.inf),
        ("position_notional_usd", None),
        ("position_notional_usd", -1.0),
        ("position_notional_usd", math.nan),
        ("position_notional_usd", math.inf),
    ],
)
def test_missing_or_degenerate_inputs_return_none(field, value):
    kwargs = dict(
        mid=0.5,
        tau_hours=TAU_HOURS,
        spot=SPOT,
        strike=SPOT,
        iv=IV,
        position_notional_usd=NOTIONAL,
    )
    kwargs[field] = value
    assert expected_hourly_adverse_usd(**kwargs) is None


def test_flat_position_costs_nothing_and_loss_scales_with_notional():
    assert _loss(notional=0.0) == 0.0
    one = _loss(notional=100.0)
    four = _loss(notional=400.0)
    assert one is not None and four is not None
    assert four == pytest.approx(4.0 * one, rel=1e-12)


def test_kernel_treats_missing_digital_inputs_as_conservative_exit():
    from polymarketbot.strategy.reward.exit_model import MarketExitInputs, decide

    inputs = MarketExitInputs(
        condition_id="c",
        question="Will BTC be above $100000 on 2027-01-01?",
        resolution_ts=1_800_000_000.0,
        now_ts=1_800_000_000.0 - 24 * 3600.0,
        mid=0.5,
        hourly_lr_yield_usd=1_000.0,
        position_notional_usd=1_000.0,
        time_to_flatten_s=60.0,
        underlying_spot=None,
        underlying_strike=100_000.0,
        underlying_iv=0.6,
    )

    def component(state: MarketExitInputs) -> float | None:
        return expected_hourly_adverse_usd(
            mid=state.mid,
            tau_hours=state.tau_hours,
            spot=state.underlying_spot,
            strike=state.underlying_strike,
            iv=state.underlying_iv,
            position_notional_usd=state.position_notional_usd,
        )

    decision = decide(inputs, components=(component,), overrides=())
    assert decision.exit is True
    assert decision.reason == "missing_component_inputs"
