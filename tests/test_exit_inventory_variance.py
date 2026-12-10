"""Tests for the inventory-variance exit term and its gamma provenance."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from polymarketbot.live.supervisor import exit_gate
from polymarketbot.live.supervisor.exit_gate import build_inputs, gate_decision
from polymarketbot.strategy.reward.exit_model import (
    MarketExitInputs,
    binary,
    deadline,
    decide,
    schedule,
)
from polymarketbot.strategy.reward.exit_model.inventory import (
    gamma_per_usd_from_kkt,
    inventory_variance_usd_per_hour,
    marginal_reward_per_share_usd_hour,
)
from polymarketbot.tools.derive_exit_gamma import derive

NOW = 1_800_000_000.0
HOUR = 3600.0
DAY = 24 * HOUR


def _inputs(**overrides) -> MarketExitInputs:
    base = dict(
        condition_id="cond-var",
        question="Will the test event happen by 2027?",
        resolution_ts=NOW + DAY,
        now_ts=NOW,
        mid=0.5,
        hourly_lr_yield_usd=10.0,
        position_notional_usd=1_000.0,
        time_to_flatten_s=60.0,
    )
    base.update(overrides)
    return MarketExitInputs(**base)


def _loss(value: float, name: str = "component"):
    def component(_inputs: MarketExitInputs) -> float | None:
        return value

    component.__name__ = name
    return component


class TestVarianceTerm:
    def test_variance_term_crosses_yield_for_large_inventory(self):
        # Adverse loss alone is below the breakeven; the q^2 penalty pushes the
        # total over it.  q=500, sigma=0.02/h, gamma=0.02/$:
        # 0.5 * 0.02 * 0.0004 * 250000 = 1.0 $/h.
        inputs = _inputs(
            hourly_lr_yield_usd=0.80,
            inventory_shares=500.0,
            sigma_p_hour=0.02,
            gamma_per_usd=0.02,
        )
        decision = decide(inputs, components=(_loss(0.5),), overrides=())
        assert decision.components["adverse_loss_usd_per_hour"] == pytest.approx(0.5)
        assert decision.components["inventory_variance_usd_per_hour"] == pytest.approx(1.0)
        assert decision.components["loss_usd_per_hour"] == pytest.approx(1.5)
        assert decision.components["threshold_usd_per_hour"] == pytest.approx(0.80)
        assert decision.exit is True
        assert decision.reason == "adverse_loss_exceeds_yield"

    def test_flat_inventory_contributes_zero_without_coefficients(self):
        # A flat book is not required to carry gamma/sigma: the term is exactly
        # zero and the verdict is unchanged.
        inputs = _inputs(inventory_shares=0.0, sigma_p_hour=None, gamma_per_usd=None)
        decision = decide(inputs, components=(_loss(5.0),), overrides=())
        assert decision.components["inventory_variance_usd_per_hour"] == 0.0
        assert decision.components["loss_usd_per_hour"] == pytest.approx(5.0)
        assert decision.exit is False

    def test_short_or_negative_inventory_is_flat(self):
        assert inventory_variance_usd_per_hour(
            gamma_per_usd=None, sigma_p_hour=None, inventory_shares=-10.0
        ) == 0.0
        assert inventory_variance_usd_per_hour(
            gamma_per_usd=None, sigma_p_hour=None, inventory_shares=0.0
        ) == 0.0

    @pytest.mark.parametrize(
        ("sigma", "gamma"),
        [(None, 0.02), (0.02, None), (float("nan"), 0.02), (0.02, -1.0)],
    )
    def test_missing_or_invalid_coefficients_fail_safe(self, sigma, gamma):
        inputs = _inputs(
            inventory_shares=100.0, sigma_p_hour=sigma, gamma_per_usd=gamma
        )
        decision = decide(inputs, components=(_loss(0.1),), overrides=())
        assert decision.exit is True
        assert decision.reason == "missing_inventory_variance_inputs"
        assert decision.components["inventory_shares"] == pytest.approx(100.0)


class TestGammaDerivation:
    def test_kkt_inversion_round_trips_a_synthetic_allocation(self):
        # The allocator's marginal condition at q*: dR/dq = gamma*sigma^2*q.
        marginal_share_hour = 0.004
        sigma = 0.02
        shares = 500.0
        gamma = gamma_per_usd_from_kkt(
            marginal_reward_per_share_usd_hour=marginal_share_hour,
            sigma_p_hour=sigma,
            inventory_shares=shares,
            purpose="artifact",
        )
        assert gamma == pytest.approx(0.004 / (0.0004 * 500.0))
        assert gamma * sigma * sigma * shares == pytest.approx(marginal_share_hour)
        # The quadratic penalty at the allocated size is half the marginal
        # reward per share times the size: 0.5 * dR/dq * q.
        penalty = inventory_variance_usd_per_hour(
            gamma_per_usd=gamma, sigma_p_hour=sigma, inventory_shares=shares
        )
        assert penalty == pytest.approx(0.5 * marginal_share_hour * shares)

    def test_kkt_inversion_is_not_a_decision_coefficient(self):
        # Re-inverting at the decision's own held size and sigma makes the
        # variance term identically 0.5*marginal*q, so sigma cancels. The
        # decision path must fall through to the measured constant instead.
        assert gamma_per_usd_from_kkt(
            marginal_reward_per_share_usd_hour=0.004,
            sigma_p_hour=0.02,
            inventory_shares=500.0,
        ) is None
        with pytest.raises(ValueError):
            gamma_per_usd_from_kkt(
                marginal_reward_per_share_usd_hour=0.004,
                sigma_p_hour=0.02,
                inventory_shares=500.0,
                purpose="moon",
            )

    def test_measured_gamma_keeps_sigma_in_the_exit_decision(self):
        # A measured constant gamma, applied with the position's own sigma:
        # halving sigma quarters the variance term and changes the verdict.
        high_sigma = decide(
            _inputs(
                hourly_lr_yield_usd=0.80,
                inventory_shares=500.0,
                sigma_p_hour=0.02,
                gamma_per_usd=0.02,
            ),
            components=(_loss(0.5),),
            overrides=(),
        )
        low_sigma = decide(
            _inputs(
                hourly_lr_yield_usd=0.80,
                inventory_shares=500.0,
                sigma_p_hour=0.01,
                gamma_per_usd=0.02,
            ),
            components=(_loss(0.5),),
            overrides=(),
        )
        assert high_sigma.components["inventory_variance_usd_per_hour"] == pytest.approx(1.0)
        assert low_sigma.components["inventory_variance_usd_per_hour"] == pytest.approx(0.25)
        assert high_sigma.exit is True
        assert low_sigma.exit is False

    def test_marginal_reward_per_share_conversion(self):
        converted = marginal_reward_per_share_usd_hour(
            marginal_yield_per_dollar_day=0.12,
            capital_per_share=0.40,
        )
        assert converted == pytest.approx(0.12 * 0.40 / 24.0)

    def test_unidentifiable_inputs_return_none(self):
        assert gamma_per_usd_from_kkt(
            marginal_reward_per_share_usd_hour=0.0,
            sigma_p_hour=0.02,
            inventory_shares=100.0,
        ) is None
        assert gamma_per_usd_from_kkt(
            marginal_reward_per_share_usd_hour=0.001,
            sigma_p_hour=None,
            inventory_shares=100.0,
        ) is None

    def test_derive_inverts_the_measured_allocation(self):
        # Synthetic hurdle + census row: no file I/O, pure KKT pipeline.
        queue_fit = {
            "fields": {
                "annual_capital_hurdle_rate": {
                    "best_market": {
                        "condition_id": "0xabc",
                        "quote": 0.20,
                        "capital": 100.0,
                        "share": 0.25,
                        "net_annualized": 3.65,
                        "gross_usd_per_day": 2.0,
                        "competing_score": 900.0,
                    },
                    "window": {"end": "2026-01-01T00:00:00Z"},
                }
            }
        }
        universe_row = {
            "conditionId": "0xabc",
            "question": "Will the test event happen by 2027?",
            "endDate": "2027-01-01T00:00:00Z",
        }
        artifact = derive(queue_fit=queue_fit, universe_row=universe_row)
        market = artifact["market"]
        assert market["classification"] == "deadline"
        assert market["tau_hours"] == pytest.approx(365.0 * 24.0)
        sigma = artifact["sigma"]["sigma_p_hour"]
        marginal = artifact["marginal_reward"]["per_share_usd_hour"]
        shares = artifact["inventory"]["shares"]
        assert artifact["gamma_per_usd"] * sigma * sigma * shares == pytest.approx(marginal)
        assert artifact["gamma_per_usd"] > 0.0
        assert artifact["basis"].startswith("allocator KKT inversion")

    def test_derive_refuses_a_diffusive_allocation_without_spot(self):
        queue_fit = {
            "fields": {
                "annual_capital_hurdle_rate": {
                    "best_market": {
                        "condition_id": "0xbtc",
                        "quote": 0.40,
                        "capital": 100.0,
                        "share": 0.10,
                        "net_annualized": 5.0,
                        "gross_usd_per_day": 2.0,
                        "competing_score": 10.0,
                    },
                    "window": {"end": "2026-01-01T00:00:00Z"},
                }
            }
        }
        universe_row = {
            "conditionId": "0xbtc",
            "question": "Will BTC be above $100000 by 2027?",
            "endDate": "2027-01-01T00:00:00Z",
        }
        with pytest.raises(SystemExit, match="sigma is unidentifiable"):
            derive(queue_fit=queue_fit, universe_row=universe_row)


class TestPayoffSigma:
    def test_binary_sigma_is_phi_d2_over_sqrt_tau(self):
        mid, tau, spot, strike, iv = 0.5, 24.0, 100.0, 100.0, 0.60
        tau_years = tau / binary.HOURS_PER_YEAR
        d2 = (math.log(spot / strike) + (0.0 - 0.5 * iv * iv) * tau_years) / (
            iv * math.sqrt(tau_years)
        )
        expected = math.exp(-0.5 * d2 * d2) / math.sqrt(2.0 * math.pi) / math.sqrt(tau)
        sigma = binary.contract_sigma_hour(
            mid=mid, tau_hours=tau, spot=spot, strike=strike, iv=iv
        )
        assert sigma == pytest.approx(expected)
        # The adverse loss is the mean absolute one-hour move times notional.
        loss = binary.expected_hourly_adverse_usd(
            mid=mid,
            tau_hours=tau,
            spot=spot,
            strike=strike,
            iv=iv,
            position_notional_usd=1_000.0,
        )
        assert loss == pytest.approx(1_000.0 * math.sqrt(2.0 / math.pi) * sigma)

    def test_binary_sigma_missing_or_degenerate_is_none(self):
        assert binary.contract_sigma_hour(
            mid=0.5, tau_hours=24.0, spot=None, strike=100.0, iv=0.6
        ) is None
        assert binary.contract_sigma_hour(
            mid=0.5, tau_hours=0.0, spot=100.0, strike=100.0, iv=0.6
        ) is None

    def test_deadline_jump_variance_uses_the_hazard(self):
        p, tau = 0.40, 100.0
        hazard = -math.log1p(-p) / tau
        expected = hazard * (1.0 - p) ** 2
        variance = deadline.jump_variance_per_hour(mid=p, tau_hours=tau)
        assert variance == pytest.approx(expected)
        assert variance == pytest.approx(0.00510823 * 0.36, rel=1e-4)
        assert deadline.jump_variance_per_hour(mid=1.0, tau_hours=tau) is None
        assert deadline.jump_variance_per_hour(mid=p, tau_hours=0.0) is None

    def test_schedule_variance_reads_the_measured_bucket(self, tmp_path):
        artifact = {
            "toxicity_curve": [
                {"tau_high_hours": 4.0, "loss_rate_per_usd_hour": 0.2},
            ],
            "categories": {
                "sports": {
                    "buckets": [
                        {
                            "tau_high_hours": 4.0,
                            "tau_low_hours": 1.0,
                            "realized_var_per_hour": 0.010,
                        },
                        {
                            "tau_high_hours": 1.0,
                            "tau_low_hours": 0.0,
                            "realized_var_per_hour": 0.0004,
                        },
                        {
                            "tau_high_hours": 12.0,
                            "tau_low_hours": 4.0,
                            "realized_var_per_hour": None,
                        },
                    ]
                },
                "far": {
                    "buckets": [
                        {
                            "tau_high_hours": 4.0,
                            "tau_low_hours": 1.0,
                            "realized_var_per_hour": 0.020,
                        }
                    ]
                },
            },
        }
        path = tmp_path / "exit_calibration.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        assert schedule.realized_var_per_hour(
            category="sports", tau_hours=2.0, path=path
        ) == pytest.approx(0.010)
        assert schedule.realized_var_per_hour(
            category="sports", tau_hours=0.5, path=path
        ) == pytest.approx(0.0004)
        # Inside the 12h bucket whose variance was not measured: never zero.
        assert schedule.realized_var_per_hour(
            category="sports", tau_hours=5.0, path=path
        ) is None
        # Beyond the farthest measured edge its measurement is held; if that
        # edge was unmeasured the answer is None, never a farther bucket.
        assert schedule.realized_var_per_hour(
            category="sports", tau_hours=20.0, path=path
        ) is None
        assert schedule.realized_var_per_hour(
            category="far", tau_hours=20.0, path=path
        ) == pytest.approx(0.020)
        assert schedule.realized_var_per_hour(
            category="missing", tau_hours=2.0, path=path
        ) is None


def _candidate(**overrides):
    base = {
        "condition_id": "0xvariance",
        "question": "Will the test event happen by 2027?",
        "explicit_event_ts": NOW + 20 * DAY,
        "explicit_event_source": "question_date",
        "mid_yes": 0.50,
        "quote_size": 100.0,
        "p_fill": 0.50,
        "fill_horizon_s": 60.0,
        "net_yield_per_dollar": 0.04,
        "allocated_capital_usd": 100.0,
    }
    base.update(overrides)
    return base


class TestGateWiring:
    def test_persisted_gamma_is_reloadable_with_provenance(self, monkeypatch, tmp_path):
        path = tmp_path / "exit_gamma.json"
        path.write_text(
            json.dumps(
                {
                    "gamma_per_usd": 0.123,
                    "source": "synthetic_allocator",
                    "basis": "KKT at q*",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(exit_gate, "_GAMMA_PATH", path)
        exit_gate._derived_gamma_record.cache_clear()
        try:
            record = exit_gate._derived_gamma_record()
            assert record is not None
            assert record["gamma_per_usd"] == pytest.approx(0.123)
            assert record["source"] == "synthetic_allocator"
        finally:
            exit_gate._derived_gamma_record.cache_clear()

    def test_held_inventory_gets_shares_sigma_and_measured_gamma(self, monkeypatch):
        monkeypatch.setattr(
            exit_gate,
            "_derived_gamma_record",
            lambda: {"gamma_per_usd": 0.50, "source": "test_artifact"},
        )
        engine = SimpleNamespace(shares_yes=200.0, shares_no=0.0)
        inputs = build_inputs(_candidate(), NOW, engine=engine)
        assert inputs.inventory_shares == pytest.approx(200.0)
        assert inputs.sigma_p_hour == pytest.approx(math.sqrt(0.25 * math.log(2.0) / 480.0))
        assert inputs.gamma_per_usd == pytest.approx(0.50)

        # Adverse loss alone is below the yield; the variance term crosses it.
        decision = gate_decision(inputs)
        assert decision.components["adverse_loss_usd_per_hour"] < decision.components[
            "threshold_usd_per_hour"
        ]
        assert decision.components["inventory_variance_usd_per_hour"] > 0.0
        assert decision.components["loss_usd_per_hour"] > decision.components[
            "threshold_usd_per_hour"
        ]
        assert decision.exit is True

    def test_missing_measured_gamma_and_preference_exits_conservatively(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(exit_gate, "_GAMMA_PATH", tmp_path / "missing.json")
        monkeypatch.setattr(exit_gate, "_risk_appetite_usd", lambda: None)
        exit_gate._derived_gamma_record.cache_clear()
        try:
            engine = SimpleNamespace(shares_yes=200.0, shares_no=0.0)
            inputs = build_inputs(_candidate(), NOW, engine=engine)
            assert inputs.inventory_shares == pytest.approx(200.0)
            assert inputs.sigma_p_hour is not None
            assert inputs.gamma_per_usd is None
            decision = gate_decision(inputs)
            assert decision.exit is True
            assert decision.reason == "missing_inventory_variance_inputs"
        finally:
            exit_gate._derived_gamma_record.cache_clear()

    def test_flat_book_does_not_require_coefficients(self):
        inputs = build_inputs(_candidate(), NOW)
        assert inputs.inventory_shares == 0.0
        decision = gate_decision(inputs)
        assert not decision.exit
        assert decision.components["inventory_variance_usd_per_hour"] == 0.0
