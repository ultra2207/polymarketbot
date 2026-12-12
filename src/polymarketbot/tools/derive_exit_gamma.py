"""Derive the exit gate's risk-aversion coefficient from the allocator's marginal condition.

The inventory-variance term in the exit gate is
``0.5 * gamma * sigma_p_hour^2 * q^2``.  ``gamma`` is not a free constant: the
allocator sizes each market until its marginal reward per dollar equals the
shadow price of capital.  Inverting that first-order condition at the size the
allocator actually chose gives

    gamma = (dR/dq at q*) / (sigma_p_hour^2 * q*)

where ``q*`` is the allocated share count, ``sigma_p_hour`` is the contract
price standard deviation per hour from the payoff model the exit gate uses,
and ``dR/dq`` is the measured marginal reward per share per hour.

Measured inputs
---------------
* ``data/derived/queue_fit.json``
  ``fields.annual_capital_hurdle_rate.best_market`` is the best measured reward
  allocation in the tape window: annualised net yield, measured pool share,
  allocated capital and the quoted price.  Its marginal reward per dollar is
  ``net_annualized * (1 - share) / 365.25`` (the derivative of the concave
  pool-share curve ``R(c) = P*alpha*c/(D + alpha*c)`` at the chosen ``c``,
  where ``D/(D + alpha*c) = 1 - share``).  ``q* = capital / quote`` and
  ``dR/dq = dR/dc * quote / 24``.
* The question and end date of that market come from
  ``data/derived/ctf_census/universe.jsonl``.  The payoff archetype is the
  exit kernel's own :func:`classify_payoff`; the per-hour sigma is the same
  bucket model the gate applies:
  - deadline/open-ended: ``sqrt(lambda * (1 - P)^2)`` with
    ``lambda = -ln(1 - P) / tau``,
  - scheduled: the measured realised variance of the artifact bucket at
    ``tau`` (``data/derived/exit_calibration.json``),
  - diffusive: the digital's ``phi(d2)/sqrt(tau)``.  The census row carries no
    spot/strike/IV, so a diffusive best market is refused rather than faked.
* ``P`` is the best market's quoted price (the bid the allocation rested at);
  it is the only mark in the hurdle record and is reported as such.

The output is written to ``data/derived/exit_gamma.json`` with the full basis,
so the exit gate can load it without recomputing and operators can audit the
number.  A market whose sigma is unidentifiable is refused; the gate then uses
the labeled ``configs/risk.yaml`` appetite preference, and never invents a
coefficient.

Usage::

    python -m polymarketbot.tools.derive_exit_gamma
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from polymarketbot.strategy.reward.exit_model import deadline, schedule
from polymarketbot.strategy.reward.exit_model.inventory import (
    gamma_per_usd_from_milp,
    marginal_reward_per_share_usd_hour,
)
from polymarketbot.strategy.reward.exit_model.kernel import classify_payoff
from polymarketbot.strategy.reward.scanner.candidates import infer_market_category

_REPO_ROOT = Path(__file__).resolve().parents[3]
QUEUE_FIT = _REPO_ROOT / "data" / "derived" / "queue_fit.json"
UNIVERSE = _REPO_ROOT / "data" / "derived" / "ctf_census" / "universe.jsonl"
OUT = _REPO_ROOT / "data" / "derived" / "exit_gamma.json"

_SECONDS_PER_HOUR = 3600.0
_DAYS_PER_YEAR = 365.25
_HOURS_PER_DAY = 24.0


def _parse_ts(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _universe_row(condition_id: str) -> dict[str, Any] | None:
    try:
        with UNIVERSE.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if str(row.get("conditionId") or row.get("condition_id") or "") == condition_id:
                    return row
    except OSError:
        return None
    return None


def _sigma_p_hour(
    *,
    classification: str,
    question: str,
    mid: float,
    tau_hours: float,
) -> tuple[float | None, dict[str, Any]]:
    if classification == "diffusive":
        return None, {
            "model": "binary",
            "missing": "census row has no underlying spot/strike/iv; refused",
        }
    if classification == "scheduled":
        category = infer_market_category(question)
        variance = schedule.realized_var_per_hour(category=category, tau_hours=tau_hours)
        basis = {
            "model": "schedule",
            "category": category,
            "tau_hours": tau_hours,
            "realized_var_per_hour": variance,
            "source": str(schedule.CALIBRATION_ARTIFACT),
        }
    else:
        variance = deadline.jump_variance_per_hour(mid=mid, tau_hours=tau_hours)
        basis = {
            "model": "deadline",
            "formula": "lambda * (1 - P)^2, lambda = -ln(1 - P) / tau",
            "tau_hours": tau_hours,
            "realized_var_per_hour": variance,
        }
    if variance is None or variance <= 0.0:
        return None, basis
    sigma = math.sqrt(variance)
    return (sigma if math.isfinite(sigma) and sigma > 0.0 else None), basis


def derive(
    *,
    queue_fit: dict[str, Any] | None = None,
    universe_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the gamma artifact from measured artifacts, or raise ``SystemExit``."""
    payload = queue_fit if queue_fit is not None else _load_json(QUEUE_FIT)
    if payload is None:
        raise SystemExit(f"missing/unreadable {QUEUE_FIT}")
    hurdle_field = (payload.get("fields") or {}).get("annual_capital_hurdle_rate")
    if not isinstance(hurdle_field, dict):
        raise SystemExit(f"{QUEUE_FIT} has no annual_capital_hurdle_rate field")
    best = hurdle_field.get("best_market")
    if not isinstance(best, dict):
        raise SystemExit("queue_fit has no best_market allocation to invert")
    try:
        condition_id = str(best["condition_id"])
        quote = float(best["quote"])
        capital = float(best["capital"])
        share = float(best["share"])
        net_annualized = float(best["net_annualized"])
        gross_per_day = float(best["gross_usd_per_day"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"best_market is missing numeric allocation fields: {exc}") from exc
    if not all(math.isfinite(v) for v in (quote, capital, share, net_annualized, gross_per_day)):
        raise SystemExit("best_market allocation contains non-finite values")
    if not (0.0 < quote < 1.0 and capital > 0.0 and 0.0 <= share < 1.0):
        raise SystemExit("best_market allocation is outside the model's domain")

    row = universe_row if universe_row is not None else _universe_row(condition_id)
    if row is None:
        raise SystemExit(f"no census row for best market {condition_id}")
    question = str(row.get("question") or "")
    resolution_ts = _parse_ts(row.get("endDate") or row.get("endDateIso"))
    window_end = _parse_ts(((hurdle_field.get("window") or {}).get("end")))
    if resolution_ts is None or window_end is None:
        raise SystemExit("cannot resolve the allocation's tau (missing end date/window end)")
    tau_hours = (resolution_ts - window_end) / _SECONDS_PER_HOUR
    if not math.isfinite(tau_hours) or tau_hours <= 0.0:
        raise SystemExit(f"allocation tau is not positive: {tau_hours!r}h")

    classification = classify_payoff(question=question)
    sigma, sigma_basis = _sigma_p_hour(
        classification=classification, question=question, mid=quote, tau_hours=tau_hours
    )
    if sigma is None:
        raise SystemExit(
            "the best allocation's per-hour sigma is unidentifiable "
            f"({classification}): {sigma_basis}"
        )

    # Derivative of the measured pool-share curve at the chosen size:
    # R = P*share, dR/dc = R*(1-share)/c.  ``net_annualized`` is the measured
    # net reward per dollar-year, so dR/dc = net_annualized*(1-share)/year.
    marginal_yield_per_dollar_day = net_annualized * (1.0 - share) / _DAYS_PER_YEAR
    marginal_share_hour = marginal_reward_per_share_usd_hour(
        marginal_yield_per_dollar_day=marginal_yield_per_dollar_day,
        capital_per_share=quote,
    )
    inventory_shares = capital / quote
    gamma = gamma_per_usd_from_milp(
        marginal_reward_per_share_usd_hour=marginal_share_hour,
        sigma_p_hour=sigma,
        inventory_shares=inventory_shares,
        purpose="artifact",
    )
    if gamma is None:
        raise SystemExit("gamma inversion returned no coefficient")

    return {
        "schema_version": 1,
        "measured_ts": datetime.now(timezone.utc).isoformat(),
        "gamma_per_usd": gamma,
        "source": (
            f"{QUEUE_FIT.relative_to(_REPO_ROOT).as_posix()}"
            ":fields.annual_capital_hurdle_rate.best_market"
        ),
        "basis": (
            "allocator marginal inversion at the best measured allocation: "
            "gamma = (dR/dc * quote / 24) / (sigma_p_hour^2 * q*)"
        ),
        "formula": {
            "marginal_yield_per_dollar_day": "net_annualized * (1 - share) / 365.25",
            "marginal_reward_per_share_usd_hour": "marginal_yield_per_dollar_day * quote / 24",
            "inventory_shares": "capital / quote",
            "gamma_per_usd": (
                "marginal_reward_per_share_usd_hour / "
                "(sigma_p_hour^2 * inventory_shares)"
            ),
        },
        "market": {
            "condition_id": condition_id,
            "question": question,
            "classification": classification,
            "quote": quote,
            "capital_usd": capital,
            "share": share,
            "net_annualized": net_annualized,
            "gross_usd_per_day": gross_per_day,
            "window_end_ts": window_end,
            "resolution_ts": resolution_ts,
            "tau_hours": tau_hours,
        },
        "marginal_reward": {
            "yield_per_dollar_day": marginal_yield_per_dollar_day,
            "per_share_usd_hour": marginal_share_hour,
        },
        "sigma": {"sigma_p_hour": sigma, **sigma_basis},
        "inventory": {"shares": inventory_shares, "capital_per_share": quote},
        "assumptions": [
            "the allocator's measured pool-share curve is R(c)=P*alpha*c/(D+alpha*c); "
            "its derivative at the chosen size is R*(1-share)/c",
            "the best allocation's quoted price is its mark P for the hazard/digital model",
            "sigma is the exit gate's own per-payoff model at that mark and tau",
            "gamma is one dollar risk-aversion coefficient; the gate applies it with each "
            "position's own model sigma and held share count",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    artifact = derive()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(
        f"gamma={artifact['gamma_per_usd']:.6g} 1/$ over {artifact['inventory']['shares']:.2f} "
        f"shares at sigma={artifact['sigma']['sigma_p_hour']:.6g}/h "
        f"({artifact['market']['classification']}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
