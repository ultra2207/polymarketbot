"""The risk statistics: the trigger fit, its intervals, and the z-score.

``fit_ofi`` is the object the gate's flow threshold is read off; the linear
impulse regression beside it is evidence, not a calibration, because it is not
identified on this tape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def _ols(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Slope, intercept, R² and HC1 standard errors for a single regressor."""
    n = int(x.size)
    if n < 3:
        # No measured windows: the regression is not identified. Returning the
        # refusal here keeps numpy from warning on an empty mean/divide and the
        # caller from publishing a slope fitted to nothing.
        nan = float("nan")
        return {
            "intercept": nan,
            "slope": nan,
            "se_intercept": nan,
            "se_slope": nan,
            "r2": nan,
            "n": float(n),
        }
    design = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fit = design @ beta
    resid = y - fit
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / tss if tss > 0.0 else float("nan")
    # HC1 covariance: robust to the heteroskedastic impact noise.
    xtx_inv = np.linalg.inv(design.T @ design)
    meat = design.T @ (design * (resid**2)[:, None])
    cov = xtx_inv @ meat @ xtx_inv * (n / max(n - 2, 1))
    se = np.sqrt(np.diag(cov))
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "se_intercept": float(se[0]),
        "se_slope": float(se[1]),
        "r2": r2,
        "n": float(n),
    }


def _ci(estimate: float, se: float, n: int) -> list[float] | None:
    if not np.isfinite(estimate) or not np.isfinite(se) or n < 3:
        return None
    # Normal approximation is adequate at the sample sizes used here and keeps
    # the fit free of a scipy dependency.
    return [estimate - 1.96 * se, estimate + 1.96 * se]


def _logistic(design: np.ndarray, target: np.ndarray, iterations: int = 60) -> dict:
    """IRLS logistic fit with its covariance and McFadden pseudo-R²."""
    beta = np.zeros(design.shape[1])
    covariance = np.zeros((design.shape[1], design.shape[1]))
    for _ in range(iterations):
        eta = design @ beta
        probability = 1.0 / (1.0 + np.exp(-eta))
        weight = np.clip(probability * (1.0 - probability), 1e-12, None)
        working = eta + (target - probability) / weight
        information = design.T @ (design * weight[:, None])
        information += np.eye(design.shape[1]) * 1e-9
        covariance = np.linalg.inv(information)
        updated = covariance @ (design.T @ (weight * working))
        if np.max(np.abs(updated - beta)) < 1e-10:
            beta = updated
            break
        beta = updated
    eta = design @ beta
    probability = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-12, 1.0 - 1e-12)
    log_likelihood = float(
        np.sum(target * np.log(probability) + (1.0 - target) * np.log(1.0 - probability))
    )
    base = float(np.clip(target.mean(), 1e-12, 1.0 - 1e-12))
    null = float(np.sum(target * np.log(base) + (1.0 - target) * np.log(1.0 - base)))
    return {
        "coefficients": beta,
        "covariance": covariance,
        "pseudo_r2": 1.0 - log_likelihood / null if null < 0.0 else float("nan"),
        "log_likelihood": log_likelihood,
    }


def _gradient_ci(
    estimate: float, covariance: np.ndarray, gradient: np.ndarray
) -> list[float]:
    variance = float(gradient @ covariance @ gradient)
    standard_error = math.sqrt(max(variance, 0.0))
    return [estimate - 1.96 * standard_error, estimate + 1.96 * standard_error]


def fit_ofi(panel: pd.DataFrame) -> dict[str, Any]:
    """Estimate ``c_depth``, ``beta_vol`` and ``v_ref`` from the window panel.

    The gate's threshold is a *trigger*: the depth-normalised flow at which the
    mid moves one tick in the flow's own direction.  The fit therefore prices
    the measured probability of that move::

        P(hit | x, V) = logistic(a + b * log x + c * log V)
        x = |sum of OFI over the reprice horizon| / d_harm

    The threshold is the flow at which that probability is one half (the stated
    target: the trigger fires where a move is more likely than not), which
    inverts to::

        log(c_depth) = -a/b + beta_vol * log(v_ref)
        beta_vol     = -c/b

    with ``v_ref`` the sample's geometric-mean trailing-24h volume, the gauge at
    which ``psi = 1`` for the median-scale market.  The linear impulse
    regression ``|dmid| ~ |OFI|/d_harm`` is fitted too and reported as evidence:
    on this tape it is *not* identified and it is not the object the gate uses.
    """
    frame = panel.copy()
    frame = frame[
        (frame["tick"] > 0.0)
        & (frame["d_harm"] > 0.0)
        & np.isfinite(frame["ofi_sum"])
        & (frame["mid0"] > 0.0)
        & (frame["mid1"] > 0.0)
    ].copy()
    frame["dmid"] = (frame["mid1"] - frame["mid0"]) / frame["tick"]
    frame["x"] = frame["ofi_sum"].abs() / frame["d_harm"]
    frame["hit"] = (
        (np.sign(frame["dmid"]) == np.sign(frame["ofi_sum"]))
        & (frame["dmid"].abs() >= 0.5)
    )
    frame = frame[frame["x"] > 0.0].copy()

    if frame.shape[0] < 3:
        # A fresh window can carry no measurable rows yet; the fit must refuse
        # with counts instead of averaging an empty slice.
        return {
            "windows": int(frame.shape[0]),
            "tokens": int(frame["asset"].nunique()) if "asset" in frame else 0,
            "hit_rate": float("nan"),
            "moving_windows": 0,
            "sign_agreement_moving": None,
            "directional_one_tick_share_moving": None,
            "impulse_exponent": float("nan"),
            "impulse_exponent_ci": None,
            "impulse_r2": float("nan"),
            "impulse_n": 0,
            "identified": False,
        }
    moving_windows = frame[frame["dmid"] != 0.0]
    result: dict[str, Any] = {
        "windows": int(frame.shape[0]),
        "tokens": int(frame["asset"].nunique()),
        "hit_rate": float(frame["hit"].mean()),
        "moving_windows": int(moving_windows.shape[0]),
        "sign_agreement_moving": float(
            (np.sign(moving_windows["dmid"]) == np.sign(moving_windows["ofi_sum"])).mean()
        )
        if moving_windows.shape[0]
        else None,
        "directional_one_tick_share_moving": float(
            frame.loc[frame["dmid"] != 0.0, "hit"].mean()
        )
        if moving_windows.shape[0]
        else None,
    }

    # Impulse-magnitude regression, reported as evidence only.  It is
    # conditional on the mid actually moving: log(0) is undefined, and the
    # unconditional slope would price a move that did not happen.
    moving = frame[frame["dmid"] != 0.0].copy()
    moving["log_x"] = np.log(moving["x"])
    moving["log_y"] = np.log(moving["dmid"].abs())
    shape = _ols(moving["log_x"].to_numpy(), moving["log_y"].to_numpy())
    result["impulse_exponent"] = shape["slope"]
    result["impulse_exponent_ci"] = _ci(
        shape["slope"], shape["se_slope"], int(shape["n"])
    )
    result["impulse_r2"] = shape["r2"]
    result["impulse_n"] = int(shape["n"])

    sample = frame[
        np.isfinite(frame["volume_24h"]) & (frame["volume_24h"] > 0.0)
    ].copy()
    if sample.shape[0] < 100 or sample["volume_24h"].nunique() < 2:
        result["volume_windows"] = int(sample.shape[0])
        result["identified"] = False
        return result

    log_volume = np.log(sample["volume_24h"].to_numpy())
    log_x = np.log(sample["x"].to_numpy())
    target = sample["hit"].to_numpy().astype(np.float64)
    design = np.column_stack([np.ones(target.size), log_x, log_volume])
    model = _logistic(design, target)
    a, b_x, c_v = model["coefficients"]
    covariance = model["covariance"]
    v_ref = float(math.exp(float(log_volume.mean())))

    if b_x == 0.0:
        result["identified"] = False
        result["volume_windows"] = int(target.size)
        return result

    # Standard 5 % (two-sided) significance: the slope must exceed 1.96 of its
    # own measured standard error, or the gate's flow threshold is not
    # localised.  Inverting a t ~ 1 slope produces numerically degenerate
    # coefficients (e.g. c_depth=1.9e40 with a 148-decade interval), so the fit
    # is not identified rather than published.  The slope's HC1 covariance is
    # the measured uncertainty; no width cutoff is applied.
    covariance_ok = bool(np.all(np.isfinite(covariance))) and bool(
        np.all(np.diag(covariance) > 0.0)
    )
    slope_variance = float(covariance[1, 1])
    b_x_se = math.sqrt(slope_variance) if slope_variance > 0.0 else float("nan")
    if (
        not covariance_ok
        or not math.isfinite(b_x_se)
        or b_x_se <= 0.0
        or abs(b_x) <= 1.96 * b_x_se
    ):
        reason = (
            "the logistic covariance is not finite and positive-definite"
            if not covariance_ok
            else (
                "the OFI log-flow slope is not significant at 5 % "
                f"(|b|={abs(b_x):.6g}, se={b_x_se:.6g}, "
                f"t={abs(b_x) / b_x_se:.3g} < 1.96); the gate's flow threshold "
                "cannot be localised"
            )
        )
        result.update(
            {
                "identified": False,
                "volume_windows": int(target.size),
                "coef_log_x": float(b_x),
                "coef_log_x_se": b_x_se,
                "why_not_identified": reason,
            }
        )
        return result

    beta_vol = -c_v / b_x
    log_c_depth = -a / b_x + beta_vol * math.log(v_ref)
    # Delta method: beta = -c/b and log c_depth = -a/b + beta*mean(log V).
    beta_gradient = np.array([0.0, c_v / b_x**2, -1.0 / b_x])
    depth_gradient = np.array(
        [
            -1.0 / b_x,
            a / b_x**2 + math.log(v_ref) * c_v / b_x**2,
            -math.log(v_ref) / b_x,
        ]
    )
    beta_ci = _gradient_ci(beta_vol, covariance, beta_gradient)
    depth_ci = _gradient_ci(log_c_depth, covariance, depth_gradient)
    result.update(
        {
            "identified": True,
            "volume_windows": int(target.size),
            "participation_hits": int(target.sum()),
            "trigger_pseudo_r2": model["pseudo_r2"],
            "coef_log_x": float(b_x),
            "coef_log_x_se": float(math.sqrt(covariance[1, 1])),
            "coef_log_volume": float(c_v),
            "coef_log_volume_se": float(math.sqrt(covariance[2, 2])),
            "v_ref": v_ref,
            "beta_vol": float(beta_vol),
            "beta_vol_ci": beta_ci,
            "c_depth": float(math.exp(log_c_depth)),
            "c_depth_ci": [math.exp(depth_ci[0]), math.exp(depth_ci[1])],
        }
    )
    return result


def identified_coefficients(
    ofi_fit: dict[str, Any],
) -> tuple[float, float, float] | None:
    """``(c_depth, v_ref, beta_vol)`` when the trigger fit is usable, else None."""
    c_depth = ofi_fit.get("c_depth")
    v_ref = ofi_fit.get("v_ref")
    beta_vol = ofi_fit.get("beta_vol")
    if (
        not all(v is not None and np.isfinite(v) and v > 0 for v in (c_depth, v_ref))
        or beta_vol is None
        or not np.isfinite(beta_vol)
    ):
        return None
    return float(c_depth), float(v_ref), float(beta_vol)


def with_trigger(
    panel: pd.DataFrame, coefficients: tuple[float, float, float]
) -> pd.DataFrame:
    """The panel with the gate's own per-window trigger threshold attached."""
    c_depth, v_ref, beta_vol = coefficients
    threshold = (
        c_depth
        * panel["d_harm"].to_numpy()
        * np.power(
            np.maximum(panel["volume_24h"].fillna(v_ref).to_numpy(), 1e-9) / v_ref,
            beta_vol,
        )
    )
    return panel.assign(threshold=threshold)


def decision_events(panel: pd.DataFrame) -> pd.DataFrame:
    """Triggered windows on the bid, i.e. the events the gate acts on."""
    return panel[
        (panel["ofi_sum"] < 0.0)
        & (panel["ofi_sum"].abs() >= panel["threshold"])
        & np.isfinite(panel["d_harm"])
        & np.isfinite(panel["bid0"])
        & np.isfinite(panel["bid1"])
        & np.isfinite(panel["micro0"])
        & np.isfinite(panel["mid0"])
    ].copy()


def standardised_quantile(values: Sequence[float], budget: float) -> float | None:
    """Empirical ``1 - budget`` quantile of the standardised OFI."""
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if array.size == 0:
        return None
    return float(np.quantile(array, 1.0 - budget))
