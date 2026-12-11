"""Kyle lambda specifications and their intervals from the event rows."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import KYLE_BOOTSTRAP_DRAWS, KYLE_HORIZONS, KYLE_MIN_EVENTS

def _centered(x: np.ndarray, y: np.ndarray, groups: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Within-market deviations when ``groups`` is given, else the raw pair."""
    if groups is None:
        return x - x.mean(), y - y.mean()
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
    dx = np.empty_like(x)
    dy = np.empty_like(y)
    xs, ys = x[order], y[order]
    for lo, hi in zip(starts, np.r_[starts[1:], sorted_groups.size], strict=True):
        dx[order[lo:hi]] = xs[lo:hi] - xs[lo:hi].mean()
        dy[order[lo:hi]] = ys[lo:hi] - ys[lo:hi].mean()
    return dx, dy


def _interval(estimate: float, se: float) -> list[float] | None:
    if not (math.isfinite(estimate) and math.isfinite(se)) or se <= 0.0:
        return None
    return [estimate - 1.96 * se, estimate + 1.96 * se]


def _ols_evidence(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None
) -> dict[str, Any]:
    """Slope with a cluster-robust interval (clustered by institution when given)."""
    n = int(x.size)
    if n < 50:
        return {"n": n, "coefficient": None, "ci95": None, "se": None, "r2": None}
    dx, dy = _centered(x, y, groups)
    sxx = float(dx @ dx)
    ss_tot = float(dy @ dy)
    if sxx <= 0.0 or ss_tot <= 0.0:
        return {"n": n, "coefficient": None, "ci95": None, "se": None, "r2": None}
    slope = float(dx @ dy) / sxx
    resid = dy - slope * dx
    r2 = 1.0 - float(resid @ resid) / ss_tot
    if groups is None:
        meat = float((resid * resid) @ (dx * dx))
        se = math.sqrt(meat / sxx**2 * n / max(n - 2, 1))
        clusters = n
    else:
        order = np.argsort(groups, kind="stable")
        sorted_groups = groups[order]
        starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
        scores = resid[order] * dx[order]
        sums = np.add.reduceat(scores, starts)
        clusters = int(starts.size)
        meat = float(sums @ sums)
        se = math.sqrt(meat / sxx**2 * clusters / max(clusters - 1, 1))
    return {
        "n": n,
        "clusters": clusters,
        "coefficient": slope,
        "se": se,
        "ci95": _interval(slope, se),
        "r2": r2,
    }


def _huber_evidence(x: np.ndarray, y: np.ndarray, *, tuning: float = 1.345) -> dict[str, Any]:
    """Huber M-estimate of the slope with its sandwich interval.

    A single large print must not set lambda: the print-size distribution has a
    heavy tail, and OLS prices it as if it were the typical trade.
    """
    n = int(x.size)
    if n < 50:
        return {"n": n, "coefficient": None, "ci95": None, "se": None}
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(dx @ dx)
    if sxx <= 0.0:
        return {"n": n, "coefficient": None, "ci95": None, "se": None}
    slope = float(dx @ dy) / sxx
    intercept = y.mean() - slope * x.mean()
    scale = 1.4826 * float(np.median(np.abs(y - intercept - slope * x)))
    if not math.isfinite(scale) or scale <= 0.0:
        scale = float(np.std(y - intercept - slope * x)) or 1.0
    for _ in range(60):
        u = (y - intercept - slope * x) / scale
        weight = np.where(np.abs(u) <= tuning, 1.0, tuning / np.maximum(np.abs(u), 1e-12))
        wx = weight * dx
        sxx = float(wx @ dx)
        if sxx <= 0.0:
            break
        slope = float(wx @ (y - y.mean())) / sxx
        intercept = y.mean() - slope * x.mean()
        new_scale = 1.4826 * float(np.median(np.abs(y - intercept - slope * x)))
        if new_scale > 0.0 and math.isfinite(new_scale):
            scale = new_scale
    u = (y - intercept - slope * x) / scale
    inside = np.abs(u) <= tuning
    psi = np.clip(u, -tuning, tuning)
    curvature = float((dx * dx)[inside].sum())
    spread = float(((psi * dx) ** 2).sum())
    if curvature <= 0.0:
        return {"n": n, "coefficient": slope, "ci95": None, "se": None, "scale": scale}
    se = math.sqrt(spread) / curvature
    return {
        "n": n,
        "coefficient": slope,
        "se": se,
        "ci95": _interval(slope, se),
        "scale": scale,
        "share_inside": float(inside.mean()),
    }


def _lad_slope(x: np.ndarray, y: np.ndarray, *, iterations: int = 40) -> float | None:
    """Median (L1) regression slope by iteratively reweighted least squares."""
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(dx @ dx)
    if sxx <= 0.0:
        return None
    slope = float(dx @ dy) / sxx
    intercept = y.mean() - slope * x.mean()
    for _ in range(iterations):
        resid = y - intercept - slope * x
        weight = 1.0 / np.maximum(np.abs(resid), 1e-9)
        wx = weight * dx
        sxx = float(wx @ dx)
        if sxx <= 0.0:
            return None
        slope = float(wx @ (y - y.mean())) / sxx
        intercept = y.mean() - slope * x.mean()
    return slope


def _lad_evidence(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, *, draws: int = KYLE_BOOTSTRAP_DRAWS
) -> dict[str, Any]:
    """Median regression with a cluster bootstrap interval over markets."""
    n = int(x.size)
    if n < 50:
        return {"n": n, "coefficient": None, "ci95": None}
    slope = _lad_slope(x, y)
    if slope is None:
        return {"n": n, "coefficient": None, "ci95": None}
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
    stops = np.r_[starts[1:], sorted_groups.size]
    blocks = list(zip(starts.tolist(), stops.tolist(), strict=True))
    rng = np.random.default_rng(11)
    estimates = []
    for _ in range(draws):
        picked = rng.integers(0, len(blocks), len(blocks))
        index = np.concatenate([order[blocks[i][0] : blocks[i][1]] for i in picked])
        value = _lad_slope(x[index], y[index])
        if value is not None and math.isfinite(value):
            estimates.append(value)
    if len(estimates) < draws // 2:
        return {"n": n, "coefficient": slope, "ci95": None, "draws": len(estimates)}
    low, high = np.quantile(estimates, (0.025, 0.975))
    return {
        "n": n,
        "coefficient": slope,
        "ci95": [float(low), float(high)],
        "draws": len(estimates),
        "se": float(np.std(estimates, ddof=1)),
    }


def _positive(evidence: dict[str, Any]) -> bool:
    interval = evidence.get("ci95")
    return bool(
        interval
        and evidence.get("coefficient") is not None
        and interval[0] > 0.0
        and evidence["coefficient"] > 0.0
    )


def summarize_kyle(events: dict[str, np.ndarray], state: dict[str, Any]) -> dict[str, Any]:
    """Four independent measurements of Kyle lambda, and the identification call.

    ``kyle_lambda`` is price change per 1,000 shares of signed flow, the unit
    :meth:`QueuePriorityValuationModel.evaluate_queue_value` prices a fill in, so
    only the specifications whose regressor is signed print size can carry the
    value. The depth-normalised flow regression measures the same impact in a
    different unit and is reported as evidence; a print's size and the depth it
    trades through move together by construction, so agreement between the two
    is corroboration, not an independent test.
    """
    y_columns = {horizon: f"dmid_{horizon:g}" for horizon in KYLE_HORIZONS}
    x = events["signed_size"].astype(np.float64) / 1000.0
    asset = events["asset"]
    keep_asset = x.size > 0
    if not keep_asset:
        return {
            "identified": False,
            "value": 0.0,
            "sample_size": 0,
            "reason": "no event rows",
            "state": state,
        }
    tokens, groups = np.unique(asset, return_inverse=True)
    result: dict[str, Any] = {
        "sample_size": int(x.size),
        "markets": int(tokens.size),
        "horizons_s": list(KYLE_HORIZONS),
        "specifications": {},
        "roles": {
            "event_study_ols": "event study: pooled slope of the print's mid move on its signed size",
            "event_study_fixed_effects": "event study, per-market panel: the same slope from within-market variation",
            "flow_depth_ols": "OFI regression: pooled slope on the depth-normalised level-1 OFI of the same window",
            "flow_depth_fixed_effects": "OFI regression, per-market panel: the same slope from within-market variation",
            "event_study_huber": "event study, Huber M-estimate: the slope with tail prints down-weighted",
            "event_study_lad": "event study, median regression: the slope of the median print",
        },
        "state": state,
    }
    candidates: list[tuple[str, dict[str, Any]]] = []
    for horizon in KYLE_HORIZONS:
        y = events[y_columns[horizon]].astype(np.float64)
        usable = np.isfinite(y) & np.isfinite(x)
        flow = events[f"flow_{horizon:g}"].astype(np.float64)
        flow_ok = usable & np.isfinite(flow)
        spec: dict[str, Any] = {}
        spec["event_study_ols"] = _ols_evidence(x[usable], y[usable])
        spec["event_study_fixed_effects"] = _ols_evidence(
            x[usable], y[usable], groups[usable]
        )
        if np.count_nonzero(flow_ok) >= KYLE_MIN_EVENTS:
            spec["flow_depth_ols"] = _ols_evidence(flow[flow_ok], y[flow_ok])
            spec["flow_depth_fixed_effects"] = _ols_evidence(
                flow[flow_ok], y[flow_ok], groups[flow_ok]
            )
        if int(np.count_nonzero(usable)) >= KYLE_MIN_EVENTS:
            spec["event_study_huber"] = _huber_evidence(x[usable], y[usable])
            spec["event_study_lad"] = _lad_evidence(
                x[usable], y[usable], groups[usable]
            )
        result["specifications"][f"{horizon:g}s"] = spec
        if horizon == 60.0:
            candidates = [
                ("event_study_fixed_effects", spec["event_study_fixed_effects"]),
                ("event_study_ols", spec["event_study_ols"]),
                ("event_study_huber", spec.get("event_study_huber", {})),
                ("event_study_lad", spec.get("event_study_lad", {})),
            ]

    identified = [(name, evidence) for name, evidence in candidates if _positive(evidence)]
    if identified:
        name, evidence = identified[0]
        result.update(
            {
                "identified": True,
                "value": float(evidence["coefficient"]),
                "estimator": name,
                "ci95": evidence.get("ci95"),
                "se": evidence.get("se"),
                "r2": evidence.get("r2"),
                "n": evidence.get("n"),
                "market_effect": name.endswith("fixed_effects"),
            }
        )
    else:
        signed_size = sorted(
            {
                name
                for horizon, spec in result["specifications"].items()
                for name, evidence in spec.items()
                if name.startswith("event_study")
            }
        )
        flow_positive = [
            f"{horizon}:{name}"
            for horizon, spec in result["specifications"].items()
            for name, evidence in spec.items()
            if name.startswith("flow_depth") and _positive(evidence)
        ]
        result.update(
            {
                "identified": False,
                "value": 0.0,
                "estimator": None,
                "rejection": {
                    "rule": (
                        "the Kyle term is dropped (lambda = 0) unless a signed-size "
                        "specification puts a positive 95 % interval on the slope; "
                        "a negative slope is not an impact and a null slope prices "
                        "no impact"
                    ),
                    "units": (
                        "the signed-size specifications report price change per "
                        "1,000 shares, the unit the queue valuation prices a fill "
                        "in; the flow-depth specifications report price change per "
                        "unit of depth-normalised OFI and cannot be substituted for "
                        "lambda"
                    ),
                    "signed_size_specifications": signed_size,
                    "ofi_regression_positive_in_own_unit": flow_positive,
                    "specifications": {name: evidence for name, evidence in candidates},
                },
            }
        )
    return result
