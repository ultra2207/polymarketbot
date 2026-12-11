"""Classify a live OFI fit against the artifact's measured intervals."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .artifact import _finish
from .intervals import _degenerate_interval, _interval_bounds, _intervals_overlap
from .models import OfiVerdict

#: Standard normal 97.5 % quantile: the two-sided 5 % significance level.
STANDARD_95_Z = 1.96


def _ratio_note(live_value: float | None, reference_value: float | None) -> str:
    """Informational live/reference value and ratio; never a verdict."""
    if live_value is None or reference_value is None:
        return "unmeasured"
    ratio = live_value / reference_value if reference_value != 0.0 else math.inf
    return f"live={live_value:.4g} artifact={reference_value:.4g} ratio={ratio:.3g}"


def _overlap_note(
    overlap: bool | None,
    live_value: float | None,
    live_interval: Any,
    reference_value: float | None,
    reference_interval: Any,
) -> str:
    """Readable decision line for one coefficient comparison."""
    state = "overlap" if overlap else "no overlap" if overlap is False else "unmeasurable"
    live_text = "unmeasured" if live_value is None else f"{live_value:.4g}"
    reference_text = (
        "unmeasured" if reference_value is None else f"{reference_value:.4g}"
    )
    return (
        f"live={live_text} CI={live_interval} artifact={reference_text} "
        f"CI={reference_interval} ({state})"
    )


def live_ofi_consistency(
    live_ofi: Mapping[str, Any],
    live_z_score: float | None,
    artifact: Mapping[str, Any],
) -> OfiVerdict:
    """Classify a live OFI fit against the artifact's measured intervals.

    ``consistent`` requires both ``c_depth`` and ``beta_vol`` HC1 intervals to
    be present, non-degenerate and overlapping with the artifact's intervals.
    ``inconsistent`` is reserved for a well-identified fit whose sane intervals
    are disjoint.  A degenerate or unidentified fit is ``inconclusive``: it is
    evidence that the fit failed, not that the regime changed, so it may never
    pull the gate.  ``z_score`` and ``v_ref`` are logged for the operator only;
    the artifact stores no interval for either.
    """
    model = artifact.get("ofi_model")
    reference_model: Mapping[str, Any] = model if isinstance(model, Mapping) else {}
    reference = artifact.get("ofi") if isinstance(artifact.get("ofi"), Mapping) else artifact

    live_c_depth = _finish(live_ofi.get("c_depth"))
    live_beta = _finish(live_ofi.get("beta_vol"))
    art_c_depth = _finish(reference.get("c_depth")) or _finish(reference_model.get("c_depth"))
    art_beta = _finish(reference.get("beta_vol")) or _finish(reference_model.get("beta_vol"))
    z_note = _ratio_note(live_z_score, _finish(reference.get("z_score")))
    v_ref_note = _ratio_note(
        _finish(live_ofi.get("v_ref")),
        _finish(reference.get("v_ref")) or _finish(reference_model.get("v_ref")),
    )

    if live_ofi.get("identified") is False:
        return OfiVerdict(
            "inconclusive",
            "live OFI fit reports identified=False "
            f"({live_ofi.get('windows')} usable windows, "
            f"{live_ofi.get('volume_windows')} with measured volume)",
        )

    health: list[str] = []
    for label, interval, positive in (
        ("live c_depth_ci", live_ofi.get("c_depth_ci"), True),
        ("live beta_vol_ci", live_ofi.get("beta_vol_ci"), False),
        ("reference c_depth_ci", reference_model.get("c_depth_ci"), True),
        ("reference beta_vol_ci", reference_model.get("beta_vol_ci"), False),
    ):
        reason = _degenerate_interval(interval, positive=positive)
        if reason is not None:
            health.append(f"{label}: {reason}")
    if health:
        return OfiVerdict(
            "inconclusive",
            "the OFI fit cannot identify the gate ("
            + "; ".join(health)
            + f"); c_depth live={live_c_depth} artifact={art_c_depth}, "
            f"beta_vol live={live_beta} artifact={art_beta}, "
            f"z_score ({z_note}), v_ref ({v_ref_note})",
        )

    # Standard t < 1: the fitted slope (or, for an older fit, the c_depth
    # estimate) must be larger than its own measured standard error.  The CI
    # half-width / 1.96 is the same normal approximation the fitter used to
    # build it; no invented width cutoff is involved.
    slope = _finish(live_ofi.get("coef_log_x"))
    slope_se = _finish(live_ofi.get("coef_log_x_se"))
    if slope is not None and slope_se is not None:
        if (
            not math.isfinite(slope_se)
            or slope_se <= 0.0
            or abs(slope) <= STANDARD_95_Z * slope_se
        ):
            return OfiVerdict(
                "inconclusive",
                "the OFI log-flow slope is not significant at 5 % "
                f"(|coef|={abs(slope):.6g}, se={slope_se:.6g}); "
                f"c_depth live={live_c_depth} artifact={art_c_depth}, "
                f"beta_vol live={live_beta} artifact={art_beta}",
            )
    else:
        bounds = _interval_bounds(live_ofi.get("c_depth_ci"))
        if bounds is not None and live_c_depth is not None:
            # The interval is the fitter's normal-approximation CI, so its
            # half-width is 1.96 standard errors.  The same 5 % significance
            # test must hold for c_depth when the slope SE is not available.
            standard_error = (bounds[1] - bounds[0]) / (2.0 * STANDARD_95_Z)
            if standard_error * STANDARD_95_Z >= abs(live_c_depth):
                return OfiVerdict(
                    "inconclusive",
                    "the c_depth estimate is not significant at 5 % "
                    f"(|c_depth|={abs(live_c_depth):.6g}, "
                    f"se~{standard_error:.6g}); "
                    f"c_depth CI={live_ofi.get('c_depth_ci')}",
                )

    depth_overlap = _intervals_overlap(
        live_ofi.get("c_depth_ci"), reference_model.get("c_depth_ci")
    )
    beta_overlap = _intervals_overlap(
        live_ofi.get("beta_vol_ci"), reference_model.get("beta_vol_ci")
    )
    detail = (
        "c_depth "
        + _overlap_note(
            depth_overlap,
            live_c_depth,
            live_ofi.get("c_depth_ci"),
            art_c_depth,
            reference_model.get("c_depth_ci"),
        )
        + "; beta_vol "
        + _overlap_note(
            beta_overlap,
            live_beta,
            live_ofi.get("beta_vol_ci"),
            art_beta,
            reference_model.get("beta_vol_ci"),
        )
        + f"; z_score informational ({z_note}); v_ref informational ({v_ref_note})"
    )
    status = "consistent" if depth_overlap and beta_overlap else "inconsistent"
    return OfiVerdict(status, detail)
