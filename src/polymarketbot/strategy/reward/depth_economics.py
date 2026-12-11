"""Per-market print-size depth economics from ``market_depth.json``.

Why this module exists
----------------------
``fill_economics.resolve_fill_economics`` prices a quote from pooled rates:
the intensity artifact's posterior fills/day and its ``mean_print_size``
(averaged over *all* prints on that market). Two markets in the same cohort
can nevertheless receive utterly different flow: one is hit by 5-share
prints, the other by 500-share prints, and at the same quoted size the
expected filled shares differ by an order of magnitude. The pooled mean
hides exactly that within-cohort variance.

``tools.fit_market_depth`` measures, per market, the distribution of
*fillable* print sizes (the intensity fitter's definition: size at least
the market's reward flow, at/through the day's median price, on the side
that would hit a touch quote) in the ``DEFAULT_MIN_FLOWS`` buckets of the
fill-horizon cells. Bucket shares are shrunk toward the market's cohort
(category inferred from its census question, else the pooled universe)
with a Dirichlet prior of total pseudo-count ``ALPHA0`` (see the fitter
for the justification): a market with one fillable print is almost
entirely its cohort, a market with hundreds is almost entirely its own
counts. This module is the consumer of that artifact. It never invents
a distribution:

* a market with no fillable prints (``n_fillable == 0``) resolves
  ``measured=False``. Whether that is genuine zero volume or merely
  insufficient observation is the zero-volume classification in
  ``fill_economics`` / the intensity artifact, which is upstream of
  depth pricing; this helper does not override it with a cohort prior.
* a missing artifact refuses with the reason.

Given a quote size ``Q`` the helper reports, from the market's own
shrunk distribution conditional on prints being fillable
(``size >= flow``):

* ``fill_probability`` - P(print size >= Q | fillable), the chance one
  fillable print fills the whole quote;
* ``expected_filled_shares_per_fill`` - E[min(size, Q) | fillable],
  computed bucket by bucket (log-uniform inside finite buckets, an
  exponential tail above the top edge scaled to the bucket's shrunk
  mean size);
* ``expected_fills`` / ``expected_filled_shares`` over a horizon when a
  fills/day rate is supplied (or read from the intensity artifact).

The within-bucket log-uniform / exponential-tail shapes are documented
approximations forced by bucketed data; the bucket shares and bucket
means they interpolate are measured. At bucket edges (the
``DEFAULT_MIN_FLOWS`` the horizon cells use) the survival probabilities
are exact functions of the measured shares.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger

log = get_logger("strategy.depth_economics")

ROOT = Path(__file__).resolve().parents[4]
DEPTH_ARTIFACT = ROOT / "data" / "derived" / "market_depth.json"

#: Fallback bucket edges, used only when the artifact carries none. The
#: fitter reads the authoritative values from
#: ``tools.ctf_quote_fill_horizon.DEFAULT_MIN_FLOWS`` and stamps them in
#: the artifact definition; these literals exist so a stripped artifact
#: degrades to the same buckets instead of refusing.
_FALLBACK_EDGES: tuple[float, ...] = (5.0, 20.0, 50.0, 200.0)
_FALLBACK_ALPHA0 = 20.0

_LOCK = threading.Lock()
_CACHE: dict[str, Any] | None = None
_CACHE_MTIME: float | None = None
_CACHE_EDGES: tuple[float, ...] = _FALLBACK_EDGES
_CACHE_ALPHA0: float = _FALLBACK_ALPHA0


def _load_depth() -> tuple[dict[str, dict[str, Any]], tuple[float, ...], float]:
    """Per-market depth rows plus (bucket edges, prior pseudo-count).

    Cached by file mtime, mirroring the loss-24h loader in
    ``fill_economics``: empty when the fit has not run.
    """
    global _CACHE, _CACHE_MTIME, _CACHE_EDGES, _CACHE_ALPHA0
    try:
        mtime = DEPTH_ARTIFACT.stat().st_mtime
    except OSError:
        with _LOCK:
            _CACHE, _CACHE_MTIME = {}, None
        return {}, _FALLBACK_EDGES, _FALLBACK_ALPHA0
    with _LOCK:
        if _CACHE is not None and _CACHE_MTIME == mtime:
            return _CACHE, _CACHE_EDGES, _CACHE_ALPHA0
        try:
            payload = json.loads(DEPTH_ARTIFACT.read_text(encoding="utf-8"))
            rows = payload.get("markets") or {}
            table = {str(k): v for k, v in rows.items() if isinstance(v, dict)}
            definition = payload.get("definition") or {}
            edges_raw = definition.get("bucket_edges") or []
            edges = tuple(float(e) for e in edges_raw) or _FALLBACK_EDGES
            alpha0 = float(definition.get("alpha0") or _FALLBACK_ALPHA0)
        except (OSError, ValueError, TypeError):
            table, edges, alpha0 = {}, _FALLBACK_EDGES, _FALLBACK_ALPHA0
        _CACHE, _CACHE_MTIME, _CACHE_EDGES, _CACHE_ALPHA0 = table, mtime, edges, alpha0
        return table, edges, alpha0


def _finite_positive(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class DepthEconomics:
    """One market's measured print-size depth at one quote size."""

    condition_id: str
    quote_size: float
    refusal: str | None = None
    flow: float | None = None
    n_fillable: int = 0
    n_prints: int = 0
    exposure_days: float = 0.0
    shares_day_basis: float | None = None
    #: P(size >= quote_size | fillable print), from shrunk bucket shares.
    fill_probability: float | None = None
    #: Same, at the largest bucket edge <= quote_size (exact at edges).
    fill_probability_at_bucket: float | None = None
    bucket_threshold: float | None = None
    #: E[min(size, quote_size) | fillable print].
    expected_filled_shares_per_fill: float | None = None
    fills_per_day: float | None = None
    horizon_s: float | None = None
    expected_fills: float | None = None
    expected_filled_shares: float | None = None
    #: Shrunk bucket shares conditional on fillable (parallel to edges).
    bucket_shares: tuple[float, ...] = field(default_factory=tuple)
    bucket_edges: tuple[float, ...] = field(default_factory=tuple)
    size_quantiles: Mapping[str, float] = field(default_factory=dict)
    own_weight: float = 0.0
    basis: str = "unmeasured"

    @property
    def measured(self) -> bool:
        return (
            self.refusal is None
            and self.fill_probability is not None
            and self.expected_filled_shares_per_fill is not None
        )


def _conditional_shares(
    shares: tuple[float, ...], edges: tuple[float, ...], flow: float
) -> tuple[float, ...]:
    """Shrunk bucket shares renormalised conditional on ``size >= flow``.

    Buckets entirely below ``flow`` are structurally unreachable for a
    fillable print and drop out; the bucket straddling ``flow`` keeps
    only its log-uniform mass at or above ``flow``.
    """
    out: list[float] = []
    for i, share in enumerate(shares):
        lo = edges[i]
        hi = edges[i + 1] if i + 1 < len(edges) else math.inf
        if hi <= flow:
            out.append(0.0)
        elif lo >= flow or share <= 0.0:
            out.append(float(share))
        else:
            frac = (math.log(hi) - math.log(flow)) / (math.log(hi) - math.log(lo))
            out.append(float(share) * min(1.0, max(0.0, frac)))
    total = sum(out)
    if total <= 0.0:
        return ()
    return tuple(v / total for v in out)


def _bucket_survival(lo: float, hi: float, q: float) -> float:
    """P(size >= q) inside one bucket, log-uniform (finite) / exponential tail.

    Only called for the bucket straddling ``q`` (finite ``hi > q > lo``)
    or the top bucket; the caller handles whole-bucket cases.
    """
    if hi == math.inf:
        return 1.0  # caller substitutes the exponential-tail branch
    return (math.log(hi) - math.log(q)) / (math.log(hi) - math.log(lo))


def _expected_capped(
    shares: tuple[float, ...],
    edges: tuple[float, ...],
    means: tuple[float | None, ...],
    flow: float,
    q: float,
) -> float:
    """E[min(size, q) | size >= flow] under the conditional bucket shares."""
    total = 0.0
    for i, share in enumerate(shares):
        if share <= 0.0:
            continue
        lo = edges[i]
        hi = edges[i + 1] if i + 1 < len(edges) else math.inf
        a = max(lo, flow)  # bucket truncated below by the fillable condition
        if q <= a:
            total += share * q
        elif hi == math.inf:
            mean = means[i] if i < len(means) else None
            excess = float(mean) - a if _finite_positive(mean) and float(mean) > a else 0.0
            if excess > 0.0:
                total += share * (a + excess * (1.0 - math.exp(-(q - a) / excess)))
            else:
                total += share * a
        elif q >= hi:
            # Log-uniform mean on [a, hi).
            total += share * (hi - a) / (math.log(hi) - math.log(a))
        else:
            span = math.log(hi) - math.log(a)
            total += share * ((q - a) / span + q * (math.log(hi) - math.log(q)) / span)
    return total


def _survival(
    shares: tuple[float, ...],
    edges: tuple[float, ...],
    means: tuple[float | None, ...],
    flow: float,
    q: float,
) -> float:
    """P(size >= q | size >= flow) under the conditional bucket shares."""
    if q <= 0.0:
        return 1.0
    total = 0.0
    for i, share in enumerate(shares):
        if share <= 0.0:
            continue
        lo = edges[i]
        hi = edges[i + 1] if i + 1 < len(edges) else math.inf
        a = max(lo, flow)
        if hi <= q:
            continue
        if a >= q:
            total += share
        elif hi == math.inf:
            mean = means[i] if i < len(means) else None
            excess = float(mean) - a if _finite_positive(mean) and float(mean) > a else 0.0
            total += share * (math.exp(-(q - a) / excess) if excess > 0.0 else 0.0)
        else:
            total += share * _bucket_survival(a, hi, q)
    return min(1.0, max(0.0, total))


def resolve_depth_economics(
    condition_id: str,
    *,
    quote_size: float,
    category: str | None = None,
    fills_per_day: float | None = None,
    horizon_s: float | None = None,
    table: Mapping[str, Mapping[str, Any]] | None = None,
    edges: tuple[float, ...] | None = None,
    alpha0: float | None = None,
) -> DepthEconomics:
    """Resolve this market's fillable-size depth at ``quote_size`` shares.

    ``category`` is accepted for call-site symmetry with
    ``resolve_fill_economics``; the shrunk shares already encode the
    market's cohort prior, so it is only recorded in the basis when the
    caller supplies one. ``table``/``edges``/``alpha0`` override the
    cached artifact (tests and smoke runs).
    """
    cid = str(condition_id or "")
    q = float(quote_size) if quote_size is not None else 0.0
    if table is None:
        rows, art_edges, art_alpha0 = _load_depth()
    else:
        rows, art_edges, art_alpha0 = table, edges or _FALLBACK_EDGES, alpha0 or _FALLBACK_ALPHA0
    use_edges = tuple(edges) if edges is not None else tuple(art_edges)
    use_alpha0 = float(alpha0) if alpha0 is not None else float(art_alpha0)
    row = rows.get(cid) if rows else None
    if row is None:
        row = rows.get(cid.lower()) if rows else None
    if row is None:
        return DepthEconomics(
            condition_id=cid,
            quote_size=q,
            refusal="no measured depth (market_depth artifact has no row)",
            bucket_edges=use_edges,
        )
    n_fillable = int(row.get("n_fillable") or 0)
    n_prints = int(row.get("n_prints") or 0)
    flow_raw = row.get("flow")
    flow = float(flow_raw) if _finite_positive(flow_raw) else use_edges[0]
    quantiles_raw = row.get("size_quantiles") or {}
    quantiles = {
        str(k): float(v)
        for k, v in quantiles_raw.items()
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    }
    base: dict[str, Any] = {
        "condition_id": cid,
        "quote_size": q,
        "flow": flow,
        "n_fillable": n_fillable,
        "n_prints": n_prints,
        "exposure_days": float(row.get("exposure_days") or 0.0),
        "size_quantiles": quantiles,
        "own_weight": (n_fillable / (n_fillable + use_alpha0)) if n_fillable > 0 else 0.0,
    }
    if not _finite_positive(q):
        return DepthEconomics(
            refusal="no measured depth (quote_size not positive)",
            basis="unmeasured",
            bucket_edges=use_edges,
            **base,
        )
    if n_fillable <= 0:
        # No fillable prints: the size distribution is unobserved. The
        # zero-volume vs insufficient-data classification belongs to the
        # intensity/fill-economics resolve path; a cohort prior here
        # would silently override it.
        return DepthEconomics(
            refusal=(
                "insufficient depth data (zero fillable prints; "
                "zero-volume classification applies upstream)"
            ),
            basis=str(row.get("basis") or "insufficient_data"),
            bucket_edges=use_edges,
            **base,
        )
    shares_raw = row.get("bucket_shares_shrunk") or row.get("bucket_shares") or []
    try:
        shares = tuple(float(s) for s in shares_raw)
    except (TypeError, ValueError):
        shares = ()
    if len(shares) != len(use_edges) or not any(s > 0.0 for s in shares):
        return DepthEconomics(
            refusal="no measured depth (bucket shares unusable)",
            basis=str(row.get("basis") or "unmeasured"),
            bucket_edges=use_edges,
            **base,
        )
    means_raw = row.get("bucket_mean_size_shrunk") or []
    means: tuple[float | None, ...] = tuple(
        float(means_raw[i]) if i < len(means_raw) and _finite_positive(means_raw[i]) else None
        for i in range(len(use_edges))
    )
    cond = _conditional_shares(shares, use_edges, flow)
    if not cond:
        return DepthEconomics(
            refusal="no measured depth (no bucket at or above flow)",
            basis=str(row.get("basis") or "unmeasured"),
            bucket_edges=use_edges,
            **base,
        )
    bucket_threshold = use_edges[0]
    for edge in use_edges:
        if edge <= q:
            bucket_threshold = edge
    prob_full = _survival(cond, use_edges, means, flow, q)
    prob_bucket = _survival(cond, use_edges, means, flow, bucket_threshold)
    per_fill = _expected_capped(cond, use_edges, means, flow, q)

    rate: float | None = None
    if _finite_positive(fills_per_day):
        rate = float(fills_per_day)  # type: ignore[arg-type]
    else:
        try:
            from polymarketbot.strategy.reward.intensity_model import (
                load_market_intensity,
            )

            lam = (load_market_intensity().get(cid) or {}).get("lambda_day")
            if _finite_positive(lam):
                rate = float(lam)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001 - intensity is optional here
            rate = None
    expected_fills: float | None = None
    expected_shares: float | None = None
    if rate is not None and horizon_s is not None and float(horizon_s) > 0.0:
        expected_fills = rate * float(horizon_s) / 86400.0
        expected_shares = expected_fills * per_fill
    cohort_tag = str(row.get("cohort") or category or "pooled")
    basis = (
        f"per-market depth n_fillable={n_fillable} "
        f"own_weight={base['own_weight']:.2f} prior={cohort_tag} "
        f"alpha0={use_alpha0:g}; fillable prints size>=flow={flow:g}, "
        "shrunk DEFAULT_MIN_FLOWS bucket shares"
    )
    return DepthEconomics(
        refusal=None,
        flow=flow,
        fill_probability=prob_full,
        fill_probability_at_bucket=prob_bucket,
        bucket_threshold=bucket_threshold,
        expected_filled_shares_per_fill=per_fill,
        fills_per_day=rate,
        horizon_s=float(horizon_s) if horizon_s is not None else None,
        expected_fills=expected_fills,
        expected_filled_shares=expected_shares,
        bucket_shares=cond,
        bucket_edges=use_edges,
        basis=basis,
        **{k: v for k, v in base.items() if k not in ("flow",)},
    )
