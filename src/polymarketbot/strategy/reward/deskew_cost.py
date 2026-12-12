"""Per-market de-skew pathway costs and the expected 24 h non-volatile loss.

A fill leaves inventory on one leg of a binary market. Restoring neutrality can
follow four measured pathways (``docs/PLAN.md`` §3b): rest the pair
(``maker_pair``), cross the held/opposite legs (``taker_pair``), merge a complete
set (``merge``), or carry the leg to settlement (``hold_to_resolution``). This
module prices each pathway per share from the market's own book and the
measured artifacts, and combines them with the market's measured pathway mix
(``data/derived/deskew_pathways.json``) into the per-share loss ``L``.

Every coefficient is either read from a measured artifact or is a documented
unit/protocol constant:

* ``holding_horizon_seconds`` and ``gas_cost_usd_per_merge`` come from
  ``data/derived/deskew_calibration.json`` diagnostics.
* the maker adverse drift comes from ``ctf_maker_markout.json`` at that
  measured holding horizon.
* the hold-to-boundary markout comes from ``data/derived/exit_calibration.json``.
* the venue's minimum order size is the published ``orderMinSize``
  (``polymarketbot.strategy.sizing.CLOB_MIN_ORDER_SHARES``).

Nothing here has a numeric fallback: a missing artifact or a missing term
returns ``None`` and names the term the caller must refuse on.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.exit_model.schedule import (
    ExitCalibration,
    load_exit_calibration,
)
from polymarketbot.strategy.reward.measurement import MakerMarkout, load_maker_markout
from polymarketbot.strategy.sizing import CLOB_MIN_ORDER_SHARES

logger = get_logger("deskew_pathway_cost")

PATHWAYS: tuple[str, ...] = (
    "maker_pair",
    "taker_pair",
    "merge",
    "hold_to_resolution",
)

PATHWAYS_ARTIFACT = Path("data/derived/deskew_pathways.json")
DESKEW_CALIBRATION_ARTIFACT = Path("data/derived/deskew_calibration.json")
ROUTE_PROXY_ARTIFACT = Path("data/derived/route_proxy.json")

#: Own round trips a realized-cost cell needs before pricing prefers it over
#: the modeled cost. Single source: the fit tool imports this constant, so
#: the artifact's basis labels and the consumer threshold cannot drift.
MIN_REALIZED_N = 5

REALIZED_COSTS_ARTIFACT = Path("data/derived/realized_costs.json")

#: Seconds in a day: the unit every daily rate is quoted in.
SECONDS_PER_DAY = 86_400.0
#: Basis points per unit fraction (1 bp = 1/10,000).
BPS_DENOMINATOR = 10_000.0

_LOCK = threading.Lock()


def _finite_positive(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class PathwayMix:
    """One market's measured pathway fractions."""

    condition_id: str
    sample: int
    basis: str
    weights: Mapping[str, float]

    def complete(self) -> bool:
        total = sum(float(self.weights.get(pathway, 0.0)) for pathway in PATHWAYS)
        return abs(total - 1.0) <= 1e-6


@dataclass(frozen=True)
class PathwayArtifact:
    """The fitted per-market pathway mix artifact."""

    markets: Mapping[str, PathwayMix]
    cohorts: Mapping[str, Mapping[str, float]]
    min_matched_round_trips: int
    measured_at: str | None
    prior_strength_alpha: float = 0.0
    """Empirical-Bayes prior strength (pseudo-counts) already inside the
    posterior weights; the route-proxy blend treats the posterior as
    pseudo-counts of size ``sample + alpha`` so the cohort prior is not
    shrunk twice."""


@dataclass(frozen=True)
class DeskewDiagnostics:
    """The measurable de-skew coefficients from the calibration diagnostics."""

    holding_horizon_s: float
    gas_cost_usd_per_merge: float


@dataclass(frozen=True)
class DeskewMarket:
    """The per-market inputs a pathway cost is read from.

    ``mid_held``/``bid_held``/``ask_held`` are the held (filled) leg's own book;
    the ``opp`` fields are the opposite leg's. ``maker_rebate_usd_per_share`` is
    the rebate the venue schedule pays the maker, already converted to a
    per-share amount by the caller. ``tau_hours`` is the measured remaining life
    to the resolution boundary and ``category`` selects the exit-calibration
    curve.
    """

    condition_id: str
    mid_held: float
    bid_held: float
    ask_held: float
    mid_opp: float
    bid_opp: float
    ask_opp: float
    fee_rate_bps: float | None
    maker_rebate_usd_per_share: float | None
    tick_size: float
    quote_size: float
    mean_print_size: float
    tau_hours: float | None
    category: str | None = None


@dataclass(frozen=True)
class MarketDeskew:
    """The priced pathways for one market, or the term that refused it."""

    condition_id: str
    basis: str | None
    sample: int | None
    weights: Mapping[str, float] | None
    costs: Mapping[str, float | None]
    loss_per_share: float | None
    refusal_reason: str | None = None
    cost_basis: str | None = None
    """Which cells priced the routes: ``realized:<route>(n=..),...`` for every
    route the realized artifact replaced, else ``None`` (all modeled)."""

    @property
    def measured(self) -> bool:
        return self.loss_per_share is not None and self.refusal_reason is None


# ---------------------------------------------------------------------------
# Pure cost arithmetic
# ---------------------------------------------------------------------------


def taker_pair_cost_per_share(
    *,
    mid_held: float | None,
    bid_held: float | None,
    mid_opp: float | None,
    ask_opp: float | None,
    fee_rate_bps: float | None,
) -> float | None:
    """Cross both legs now: ``(mid_held-bid_held) + (ask_opp-mid_opp) + fee``.

    Prices are USD per share and ``fee_rate_bps`` is the venue's published
    basis-point rate, added as ``bps/1e4``. Any missing or non-positive book
    side is an unmeasured cost, never a zero.
    """
    if fee_rate_bps is None:
        return None
    for value in (mid_held, bid_held, mid_opp, ask_opp):
        if not _finite_positive(value):
            return None
    if not 0.0 < float(mid_held) < 1.0 or not 0.0 < float(mid_opp) < 1.0:
        return None
    if float(bid_held) >= 1.0 or float(ask_opp) <= 0.0:
        return None
    return (
        (float(mid_held) - float(bid_held))
        + (float(ask_opp) - float(mid_opp))
        + float(fee_rate_bps) / BPS_DENOMINATOR
    )


def maker_pair_cost_per_share(
    *,
    adverse_drift_usd_per_share: float | None,
    half_spread_usd_per_share: float | None,
    maker_rebate_usd_per_share: float | None,
) -> float | None:
    """Rest the completing leg: measured drift + half-spread - maker rebate."""
    for value in (
        adverse_drift_usd_per_share,
        half_spread_usd_per_share,
        maker_rebate_usd_per_share,
    ):
        if value is None or not math.isfinite(float(value)):
            return None
    half_spread = float(half_spread_usd_per_share)
    if half_spread < 0.0:
        return None
    return (
        float(adverse_drift_usd_per_share)
        + half_spread
        - float(maker_rebate_usd_per_share)
    )


def merge_cost_per_share(
    *,
    gas_cost_usd_per_merge: float | None,
    merge_shares: float | None,
) -> float | None:
    """Measured gas per merge divided by the shares in one merge batch."""
    if gas_cost_usd_per_merge is None or not math.isfinite(float(gas_cost_usd_per_merge)):
        return None
    if float(gas_cost_usd_per_merge) < 0.0:
        return None
    if not _finite_positive(merge_shares):
        return None
    return float(gas_cost_usd_per_merge) / float(merge_shares)


def hold_to_resolution_cost_per_share(
    *,
    calibration: ExitCalibration | None,
    mid_held: float | None,
    tau_hours: float | None,
    category: str | None = None,
    quantile: str = "p95",
) -> float | None:
    """Measured adverse markout carried to the resolution boundary.

    Reads the exit calibration's hourly loss rate at the market's current
    ``tau_hours`` (log-tau interpolation over measured buckets), scales it by
    the Bernoulli variance ratio ``4P(1-P)`` and the remaining hours, and clips
    the hourly rate at ``1/tau`` so a binary position cannot lose more than its
    notional. The result is USD per share and bounded by the held price.
    ``quantile="p95"`` is the conservative cross-market tail rate the exit gate
    prices a single fill with; a bucket measured without p95 falls back to its
    median inside the calibration.
    """
    if calibration is None:
        return None
    if not _finite_positive(mid_held) or not 0.0 < float(mid_held) < 1.0:
        return None
    if not _finite_positive(tau_hours):
        return None
    mid = float(mid_held)
    tau = float(tau_hours)
    rate = calibration.rate_at(tau, category=category, quantile=quantile)
    if rate is None or not math.isfinite(float(rate)) or float(rate) < 0.0:
        return None
    rate = min(float(rate), 1.0 / tau)
    variance_ratio = 4.0 * mid * (1.0 - mid)
    return mid * rate * variance_ratio * tau


def expected_loss_per_share(
    weights: Mapping[str, float] | None,
    costs: Mapping[str, float | None],
) -> tuple[float | None, str | None]:
    """``L = sum_p w[p]*c[p]``; names the first missing cost.

    A pathway with zero measured weight does not have to be priced (it is never
    taken), but every pathway with positive weight must carry a measured cost.
    """
    if weights is None:
        return None, "unmeasured: de-skew pathway mix"
    missing = [
        pathway
        for pathway in PATHWAYS
        if float(weights.get(pathway, 0.0)) > 0.0 and costs.get(pathway) is None
    ]
    if missing:
        return None, "unmeasured: pathway cost(s) " + ", ".join(missing)
    taken = [pathway for pathway in PATHWAYS if float(weights.get(pathway, 0.0)) > 0.0]
    return (
        sum(float(weights.get(pathway, 0.0)) * float(costs[pathway]) for pathway in taken),
        None,
    )


def expected_nonvol_loss_24h(
    *,
    p_fill: float | None,
    quote_horizon_s: float | None,
    queue_multiplier: float | None,
    quote_size: float | None,
    mean_print_size: float | None,
    loss_per_share: float | None,
) -> dict[str, float | None]:
    """``E[nonvol_loss_24h] = N * s * L`` with the measured terms.

    ``N = p_fill * (86400/quote_horizon_s) * queue_multiplier`` and
    ``s = min(quote_size, mean_print_size)``. A missing term returns ``None``
    for every derived quantity instead of a stand-in.
    """
    if (
        p_fill is None
        or not math.isfinite(float(p_fill))
        or float(p_fill) < 0.0
    ):
        return {"N": None, "s": None, "E": None}
    if not _finite_positive(quote_horizon_s):
        return {"N": None, "s": None, "E": None}
    if (
        queue_multiplier is None
        or not math.isfinite(float(queue_multiplier))
        or float(queue_multiplier) <= 0.0
    ):
        return {"N": None, "s": None, "E": None}
    if not _finite_positive(quote_size) or not _finite_positive(mean_print_size):
        return {"N": None, "s": None, "E": None}
    if loss_per_share is None or not math.isfinite(float(loss_per_share)):
        return {"N": None, "s": None, "E": None}
    n = float(p_fill) * (SECONDS_PER_DAY / float(quote_horizon_s)) * float(
        queue_multiplier
    )
    s = min(float(quote_size), float(mean_print_size))
    return {"N": n, "s": s, "E": n * s * float(loss_per_share)}


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------

_PATHWAY_ARTIFACT: PathwayArtifact | None = None
_PATHWAY_TRIED = False
_DIAGNOSTICS: DeskewDiagnostics | None = None
_DIAGNOSTICS_TRIED = False
_MARKOUT: MakerMarkout | None = None
_MARKOUT_TRIED = False


@dataclass(frozen=True)
class RealizedCostCell:
    """One route's measured cost from ``realized_costs.json`` (USD/share)."""

    cost_usd_per_share: float
    n: int
    basis: str


@dataclass(frozen=True)
class RealizedCosts:
    """The fitted realized-cost artifact: market, cohort and pooled cells."""

    markets: Mapping[str, Mapping[str, RealizedCostCell]]
    cohorts: Mapping[str, Mapping[str, RealizedCostCell]]
    pooled: Mapping[str, RealizedCostCell]

    def cell_for(
        self, condition_id: str, category: str | None, route: str
    ) -> RealizedCostCell | None:
        """The realized cell for one route, or ``None`` to stay modeled.

        Preference order market -> cohort -> pooled, each level only when
        its basis is ``realized`` with ``n >= MIN_REALIZED_N`` own round
        trips. A shrunk cell (parent data only) never prices: it is the
        modeled fallback's neighbour, not a measurement of this market.
        """
        levels: list[Mapping[str, RealizedCostCell] | None] = [
            self.markets.get(str(condition_id)),
            self.cohorts.get(str(category)) if category else None,
            self.pooled,
        ]
        for level in levels:
            cell = level.get(route) if level else None
            if (
                cell is not None
                and cell.basis == "realized"
                and cell.n >= MIN_REALIZED_N
            ):
                return cell
        return None


_REALIZED_COSTS: RealizedCosts | None = None
_REALIZED_COSTS_MTIME: float | None = None
_REALIZED_COSTS_TRIED = False
_REALIZED_WARNED_MTIME: float | None = None
_REALIZED_WARNED_DONE = False


def _parse_realized_routes(raw: Any) -> dict[str, RealizedCostCell]:
    cells: dict[str, RealizedCostCell] = {}
    if not isinstance(raw, dict):
        return cells
    for route in ("maker_pair", "taker_pair", "merge"):
        entry = raw.get(route)
        if not isinstance(entry, dict):
            continue
        cost_cents = entry.get("cost_cents_per_share")
        try:
            n = int(entry.get("n") or 0)
            cost = float(cost_cents) / 100.0 if cost_cents is not None else None
        except (TypeError, ValueError):
            continue
        basis = str(entry.get("basis") or "none")
        if (
            cost is None
            or not math.isfinite(cost)
            or n < 0
            or basis not in ("realized", "shrunk", "none")
        ):
            continue
        cells[route] = RealizedCostCell(cost_usd_per_share=cost, n=n, basis=basis)
    return cells


def load_realized_costs(
    path: str | Path = REALIZED_COSTS_ARTIFACT,
) -> RealizedCosts | None:
    """The realized-cost artifact, mtime-cached; ``None`` when unusable.

    A missing or malformed artifact warns once per file state and returns
    ``None`` so pricing keeps the modeled cells; realized data can only
    replace a modeled cost, never gate it.
    """
    global _REALIZED_COSTS, _REALIZED_COSTS_MTIME, _REALIZED_COSTS_TRIED
    global _REALIZED_WARNED_MTIME, _REALIZED_WARNED_DONE
    target = Path(path)
    try:
        mtime = target.stat().st_mtime
    except OSError:
        if not _REALIZED_WARNED_DONE or _REALIZED_WARNED_MTIME is not None:
            _REALIZED_WARNED_DONE = True
            _REALIZED_WARNED_MTIME = None
            logger.warning(
                "realized deskew costs unavailable (data/derived/"
                "realized_costs.json missing); modeled pathway costs stand"
            )
        return None
    with _LOCK:
        if _REALIZED_COSTS_TRIED and _REALIZED_COSTS_MTIME == mtime:
            return _REALIZED_COSTS
    realized: RealizedCosts | None = None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    if isinstance(payload, dict):
        markets: dict[str, dict[str, RealizedCostCell]] = {}
        raw_markets = payload.get("markets")
        if isinstance(raw_markets, dict):
            for cid, row in raw_markets.items():
                if isinstance(row, dict):
                    markets[str(cid)] = _parse_realized_routes(row.get("routes"))
        cohorts: dict[str, dict[str, RealizedCostCell]] = {}
        raw_cohorts = payload.get("cohorts")
        if isinstance(raw_cohorts, dict):
            for name, routes in raw_cohorts.items():
                cohorts[str(name)] = _parse_realized_routes(routes)
        realized = RealizedCosts(
            markets=markets,
            cohorts=cohorts,
            pooled=_parse_realized_routes(payload.get("pooled")),
        )
    if realized is None and (not _REALIZED_WARNED_DONE or _REALIZED_WARNED_MTIME != mtime):
        _REALIZED_WARNED_DONE = True
        _REALIZED_WARNED_MTIME = mtime
        logger.warning(
            "realized deskew costs unusable (data/derived/realized_costs.json "
            "malformed); modeled pathway costs stand"
        )
    with _LOCK:
        _REALIZED_COSTS = realized
        _REALIZED_COSTS_MTIME = mtime
        _REALIZED_COSTS_TRIED = True
    return realized


def _parse_weights(raw: Any, context: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise TypeError(f"{context} pathway fractions must be a JSON object")
    weights: dict[str, float] = {}
    for pathway in PATHWAYS:
        if pathway not in raw:
            raise ValueError(f"{context} is missing pathway {pathway!r}")
        value = float(raw[pathway])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{context} pathway {pathway!r} out of range: {value!r}")
        weights[pathway] = value
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{context} pathway fractions sum to {total!r}, not 1")
    return weights


def load_pathway_artifact(
    path: str | Path = PATHWAYS_ARTIFACT,
) -> PathwayArtifact | None:
    """Read the measured path mixes; ``None`` when the fit has not run."""
    global _PATHWAY_ARTIFACT, _PATHWAY_TRIED
    if _PATHWAY_TRIED:
        return _PATHWAY_ARTIFACT
    with _LOCK:
        if not _PATHWAY_TRIED:
            target = Path(path)
            from polymarketbot.strategy.reward.artifact_freshness import (
                StaleArtifactError,
                require_fresh,
            )

            try:
                # 24h freshness budget (operator-stated 2026-12-12): the daemon
                # refreshes hourly, so refuse only after a full day without a
                # refresh instead of the old 2h budget, which treated a few
                # hours of daemon downtime as an unmeasured market universe.
                require_fresh(target, 86400.0, "deskew pathway artifact")
                payload = json.loads(target.read_text(encoding="utf-8"))
            except StaleArtifactError as exc:
                logger.warning(f"{exc}; de-skew mix treated as unmeasured")
                _PATHWAY_ARTIFACT = None
                _PATHWAY_TRIED = True
                return _PATHWAY_ARTIFACT
            except FileNotFoundError:
                _PATHWAY_ARTIFACT = None
            else:
                if not isinstance(payload, dict):
                    raise TypeError(f"deskew pathway artifact {target} is not an object")
                raw_markets = payload.get("markets")
                if not isinstance(raw_markets, dict):
                    raise TypeError(f"deskew pathway artifact {target} has no markets")
                markets: dict[str, PathwayMix] = {}
                for cid, row in raw_markets.items():
                    if not isinstance(row, dict):
                        raise TypeError(
                            f"deskew pathway artifact {target} row {cid!r} is not an object"
                        )
                    markets[str(cid)] = PathwayMix(
                        condition_id=str(cid),
                        sample=int(row.get("sample") or 0),
                        basis=str(row.get("basis") or "unmeasured"),
                        weights=_parse_weights(row.get("weights"), f"market {cid}"),
                    )
                raw_cohorts = payload.get("cohorts") or {}
                if not isinstance(raw_cohorts, dict):
                    raise TypeError(f"deskew pathway artifact {target} cohorts not object")
                cohorts = {
                    str(name): _parse_weights(fractions, f"cohort {name}")
                    for name, fractions in raw_cohorts.items()
                }
                _PATHWAY_ARTIFACT = PathwayArtifact(
                    markets=markets,
                    cohorts=cohorts,
                    min_matched_round_trips=int(
                        payload.get("min_matched_round_trips") or 0
                    ),
                    measured_at=payload.get("measured_at"),
                    prior_strength_alpha=float(
                        payload.get("prior_strength_alpha") or 0.0
                    ),
                )
            _PATHWAY_TRIED = True
    return _PATHWAY_ARTIFACT

# ---------------------------------------------------------------------------
# Prints-only route proxy (below realized, below measured-live)
# ---------------------------------------------------------------------------

#: Fallback cap on the proxy sample entering the blend when an artifact
#: predates the header field; the fitter writes the same cap in its header.
PROXY_EFFECTIVE_SAMPLE_CAP = 20.0


@dataclass(frozen=True)
class RouteProxyCell:
    """One market's raw prints-only proxy fractions (unshrunk)."""

    weights: Mapping[str, float]
    sample: int


@dataclass(frozen=True)
class RouteProxyArtifact:
    """The fitted proxy artifact: raw per-market fractions plus the
    overlap-validation discount that sizes their effective sample."""

    markets: Mapping[str, RouteProxyCell]
    discount: float
    effective_sample_cap: float


_ROUTE_PROXY: RouteProxyArtifact | None = None
_ROUTE_PROXY_MTIME: float | None = None
_ROUTE_PROXY_TRIED = False


def load_route_proxy(
    path: str | Path = ROUTE_PROXY_ARTIFACT,
) -> RouteProxyArtifact | None:
    """The route-proxy artifact, mtime-cached; ``None`` when unusable.

    A missing or malformed artifact (including a missing/invalid validation
    discount) returns ``None`` so pricing keeps the measured-live weights
    exactly as before the proxy existed.
    """
    global _ROUTE_PROXY, _ROUTE_PROXY_MTIME, _ROUTE_PROXY_TRIED
    target = Path(path)
    try:
        mtime = target.stat().st_mtime
    except OSError:
        return None
    with _LOCK:
        if _ROUTE_PROXY_TRIED and _ROUTE_PROXY_MTIME == mtime:
            return _ROUTE_PROXY
    proxy: RouteProxyArtifact | None = None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    if isinstance(payload, dict):
        validation = payload.get("validation")
        discount_raw = validation.get("discount") if isinstance(validation, dict) else None
        try:
            discount = float(discount_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            discount = math.nan
        raw_markets = payload.get("markets")
        if (
            math.isfinite(discount)
            and 0.0 < discount <= 1.0
            and isinstance(raw_markets, dict)
        ):
            markets: dict[str, RouteProxyCell] = {}
            for cid, row in raw_markets.items():
                if not isinstance(row, dict):
                    continue
                try:
                    weights = _parse_weights(row.get("weights"), f"proxy market {cid}")
                except (TypeError, ValueError):
                    continue
                try:
                    sample = int(row.get("sample") or 0)
                except (TypeError, ValueError):
                    continue
                if sample > 0:
                    markets[str(cid)] = RouteProxyCell(weights=weights, sample=sample)
            try:
                cap = float(payload.get("effective_sample_cap") or PROXY_EFFECTIVE_SAMPLE_CAP)
            except (TypeError, ValueError):
                cap = PROXY_EFFECTIVE_SAMPLE_CAP
            if not math.isfinite(cap) or cap <= 0.0:
                cap = PROXY_EFFECTIVE_SAMPLE_CAP
            proxy = RouteProxyArtifact(
                markets=markets, discount=discount, effective_sample_cap=cap
            )
    with _LOCK:
        _ROUTE_PROXY = proxy
        _ROUTE_PROXY_MTIME = mtime
        _ROUTE_PROXY_TRIED = True
    return proxy


def blended_weights(
    mix: PathwayMix, alpha: float, proxy: RouteProxyArtifact | None
) -> tuple[dict[str, float], str]:
    """Measured-live posterior blended with proxy pseudo-counts.

    The pathways posterior already contains the cohort prior at strength
    ``alpha``; it enters as pseudo-counts of size ``sample + alpha`` so the
    prior is not shrunk twice. Proxy pseudo-counts are
    ``discount * min(proxy_sample, cap)`` with the discount derived from
    overlap validation in the proxy artifact. No proxy row (or no usable
    artifact) returns the measured weights and basis unchanged.
    """
    weights = {p: float(mix.weights.get(p, 0.0)) for p in PATHWAYS}
    if proxy is None:
        return weights, mix.basis
    cell = proxy.markets.get(str(mix.condition_id))
    if cell is None:
        return weights, mix.basis
    proxy_eff = proxy.discount * min(float(cell.sample), proxy.effective_sample_cap)
    live_mass = float(mix.sample) + max(float(alpha), 0.0)
    total = live_mass + proxy_eff
    if proxy_eff <= 0.0 or total <= 0.0:
        return weights, mix.basis
    blended = {
        p: (live_mass * weights[p] + proxy_eff * float(cell.weights.get(p, 0.0))) / total
        for p in PATHWAYS
    }
    basis = f"{mix.basis}; proxy-blend(live_n={mix.sample},proxy_eff={proxy_eff:.1f})"
    return blended, basis


def load_deskew_diagnostics(
    path: str | Path = DESKEW_CALIBRATION_ARTIFACT,
) -> DeskewDiagnostics | None:
    """Read the measured holding horizon and merge gas; ``None`` when absent."""
    global _DIAGNOSTICS, _DIAGNOSTICS_TRIED
    if _DIAGNOSTICS_TRIED:
        return _DIAGNOSTICS
    with _LOCK:
        if not _DIAGNOSTICS_TRIED:
            target = Path(path)
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except FileNotFoundError:
                _DIAGNOSTICS = None
            else:
                if not isinstance(payload, dict):
                    raise TypeError(f"deskew calibration {target} is not an object")
                diagnostics = payload.get("diagnostics")
                if not isinstance(diagnostics, dict):
                    raise TypeError(
                        f"deskew calibration {target} carries no diagnostics"
                    )
                horizon = diagnostics.get("holding_horizon_seconds")
                gas = diagnostics.get("gas_cost_usd_per_merge")
                if horizon is None or gas is None:
                    raise ValueError(
                        f"deskew calibration {target} diagnostics missing "
                        "holding_horizon_seconds or gas_cost_usd_per_merge"
                    )
                horizon_s = float(horizon)
                gas_usd = float(gas)
                if not _finite_positive(horizon_s) or gas_usd < 0.0:
                    raise ValueError(
                        f"deskew calibration {target} diagnostics out of range: "
                        f"horizon={horizon_s!r} gas={gas_usd!r}"
                    )
                _DIAGNOSTICS = DeskewDiagnostics(
                    holding_horizon_s=horizon_s,
                    gas_cost_usd_per_merge=gas_usd,
                )
            _DIAGNOSTICS_TRIED = True
    return _DIAGNOSTICS


def _maker_markout_table() -> MakerMarkout | None:
    global _MARKOUT, _MARKOUT_TRIED
    if _MARKOUT_TRIED:
        return _MARKOUT
    with _LOCK:
        if not _MARKOUT_TRIED:
            try:
                _MARKOUT = load_maker_markout()
            except Exception as exc:  # noqa: BLE001 - a missing measurement is data
                logger.warning(f"de-skew maker drift unavailable: {exc}")
                _MARKOUT = None
            _MARKOUT_TRIED = True
    return _MARKOUT


def reset_caches() -> None:
    """Drop the cached artifacts (process/test isolation)."""
    global _PATHWAY_ARTIFACT, _PATHWAY_TRIED
    global _DIAGNOSTICS, _DIAGNOSTICS_TRIED
    global _MARKOUT, _MARKOUT_TRIED
    global _REALIZED_COSTS, _REALIZED_COSTS_MTIME, _REALIZED_COSTS_TRIED
    global _ROUTE_PROXY, _ROUTE_PROXY_MTIME, _ROUTE_PROXY_TRIED
    with _LOCK:
        _PATHWAY_ARTIFACT = None
        _PATHWAY_TRIED = False
        _DIAGNOSTICS = None
        _DIAGNOSTICS_TRIED = False
        _MARKOUT = None
        _MARKOUT_TRIED = False
        _REALIZED_COSTS = None
        _REALIZED_COSTS_MTIME = None
        _REALIZED_COSTS_TRIED = False
        _ROUTE_PROXY = None
        _ROUTE_PROXY_MTIME = None
        _ROUTE_PROXY_TRIED = False


# ---------------------------------------------------------------------------
# Per-market pricing
# ---------------------------------------------------------------------------


def _invalid_market_reason(market: DeskewMarket) -> str | None:
    for name in ("mid_held", "mid_opp"):
        value = getattr(market, name)
        if not _finite_positive(value) or not 0.0 < float(value) < 1.0:
            return f"unmeasured: book {name} ({value!r})"
    for name in ("bid_held", "ask_held", "bid_opp", "ask_opp"):
        value = getattr(market, name)
        if value is None or not math.isfinite(float(value)) or not 0.0 < float(value) < 1.0:
            return f"unmeasured: book {name} ({value!r})"
    if market.ask_held < market.bid_held or market.ask_opp < market.bid_opp:
        return "unmeasured: crossed book"
    if not _finite_positive(market.quote_size):
        return f"unmeasured: quote size ({market.quote_size!r})"
    if not _finite_positive(market.mean_print_size):
        return f"unmeasured: mean print size ({market.mean_print_size!r})"
    if market.fee_rate_bps is None or not math.isfinite(float(market.fee_rate_bps)):
        return f"unmeasured: fee rate (fee_rate_bps={market.fee_rate_bps!r})"
    if market.maker_rebate_usd_per_share is None or not math.isfinite(
        float(market.maker_rebate_usd_per_share)
    ):
        return (
            "unmeasured: maker rebate "
            f"(maker_rebate_usd_per_share={market.maker_rebate_usd_per_share!r})"
        )
    if market.tau_hours is None or not _finite_positive(market.tau_hours):
        return f"unmeasured: time to resolution ({market.tau_hours!r})"
    return None


def price_market(market: DeskewMarket) -> MarketDeskew:
    """Price all four pathways for ``market`` and combine them into ``L``.

    Refuses (``loss_per_share is None`` and ``refusal_reason`` names the term)
    when the market's pathway row, the de-skew diagnostics, the maker drift
    cell, the exit calibration or any weighted pathway cost is missing.
    """
    empty_costs: dict[str, float | None] = {pathway: None for pathway in PATHWAYS}
    invalid = _invalid_market_reason(market)
    if invalid is not None:
        return MarketDeskew(
            market.condition_id, None, None, None, empty_costs, None, invalid
        )
    artifact = load_pathway_artifact()
    if artifact is None:
        return MarketDeskew(
            market.condition_id,
            None,
            None,
            None,
            empty_costs,
            None,
            "unmeasured: de-skew pathway artifact absent",
        )
    mix = artifact.markets.get(str(market.condition_id))
    if mix is None:
        return MarketDeskew(
            market.condition_id,
            None,
            None,
            None,
            empty_costs,
            None,
            f"unmeasured: no de-skew pathway row for {market.condition_id}",
        )
    # Prints-only proxy blend: below realized costs (which replace route
    # cells below) and below measured-live weights; absent/unusable proxy
    # artifact leaves the measured posterior exactly as fitted.
    eff_weights, eff_basis = blended_weights(
        mix, artifact.prior_strength_alpha, load_route_proxy()
    )
    diagnostics = load_deskew_diagnostics()
    if diagnostics is None:
        return MarketDeskew(
            market.condition_id,
            eff_basis,
            mix.sample,
            eff_weights,
            empty_costs,
            None,
            "unmeasured: de-skew calibration diagnostics absent",
        )
    markouts = _maker_markout_table()
    if markouts is None:
        return MarketDeskew(
            market.condition_id,
            eff_basis,
            mix.sample,
            eff_weights,
            empty_costs,
            None,
            "unmeasured: single-leg markout artifact absent",
        )
    adverse_drift = markouts.markout(diagnostics.holding_horizon_s, market.tick_size)
    if adverse_drift is None:
        return MarketDeskew(
            market.condition_id,
            eff_basis,
            mix.sample,
            eff_weights,
            empty_costs,
            None,
            "unmeasured: maker adverse drift at the "
            f"{diagnostics.holding_horizon_s:.1f}s holding horizon for "
            f"tick={market.tick_size:g}",
        )
    half_spread = (float(market.ask_held) - float(market.bid_held)) / 2.0
    costs: dict[str, float | None] = {
        "taker_pair": taker_pair_cost_per_share(
            mid_held=market.mid_held,
            bid_held=market.bid_held,
            mid_opp=market.mid_opp,
            ask_opp=market.ask_opp,
            fee_rate_bps=market.fee_rate_bps,
        ),
        "maker_pair": maker_pair_cost_per_share(
            adverse_drift_usd_per_share=adverse_drift,
            half_spread_usd_per_share=half_spread,
            maker_rebate_usd_per_share=market.maker_rebate_usd_per_share,
        ),
        "merge": merge_cost_per_share(
            gas_cost_usd_per_merge=diagnostics.gas_cost_usd_per_merge,
            merge_shares=max(float(market.quote_size), CLOB_MIN_ORDER_SHARES),
        ),
        "hold_to_resolution": hold_to_resolution_cost_per_share(
            calibration=load_exit_calibration(),
            mid_held=market.mid_held,
            tau_hours=market.tau_hours,
            category=market.category,
        ),
    }
    cost_tags: list[str] = []
    if costs["hold_to_resolution"] is None and _finite_positive(market.mid_held):
        # No measured hold cell (unresolved tau or calibration gap): price
        # the route at its theoretical worst case instead of vetoing the
        # market — a held leg carried to settlement loses at most its
        # purchase price if it expires worthless. Conservative by
        # construction (never understates), tagged in the basis; the exit
        # gate prices deadline risk independently.
        costs["hold_to_resolution"] = float(market.mid_held)
        cost_tags.append("hold=worstcase-bound")
    # Realized-feedback overlay: a route whose own round trips clear
    # MIN_REALIZED_N prices from cash actually paid, not the modeled
    # algebra above; every other route keeps its modeled cell. The
    # replacement is recorded in the basis so logs distinguish the two.
    realized_used: list[str] = []
    realized = load_realized_costs()
    if realized is not None:
        for route in ("maker_pair", "taker_pair", "merge"):
            cell = realized.cell_for(
                market.condition_id, market.category, route
            )
            if cell is not None:
                costs[route] = cell.cost_usd_per_share
                realized_used.append(f"{route}=realized(n={cell.n})")
    cost_basis = (
        "realized:" + ",".join(realized_used) if realized_used else None
    )
    if cost_tags:
        cost_basis = (
            f"{cost_basis}; {','.join(cost_tags)}" if cost_basis else ",".join(cost_tags)
        )
    priced_basis = (
        f"{eff_basis}; {cost_basis}" if cost_basis else eff_basis
    )
    loss, reason = expected_loss_per_share(eff_weights, costs)
    if loss is None:
        return MarketDeskew(
            market.condition_id,
            priced_basis,
            mix.sample,
            eff_weights,
            costs,
            None,
            f"{reason} for {market.condition_id}",
            cost_basis,
        )
    return MarketDeskew(
        market.condition_id,
        priced_basis,
        mix.sample,
        eff_weights,
        costs,
        loss,
        None,
        cost_basis,
    )


def deskew_loss_per_share(market: DeskewMarket) -> tuple[float | None, str | None]:
    """Convenience wrapper: ``(L, refusal_reason)`` for one market."""
    priced = price_market(market)
    return priced.loss_per_share, priced.refusal_reason


def hold_to_boundary_cents(
    *,
    avg_price: float,
    tau_hours: float | None,
    category: str | None = None,
) -> tuple[float | None, str | None]:
    """The measured hold-to-resolution cost in cents/share, or the missing term.

    Used by the shutdown flatten: the cost the exit avoids by crossing now is
    the deskew model's ``hold_to_resolution`` pathway, read from the exit
    calibration at the market's real remaining life. The reset-distance markout
    is not used.
    """
    if tau_hours is None:
        return None, "unmeasured: time to resolution"
    cost = hold_to_resolution_cost_per_share(
        calibration=load_exit_calibration(),
        mid_held=avg_price,
        tau_hours=tau_hours,
        category=category,
    )
    if cost is None:
        return None, (
            "unmeasured: hold-to-resolution markout at "
            f"tau={float(tau_hours):.3f}h (exit calibration absent or "
            "carries no measured cell)"
        )
    return cost * 100.0, None
