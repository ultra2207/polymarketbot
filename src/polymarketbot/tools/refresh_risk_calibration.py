"""Measure the quote-gate risk calibration and publish it for startup.

Startup must not replay the tape: a multi-market portfolio builds N engines and
the fit held the run in startup for minutes. This tool is the only producer of
``data/derived/risk_calibration.json``; the measurement daemon runs it every
6 h and the engine reads the artifact (refusing when it is missing or >12 h old).

The fit itself is bounded: past ``--budget-s`` the fitter stops and, if the
coefficients are not identified, the tool exits non-zero without publishing.
"""

from __future__ import annotations

import argparse
import time

from polymarketbot.live.base import measure_risk_calibration
from polymarketbot.logs import get_logger

log = get_logger("tools.refresh_risk_calibration")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget-s", type=float, default=240.0)
    args = ap.parse_args(argv)
    started = time.time()
    try:
        calibration = measure_risk_calibration(budget_s=args.budget_s)
    except Exception as exc:  # noqa: BLE001 - the daemon records the failure
        log.error(f"risk calibration refused after {time.time() - started:.1f}s: {exc}")
        return 1
    log.info(
        f"risk calibration published in {time.time() - started:.1f}s: "
        f"c_depth={calibration.c_depth:g} z={calibration.z_score:g} "
        f"beta_vol={calibration.beta_vol:g} "
        f"streak={calibration.consecutive_fills_threshold}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
