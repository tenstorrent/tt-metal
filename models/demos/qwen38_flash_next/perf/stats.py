# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Repetition statistics and the noise-floor rule shared by bench.py and compare.py.

Every metric is measured once per repetition. Its summary is the median over the repetitions and the spread
(max - min) / median. The spread is the metric's noise floor: a change is an improvement (or a regression) only
if the medians differ by more than the larger of the two runs' noise floors.
"""

import math
import statistics

# Metrics where a smaller value is better; every other metric is better when larger.
LOWER_IS_BETTER = {"ttft_ms", "decode_ms_per_step", "prefill_ms", "decode_total_s"}


def summarize(values):
    values = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    median = statistics.median(values)
    lo, hi = min(values), max(values)
    return {
        "median": median,
        "min": lo,
        "max": hi,
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
        # Relative spread: the noise floor of this metric for this configuration.
        "spread_pct": 100.0 * (hi - lo) / median if median else float("nan"),
    }


def compare(metric, baseline, candidate):
    """baseline / candidate: summarize() results. -> {"delta_pct", "noise_floor_pct", "verdict"}, where the delta
    is positive when the candidate is better and the verdict is "better", "worse", "within noise", or "no noise
    floor" when either run has fewer than two repetitions."""
    if not baseline or not candidate or not baseline["median"]:
        return None
    change = 100.0 * (candidate["median"] - baseline["median"]) / baseline["median"]
    gain = -change if metric in LOWER_IS_BETTER else change
    floor = max(baseline["spread_pct"], candidate["spread_pct"])
    if min(baseline["n"], candidate["n"]) < 2 or not math.isfinite(floor):
        # One repetition has no spread: there is no noise floor to judge the change against.
        return {"delta_pct": gain, "noise_floor_pct": None, "verdict": "no noise floor"}
    if abs(gain) <= floor:
        verdict = "within noise"
    else:
        verdict = "better" if gain > 0 else "worse"
    return {"delta_pct": gain, "noise_floor_pct": floor, "verdict": verdict}
