# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Checking measured metrics against a `perf_spec`, and proposing a new one from a run."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

from .spec import Bounds

# A new time.* bound sits this far above the measured value when --generate_baseline proposes it.
TIME_HEADROOM = 1.05

PASS, FAIL, REPORT_FAIL, MISSING, UNBOUNDED = "pass", "fail", "report_fail", "missing", "unbounded"


@dataclass
class MetricResult:
    name: str
    side: str  # "test", "reference" or "comparison"
    value: float | None
    status: str
    low: float | None = None
    high: float | None = None
    baseline: float | None = None
    gate: str | None = None
    unit: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if out["value"] is not None and not math.isfinite(out["value"]):
            out["value"] = str(out["value"])  # JSON has no NaN or inf
        return {k: v for k, v in out.items() if v is not None or k in ("value", "low", "high")}


def check(values: dict[str, float], perf_spec: dict[str, Bounds], *, side: str) -> list[MetricResult]:
    """One result per bounded metric, then one `unbounded` result per measured metric without bounds."""
    results = []
    for name, bounds in perf_spec.items():
        low, high, gate = bounds.get("low"), bounds.get("high"), bounds.get("gate", "hard")
        value = values.get(name)
        if value is None:
            status = MISSING
        else:
            # NaN (e.g. PCC of a constant output) fails; +inf (PSNR of identical clips) passes a low bound.
            ok = not math.isnan(value) and (low is None or value >= low) and (high is None or value <= high)
            status = PASS if ok else (FAIL if gate == "hard" else REPORT_FAIL)
        results.append(
            MetricResult(
                name=name,
                side=side,
                value=value,
                status=status,
                low=low,
                high=high,
                baseline=bounds.get("baseline"),
                gate=gate,
                unit=bounds.get("unit"),
                note=bounds.get("note"),
            )
        )
    for name in sorted(set(values) - set(perf_spec)):
        results.append(MetricResult(name=name, side=side, value=values[name], status=UNBOUNDED))
    return results


def verdict(results: list[MetricResult]) -> str:
    """`fail` if a hard bound failed or a bounded metric is missing, else `pass`."""
    return "fail" if any(r.status in (FAIL, MISSING) for r in results) else "pass"


def propose(perf_spec: dict[str, Bounds], values: dict[str, float]) -> dict[str, Bounds]:
    """A proposed `perf_spec` for --generate_baseline.

    Every measured metric gets `baseline` set to its value. Existing `low` and `high` stay. A new
    `time.*` metric gets `high` at TIME_HEADROOM times its value; any other new metric gets a baseline
    only, and a person sets its bounds.
    """
    proposed = copy.deepcopy(perf_spec)
    for name, value in sorted(values.items()):
        if value is None or not math.isfinite(value):
            continue
        entry = proposed.setdefault(name, {})
        is_new = name not in perf_spec
        entry["baseline"] = round(value, 6)
        if is_new and name.startswith("time.") and not name.startswith("time.speedup"):
            entry["high"] = round(value * TIME_HEADROOM, 6)
            entry.setdefault("unit", "s" if name.endswith("_s") else None)
            if entry["unit"] is None:
                del entry["unit"]
    return proposed
