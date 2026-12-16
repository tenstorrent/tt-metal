# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare localized Theseus observations. Pipe a JSON array of {frozen, previous, current} rows
through this script. Each run supplies the fields of Observation, with a nested Probe.
Use null for an absent run or samples. Identities are supplied by the producer, not inferred
from filenames. Keep source logs for the exact command, active path and execution conditions.
"""

import json
import math
import sys
from dataclasses import asdict, dataclass, fields
from statistics import median_high

FROZEN = "554541d6bae57a0be62285da67cbe1f60aa4275f"


@dataclass(frozen=True)
class Probe:
    """Absolute token interval [start, stop). Include host, layout and cache state in configuration."""

    checkpoint: str
    prompt: str
    input_id: str  # actual replay inputs or history recipe, independent of the prompt
    golden: str
    configuration: str
    start: int
    stop: int
    boundary: str  # e.g. L2.mlp_out or synchronized adapter with acks
    metric: str  # including units
    kind: str  # measured or modeled

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.type is str:
                value = getattr(self, field.name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing {field.name}")
        if type(self.start) is not int or type(self.stop) is not int or not 0 <= self.start < self.stop:
            raise ValueError("Invalid token window")
        if self.kind not in ("measured", "modeled"):
            raise ValueError(f"Unknown evidence kind {self.kind}")


@dataclass(frozen=True)
class Observation:
    revision: str
    source: str
    probe: Probe
    samples: list[float] | None

    def value(self) -> float | None:
        """Frozen chunk wall uses sorted sample six of ten, serving wall three of five."""
        if not all(isinstance(s, str) and s.strip() for s in (self.revision, self.source)):
            raise ValueError("Expected revision and source")
        if self.samples is None:
            return None
        count = 1
        if self.probe.kind == "measured":
            count = {"chunk_wall_ms": 10, "serving_wall_ms": 5}.get(self.probe.metric, 1)
        if not isinstance(self.samples, list) or len(self.samples) != count:
            raise ValueError(f"{self.probe.metric} requires {count} samples")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in self.samples):
            raise ValueError("Expected finite samples")
        if self.probe.metric.endswith("_ms") and min(self.samples) < 0:
            raise ValueError("Expected nonnegative durations")
        return median_high(self.samples)


def compare(*, frozen: Observation | None, previous: Observation | None, current: Observation | None) -> dict:
    """Return signed current minus baseline deltas in the original units, retaining raw provenance."""
    if frozen is not None and frozen.revision != FROZEN:
        raise ValueError("Wrong Frozen revision")
    runs = dict(frozen=frozen, previous=previous, current=current)
    probe = next((run.probe for run in runs.values() if run is not None), None)
    if probe is None:
        raise ValueError("Missing probe")
    values = {}
    for role, run in runs.items():
        if run is not None and run.probe != probe:
            mismatch = [f.name for f in fields(probe) if getattr(run.probe, f.name) != getattr(probe, f.name)]
            raise ValueError(f"{role} mismatched {mismatch}")
        values[role] = run.value() if run is not None else None

    def delta(role: str) -> float | None:
        if values["current"] is None or values[role] is None:
            return None
        return values["current"] - values[role]

    return {
        "runs": {role: asdict(run) if run else None for role, run in runs.items()},
        "values": values,
        "missing": [role for role, value in values.items() if value is None],
        "incremental": delta("previous"),
        "cumulative": delta("frozen"),
    }


if __name__ == "__main__":
    results = []
    for row in json.load(sys.stdin):
        for run in row.values():
            if run is not None:
                run["probe"] = Probe(**run["probe"])
        results.append(compare(**{role: Observation(**run) if run is not None else None for role, run in row.items()}))
    json.dump(results, sys.stdout, indent=2, allow_nan=False)
