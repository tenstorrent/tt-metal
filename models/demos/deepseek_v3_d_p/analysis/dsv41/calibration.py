# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the six ordered Frozen probes with partial DJ service. See calibration.md."""

import json
import math
import sys
from statistics import median_high

from models.demos.deepseek_v3_d_p.analysis.dsv41.probes import positions
from models.demos.deepseek_v3_d_p.analysis.dsv41.scaling import scaling


def _wall(record: dict, key: str, count: int, model: float) -> dict:
    runs = record[key + "_runs"]
    if len(runs) != count or not all(math.isfinite(t) and t > 0 for t in runs) or median_high(runs) != record[key]:
        raise ValueError(f"Invalid {key} samples at {record['label']}")
    return dict(
        measured_ms=record[key], gap_ms=record[key] - model, gap_range_ms=[min(runs) - model, max(runs) - model]
    )


def reconcile(records: list[dict]) -> list[dict]:
    """Report measured minus model in ms. Reject stale model snapshots and mismatched positions."""
    results = []
    probes = (p for p in positions() if p["tokens"] == 5120)
    for p, record in zip(probes, records, strict=True):
        if any(record[k] != p[k] for k in ("chunk_index", "prefix", "end", "label")):
            raise ValueError(f"Expected Frozen probe {p['label']}")
        if not all(record[k] == 1 for k in ("chunk_wall_settled", "chunk_wall_cache_hits_only", "chunk_wall_clean")):
            raise ValueError(f"Unclean isolated timing at {p['label']}")
        dj = next(row for row in scaling(p["tokens"], p["prefix"]) if row["tp"] is None and row["cut"] is None)
        model = sum(dj["cluster"]["stage_ms"])
        if dj["unsupported"] or round(model, 4) != record["modeled_dj_partial_ms"]:
            raise ValueError(f"Check DJ model revision at {p['label']}")
        result = dict(p, partial_ms=model, isolated=_wall(record, "chunk_wall_ms", 10, model), device=None, served=None)
        result["modeled_cohort_ms"] = dj["cluster"]["cohort_ms"]
        if p["prefix"]:
            device = record["steady_device_ms"]
            if not math.isfinite(device) or device <= 0 or record["steady_device_new_programs"]:
                raise ValueError(f"Invalid device timing at {p['label']}")
            result["device"] = dict(measured_ms=device, gap_ms=device - model)
            result["served"] = _wall(record, "serving_wall_ms", 5, model)
        results.append(result)
    return results


if __name__ == "__main__":
    print(json.dumps(reconcile(json.load(sys.stdin)), indent=2, allow_nan=False))
