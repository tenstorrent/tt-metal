# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Read RA.1_rows_wd4.json on stdin. Print role totals in device ms per packed chunk."""

import json
import sys
from math import isfinite

from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import Work
from models.demos.deepseek_v3_d_p.analysis.dsv41.reference import reference, stage_ns

ROLES = {
    "window": [0],
    "window+Engram": [1],
    "source": [2, 8],
    "source+Engram": [14],
    "reader": [i for i in range(3, 20) if i not in (8, 14)],
    "KV": [20],
}
# Match stable calls by name, disambiguating projections by profiled operands.
MATCH = {
    "moe_head": "moe_head",
    "sparse_dispatch_2d": "sparse_dispatch_2d",
    "routed_experts_combine": "routed_experts_combine",
    "moe_tail": "moe_tail",
    "sparse_sdpa": "sdpa",
    "ring_indexer_score": "ring_indexer_score",
}
PROJECTIONS = {
    "5120x1792": "q_a",
    "163840x256": "q_b",
    "131072x256": "o_a",
    "8192x5120": "o_b",
    "5120x1024": "compress",
    "5120x512": "compress",
    "512x128": "key_projection",
    "1280x4096": "index_q",
    "5120x32": "index_weight",
}
OLD = {"block_keys", "block_max_bf16", "block_gather", "topk_large_indices"}


def match(rows: list, prefix: int) -> tuple[list[tuple[str, str, Work, float]], dict[str, list[float]]]:
    """Pair WD.4 rows with reference calls and retain other, retired and full model ms by role."""
    layers = reference(2048, prefix, lanes=4)
    outside = {"embedding": layers[0].pop("embedding")}
    groups = {role: {f"L{i}": layers[i] for i in indices} for role, indices in ROLES.items()}
    groups["outside"] = {"embed": outside, "prologue": {}, "end": {}}
    owners = {label: role for role, group in groups.items() for label in group}
    direct = set(MATCH.values()) | set(PROJECTIONS.values())
    expected = {
        (label, key) for group in groups.values() for label, layer in group.items() for key in direct & layer.keys()
    }
    matched = []
    totals = {role: [0.0, 0.0, stage_ns(list(group.values())) / 1e6] for role, group in groups.items()}
    for label, section, op, shape, count, ms, cores in rows:
        name = op.split(".")[-1]
        key = MATCH.get(name)
        if name in ("linear", "grouped_matmul"):
            key = PROJECTIONS[shape.split(" · ")[1].split()[0]]
        bucket = totals[owners[label]]
        if key:
            if count != 1:
                raise ValueError(f"unexpected multiplicity for {label} {name}")
            if (label, key) not in expected or not isfinite(ms) or ms <= 0:
                raise ValueError(f"unexpected or invalid WD.4 row {label} {key}: {ms}")
            expected.remove((label, key))
            role = owners[label]
            matched.append((role, key, groups[role][label][key], ms))
        elif prefix == 1024000 and name in OLD:
            bucket[1] += ms
        else:
            bucket[0] += ms
    if expected:
        raise ValueError(f"missing WD.4 rows {expected}")
    return matched, totals


def reconcile(records: dict) -> None:
    for prefix in (131072, 1024000):
        rows = records[f"4x2k|steady|{prefix}"]
        print(prefix, len(rows), "rows", sum(row[4] for row in rows), "calls")
        print("role matched_ms matched_model_ms delta_ms other_ms retired_ms full_model_ms")
        matched, totals = match(rows, prefix)
        for role, (other, retired, full) in totals.items():
            measured = sum(ms for owner, _, _, ms in matched if role == owner)
            model = sum(work.bounds().ideal_ns for owner, _, work, _ in matched if role == owner) / 1e6
            values = measured, model, measured - model, other, retired, full
            print(role, *(f"{value:.3f}" for value in values))


if __name__ == "__main__":
    reconcile(json.load(sys.stdin))
