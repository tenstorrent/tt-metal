# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare B1 checkpoints with the clocks and limits of the Blaze 4x4 tests.

Use these for diagnosis. The shared cases have synthetic weights, different
geometry or a different mesh topology. They cannot certify a Flash checkpoint.
"""

import math
from collections import defaultdict
from statistics import median

from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN
from models.demos.deepseek_v3_d_p.tests.measure.stage_targets import (
    DSA_STAGE_MS,
    FFN_RING_RING_4X4_CEILING_US,
    KDA_STAGE_MS,
    LONG_CACHE_TOKENS,
    MOE_PERF_MARGIN,
    MOE_STAGE_BANDS,
    MOE_STAGE_MS,
    MOE_STAGE_US,
    WARM_CACHE_TOKENS,
)
from tt_py_test_utils_common.moe_block_op_checks import BLOCK_OPS, SLACK_US

# IDs refer to the shared synthetic block cases. The GLM host and line × ring
# device gates use different meshes, so include both GLM program baselines.
_MOE_CASES = (
    ("mistral_5_flash", "line_ring", "mistral_5_flash-4x4-2560"),
    ("mistral_large_4", "line_ring", "mistral_large_4_stage-4x4-2560"),
    ("glm_5_3", "line_ring", "glm53-4x4-2560"),
    ("kimi_k3_1", "ring_ring", "kimi_k3_1-xy4-2560"),
    ("glm_5_3", "ring_ring", "glm53-xy4-2560"),
)


def _target(model, topology, us, margin=0, *, band=True, slack=0):
    return dict(
        model=model,
        topology=topology,
        target_us=us,
        lower_us=us * (1 - margin) if band else None,
        upper_us=us * (1 + margin) + slack,
    )


def _targets(block, start, metric):
    if metric == "device_sum":
        yield _target("glm_5_3", "ring_ring", FFN_RING_RING_4X4_CEILING_US, band=False)
    elif metric in BLOCK_OPS:
        op = list(BLOCK_OPS).index(metric)
        for model, mesh, case in _MOE_CASES:
            us = MOE_STAGE_US[case][op]
            if case in MOE_STAGE_BANDS:
                yield _target(model, mesh, us, MOE_STAGE_BANDS[case][op])
            else:
                yield _target(model, mesh, us, MOE_PERF_MARGIN, band=False, slack=SLACK_US)
    elif metric in ("traced", "untraced"):
        i = int(metric == "traced")
        if block == "dsa" and start in (WARM_CACHE_TOKENS, LONG_CACHE_TOKENS):
            for model in ("kimi_k3_1", "glm_5_3", "mistral_large_4"):
                ms = DSA_STAGE_MS[model][i + (2 if start == LONG_CACHE_TOKENS else 0)]
                yield _target(model, "line_ring", ms * 1000, MARGIN[metric])
        elif block == "gdp" and start == 1600:
            yield _target("kimi_k3_1", "line_ring", KDA_STAGE_MS["SP4xTP4", metric] * 1000, MARGIN[metric])
        elif block == "moe":
            for model, mesh, case in _MOE_CASES:
                if case in MOE_STAGE_MS:
                    yield _target(model, mesh, MOE_STAGE_MS[case][i] * 1000, MARGIN[metric])


def _compare(layers, targets):
    for ref in targets:
        lower, upper = ref["lower_us"], ref["upper_us"]
        ref["over"] = sorted(layer for layer, t in layers.items() if t > upper)
        ref["below"] = sorted(layer for layer, t in layers.items() if lower is not None and t < lower)
    return dict(
        layers=len(layers),
        median_us=median(layers.values()),
        min_us=min(layers.values()),
        max_us=max(layers.values()),
        references=targets,
    )


def reference_timings(rows):
    """Read validated Flash rows. Compare first replay, eager minimum and device statistics separately."""
    groups = defaultdict(dict)
    clocks, barriers = set(), set()
    for row in rows:
        block, start, layer = row["block"], row["start"], row["layer"]
        if block == "ffn":
            groups[block, start, "device_sum"][layer] = median(row["device_us"])
            continue
        clocks.add(("traced_ms" in row, "eager_ms" in row))
        if "traced_ms" in row:
            for key, count, metric in (("traced_ms", 1, "traced"), ("eager_ms", 10, "untraced")):
                times = row.get(key)
                if (
                    not isinstance(times, list)
                    or len(times) != count
                    or not all(math.isfinite(t) and t > 0 for t in times)
                ):
                    raise ValueError(f"Expected {count} positive {key} samples for {block} L{layer} at {start}")
                groups[block, start, metric][layer] = 1000 * min(times)
        if block == "moe":
            # Do not compare an unsynchronized profile with the donor's
            # barrier run. Preserve the missing marker on historical logs.
            barrier = row.get("moe_perf_barrier")
            if barrier is not None and type(barrier) is not bool:
                raise ValueError("Invalid MoE profiling barrier flag")
            barriers.add(barrier)
            if barrier is False:
                continue
            for name in BLOCK_OPS:
                groups[block, start, name][layer] = row["op_us"][name]
    if len(clocks) > 1 or (False, True) in clocks:
        raise ValueError("Inconsistent host timing clocks across Flash blocks")
    if len(barriers) > 1:
        raise ValueError("Inconsistent MoE profiling barriers across Flash blocks")
    results = []
    for (block, start, metric), layers in sorted(groups.items()):
        targets = list(_targets(block, start, metric))
        if targets:
            results.append(dict(block=block, start=start, metric=metric, **_compare(layers, targets)))
    return dict(moe_perf_barrier=next(iter(barriers), None), comparisons=results)
