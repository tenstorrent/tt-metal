# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batch-one acceptance on a two-link Blackhole 4×4 line × ring stage.

All limits are in microseconds. These are performance objectives. The device FFN
clock, synchronized trace clock and MoE per-program clock are distinct.
"""

import json
import math
from pathlib import Path
from statistics import median

from models.demos.deepseek_v3_d_p.tests.measure.accuracy import nrmse, pcc
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH, FlashStage
from tt_py_test_utils_common.moe_block_op_checks import assert_no_perf_failures, perf_failure

# The GLM FFN clock measures seven program sums. The line × ring donor's
# 357 us scaled for 2 H I @ HiFi4 vs 3 H I @ HiFi2 gives 800 us, just
# above 726 us + 10% on either tray half.
DENSE_DEVICE_US = 800

# Compare like starts. K3.1 gates KDA at 1600, with prior state in the slot.
# For sparse attention require populated history using the donor input generator.
# At 512k the ring uses BFP8_B index keys and dispatches selected scaled FP8 KV.
# The last full aligned chunk ends at 1,047,040. The last 1,536 tokens
# take a separate eager path. Keep the clocks for these two cases separate.
LAST_FULL_START = (DEPTH // CHUNK - 1) * CHUNK
# Round up the worst assigned-stage trace with roughly 10% margin. Allow
# another 2.25 ms to stream the extra index rows from 512k to the last chunk.
TRACE_US = {
    "gdp": {0: 1320, 1600: 1360},
    "dsa": {0: 1300, 51200: 1950, 512000: 4950, LAST_FULL_START: 7200},
    # MoE has no growing KV input. The same ceiling applies to any complete chunk.
    "moe": {0: 2650},
}

# The saturated 32-expert chip must read 396.36 MB at BFP4_B. 2.05 ms
# requires 193 GB/s of useful weights. Include the deliberately skewed case.
MOE_US = {
    "moe_head": 350,
    "sparse_dispatch_2d": 110,
    "routed_experts_combine": 2050,
    "moe_tail": 120,
}


def block_accuracy(actual, expected, packed_expected=None):
    """Score one device result against checkpoint and stored weights outside the timed region."""
    actual, expected = actual.flatten(), expected.flatten()
    result = dict(accuracy_precision="fp64", pcc=float(pcc(expected, actual)), nrmse=float(nrmse(expected, actual)))
    if packed_expected is not None:
        packed = packed_expected.flatten()
        # Least-squares error after fitting a single gain and bias to the full output.
        # This is a diagnostic for this fixed output. It never feeds back into the gate.
        ref = expected.double()
        variance, mean = float(ref.var(correction=0)), float(ref.mean())
        energy = variance + mean * mean
        residual = variance * max(0.0, 1.0 - result["pcc"] ** 2)
        result.update(
            best_affine_nrmse=math.sqrt(residual / energy) if energy else 0.0,
            packed_pcc=float(pcc(packed, actual)),
            packed_nrmse=float(nrmse(packed, actual)),
            conversion_nrmse=float(nrmse(expected, packed)),
        )
    return result


def moe_fixture_starts(start=0, chunks=1):
    """Each fixture is a separate, complete B1 call at a real prompt offset."""
    if (
        type(start) is not int
        or type(chunks) is not int
        or chunks < 1
        or start < 0
        or start % CHUNK
        or start + chunks * CHUNK > DEPTH
    ):
        raise ValueError("Expected complete aligned MoE chunks within the logical context")
    return range(start, start + chunks * CHUNK, CHUNK)


def moe_replay_groups(inputs, starts, golden, extra):
    """Reuse a single packed layer for separate prompts, each with its own source records."""
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE

    if not isinstance(extra, list):
        raise ValueError("Expected a list of additional MoE replays")
    groups = []
    used = set()

    def add(folder, offsets, replay):
        if used.intersection(offsets):
            raise ValueError("Duplicate MoE offset in one collection of block results")
        manifest = json.loads((Path(replay) / "manifest.json").read_text())
        if manifest["profile"] != ORIGINAL_PROFILE or manifest["chunk_size"] != CHUNK:
            raise ValueError("Expected an original full-chunk MoE replay")
        if offsets[-1] + CHUNK > len(manifest["tokens"]):
            raise ValueError("MoE fixture outside the recorded prompt")
        groups.append((Path(folder), offsets, manifest))
        used.update(offsets)

    add(inputs, starts, golden)
    for row in extra:
        offsets = moe_fixture_starts(row["start"], row.get("chunks", 1))
        add(row["inputs"], offsets, row["golden"])
    return groups


def block_cases(cfg, rank):
    """Each mixer and each active feed-forward block on its assigned pipeline stage."""
    layout = FlashStage.build(cfg, rank, forward_chunks=1, users=16).layout
    for i in layout.layers:
        yield ("dsa" if i in layout.dsa else "gdp"), i
        kind = cfg["ffn_layer_types"][i]
        if kind != "none":
            yield {"dense": "ffn", "moe": "moe"}[kind], i


def _median_finite(values, expected):
    if len(values) != expected or not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError(f"Expected {expected} positive finite samples")
    return median(values)


def budget_samples(result):
    """Give each benchmark its native statistic and a one-sided ceiling."""
    block = result["block"]
    if block == "ffn":
        yield "device", _median_finite(result["device_us"], 7), DENSE_DEVICE_US
        return
    start = result["start"]
    if block == "moe":
        moe_fixture_starts(start)
    limit = TRACE_US[block][0 if block == "moe" else start]
    yield "trace", _median_finite(result["replay_ms"], 15) * 1000, limit
    if block == "moe":
        for name, limit in MOE_US.items():
            value = result["op_us"][name]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid duration for {name}")
            yield name, value, limit


def check_budgets(results):
    # Report every overrun before failing. A faster implementation may pass.
    failures = []
    for result in results:
        label = f"Flash F1 L{result['layer']} {result['block']} prior={result['start']}"
        for name, value, limit in budget_samples(result):
            failures.append(perf_failure(f"{label} {name}", value, limit, margin=0, slack_us=0))
    assert_no_perf_failures(failures)
