# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Same wall-clock interval and Blaze device profiler for Flash and its donor models."""

import math
from time import perf_counter

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import _traced_times
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stage_profile import combine_tail_span
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.stream_profile import profile_chip_ids
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from tt_py_test_utils_common.moe_block_op_checks import BLOCK_OPS, PERF_RUNS, median_us


def moe_payload_sizes():
    """Flash and reference defaults, a full tile and the next larger probe."""
    return tuple(
        dict.fromkeys(
            [model_fabric_payload(m) for m in ("mistral_5_flash", "glm_5_3", "kimi_k3_1")]
            + [FlashConfig.EMB_SIZE, 4352, 4096]
        )
    )


def measure_owners(records, chips, durations):
    """Match DM and compute work to the same physical chip on one isolated replay.

    Chip arrays follow the source mesh's row-major owner order. Keep the original
    gate numbers, which use the slowest chip of each program independently.
    """
    if len(set(chips)) != 16 or len(chips) != 16:
        raise ValueError("Expected 16 different owner chips")
    by_chip = {chip: {} for chip in chips}
    for record in records:
        if not record["runtime_id"]:
            continue
        sources = [s.replace("\\", "/") for s in record["kernel_sources"]]
        matched = [name for name, tag in BLOCK_OPS.items() if any(tag in s for s in sources)]
        if not matched:
            continue
        chip = record["chip_id"]
        if chip not in by_chip or len(matched) != 1 or matched[0] in by_chip[chip]:
            hits = [
                (r["runtime_id"], r["start_timestamp"], r["end_timestamp"])
                for r in records
                if r["chip_id"] == chip and any(BLOCK_OPS[matched[0]] in src for src in r["kernel_sources"])
            ]
            raise ValueError(f"Unexpected MoE program on profiler chip {chip}: {matched} {hits}")
        by_chip[chip][matched[0]] = record

    programs = {op: [] for op in BLOCK_OPS}
    timings = {}
    head_dispatch = []
    expert_gaps = []
    for chip, ops in by_chip.items():
        if ops.keys() != BLOCK_OPS.keys():
            raise ValueError(f"Missing MoE program on profiler chip {chip}")
        last = None
        for op in BLOCK_OPS:
            record = ops[op]
            start, end, rate = record["start_timestamp"], record["end_timestamp"], record["frequency"]
            if (
                not math.isfinite(rate)
                or rate <= 0
                or start >= end
                or (last is not None and last > start)
                or not math.isclose(record["duration_ns"], (end - start) / rate)
            ):
                raise ValueError(f"Inconsistent MoE timing on chip {chip} at {op}")
            last = end
            programs[op].append(round(record["duration_ns"]))

        head, dispatch = ops["moe_head"], ops["sparse_dispatch_2d"]
        rate = (head["frequency"] + dispatch["frequency"]) / 2
        head_dispatch.append(round((dispatch["end_timestamp"] - head["start_timestamp"]) / rate))
        combine, tail = ops["routed_experts_combine"], ops["moe_tail"]
        # Keep both local gaps. The slowest tail can run on a chip that
        # reaches the TP collective well before the rest of its row.
        expert_gaps.append(
            [
                round(2 * (b["start_timestamp"] - a["end_timestamp"]) / (a["frequency"] + b["frequency"]))
                for a, b in ((dispatch, combine), (combine, tail))
            ]
        )
        # Subtract integer ticks before conversion. Clocks need not agree
        # between chips and can be recalibrated within a capture.
        rate = (combine["frequency"] + tail["frequency"]) / 2
        timings[chip] = tuple(
            n / (rate * 1e6)
            for n in (
                tail["start_timestamp"] - combine["start_timestamp"],
                tail["end_timestamp"] - tail["start_timestamp"],
                combine["end_timestamp"] - combine["start_timestamp"],
            )
        )
    if any(max(values) != round(durations[name]) for name, values in programs.items()):
        raise ValueError("Owner samples and gate timings came from different profiler records")
    return dict(
        by_owner_ns=programs,
        head_dispatch_ns=head_dispatch,
        expert_gaps_ns=expert_gaps,
        pair=combine_tail_span(timings),
    )


def measure_moe(run, mesh, *, samples_ns=None, owner_profile=None):
    """The caller has warmed both weights and programs. Time eager and trace separately."""
    ttnn.synchronize_device(mesh)
    start = perf_counter()
    for _ in range(10):
        ttnn.deallocate(run())
    ttnn.synchronize_device(mesh)
    eager_ms = (perf_counter() - start) * 1e3 / 10
    out = []
    captures = []
    times = _traced_times(run, mesh, out, on_records=captures.append if owner_profile is not None else None)
    if samples_ns is not None:
        samples_ns.update(times)
    timings = {}
    for name in BLOCK_OPS:
        samples = times[name]
        assert len(samples) == PERF_RUNS, (name, samples)
        timings[name] = median_us(samples)
    if owner_profile is not None:
        chips = profile_chip_ids(mesh)
        assert len(captures) == PERF_RUNS
        owner_profile.update(
            chips=chips,
            replays=[
                measure_owners(records, chips, {name: times[name][i] for name in BLOCK_OPS})
                for i, records in enumerate(captures)
            ],
        )
    return eager_ms, timings, sum(times["other"]) / PERF_RUNS / 1000, out[0]
