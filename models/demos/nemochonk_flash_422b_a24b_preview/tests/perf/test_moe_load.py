# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Separate active weight volume and routing skew on a 4x4 Flash stage."""

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import linear_regression, median

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import routed_owner_cost
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    check_dispatch_traffic,
    check_placement,
    check_routed_traffic,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_block import measure_block
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler

# Rotate each set through each measurement position once.
WEIGHT_SWEEP = (16, 28, 20, 32, 24)


def weight_sweep():
    for trial in range(len(WEIGHT_SWEEP)):
        yield from ((trial, n) for n in WEIGHT_SWEEP[trial:] + WEIGHT_SWEEP[:trial])


def weight_response(measurements):
    """Estimate incremental time per expert at fixed per-chip load and padded tile count."""
    expected = set(weight_sweep())
    if len(measurements) != len(expected) or {(m["trial"], m["active_per_chip"]) for m in measurements} != expected:
        raise ValueError("Incomplete active expert sweep")
    if any(m["peak"] != 1600 or m["peak_tiles"] != 64 for m in measurements):
        raise ValueError("Expected balanced routing and 64 row tiles")
    active = sorted(WEIGHT_SWEEP)
    combine = []
    for count in active:
        samples = [m["op_us"]["routed_experts_combine"] for m in measurements if m["active_per_chip"] == count]
        if not all(math.isfinite(t) and t > 0 for t in samples):
            raise ValueError("Invalid routed timing")
        combine.append(median(samples))
    slope, intercept = linear_regression(active, combine)
    expert_bytes = routed_owner_cost(16, 1600, 64)["weight_bytes"] // 16
    return dict(
        active_per_chip=active,
        combine_us=combine,
        us_per_expert=slope,
        max_residual_us=max(abs(t - (intercept + slope * n)) for n, t in zip(active, combine, strict=True)),
        # Includes all per-expert overhead. This is not a DRAM counter.
        incremental_weight_gbs=expert_bytes / (slope * 1000) if slope > 0 else None,
    )


def fixed_routes(active, peak, *, owner=9):
    """Select ten distinct experts on each row and give one chip exactly peak assignments."""
    if not 0 <= owner < 16 or not 4 <= active <= 32 or not 1600 <= peak <= min(active, 10) * CHUNK:
        raise ValueError("Invalid routed workload")
    # Rotate through physical expert IDs, spreading the rest over the other 15 chips.
    rows = torch.arange(CHUNK)
    before = rows * peak // CHUNK
    width = ((rows + 1) * peak // CHUNK - before)[:, None]
    slot = torch.arange(10)[None, :]
    other = rows[:, None] * 10 - before[:, None] + slot - width

    def local(ordinal):
        # Use 25 cycles of 64 assignments. Each expert gets 2, 3 or 4
        # positions per cycle, so 50, 75 or 100 rows round to exactly
        # 2, 3 or 4 tiles. The 16 and 32 cases retain their original IDs.
        if peak == 1600 and 16 <= active <= 32:
            ordinal = ordinal % 64
        return ordinal % active

    high = local(slot + before[:, None]) + owner * 32
    low = ((other % 15 + 1 + owner) % 16) * 32 + local(other // 15)
    ids = torch.where(slot < width, high, low)
    counts = torch.bincount(ids.flatten(), minlength=512).reshape(16, 32)
    if (counts > 0).sum() != active * 16 or counts[owner].sum() != peak or not (ids.sort().values.diff() > 0).all():
        raise ValueError("Requested active set cannot be realized")
    return ids


def fixed_expert_skew(active, hot):
    """Keep every destination, 1,600 assignments and 64 row tiles per chip. Vary only local expert counts."""
    peaks = {(16, 1): (1540,), (16, 2): (1000, 545), (32, 1): (1025,), (32, 2): (641, 385)}
    if (active, hot) not in peaks:
        raise ValueError("Expected 16 or 32 experts with one or two long runs")
    # Each chip is selected at most once per token. Reassign the 1,600
    # arrivals on each chip without changing the ten chips on any token.
    destinations = fixed_routes(active, 1600) // 32
    order = destinations.flatten().argsort(stable=True)
    counts = peaks[active, hot]
    rows, extra = divmod(1600 - sum(counts), active - hot)
    lengths = [*counts, *(rows + int(i < extra) for i in range(active - hot))]
    local = torch.arange(active).repeat_interleave(torch.tensor(lengths))
    # A coprime stride spreads each long run across the chunk.
    slots = torch.empty_like(order)
    slots[order] = local[torch.arange(1600) * 101 % 1600].repeat(16)
    return 32 * destinations + slots.reshape_as(destinations)


def planner_routes(count, *, last):
    """One expert just below, at or above the helper threshold, or on every token."""
    if not 1023 <= count <= CHUNK:
        raise ValueError("Expected a hot expert near the split or up to one full chunk")
    owner, expert = (15, 31) if last else (0, 0)
    picks = fixed_routes(32, CHUNK, owner=owner)
    assert torch.all(picks[:, 0] // 32 == owner)
    # Use opposite halves of the source list. The first/last local expert
    # also exercises the first and last possible packed expert index.
    position = torch.arange(CHUNK)
    if last:
        position = position.flip(0)
    other = (expert + 1 + position % 31) % 32
    picks[:, 0] = owner * 32 + torch.where(position < count, expert, other)
    return picks


def measure_fixed_routes(mesh, layer, x, shared, payload, expected):
    """Profile one complete B1 chunk, then verify the table and physical route words."""
    measured, _ = measure_block(mesh, lambda: layer(x, shared), "moe", None, start=0, payload_bytes=payload)
    head = layer._block(CHUNK).last_head
    picks = check_placement(head)
    assert torch.equal(picks.sort().values, expected.sort().values)
    measured["dispatch_traffic"] = check_dispatch_traffic(head, picks)
    measured["topk_sha256"] = hashlib.sha256(picks.contiguous().numpy()).hexdigest()
    return measured


@stage_mesh(trace_region_size=128 << 20)
@pytest.mark.timeout(900)
@pytest.mark.parametrize("study", ["weights", "pin_two", "planner"])
def test_routed_load(mesh_device, device_params, study):
    """A routing diagnostic. Keep shared and routed matrices from the checkpoint."""
    mesh = mesh_device
    require_high_power("MoE load sweep")
    require_realtime_profiler("MoE load sweep")
    rank = int(os.environ.get("M5_RANK", "0"))
    idx = (7, 41)[rank]
    root = Path(os.environ["M5_CHECKPOINT"])
    values, _ = load_inputs(Path(os.environ["M5_BLOCK_INPUTS"]), root, idx)
    ref = NemoChonkReference({"paths.hf": str(root), "reference.weight_dtype": "bfloat16"}, layers=[idx])

    def put(x):
        return ttnn.from_torch(
            x.bfloat16().reshape(1, 1, CHUNK, 5632),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
        )

    try:
        stage = FlashStage.build(ref.cfg, rank, forward_chunks=1, users=16)

        def make_layer(pin_two):
            op = FlashMoE(mesh, idx, ref.w[idx], combine_landing=stage.combine_landing, pin_two_experts=pin_two)
            folder = op.adapter.weight_cache_path(tuple(mesh.shape))
            if folder is not None:
                op.cache = claim_routed_cache(folder, ref.ckpt, mesh.arch())
            # The identity router selects exactly the ten positive coordinates
            # of the synthetic shortcut. Exclude it from checkpoint accuracy.
            op.host_sd["gate_weights"] = {"weight": torch.eye(512, 5632), "e_score_correction_bias": torch.zeros(512)}
            layout = op._routed_layout(op._block(CHUNK))
            check_routed_traffic(layout)
            assert layout["pin_two_experts"] is pin_two
            return op

        layer = make_layer(study == "planner")
        shared = put(values["ffn_norm"])

        def run(op, expected):
            rows = values["shortcut"].clone()
            rows[:, :512].zero_()
            rows.scatter_(1, expected, 4.0)
            x = put(rows)
            payload = device_params["fabric_router_config"].max_packet_payload_size_bytes
            try:
                return measure_fixed_routes(mesh, op, x, shared, payload, expected)
            finally:
                ttnn.deallocate(x)

        if study == "planner":
            for last in (False, True):
                for count in (1023, 1024, 1025, CHUNK):
                    measured = run(layer, planner_routes(count, last=last))
                    fields = {k: measured[k] for k in ("topk_sha256", "output_sha256", "dispatch_traffic", "op_us")}
                    print("Flash planner " + json.dumps(dict(last=last, count=count, **fields), allow_nan=False))
            return

        balanced_owners = fixed_routes(16, 1600).sort().values // 32

        def measure(active, peak, *, hot=0, op=layer):
            expected = fixed_expert_skew(active, hot) if hot else fixed_routes(active, peak)
            measured = run(op, expected)
            counts = torch.bincount(expected.flatten(), minlength=512).reshape(16, 32)
            tiles = int(((counts + 31) // 32).sum(1).max())
            if peak == 1600:
                assert torch.all((counts > 0).sum(1) == active)
                assert torch.all(counts.sum(1) == 1600)
                assert torch.all(((counts + 31) // 32).sum(1) == 64)
                assert torch.equal(expected.sort().values // 32, balanced_owners)
            return dict(
                layer=idx,
                pin_two_experts=op.options.pin_two_experts,
                long_runs=hot,
                topk_sha256=measured["topk_sha256"],
                output_sha256=measured["output_sha256"],
                active_per_chip=active,
                peak=peak,
                peak_tiles=tiles,
                trace_median_ms=median(measured["replay_ms"]),
                op_us=measured["op_us"],
                op_samples_ns=measured["op_samples_ns"],
                owner_profile=measured["owner_profile"],
                dispatch_traffic=measured["dispatch_traffic"],
                bounds=routed_owner_cost(active, peak, tiles),
            )

        if study == "pin_two":
            paired = make_layer(True)
            for active in (16, 32):
                for hot in (0, 1, 2):
                    samples = [measure(active, 1600, hot=hot, op=op) for op in (layer, paired)]
                    for name in ("topk_sha256", "output_sha256", "dispatch_traffic"):
                        assert samples[0][name] == samples[1][name], name
                    print("Flash pin comparison " + json.dumps(samples, allow_nan=False))
            return

        balanced = []
        for trial, active in weight_sweep():
            data = dict(measure(active, 1600), trial=trial)
            balanced.append(data)
            print("Flash fixed tiles " + json.dumps(data, allow_nan=False))
            if trial == 0 and active in (16, 32):
                print("Flash controlled MoE " + json.dumps(data, allow_nan=False))
        print("Flash weight response " + json.dumps(dict(layer=idx, **weight_response(balanced)), allow_nan=False))
        for active in (16, 32):
            for peak in (3331, 5120, 6400, 8166):
                print("Flash controlled MoE " + json.dumps(measure(active, peak), allow_nan=False))
    finally:
        release_blocks(mesh)
        ref.ckpt.close()
