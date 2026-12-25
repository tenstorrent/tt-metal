# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Common device timing, synchronized replay and measured MoE cases on real inputs."""

import hashlib
import json
import os
from statistics import median
from time import perf_counter

import torch
from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING, acknowledge_corruptible

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, measure_host
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import dsa_row_counts
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_layout import CHECKPOINT_CONVERSIONS, PAIR_BLOCKS
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    check_dispatch_traffic,
    check_placement,
    check_routed_traffic,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import block_accuracy, budget_samples
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_moe import measure_moe
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.projection_plans import projection_plans, selected_rows
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged


def _read(mesh, t):
    return (
        ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
        .float()
        .reshape(CHUNK, 5632)
    )


def _device_samples(mesh, fn):
    # GLM-5.3 FFN gate metric. Sum each program's slowest-chip time, median of seven samples.
    samples = []
    records = []

    def run():
        ttnn.deallocate(fn())

    run()
    run()
    ttnn.synchronize_device(mesh)
    for _ in range(7):
        _, programs = profile_realtime_program_merged(mesh, run)
        assert programs
        records.append([(p["duration_ns"], list(p["kernel_sources"])) for p in programs.values()])
        samples.append(sum(p["duration_ns"] for p in programs.values()) * 1e-3)
    return samples, records


def _exact(a, b, *, name):
    torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)


def gdp_state_hash(state, layer, end):
    # Read the compact carry and history from each owner outside every timed region.
    digest = hashlib.sha256()
    for tensor in state.gdp.read(layer, 1, end):
        for shard in ttnn.get_device_tensors(tensor):
            host = ttnn.to_torch(shard).contiguous()
            assert torch.isfinite(host).all()
            digest.update(host.view(torch.uint8).numpy())
        ttnn.deallocate(tensor)
    return digest.hexdigest()


def measure_block(
    mesh,
    fn,
    block,
    expected,
    reset=None,
    *,
    start,
    payload_bytes,
    attention=None,
    packed_expected=None,
    state_hash=None,
):
    trace_args = {}
    if attention is not None:
        trace_args = dict(attach=attention.set_trace_controller, detach=lambda: attention.set_trace_controller(None))
    if reset:
        reset()
    with projection_plans() as plans, selected_rows(attention) as selected:
        before = fn()
    ttnn.synchronize_device(mesh)
    actual = _read(mesh, before)
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual)
    ttnn.deallocate(before)
    result = {"projection_plans": plans}
    if state_hash is not None:
        result["gdp_state_sha256"] = state_hash()
    if block in ("moe", "gdp"):
        result["output_sha256"] = hashlib.sha256(actual.contiguous().numpy()).hexdigest()
    if attention is not None:
        composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(0, 1))
        picks = ttnn.to_torch(selected.pop(), mesh_composer=composer).reshape(16, 160, 2048).int()
        compact = attention._full_layer_dispatches(start, None)
        counts = dsa_row_counts(
            picks.numpy(),
            start,
            dispatch_payload=payload_bytes if compact else None,
            scaled_fp8_vk=attention._dispatch_vk_only,
        )
        # Match the real ordered global top-k before compact renumbering and
        # the returned tensor. Per-link traffic alone cannot prove parity.
        # Both transfers to the host already happened outside the timed loop.
        result.update(
            kv_rows=counts,
            historical_rows_chip0=counts["historical"][0],
            topk_sha256=hashlib.sha256(picks.contiguous().numpy()).hexdigest(),
            output_sha256=hashlib.sha256(actual.contiguous().numpy()).hexdigest(),
            vk_packets=attention._dispatch_vk_only,
        )
        if start:
            assert min(counts["historical"]) > 2 * picks.shape[-1], "Collapsed DSA history"
            print("Flash history", start, "unique chip 0", counts["historical"][0], flush=True)
    if expected is not None:
        result.update(block_accuracy(actual, expected, packed_expected))

    def dsa_step():
        # Replay overwrites the result of the output projection. No state
        # or persistent buffer from this call should be overwritten.
        y = fn()
        acknowledge_corruptible(y)
        return y

    traced_step = dsa_step if attention is not None and TRACE_ALLOC_TRACKING else fn

    # Same host gate method as K3.1 KDA and the sparse MLA cases. Keep every sample.
    clock = hold_full_cpu_clock()
    try:
        untraced, traced, replay_pcc = measure_host(
            mesh, traced_step, check_output=None if reset else _exact, **trace_args
        )
        result.update(eager_ms=untraced, traced_ms=traced, replay_pcc=replay_pcc)
        with TracedStep(mesh, traced_step, **trace_args) as trace:
            trace.capture()
            trace.replay()
            samples = []
            for _ in range(15):
                start = perf_counter()
                trace.replay()
                samples.append((perf_counter() - start) * 1e3)
            result.update(replay_ms=samples)
            if reset:
                # KDA's clock advances one slot. Compare the same incoming
                # carry separately, keeping initialization outside timing.
                reset()
                trace.replay()
            _exact(actual, _read(mesh, trace.output), name="last replay against original eager output")
        if state_hash is not None:
            assert state_hash() == result["gdp_state_sha256"], "GDP carry or convolution history changed on replay"
        if block == "moe":
            result["moe_perf_barrier"] = os.getenv("MOE_PERF_BARRIER", "1") == "1"
            result["op_samples_ns"] = {}
            result["owner_profile"] = {}
            _, times, other, y = measure_moe(
                fn, mesh, samples_ns=result["op_samples_ns"], owner_profile=result["owner_profile"]
            )
            result.update(op_us=times, other_us=other)
            _exact(actual, _read(mesh, y), name="MoE barrier replay")
            ttnn.deallocate(y)
        else:
            result["device_us"], result["records"] = _device_samples(mesh, fn)
    finally:
        clock.restore()
    return result, actual


def put_block_input(mesh, x):
    assert x.shape == (CHUNK, 5632)
    return ttnn.from_torch(
        x.bfloat16().reshape(1, 1, CHUNK, 5632),
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
    )


def record_block(r, results, failures):
    """Keep a complete row for every measured case, including misses."""
    start = r["start"]
    r["limits_us"] = {k: [meas, limit] for k, meas, limit in budget_samples(r)}
    results.append(r)
    print("Flash block " + json.dumps(r, allow_nan=False), flush=True)
    if "packed_pcc" in r and not (r["packed_pcc"] >= 0.99 and r["packed_nrmse"] <= 0.10):
        failures.append((start, "BFP4_B parity", r["packed_pcc"], r["packed_nrmse"]))
    if "pcc" in r and not (r["pcc"] >= 0.99 and r["nrmse"] <= 0.10):
        failures.append((start, r["pcc"], r["nrmse"]))


def measure_moe_case(
    mesh,
    feed_forward,
    layer,
    start,
    source,
    payload,
    shortcut,
    shared,
    router,
    expected,
    packed,
    *,
    conversion="plain",
    correction=None,
    routed_digest=None,
    calibration=None,
):
    """Measure one full F1 MoE from the same activations, in isolation or during stage loading."""
    residual_count = feed_forward.options.up_residual_experts
    a = put_block_input(mesh, shortcut)
    b = put_block_input(mesh, shared)
    try:
        r, actual = measure_block(
            mesh,
            lambda: feed_forward(a, b),
            "moe",
            expected,
            start=start,
            payload_bytes=payload,
            packed_expected=packed,
        )
    finally:
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    r.update(
        layer=layer,
        block="moe",
        start=start,
        tokens=CHUNK,
        source=source,
        trace_median_ms=median(r["replay_ms"]),
        fabric_payload_bytes=payload,
    )
    moe = feed_forward._block(CHUNK, 1)
    if calibration is not None:
        r["calibration_sha256"] = calibration
    if conversion != "plain":
        r["routed_conversion"] = CHECKPOINT_CONVERSIONS[conversion]
    if routed_digest is not None:
        r["routed_sha256"] = routed_digest
    picks, weight_bits = check_placement(moe.last_head, return_weights=True)
    logical_ids = feed_forward.checkpoint_ids[picks]
    layout = feed_forward._routed_layout(moe)
    assert layout["pin_two_experts"] == feed_forward.options.pin_two_experts
    assert layout["up_residual_experts"] == residual_count
    counts = torch.bincount(picks.flatten(), minlength=512).reshape(16, 32)
    if correction is not None:
        slots = feed_forward.checkpoint_ids.view(16, 32)
        assert set(slots[:, :residual_count].flatten().tolist()) == correction.delta.keys()
        r["up_residual_experts"] = residual_count
        correction_blocks = layout["up_residual_k_blocks"]
        assert correction_blocks == getattr(correction, "k_blocks", 6)
        r["up_residual_k_blocks"] = correction_blocks
        r["extra_weight_bytes_per_chip"] = residual_count * correction_blocks * 256 * 7168 // 1024 * 576
        r["corrected_experts"] = slots[:, :residual_count].tolist()
        corrected = counts[:, :residual_count]
        r["corrected_active_per_chip"] = (corrected > 0).sum(1).tolist()
        r["corrected_tiles_per_chip"] = ((corrected + 31) // 32).sum(1).tolist()
    if conversion in PAIR_BLOCKS:
        r["down_residual_k_blocks"] = layout["down_residual_k_blocks"]
        r["down_h_buffers"] = layout["down_h_buffers"]
        assert r["down_h_buffers"] in (3, 4)
        r["extra_weight_bytes_per_chip"] += 32 * layout["down_residual_k_blocks"] * 8 * 64 * 1536 // 1024 * 576
        assert correction.check_traffic(layout) == 32 * 2 * 6193152 + r["extra_weight_bytes_per_chip"]
    elif not feed_forward.options.routed_bf8:
        check_routed_traffic(layout)
    r.update(
        moe_head_gather=moe.gather_shared_input,
        pin_two_experts=layout["pin_two_experts"],
        balanced_experts=feed_forward.balance_experts,
        remapped_slots=feed_forward.dims.router.remap_experts,
        logical_topk_sha256=hashlib.sha256(logical_ids.contiguous().numpy()).hexdigest(),
        router_weights_sha256=hashlib.sha256(weight_bits.contiguous().numpy()).hexdigest(),
        dispatch_traffic=check_dispatch_traffic(moe.last_head, picks),
        topk_sha256=hashlib.sha256(picks.contiguous().numpy()).hexdigest(),
        combine_landing=feed_forward.options.combine_landing or "default",
        routed_weight_format="bfloat8_b" if feed_forward.options.routed_bf8 else "bfloat4_b",
        down_ksplit=layout["down_ksplit"],
        down_workers=layout["down_core_count"],
        matched=int((router.gather(1, logical_ids) > 0).sum()),
        picks=picks.numel(),
        active=int((counts > 0).sum()),
        max_active=int((counts > 0).sum(1).max()),
        max_load=int(counts.sum(1).max()),
        tiles=int(((counts + 31) // 32).sum()),
        active_per_chip=(counts > 0).sum(1).tolist(),
        assignments_per_chip=counts.sum(1).tolist(),
        tiles_per_chip=((counts + 31) // 32).sum(1).tolist(),
    )
    if folder := os.getenv("M5_CAPTURE_MOE_ROUTES"):
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_observation import capture

        capture(folder, r, logical_ids, weight_bits, actual)
    return r
