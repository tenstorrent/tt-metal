# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Common device timing, synchronized replay and measured MoE cases on real inputs."""

import hashlib
import json
import os
from statistics import median

import torch
from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING, acknowledge_corruptible

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import device_samples_us, measure_host
from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import _traced_times
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.compare_replays import within_tolerance
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import dsa_row_counts
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
    check_dispatch_traffic,
    check_placement,
    check_routed_traffic,
    expert_counts,
    owner_loads,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import block_accuracy, budget_samples
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.projection_plans import projection_plans, selected_rows
from models.demos.nemochonk_flash_422b_a24b_preview.tt.routed_weights import ROUTED_CONVERSION
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from tt_py_test_utils_common.measure.trace import time_traced
from tt_py_test_utils_common.moe_block_op_checks import BLOCK_OPS, PERF_RUNS, median_us
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock


def tensor_digest(t):
    return hashlib.sha256(t.contiguous().numpy()).hexdigest()


def _read(mesh, t, width):
    return (
        ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
        .float()
        .reshape(width * CHUNK, 5632)
    )


def _exact(a, b, *, name):
    torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)


def gdp_state_hash(state, layer, end):
    # Read the compact carry and history from each owner outside every timed region.
    digest = hashlib.sha256()
    for tensor in state.gdp.read(layer, 1, end, end)[:2]:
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
    width=1,
):
    if width != 1 and (width != 4 or block != "moe"):
        raise ValueError("Packed block timing supports only F4 MoE")
    trace_args = {}
    if attention is not None:
        trace_args = dict(attach=attention.set_trace_controller, detach=lambda: attention.set_trace_controller(None))
    if reset:
        reset()
    with projection_plans() as plans, selected_rows(attention) as selected:
        before = fn()
    ttnn.synchronize_device(mesh)
    actual = _read(mesh, before, width)
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual)
    ttnn.deallocate(before)
    result = dict(
        block=block, start=start, tokens=width * CHUNK, fabric_payload_bytes=payload_bytes, projection_plans=plans
    )
    if state_hash is not None:
        result["gdp_state_sha256"] = state_hash()
    if block in ("moe", "gdp"):
        result["output_sha256"] = tensor_digest(actual)
    if attention is not None:
        composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(0, 1))
        picks = ttnn.to_torch(selected.pop(), mesh_composer=composer).reshape(16, 160, 2048).int()
        compact = attention._full_layer_dispatches(start, None)
        vk_only = attention._sparse_kv_gather_buffer.shape[-1] == 528
        counts = dsa_row_counts(
            picks.numpy(),
            start,
            dispatch_payload=payload_bytes if compact else None,
            scaled_fp8_vk=vk_only,
        )
        # Match the real ordered global top-k before compact renumbering and
        # the returned tensor. Per-link traffic alone cannot prove parity.
        # Both transfers to the host already happened outside the timed loop.
        result.update(
            kv_transfer="dispatch" if compact else "overlap",
            scratch_rows=attention._sparse_kv_gather_buffer.shape[2],
            kv_rows=counts,
            historical_rows_chip0=counts["historical"][0],
            topk_sha256=tensor_digest(picks),
            output_sha256=tensor_digest(actual),
            vk_packets=vk_only,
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

    def measure_replays(trace):
        # Keep the first replay for the K3.1 clock. Measure the steady-state median on the same capture.
        trace.replay()
        result["replay_ms"] = [time_traced(trace)[0] for _ in range(15)]
        result["trace_median_ms"] = median(result["replay_ms"])
        if reset:
            # Resume the GDP slot from the original incoming carry outside timing.
            reset()
            trace.replay()
        _exact(actual, _read(mesh, trace.output, width), name="last replay against original eager output")

    clock = hold_full_cpu_clock()
    try:
        untraced, traced, replay_pcc = measure_host(
            mesh, traced_step, check_output=None if reset else _exact, after_replay=measure_replays, **trace_args
        )
        result.update(eager_ms=untraced, traced_ms=traced, replay_pcc=replay_pcc)
        if state_hash is not None:
            assert state_hash() == result["gdp_state_sha256"], "GDP carry or convolution history changed on replay"
        if block == "moe":
            result["moe_perf_barrier"] = os.getenv("MOE_PERF_BARRIER", "1") == "1"
            outputs = []
            times = _traced_times(fn, mesh, outputs, report_span=True)
            assert all(len(times[name]) == PERF_RUNS for name in BLOCK_OPS)
            result["moe_span_us"] = [ns / 1000 for ns in times["moe_span"]]
            result["op_us"] = {name: median_us(times[name]) for name in BLOCK_OPS}
            result["other_us"] = sum(times["other"]) / PERF_RUNS / 1000
            _exact(actual, _read(mesh, outputs[0], width), name="MoE barrier replay")
            ttnn.deallocate(outputs[0])
        else:
            result["device_us"] = device_samples_us(mesh, fn)
    finally:
        clock.restore()
    return result, actual


def put_block_input(mesh, x, *, width=1):
    assert width in (1, 4) and x.shape == (width * CHUNK, 5632)
    return chunk_to_device(mesh, x.bfloat16().reshape(1, 1, width * CHUNK, 5632), [2, 3])


def moe_inputs(root, layer, groups):
    for folder, starts, manifest in groups:
        for start in starts:
            values, source = load_inputs(folder, root, layer, start)
            if manifest is not None and manifest["records"][f"{start}-L{layer}"] != source:
                raise ValueError("MoE fixture does not match the original replay inputs")
            yield start, values, source


def record_block(r, results, failures):
    """Keep a complete row for every measured case, including misses."""
    start = r["start"]
    r["limits_us"] = {k: [meas, limit] for k, meas, limit in budget_samples(r)}
    results.append(r)
    print("Flash block " + json.dumps(r, allow_nan=False), flush=True)
    if "packed_pcc" in r and not within_tolerance(r["packed_pcc"], r["packed_nrmse"]):
        failures.append((start, "BFP4_B parity", r["packed_pcc"], r["packed_nrmse"]))
    if "pcc" in r and not within_tolerance(r["pcc"], r["nrmse"]):
        failures.append((start, r["pcc"], r["nrmse"]))


def measure_moe_case(mesh, feed_forward, layer, start, source, payload, values, *, packed=None):
    """Measure one full F1 MoE from the same activations, in isolation or during stage loading."""
    a = put_block_input(mesh, values["shortcut"])
    b = put_block_input(mesh, values["ffn_norm"])
    try:
        r, _ = measure_block(
            mesh,
            lambda: feed_forward(a, b),
            "moe",
            values["shared_out"] + values["routed_out"],
            start=start,
            payload_bytes=payload,
            packed_expected=packed,
        )
    finally:
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    r.update(layer=layer, source=source)
    moe = feed_forward._block(CHUNK, 1)
    r["routed_conversion"] = ROUTED_CONVERSION
    picks, weight_bits = check_placement(moe.last_head, return_weights=True)
    logical_ids = feed_forward.checkpoint_ids[picks]
    layout = feed_forward._routed_layout(moe)
    assert moe.dtypes.routed_weights == ttnn.bfloat4_b
    counts = expert_counts(picks)
    check_routed_traffic(layout)
    r.update(
        remapped_slots=feed_forward.dims.router.remap_experts,
        logical_topk_sha256=tensor_digest(logical_ids),
        router_weights_sha256=tensor_digest(weight_bits),
        dispatch_traffic=check_dispatch_traffic(moe.last_head, picks),
        topk_sha256=tensor_digest(picks),
        combine_landing=feed_forward.options.combine_landing or "default",
        routed_weight_format="bfloat4_b",
        down_ksplit=layout["down_ksplit"],
        down_workers=layout["down_core_count"],
        matched=int((values["router"].gather(1, logical_ids) > 0).sum()),
        picks=picks.numel(),
        **owner_loads(counts),
    )
    return r
