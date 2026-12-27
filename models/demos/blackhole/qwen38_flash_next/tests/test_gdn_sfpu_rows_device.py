# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_sfpu_rows: the slice-order layout round trip (host), the SFPU recurrence (each loop variant) against a float64
reference at R = 1..5 and 8 rows, and per variant its traced cost per call at R = 1..5 (µs per call, slope per extra
row) plus the SFPU row loop alone (repeat probe: cycles per state element at the nominal 1.35 GHz)."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_sfpu_rows as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

device_test = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)
CALLS, REPLAYS = 32, 5
# single-die programs: no fabric (no ethernet cores involved, so a neighbour's fabric state cannot stall the open)
PLAIN = {k: v for k, v in DEVICE_PARAMS.items() if not k.startswith("fabric") and k != "reliability_mode"}
NOMINAL_MHZ = 1350
PROBE_REPEATS = (1, 9)


def test_slice_order_round_trip():
    order = gs.slice_order()
    assert sorted(order.reshape(-1).tolist()) == list(range(gs.SLICE_WORDS))
    # key row i is SFPU vector i: DST rows 4 (i // 2) + rho, column 2 e + i % 2 hold column 8 rho + e
    for i in (0, 1, 2, 77, 127):
        for rho in range(4):
            for e in range(8):
                assert order[i, 8 * rho + e] == 16 * (4 * (i // 2) + rho) + 2 * e + i % 2
    state = torch.randn(2, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM)
    flat = gs.to_sfpu_layout(state)
    assert flat.shape == (2, gs.STATE_ROWS, gs.PAGE_WORDS)
    assert torch.equal(gs.from_sfpu_layout(flat), state)
    # slice (h, b) is pages 4 (4 h + b) .. + 4
    h, b = 7, 2
    page0 = 4 * (4 * h + b)
    words = flat[0, page0 : page0 + 4].reshape(-1)
    assert words[int(order[5, 9])] == state[0, h, 5, 32 * b + 9]


def _inputs(rng, rows):
    state = torch.randn(gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05
    keys = torch.randn(rows, gs.KEY_HEADS, gs.HEAD_DIM, generator=rng)
    keys = (keys / keys.norm(dim=-1, keepdim=True)).reshape(rows, -1).to(torch.bfloat16)
    queries = torch.randn(rows, gs.KEY_HEADS, gs.HEAD_DIM, generator=rng)
    queries = (queries / queries.norm(dim=-1, keepdim=True)).reshape(rows, -1).to(torch.bfloat16)
    values = (torch.randn(rows, gs.HEADS * gs.HEAD_DIM, generator=rng) * 0.2).to(torch.bfloat16)
    beta = torch.sigmoid(torch.randn(rows, gs.HEADS, generator=rng))
    decay = torch.exp(-torch.nn.functional.softplus(torch.randn(rows, gs.HEADS, generator=rng)))
    return state, keys, queries, values, beta, decay


def _pad_rows(x, width):
    tile = torch.zeros(1, 1, 32, width, dtype=x.dtype)
    tile[0, 0, : x.shape[0]] = x
    return tile


def _upload_all(mesh_device, state, keys, queries, values, beta, decay):
    return (
        upload(
            mesh_device,
            gs.to_sfpu_layout(state).reshape(1, 1, gs.STATE_ROWS, gs.PAGE_WORDS),
            ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        ),
        upload(mesh_device, _pad_rows(keys, gs.KEY_HEADS * gs.HEAD_DIM), ttnn.bfloat16),
        upload(mesh_device, _pad_rows(queries, gs.KEY_HEADS * gs.HEAD_DIM), ttnn.bfloat16),
        upload(mesh_device, _pad_rows(values, gs.HEADS * gs.HEAD_DIM), ttnn.bfloat16),
        upload(mesh_device, gs.gate_tile(beta, decay), ttnn.float32),
    )


def _outputs(mesh_device):
    state_out = fp.allocate((1, 1, gs.STATE_ROWS, gs.PAGE_WORDS), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh_device)
    out = fp.allocate((1, 1, 32, gs.HEADS * gs.HEAD_DIM), ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
    return state_out, out


@device_test
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [PLAIN], indirect=True)
@pytest.mark.parametrize("variant", gs.VARIANTS)
def test_gdn_sfpu_rows_matches_reference(mesh_device, variant):
    rng = torch.Generator().manual_seed(61)
    worst = 0.0
    for rows in (1, 2, 3, 4, 5, 8):
        state, keys, queries, values, beta, decay = _inputs(rng, rows)
        inputs = _upload_all(mesh_device, state, keys, queries, values, beta, decay)
        state_out, out = _outputs(mesh_device)
        gs.run(*inputs, state_out, out, rows=rows, variant=variant)
        o = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).reshape(32, -1).to(torch.float64)
        new_state = gs.from_sfpu_layout(ttnn.to_torch(ttnn.get_device_tensors(state_out)[0]).reshape(gs.STATE_ROWS, -1))
        ref_o, ref_state = gs.reference(state, keys, queries, values, beta, decay, rows)
        o_err = (o[:rows] - ref_o).abs().max().item() / ref_o.abs().max().item()
        s_err = (new_state.to(torch.float64) - ref_state).abs().max().item() / ref_state.abs().max().item()
        pad = o[rows:].abs().max().item() if rows < 32 else 0.0
        print(
            f"RESULT gdn_sfpu_rows variant={variant} rows={rows} o_rel_err={o_err:.3e} state_rel_err={s_err:.3e} pad_max={pad:.1e}"
        )
        worst = max(worst, o_err, s_err)
        assert pad == 0.0
        for t in (*inputs, state_out, out):
            ttnn.deallocate(t)
    print(f"RESULT gdn_sfpu_rows variant={variant} worst_rel_err={worst:.3e}")
    assert worst < 1e-4


def _traced_us(mesh_device, step) -> float:
    step()
    ttnn.synchronize_device(mesh_device)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        for _ in range(CALLS):
            step()
    finally:
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        times = []
        for _ in range(REPLAYS):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - t0) * 1e6 / CALLS)
        return statistics.median(times)
    finally:
        ttnn.release_trace(mesh_device, trace)


@device_test
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**PLAIN, "trace_region_size": 8_000_000}], indirect=True)
@pytest.mark.parametrize("variant", gs.VARIANTS)
def test_gdn_sfpu_rows_cost_per_row(mesh_device, variant):
    rng = torch.Generator().manual_seed(62)
    state, keys, queries, values, beta, decay = _inputs(rng, 8)
    inputs = _upload_all(mesh_device, state, keys, queries, values, beta, decay)
    state_out, out = _outputs(mesh_device)
    costs, probe = {}, {}
    try:
        for rows in range(1, 6):
            costs[rows] = _traced_us(mesh_device, lambda: gs.run(*inputs, state_out, out, rows=rows, variant=variant))
            print(f"RESULT gdn_sfpu_rows_cost variant={variant} rows={rows} us_per_call={costs[rows]:.2f}")
        for repeat in PROBE_REPEATS:
            probe[repeat] = _traced_us(
                mesh_device, lambda: gs.run(*inputs, state_out, out, rows=1, variant=variant, repeat=repeat)
            )
    finally:
        for t in (*inputs, state_out, out):
            ttnn.deallocate(t)
    xs = list(costs)
    mx, my = statistics.mean(xs), statistics.mean(costs.values())
    slope = sum((x - mx) * (costs[x] - my) for x in xs) / sum((x - mx) ** 2 for x in xs)
    # one row = 128 state vectors through both loops: cycles per state element (both loops) and per loop element
    loop_us = (probe[PROBE_REPEATS[1]] - probe[PROBE_REPEATS[0]]) / (PROBE_REPEATS[1] - PROBE_REPEATS[0])
    print(
        f"RESULT gdn_sfpu_rows_cost variant={variant} us_per_extra_row={slope:.2f} intercept_us={my - slope * mx:.2f} "
        f"row_loop_us={loop_us:.3f} cycles_per_state_row={loop_us * NOMINAL_MHZ / 128:.1f} "
        f"slope_cycles_per_state_row={slope * NOMINAL_MHZ / 128:.1f}"
    )


@device_test
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [PLAIN], indirect=True)
def test_board_sanity(mesh_device):
    """A stock eltwise op on the same mesh: separates a board left hung by an earlier job from a kernel fault."""

    host = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32) / 1024
    tensor = upload(mesh_device, host, ttnn.bfloat16)
    got = ttnn.to_torch(ttnn.get_device_tensors(ttnn.add(tensor, tensor))[0]).float()
    assert torch.allclose(got, (2 * host).to(torch.bfloat16).float())
    print("RESULT board_sanity ok")
