# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""gdn_step with the row-only SFPU ops (QWEN38_GDN_STEP_ROW_SFPU, default on) against the whole-tile ops on the same
inputs: gated output, new state and the newest ring slot bitwise equal on every chip, for one lane in the slice forms
(one and three DST sections, the model's state) and one, two and five lanes in the tile form; then both forms' traced
µs per call for one lane."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
CALLS, REPLAYS = 32, 5
PLAIN = {k: v for k, v in DEVICE_PARAMS.items() if not k.startswith("fabric") and k != "reliability_mode"}
CASES = [(1, "slice"), (1, "slice3"), (1, "tile"), (2, "tile"), (5, "tile")]


def _dies(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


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


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**PLAIN, "trace_region_size": 8_000_000}], indirect=True)
@pytest.mark.parametrize("rows, form", CASES, ids=[f"rows{r}-{f}" for r, f in CASES])
@pytest.mark.parametrize("seed", [5, 61])
def test_gdn_step_row_sfpu_bitwise(mesh_device, monkeypatch, rows, form, seed):
    monkeypatch.setenv("QWEN38_GDN_SLICE_SECTIONS", "3" if form == "slice3" else "1")
    rng = torch.Generator().manual_seed(seed)
    owned = []

    def own(tensor):
        owned.append(tensor)
        return tensor

    def bf16(*shape, scale=1.0):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    try:
        taps = [
            own(upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH, scale=0.5), ttnn.bfloat16, shard_dim=3))
            for _ in range(4)
        ]
        dt = own(
            upload(mesh_device, torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2, ttnn.float32, shard_dim=3)
        )
        na = own(upload(mesh_device, -torch.rand(1, 1, 1, DIES * gs.HEADS, generator=rng), ttnn.float32, shard_dim=3))
        constants = own(gs.constant_tiles(mesh_device, dt, na))
        h_norm = (1.0 + torch.randn(1, 1, 1, gs.HEAD_DIM, generator=rng) * 0.1).to(torch.bfloat16)
        norm = own(upload(mesh_device, h_norm, ttnn.bfloat16))
        h_slots = [bf16(1, 1, rows, DIES * gs.QKV_WIDTH, scale=2.0) for _ in range(4)]
        h_proj = bf16(1, 1, rows, DIES * gs.PROJECTION_WIDTH, scale=2.0)
        if form.startswith("slice"):
            h_state = torch.randn(rows, 1, DIES * gs.SLICE_ROWS, gs.SLICE_WORDS, generator=rng) * 0.05
            state_args = dict(layout=ttnn.ROW_MAJOR_LAYOUT, shard_dim=2)
            split = gs.SPLIT
        else:
            h_state = torch.randn(rows, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05
            state_args = dict(shard_dim=1)
            split = None
        projected = own(upload(mesh_device, h_proj, ttnn.bfloat16, shard_dim=3, memory_config=ttnn.L1_MEMORY_CONFIG))
        older = [own(upload(mesh_device, t, ttnn.bfloat16, shard_dim=3)) for t in h_slots[:3]]

        def arm(knob):
            monkeypatch.setenv(gs.ROW_SFPU_ENV, knob)
            newest = own(upload(mesh_device, h_slots[3], ttnn.bfloat16, shard_dim=3))
            state = own(upload(mesh_device, h_state, ttnn.float32, **state_args))
            out = own(fp.allocate((1, 1, rows, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))
            gs.run(projected, older, newest, taps, constants, norm, state, out, split=split)
            ttnn.synchronize_device(mesh_device)
            return {"out": _dies(out), "state": _dies(state), "newest": _dies(newest)}, (newest, state, out)

        whole, _ = arm("0")
        row, row_io = arm("1")
        for name in ("out", "state", "newest"):
            for die, (a, b) in enumerate(zip(whole[name], row[name])):
                assert a.dtype == b.dtype and torch.equal(
                    a, b
                ), f"rows {rows} {form} seed {seed}: {name} differs on die {die}"
        finite = all(torch.isfinite(t.float()).all() for t in row["out"])
        print(f"RESULT gdn_step_row_sfpu rows={rows} form={form} seed={seed} bitwise=1 out_finite={int(finite)}")

        if rows == 1 and seed == 5 and form in ("slice", "slice3"):
            costs = {}
            for knob in ("0", "1", "0", "1"):
                monkeypatch.setenv(gs.ROW_SFPU_ENV, knob)
                newest, state, out = row_io
                costs.setdefault(knob, []).append(
                    _traced_us(
                        mesh_device,
                        lambda: gs.run(projected, older, newest, taps, constants, norm, state, out, split=split),
                    )
                )
            print(
                f"RESULT gdn_step_row_sfpu_cost form={form} whole_us={[round(x, 2) for x in costs['0']]} "
                f"row_us={[round(x, 2) for x in costs['1']]}"
            )
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
