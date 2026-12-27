# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_step with the slice-order state (the recurrence on the SFPU, state in DST) against gdn_step with the tile state
(the FPU recurrence) and the host oracle on the same inputs, then both forms' traced µs per call."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_sfpu_rows as sr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
CALLS, REPLAYS = 32, 5
PLAIN = {k: v for k, v in DEVICE_PARAMS.items() if not k.startswith("fabric") and k != "reliability_mode"}


def _die0(tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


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
def test_gdn_step_slice_state_matches_tile_state(mesh_device):
    rng = torch.Generator().manual_seed(71)
    owned = []

    def own(tensor):
        owned.append(tensor)
        return tensor

    def bf16(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    try:
        h_taps = [bf16(1, 1, 1, DIES * gs.QKV_WIDTH) for _ in range(4)]
        h_dt = torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2
        h_na = -torch.rand(1, 1, 1, DIES * gs.HEADS, generator=rng)
        h_norm = (1.0 + torch.randn(1, 1, 1, gs.HEAD_DIM, generator=rng) * 0.1).to(torch.bfloat16)
        h_state = torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05
        h_slots = [bf16(1, 1, 1, DIES * gs.QKV_WIDTH) for _ in range(4)]
        h_proj = bf16(1, 1, 1, DIES * gs.PROJECTION_WIDTH)

        taps = [own(upload(mesh_device, t, ttnn.bfloat16, shard_dim=3)) for t in h_taps]
        dt = own(upload(mesh_device, h_dt, ttnn.float32, shard_dim=3))
        na = own(upload(mesh_device, h_na, ttnn.float32, shard_dim=3))
        constants = own(gs.constant_tiles(mesh_device, dt, na))
        norm = own(upload(mesh_device, h_norm, ttnn.bfloat16))
        slots = [own(upload(mesh_device, t, ttnn.bfloat16, shard_dim=3)) for t in h_slots]
        projected = own(upload(mesh_device, h_proj, ttnn.bfloat16, shard_dim=3, memory_config=ttnn.L1_MEMORY_CONFIG))
        tile_state = own(upload(mesh_device, h_state, ttnn.float32, shard_dim=1))
        per_die = [sr.to_sfpu_layout(h_state[:, d * gs.HEADS : (d + 1) * gs.HEADS]) for d in range(DIES)]
        h_slice = torch.cat(per_die, dim=1).reshape(1, 1, DIES * sr.STATE_ROWS, sr.PAGE_WORDS)
        slice_state = own(upload(mesh_device, h_slice, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, shard_dim=2))
        out_tile = own(fp.allocate((1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))
        out_slice = own(fp.allocate((1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))

        gs.run(projected, slots[:3], slots[3], taps, constants, norm, tile_state, out_tile, split=gs.SPLIT)
        gs.run(projected, slots[:3], slots[3], taps, constants, norm, slice_state, out_slice, split=gs.SPLIT)
        o_tile = _die0(out_tile).float().reshape(-1)[: gs.VALUE_WIDTH]
        o_slice = _die0(out_slice).float().reshape(-1)[: gs.VALUE_WIDTH]
        s_tile = _die0(tile_state).float().reshape(gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM)
        s_slice = sr.from_sfpu_layout(_die0(slice_state).float().reshape(sr.STATE_ROWS, sr.PAGE_WORDS))

        hd = slice(0, gs.HEADS)
        new_state, gated, *_ = gs.reference_step(
            h_proj[0, 0, :, : gs.PROJECTION_WIDTH],
            [t[0, 0, :, : gs.QKV_WIDTH] for t in h_slots[:3]],
            [t[0, 0, 0, : gs.QKV_WIDTH] for t in h_taps],
            h_dt[0, 0, 0, hd].float(),
            h_na[0, 0, 0, hd].float(),
            h_norm[0, 0, 0],
            h_state[:, hd].float(),
        )
        ref_o = gated.float().reshape(-1)
        ref_s = new_state.float().reshape(gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM)

        def rel(a, b):
            return (a - b).abs().max().item() / max(b.abs().max().item(), 1e-30)

        errs = {
            "o_slice_vs_tile": rel(o_slice, o_tile),
            "state_slice_vs_tile": rel(s_slice, s_tile),
            "o_tile_vs_ref": rel(o_tile, ref_o),
            "o_slice_vs_ref": rel(o_slice, ref_o),
            "state_tile_vs_ref": rel(s_tile, ref_s),
            "state_slice_vs_ref": rel(s_slice, ref_s),
        }
        print("RESULT gdn_step_slice " + " ".join(f"{k}={v:.3e}" for k, v in errs.items()))
        bad = (~torch.isfinite(o_slice)).nonzero().reshape(-1)
        if bad.numel():
            print(f"RESULT gdn_step_slice nonfinite={bad.numel()} first={bad[:16].tolist()}")
        close = ((o_slice - ref_o).abs() <= 0.05 * ref_o.abs().max()).float()
        print(
            f"RESULT gdn_step_slice cols_close={int(close.sum())}/{close.numel()} per_block_close="
            f"{[int(close[b * 32:(b + 1) * 32].sum()) for b in range(8)]}"
        )
        print(f"RESULT gdn_step_slice o_slice[0:8]={o_slice[:8].tolist()} ref[0:8]={ref_o[:8].tolist()}")
        assert errs["state_slice_vs_ref"] <= max(2 * errs["state_tile_vs_ref"], 1e-4)
        assert errs["o_slice_vs_ref"] <= max(2 * errs["o_tile_vs_ref"], 2e-2)

        tile_us = _traced_us(
            mesh_device,
            lambda: gs.run(projected, slots[:3], slots[3], taps, constants, norm, tile_state, out_tile, split=gs.SPLIT),
        )
        slice_us = _traced_us(
            mesh_device,
            lambda: gs.run(
                projected, slots[:3], slots[3], taps, constants, norm, slice_state, out_slice, split=gs.SPLIT
            ),
        )
        print(f"RESULT gdn_step_slice_cost tile_us_per_call={tile_us:.2f} slice_us_per_call={slice_us:.2f}")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
