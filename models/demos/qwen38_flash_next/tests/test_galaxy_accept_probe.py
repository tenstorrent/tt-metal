# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where a large position loses its low bits on the way into the device accept (test_galaxy_accept_device's
chain_state: start 538235 came back 538112 + kept, 2026-11-27): one state row with positions up to 2^20, read back
after each step of accept_device's path (the row's bits, tilized, bitcast to fp32, the start masked out with a
multiply, a select, plus an add), for an int32 and a uint32 row and for one row and eight. Prints ACCEPT_PROBE
lines: the first step whose values differ from the host's.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_accept_probe.py -s | grep ACCEPT_PROBE"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.decode_pack_device import POS, STATE_WIDTH, state_rows
from models.demos.qwen38_flash_next.tt.slots import packed_host_tensor

POSITIONS = [538235, 318080, 794571, 8191, 2049, 2047, 1 << 20, (1 << 20) - 1]


def _replicated(mesh, x, dtype, layout):
    return ttnn.from_torch(
        x,
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chip0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("dtype", ["int32", "uint32", "packed"])
@pytest.mark.parametrize("rows", [1, 8])
def test_where_positions_lose_bits(mesh_device, dtype, rows):
    starts = torch.tensor(POSITIONS[:rows] if rows <= len(POSITIONS) else POSITIONS)
    state = state_rows(starts[None], torch.ones(1, len(starts), dtype=torch.bool))[0]  # [rows, STATE_WIDTH] fp32
    want = state[:, POS].double()
    bits = state.contiguous().view(torch.int32)[None, None]  # [1, 1, rows, W]
    if dtype == "packed":  # as test_galaxy_accept_device builds its state row: packed_host_tensor (uint32), to_device
        mr, mc = tuple(mesh_device.shape)
        flat = bits.reshape(1, 1, 1, rows * STATE_WIDTH).expand(mr, mc, 1, rows * STATE_WIDTH).contiguous()
        dev = ttnn.to_device(packed_host_tensor(mesh_device, flat), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dev = ttnn.reshape(dev, (1, 1, rows, STATE_WIDTH))
    else:
        tt_dtype = ttnn.int32 if dtype == "int32" else ttnn.uint32
        source = bits if dtype == "int32" else bits.to(torch.int64)
        dev = _replicated(mesh_device, source, tt_dtype, ttnn.ROW_MAJOR_LAYOUT)
    steps = {}
    steps["row_bits"] = _chip0(dev).reshape(rows, -1)[:, POS].to(torch.int64).to(torch.int32).view(torch.float32)
    tiled = ttnn.to_layout(dev, ttnn.TILE_LAYOUT)
    steps["tiled_bits"] = _chip0(tiled).reshape(rows, -1)[:, POS].to(torch.int64).to(torch.int32).view(torch.float32)
    f32 = ttnn.bitcast(tiled, ttnn.float32)
    steps["bitcast"] = _chip0(f32).reshape(rows, -1)[:, POS]
    e_pos = torch.zeros(1, 1, 1, STATE_WIDTH)
    e_pos[..., POS] = 1.0
    e_dev = _replicated(mesh_device, e_pos, ttnn.float32, ttnn.TILE_LAYOUT)
    masked = ttnn.multiply(f32, e_dev, dtype=ttnn.float32)
    steps["multiply"] = _chip0(masked).reshape(rows, -1)[:, POS]
    picked = ttnn.where(ttnn.ne(e_dev, 0.0), f32, 0.0)
    steps["where"] = _chip0(picked).reshape(rows, -1)[:, POS]
    one = _replicated(mesh_device, e_pos, ttnn.float32, ttnn.TILE_LAYOUT)
    plus = ttnn.add(masked, one, dtype=ttnn.float32)
    steps["add_one"] = _chip0(plus).reshape(rows, -1)[:, POS] - 1.0
    first_bad = None
    for name, got in steps.items():
        ok = torch.equal(got.double(), want)
        if not ok and first_bad is None:
            first_bad = name
        print(
            f"ACCEPT_PROBE dtype={dtype} rows={rows} step={name} exact={ok} "
            f"got={got.double().tolist()[:4]} want={want.tolist()[:4]}",
            flush=True,
        )
    print(f"ACCEPT_PROBE dtype={dtype} rows={rows} first_inexact_step={first_bad}", flush=True)
