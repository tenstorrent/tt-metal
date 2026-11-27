# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The position pack built on device (tt/decode_pack_device.py) against the host's (decode_fields + DecodePack.host),
bit for bit on every chip, on the Galaxy (8, 4), and its traced time. The model is the 4-layer random stack of
test_galaxy_slots (its decode pack and QSA indexer are the real model's). Prints DECODE_PACK_DEVICE lines.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_decode_pack_device.py -s | grep DECODE_PACK_DEVICE"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import time_traced
from models.demos.qwen38_flash_next.tt.decode_pack_device import (
    PackLayout,
    TtnnOps,
    build_pack_device,
    state_row_ints,
    state_rows,
)
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.slots import packed_host_tensor

EDGES = [0, 1, 2, 3, 4, 7, 8, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 4095, 4096]
PACK_MAX_SEQ_LEN = 8192


def _state_device(mesh, state):
    """State rows as the chain state holds them: their integers, uint32 ROW_MAJOR (state_row_ints)."""
    rows, cols = state.shape[:2]
    return ttnn.from_torch(
        state_row_ints(state)[:, :, None],
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def _packed_host(mesh, packed, rows, cols):
    compose = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(rows, cols), dims=(0, 1))
    host = ttnn.to_torch(packed, mesh_composer=compose)
    # uint32 comes back as int32, uint32 or int64 (0 .. 2^32 - 1) depending on the build: the same 32 bits as int32
    host = host.to(torch.int32) if host.dtype == torch.int64 else host.view(torch.int32)
    return host.reshape(rows, cols, 1, -1)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
def test_device_pack_equals_the_host_pack(mesh_device):
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model

    # A RoPE table past the edges (the dense / sparse switch at 2050 / 2051, 4096): the stack's default is 1024 rows.
    model, _, _ = _model(mesh_device, max_seq_len=PACK_MAX_SEQ_LEN)
    rows, cols = model.rows, model.cols
    model.slots.live[:] = True
    layout = PackLayout.of(model)
    ops = TtnnOps(mesh_device)
    ops.prepare(layout)
    g = torch.Generator().manual_seed(11)
    cases = [(torch.tensor((EDGES * 2)[: rows * cols]).reshape(rows, cols), torch.ones(rows, cols, dtype=torch.bool))]
    for _ in range(4):
        cases.append(
            (
                torch.randint(0, model.args.max_seq_len, (rows, cols), generator=g),
                torch.rand(rows, cols, generator=g) > 0.3,
            )
        )
    packed = ttnn.to_device(
        packed_host_tensor(mesh_device, torch.zeros(rows, cols, 1, layout.width, dtype=torch.int32)),
        mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    try:
        for i, (positions, active) in enumerate(cases):
            want = model.decode_pack().host(model.decode_fields(positions, active))
            state = _state_device(mesh_device, state_rows(positions, active))
            build_pack_device(ops, state, layout, packed)
            got = _packed_host(mesh_device, packed, rows, cols)
            ttnn.deallocate(state)
            bad = (got != want).nonzero()
            names = sorted({n for n, off, w in layout.fields for b in bad.tolist() if off <= b[3] < off + w})
            print(
                f"DECODE_PACK_DEVICE case={i} bitwise={not len(bad)} differing={len(bad)}/{want.numel()} fields={names}",
                flush=True,
            )
            assert not len(bad), f"case {i}: {len(bad)} values differ in {names}"
        state = _state_device(mesh_device, state_rows(*cases[1]))
        ms = time_traced(mesh_device, lambda: (build_pack_device(ops, state, layout, packed), [])[1])
        print(f"DECODE_PACK_DEVICE traced build: {1e3 * ms:.1f} us per pack (one input set)", flush=True)
        ttnn.deallocate(state)
    finally:
        ttnn.deallocate(packed)
        ops.free()
