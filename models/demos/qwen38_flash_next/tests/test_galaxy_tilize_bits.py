# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which 32-bit patterns survive ttnn.to_layout(ROW_MAJOR -> TILE) on the Galaxy: a uint32 tensor (the decode / verify
input packs, their state rows) and the same bits as a float32 tensor (tilize's exact unpack-to-dest path, ttnn only
takes it for FLOAT32 inputs). Patterns: fp32 positions past 2^11 (state rows' POS, QSA query positions), all-ones
masks, small and large integers. Prints TILIZE_BITS lines; asserts the fp32 route is exact.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_tilize_bits.py -s | grep TILIZE_BITS"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy

PATTERNS = {
    "fp32 538235.0": torch.tensor([538235.0]).view(torch.int32),
    "fp32 1024.0": torch.tensor([1024.0]).view(torch.int32),
    "fp32 2049.0": torch.tensor([2049.0]).view(torch.int32),
    "fp32 262143.0": torch.tensor([262143.0]).view(torch.int32),
    "all ones": torch.tensor([-1], dtype=torch.int32),
    "int 7": torch.tensor([7], dtype=torch.int32),
    "int 12345": torch.tensor([12345], dtype=torch.int32),
    "int 2^20 + 3": torch.tensor([(1 << 20) + 3], dtype=torch.int32),
    "int 0x7fffffff": torch.tensor([0x7FFFFFFF], dtype=torch.int32),
}


def _bits_after_tilize(mesh, host_int32, as_float):
    t = ttnn.from_torch(
        host_int32.reshape(1, 1, 1, -1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    source = ttnn.bitcast(t, ttnn.float32) if as_float else t
    tiled = ttnn.to_layout(source, ttnn.TILE_LAYOUT)
    back = ttnn.bitcast(tiled, ttnn.uint32) if as_float else tiled
    host = ttnn.to_torch(ttnn.get_device_tensors(back)[0]).reshape(-1)[: host_int32.numel()]
    for x in {id(v): v for v in (t, source, tiled, back)}.values():
        ttnn.deallocate(x)
    return host.to(torch.int64) & 0xFFFFFFFF


@torch.no_grad()
@parametrize_galaxy()
def test_tilize_keeps_32_bit_patterns(mesh_device):
    names = list(PATTERNS)
    values = torch.cat([PATTERNS[n] for n in names])
    values = torch.cat([values, torch.zeros(64 - values.numel(), dtype=torch.int32)])  # one STATE_WIDTH row
    want = values.to(torch.int64) & 0xFFFFFFFF
    results = {}
    for route, as_float in (("uint32", False), ("fp32 bitcast", True)):
        got = _bits_after_tilize(mesh_device, values, as_float)
        results[route] = got
        for i, name in enumerate(names):
            print(
                f"TILIZE_BITS route={route} {name}: want 0x{int(want[i]):08x} got 0x{int(got[i]):08x} "
                f"exact={int(got[i]) == int(want[i])}",
                flush=True,
            )
    assert torch.equal(results["fp32 bitcast"], want), "the fp32 tilize route changed bits"
