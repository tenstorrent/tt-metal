# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which 32-bit patterns survive ttnn.to_layout(ROW_MAJOR -> TILE) on the Galaxy: a uint32 tensor (the decode / verify
input packs, their state rows) and the same bits as a float32 tensor (tilize's exact unpack-to-dest path, ttnn only
takes it for FLOAT32 inputs). Patterns: fp32 positions past 2^11 (state rows' POS, QSA query positions), all-ones
masks, small and large integers; and integers tilized then typecast to fp32 (the route the state rows and the QSA
query position take). Prints TILIZE_BITS lines; asserts the integer typecast route is exact (the fp32 bitcast one is
not: the top 19 bits of each pattern, 2026-11-27).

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
    # The route the state rows and the QSA query take since 2026-11-27: the values as integers, a uint32 tilize, then
    # a typecast to fp32 (exact below 2^24): every non-negative integer below 2^24 must come back as itself.
    ints = torch.tensor([0, 1, 7, 2047, 2048, 2049, 8191, 12345, 262143, 538235, (1 << 20) + 3, (1 << 24) - 1])
    host = ttnn.from_torch(
        torch.cat([ints, torch.zeros(64 - ints.numel(), dtype=torch.int64)]).to(torch.int32).reshape(1, 1, 1, -1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    tiled = ttnn.to_layout(host, ttnn.TILE_LAYOUT)
    values = ttnn.typecast(tiled, ttnn.float32)
    got = ttnn.to_torch(ttnn.get_device_tensors(values)[0]).reshape(-1)[: ints.numel()].double()
    for t in (host, tiled, values):
        ttnn.deallocate(t)
    exact = torch.equal(got, ints.double())
    print(f"TILIZE_BITS route=int typecast values={ints.tolist()} got={got.long().tolist()} exact={exact}", flush=True)
    assert exact, "the integer typecast route changed values"
    print(
        f"TILIZE_BITS fp32 bitcast route exact={torch.equal(results['fp32 bitcast'], want)} (known lossy)", flush=True
    )
