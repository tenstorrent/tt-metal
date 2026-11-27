# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""R1f two-zone split (Refinement 3; parked by default, R1F_TWO_ZONE = False): numerics of a FORCED two-zone program --
two R1a zones on disjoint grid rows and N ranges, merged into one dispatch -- so the live knob stays correct. Zone 1:
2 bands x the grid width over N [0, 2 * gx) tiles; zone 2: 2 bands x min(gx, 4) columns over the rest, on the rows
below. Holds on any grid >= 8 x 8."""

import sys
from dataclasses import replace

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor  # noqa: F401

_PD = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor"]


@pytest.mark.parametrize("bias", [False, True])
def test_forced_two_zone_split(device, monkeypatch, bias):
    gx = device.compute_with_storage_grid_size().x
    gn2 = min(gx, 4)
    M, K, N = 256, 1024, (2 * gx + gn2) * 32  # 8 tile rows: zone bands of 4 rows

    def split(geom, gx_, gy_, budget):
        n1 = 2 * gx_
        g1 = replace(geom, tensor_n_tiles=n1, out_n_tiles=n1)
        g2 = replace(geom, tensor_n_tiles=geom.tensor_n_tiles - n1, out_n_tiles=geom.tensor_n_tiles - n1)
        gr1 = _PD.GridChoice(2, gx_, 4, 2, 1, "rect")
        gr2 = _PD.GridChoice(2, gn2, 4, 1, 1, "rect")
        z1 = _PD.Zone(g1, gr1, _PD.choose_blocking(g1, gr1, budget), 0, 0)
        z2 = _PD.Zone(g2, gr2, _PD.choose_blocking(g2, gr2, budget), 2, n1)
        grid = _PD.GridChoice(4, gx_, 4, 2, 1, "zones", zones=(z1, z2))
        return grid, z1.blk

    monkeypatch.setattr(_PD, "choose_split", split)
    torch.manual_seed(0)
    ta, tb = torch.randn(1, M, K), torch.randn(K, N) / K**0.5
    tbias = torch.randn(1, N) if bias else None
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a, b = tt(ta, ttnn.bfloat16), tt(tb, ttnn.bfloat8_b)
    bias_t = tt(tbias, ttnn.bfloat16) if bias else None
    out = g1_minimal_matmul(a, b, bias_t, compute_kernel_config=_compute_cfg(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ref = ta.float() @ ttnn.to_torch(b).float()
    if bias:
        ref = ref + ttnn.to_torch(bias_t).float()
    got = ttnn.to_torch(out).float()
    pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
    worst = (got - ref).abs().amax(dim=-2).flatten()  # per output column: a misplaced zone shows as a column band
    assert pcc > 0.999, f"pcc {pcc}; worst columns {worst.topk(5)}"


def _compute_cfg():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)
