# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf tooling (Refinement 3): one bf16 x bfp4 LoFi matmul on a FORCED split, to price a candidate before the cost
model does. Skipped unless G1MM_ZONE is set:

    G1MM_ZONE="M,K,N,grid_m,grid_n,core_m,core_n,q_n,placement"   (placement: rect / rect_t / flat / bank)
    G1MM_ZONE="M,K,N,zones,um1,core_m1,core_n1,gm2,gn2,core_m2,core_n2"  (an R1f two-zone split: zone 1 = rect
        um1 x grid-width over N [0, gx * core_n1), zone 2 = rect gm2 x gn2 on the rows below over the rest)

Run under `scripts/run_safe_pytest.sh --profile` and read DEVICE KERNEL DURATION. G1MM_PD_SET overrides descriptor
constants as in test_g1_minimal_matmul_loose_perf.py. No numerics (the regime tests gate them).
"""

import ast
import os
import sys

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor  # noqa: F401

_PD = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor"]
_ZONE = os.environ.get("G1MM_ZONE", "")


@pytest.mark.skipif(not _ZONE, reason="perf tooling: set G1MM_ZONE")
def test_zone_probe(device, monkeypatch):
    f = _ZONE.split(",")
    M, K, N = map(int, f[:3])
    if f[3] == "zones":
        um1, cm1, cn1, gm2, gn2, cm2, cn2 = map(int, f[4:11])

        def split(geom, gx, gy, budget):
            from dataclasses import replace

            n1 = gx * cn1
            g1 = replace(geom, tensor_n_tiles=n1, out_n_tiles=n1)
            g2 = replace(geom, tensor_n_tiles=geom.tensor_n_tiles - n1, out_n_tiles=geom.tensor_n_tiles - n1)
            gr1 = _PD.GridChoice(um1, gx, cm1, cn1, 1, "rect")
            gr2 = _PD.GridChoice(gm2, gn2, cm2, cn2, 1, "rect")
            z1 = _PD.Zone(g1, gr1, _PD.choose_blocking(g1, gr1, budget), 0, 0)
            z2 = _PD.Zone(g2, gr2, _PD.choose_blocking(g2, gr2, budget), um1, n1)
            return _PD.GridChoice(um1 + gm2, gx, max(cm1, cm2), max(cn1, cn2), 1, "zones", zones=(z1, z2)), z1.blk

    else:
        gm, gn, cm, cn, q = map(int, f[3:8])
        grid = _PD.GridChoice(gm, gn, cm, cn, q, f[8])

        def split(geom, gx, gy, budget):
            return grid, _PD.choose_blocking(geom, grid, budget)

    for kv in filter(None, os.environ.get("G1MM_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", os.environ.get("G1_MINIMAL_MATMUL_KNOBS", ""))
    monkeypatch.setattr(_PD, "choose_split", split)
    ta, tb = torch.randn(1, M, K), torch.randn(K, N) / K**0.5
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
    out = g1_minimal_matmul(a, b, compute_kernel_config=cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.synchronize_device(device)
    assert out.shape[-1] == N
    if os.environ.get("G1MM_ZONE_CHECK"):  # numerics against the bfp4-rounded B (not under an ablation)
        ref = ta.float() @ ttnn.to_torch(b).float()
        got = ttnn.to_torch(out).float()
        pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
        bad = (got - ref).abs().amax(dim=1)  # per output column
        assert pcc > 0.999, f"pcc {pcc}, worst columns {bad.topk(5)}"
