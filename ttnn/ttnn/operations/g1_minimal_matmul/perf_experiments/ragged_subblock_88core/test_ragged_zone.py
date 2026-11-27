# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""E3 ragged_subblock_88core: the focus (Qwen3.8 MLP gate_up, A 1x512x5120 bf16, B 5120x8704 bfp4, LoFi, fp32 DEST, out
bf16 DRAM) on a COPY of g1_minimal_matmul (./g1mm_copy) with a forced split, the ragged-N raw K-walk knobs and the
ablation defines. Env:
  RG_ZONE="M,K,N,grid_m,grid_n,core_m,core_n,q_n,placement"  forced split (unset: the copy's own planner)
  G1MM_PD_SET="RAGGED_SUBBLOCK=2,RAGGED_FORCE_SBW=4,NONE_RAW_WALK_MIN_RATIO=0"  descriptor constants of the copy
  G1_MINIMAL_MATMUL_KNOBS="GM_ABLATE_OUT+GM_ABLATE_DM"  ablation defines (outputs garbage; numerics skipped)
  RG_CHECK=1  PCC vs the bfp4-rounded-B torch matmul (>= 0.999)
Run under scripts/run_safe_pytest.sh --profile --no-py-zones and read DEVICE KERNEL DURATION.
"""

import ast
import os
import sys

import pytest
import ttnn

from ttnn.operations.g1_minimal_matmul.perf_experiments.ragged_subblock_88core.g1mm_copy import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.perf_experiments.ragged_subblock_88core.g1mm_copy.g1_minimal_matmul_program_descriptor  # noqa: F401,E501

_PD = sys.modules[
    "ttnn.operations.g1_minimal_matmul.perf_experiments.ragged_subblock_88core.g1mm_copy.g1_minimal_matmul_program_descriptor"
]

SHAPE = os.environ.get("RG_SHAPE", "512,5120,8704")


def test_ragged(device, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    M, K, N = map(int, SHAPE.split(","))
    zone = os.environ.get("RG_ZONE", "")
    plan = {}
    if zone:
        f = zone.split(",")
        gm, gn, cm, cn, q = map(int, f[3:8])
        grid = _PD.GridChoice(gm, gn, cm, cn, q, f[8])

        def split(geom, gx, gy, budget):
            blk = _PD.choose_blocking(geom, grid, budget)
            plan["blk"], plan["grid"] = blk, grid
            return grid, blk

        monkeypatch.setattr(_PD, "choose_split", split)
    else:
        orig = _PD.choose_split

        def split(geom, gx, gy, budget):
            r = orig(geom, gx, gy, budget)
            plan["grid"], plan["blk"] = r
            if os.environ.get("RG_COSTS"):  # the planner's view: split_cost terms of every candidate, best first
                rows = []
                for g in _PD.grid_candidates(geom, gx, gy):
                    try:
                        b = _PD.choose_blocking(geom, g, budget)
                    except RuntimeError:
                        continue
                    t = _PD.split_cost_terms(geom, g, b)
                    rows.append((max(t), g, b, t))
                rows.sort(key=lambda x: x[0])
                for c, g, b, t in rows[:8]:
                    print(
                        f"RG_COST {c:9.0f} terms={[round(x) for x in t]} {g.grid_m}x{g.grid_n} {g.core_m_tiles}x"
                        f"{g.core_n_tiles} q{g.q_n} {g.placement} blk {b.block_m_tiles}x{b.block_n_tiles} "
                        f"sb {b.sb_h}x{b.sb_w} bk {b.block_k_tiles}"
                    )
            return r

        monkeypatch.setattr(_PD, "choose_split", split)
    for kv in filter(None, os.environ.get("G1MM_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    knobs = os.environ.get("G1_MINIMAL_MATMUL_KNOBS", "")
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", knobs)
    torch.manual_seed(0)
    ta, tb = torch.randn(1, M, K), torch.randn(K, N) / K**0.5
    a = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out = g1_minimal_matmul(a, b, compute_kernel_config=cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
    ttnn.synchronize_device(device)
    blk = plan.get("blk")
    print(f"\nRG_PLAN grid={plan.get('grid')} blk={blk}")
    if blk is not None:
        print(f"RG_WIDTHS {_PD.ragged_widths(blk.block_n_tiles, blk.sb_w)}")
    assert out.shape[-1] == N
    if os.environ.get("RG_CHECK") and not knobs:
        ref = ta.float() @ ttnn.to_torch(b).float()
        got = ttnn.to_torch(out).float()
        pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
        rel = ((got - ref).norm() / ref.norm()).item()
        print(f"RG_PCC {pcc:.6f} rel_rms {rel:.5f}")
        bad = (got - ref).abs().amax(dim=1)
        assert pcc >= 0.999, f"pcc {pcc}, worst columns {bad.topk(5)}"
