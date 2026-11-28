# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""out_tail_overlap (E2) bench: one g1_minimal_matmul call on a LOOSE case, through the experiment's COPY of the op
package (pkg/: descriptor + kernels), never the real op.

Run under `scripts/run_safe_pytest.sh --profile --no-py-zones <this file>` and read DEVICE KERNEL DURATION.

Env:
  G1MM_LOOSE_ONLY="0"          LOOSE case indices (default 0, the PERF FOCUS)
  G1_MINIMAL_MATMUL_KNOBS      ablation defines (GM_ABLATE_B, GM_ABLATE_OUT, ...), as the op's loose harness
  G1MM_PD_SET="K=V,..."        descriptor constants of the COPY (e.g. OTO_NB_N=2, OTO_WRITER=1,
                               NONE_RAW_WALK_MIN_RATIO=0, OTO_SB=(2,2))
  OTO_CHECK=1                  PCC / rel-RMS vs torch on the bfp4-rounded B (skipped under an ablation)
"""

import ast
import os

import pytest
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul.perf_experiments.out_tail_overlap.pkg import g1_minimal_matmul
from ttnn.operations.g1_minimal_matmul.perf_experiments.out_tail_overlap.pkg import (
    g1_minimal_matmul_program_descriptor as _PD,
)

_ONLY = {int(i) for i in os.environ.get("G1MM_LOOSE_ONLY", "0").split(",") if i.strip()}
CASES = [(i, c) for i, c in enumerate(LOOSE_CASES) if i in _ONLY]


def _id(i, c):
    a = "x".join(map(str, c["inputs"][0]))
    b = "x".join(map(str, c["inputs"][1]))
    return f"{i:02d}_A{a}_B{b}"


@pytest.mark.parametrize("idx,case", CASES, ids=[_id(i, c) for i, c in CASES])
def test_oto(device, idx, case, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    knobs = os.environ.get("G1_MINIMAL_MATMUL_KNOBS", "")
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", knobs)
    for kv in filter(None, os.environ.get("G1MM_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    ex = case["extras"]
    assert case["activation"] == "none" and case["bias"] != "bias" and len(case["inputs"]) == 2
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    torch.manual_seed(0)
    ta = torch.randn(a_shape)
    tb = torch.randn(b_shape) / b_shape[-2] ** 0.5
    a = ttnn.from_torch(ta, dtype=case["dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(tb, dtype=case["weight_dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ex["math_fidelity"],
        # OTO_FP32DEST=0: the same shape under 16-bit DEST (a regime probe: baseline and candidate both run it)
        fp32_dest_acc_en=case["fp32_dest_acc_en"]
        if "OTO_FP32DEST" not in os.environ
        else bool(int(os.environ["OTO_FP32DEST"])),
        math_approx_mode=bool(ex.get("math_approx_mode", False)),
    )
    kw = {}
    if ex.get("memory_config") == "dram":
        kw["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    if "output_dtype" in ex:
        kw["dtype"] = ex["output_dtype"]
    out = g1_minimal_matmul(a, b, None, compute_kernel_config=cfg, **kw)
    ttnn.synchronize_device(device)
    geom, grid, blk, _ = _PD.OTO_LAST_PLAN
    print(
        f"\nOTO_PLAN case {idx}: grid {grid.grid_m}x{grid.grid_n} core {grid.core_m_tiles}x{grid.core_n_tiles} "
        f"{grid.placement} | block {blk.block_m_tiles}x{blk.block_n_tiles} k {blk.block_k_tiles}x{blk.num_k_blocks} "
        f"(last {blk.last_block_k_tiles}) sb {blk.sb_h}x{blk.sb_w} depth a/w {blk.depth_act}/{blk.depth_weight} "
        f"staging {blk.line_staging} r1g {blk.r1g} | knobs '{knobs}' pd '{os.environ.get('G1MM_PD_SET', '')}'"
    )
    assert out.shape[-1] == b_shape[-1]
    if os.environ.get("OTO_CHECK") and not knobs:
        ref = ta.float() @ ttnn.to_torch(b).float()
        got = ttnn.to_torch(out).float().reshape(ref.shape)
        pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
        rel_rms = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print(f"OTO_NUMERICS case {idx}: pcc {pcc:.6f} rel_rms {rel_rms:.5f}")
        assert pcc >= float(os.environ.get("OTO_PCC_MIN", "0.999")), pcc


@pytest.mark.skipif(
    not os.environ.get("OTO_PLANS"), reason="set OTO_PLANS=1: print every LOOSE case's plan (no op run)"
)
def test_oto_plans(device):
    for i, c in enumerate(LOOSE_CASES):
        ex = c["extras"]
        shp = c["inputs"]
        if len(shp) > 2:
            kp, ks = shp[2]
            a = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([*shp[0][:-1], k]), c["dtype"], ttnn.TILE_LAYOUT, device)
                for k in (kp, ks)
            ]
        else:
            a = ttnn.allocate_tensor_on_device(ttnn.Shape(shp[0]), c["dtype"], ttnn.TILE_LAYOUT, device)
        b = ttnn.allocate_tensor_on_device(ttnn.Shape(shp[1]), c["weight_dtype"], ttnn.TILE_LAYOUT, device)
        n_out = shp[1][-1] // (2 if c["activation"] == "swiglu" else 1)
        mc = ttnn.DRAM_MEMORY_CONFIG if ex.get("memory_config") == "dram" else ttnn.L1_MEMORY_CONFIG
        a0 = a[0] if isinstance(a, list) else a
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([*shp[0][:-1], n_out]), ex.get("output_dtype", c["dtype"]), ttnn.TILE_LAYOUT, device, mc
        )
        epi = _PD.make_epilogue(c["bias"] == "bias", c["activation"])
        row = (
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, shp[1][-1]]), c["weight_dtype"], ttnn.TILE_LAYOUT, device)
            if c["bias"] == "bias"
            else None
        )
        geom, grid, blk, _ = _PD.plan(a, b, out, c["fp32_dest_acc_en"], device, epi, row, ex["math_fidelity"])
        mode = _PD.operand_mode(geom, grid, blk)
        print(
            f"OTO_PLANS {i:2d} {shp[0]}x{shp[1]} {c['activation']}/{c['bias']} {c['dtype']}x{c['weight_dtype']} "
            f"fp32dest={c['fp32_dest_acc_en']} | grid {grid.grid_m}x{grid.grid_n} {grid.placement} core "
            f"{grid.core_m_tiles}x{grid.core_n_tiles} | blk {blk.block_m_tiles}x{blk.block_n_tiles} k "
            f"{blk.block_k_tiles}x{blk.num_k_blocks} sb {blk.sb_h}x{blk.sb_w} mode {mode} split {blk.line_staging} "
            f"r1g {blk.r1g} wres {blk.weight_resident} ares {blk.act_resident} | chunkL "
            f"{_PD.oto_chunk_l(geom, blk, epi) if _PD.OTO_CHUNK_L else 'n/a'}"
        )
