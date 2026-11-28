# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""P2E2 bake-off: the R1a split B line's DRAM reads striped over BOTH NoCs, on a COPY of g1_minimal_matmul (./gmm).

Variants (descriptor constants of the copy; kernels/g1_minimal_matmul_reader.cpp GM_B_DUAL_NOC, line_stream.hpp
TRID_N1):
  baseline   the op today (DM_DEDICATED_NOC, B line reads on NoC0)
  dyn        DM_DYNAMIC_NOC on every DM kernel, reads still NoC0 only (the mode's own cost)
  row12      dynamic + every other K row of a B turn on NoC1
  tile12     dynamic + every other tile column on NoC1
  half12     dynamic + the first half of each row's columns on NoC1
  row13 / row23 / tile13  other NoC1 fractions (1/3, 2/3)

Each test makes exactly ONE op call (so the profiler CSV has one row per test, in order) and gates it on PCC /
relative RMS vs torch on the device-quantized operands, and prints the output's hash (a data-movement-only change must
be bit-identical to baseline: same seed per case). Filters: DN_CASES="0,2" (LOOSE_CASES indices), DN_VARIANTS=
"baseline,row12". DN_KNOBS = ablation defines (numerics not gated); DN_PD_SET="K=V,..." descriptor overrides.
"""

import ast
import hashlib
import math
import os

import pytest
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_dual_noc_reads.gmm import g1_minimal_matmul as _OP
from ttnn.operations.g1_minimal_matmul.perf_experiments.b_dual_noc_reads.gmm import (
    g1_minimal_matmul_program_descriptor as _PD,
)

VARIANTS = {
    "baseline": dict(B_DUAL_NOC=0, B_DUAL_DYN_ONLY=False),
    "dyn": dict(B_DUAL_NOC=0, B_DUAL_DYN_ONLY=True),
    "row12": dict(B_DUAL_NOC=1, B_DUAL_NUM=1, B_DUAL_DEN=2),
    "row13": dict(B_DUAL_NOC=1, B_DUAL_NUM=1, B_DUAL_DEN=3),
    "row23": dict(B_DUAL_NOC=1, B_DUAL_NUM=2, B_DUAL_DEN=3),
    "tile12": dict(B_DUAL_NOC=2, B_DUAL_NUM=1, B_DUAL_DEN=2),
    "tile13": dict(B_DUAL_NOC=2, B_DUAL_NUM=1, B_DUAL_DEN=3),
    "half12": dict(B_DUAL_NOC=3, B_DUAL_NUM=1, B_DUAL_DEN=2),
    "all1": dict(B_DUAL_NOC=1, B_DUAL_NUM=1, B_DUAL_DEN=1),
    # BRISC share (dedicated NoCs; kernels/b_share.hpp): the writer issues NUM / DEN of each B turn's K rows on NoC1.
    "br12": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=2),
    "br13": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=3),
    "br14": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=4),
    "br23": dict(B_DUAL_NOC=11, B_DUAL_NUM=2, B_DUAL_DEN=3),
    "br13w3": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=3, B_BSH_WINDOW=3),
    "br13w4": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=3, B_BSH_WINDOW=4),
    "br15": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=5),
    "br16": dict(B_DUAL_NOC=11, B_DUAL_NUM=1, B_DUAL_DEN=6),
    "br25": dict(B_DUAL_NOC=11, B_DUAL_NUM=2, B_DUAL_DEN=5),
}

_CASES = [int(i) for i in os.environ.get("DN_CASES", "0").split(",") if i.strip()]
_VARS = [v.strip() for v in os.environ.get("DN_VARIANTS", "baseline,row12").split(",") if v.strip()]
PARAMS = [(i, v) for i in _CASES for v in _VARS]


def _quant(t, dt):
    import torch  # local: no global torch import under ttnn/

    if dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dt, layout=ttnn.TILE_LAYOUT)).float()
    return t.to(torch.bfloat16 if dt == ttnn.bfloat16 else torch.float32).float()


def _pad_k(t, width):
    import torch

    if t.shape[-1] == width:
        return t
    return torch.cat([t, torch.zeros(*t.shape[:-1], width - t.shape[-1], dtype=t.dtype)], dim=-1)


def _pad32(x):
    return -(-int(x) // 32) * 32


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.mark.parametrize("idx,variant", PARAMS, ids=[f"dnc{i:02d}-{v}" for i, v in PARAMS])
def test_dual_noc(device, idx, variant, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    for k, v in VARIANTS[variant].items():
        monkeypatch.setattr(_PD, k, v)
    knobs = os.environ.get("DN_KNOBS", "")  # ablation defines (perf tooling): numerics are garbage, not gated
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", knobs)
    wknobs = os.environ.get("DN_WKNOBS", "")  # writer-only ablation defines
    monkeypatch.setattr(_PD, "WRITER_ABLATE", wknobs)
    knobs = knobs + wknobs
    for kv in filter(None, os.environ.get("DN_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    case = LOOSE_CASES[idx]
    ex = case["extras"]
    a_shape, b_shape = list(case["inputs"][0]), list(case["inputs"][1])
    segs = tuple(case["inputs"][2]) if len(case["inputs"]) > 2 else None
    torch.manual_seed(1000 + idx)
    tt = lambda x, dt: ttnn.from_torch(x.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    k_log = sum(segs) if segs else a_shape[-1]
    a_t = torch.randn(a_shape)
    w_t = torch.randn(k_log, b_shape[-1]) / math.sqrt(k_log)
    if segs:
        blocks = []
        for blk, ks in zip(torch.split(w_t, list(segs), dim=0), segs):
            pad = _pad32(ks) - ks
            blocks.append(torch.cat([blk, torch.zeros(pad, blk.shape[-1])], 0) if pad else blk)
        w_t = torch.cat(blocks, 0)
        parts = torch.split(a_t, list(segs), dim=-1)
        a = [tt(p, case["dtype"]) for p in parts]
        a_q = torch.cat([_pad_k(_quant(p, case["dtype"]), _pad32(ks)) for p, ks in zip(parts, segs)], -1)
    else:
        a = tt(a_t, case["dtype"])
        a_q = _quant(a_t, case["dtype"])
    b = tt(w_t, case["weight_dtype"])
    bias_t = torch.randn(1, b_shape[-1]) * 0.5 if case["bias"] == "bias" else None
    bias = tt(bias_t, case["weight_dtype"]) if bias_t is not None else None
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ex["math_fidelity"],
        fp32_dest_acc_en=case["fp32_dest_acc_en"],
        math_approx_mode=bool(ex.get("math_approx_mode", False)),
    )
    kw = {}
    if ex.get("memory_config") == "dram":
        kw["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    if "output_dtype" in ex:
        kw["dtype"] = ex["output_dtype"]
    act = case["activation"]
    assert act in ("none", "swiglu"), act
    _PD.BSH_APPLIED.clear()
    out = _OP(a, b, bias, compute_kernel_config=cfg, fuse_swiglu=act == "swiglu", **kw)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(out).float()
    y = torch.matmul(a_q, _quant(w_t, case["weight_dtype"]))
    if bias_t is not None:
        y = y + _quant(bias_t, case["weight_dtype"])
    if act == "swiglu":
        *lead, n = y.shape
        t = y.reshape(*lead, n // 64, 2, 32)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)
    got = got.reshape(y.shape)
    pcc = _pcc(got, y)
    rrms = float((got - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt())
    h = hashlib.md5(got.numpy().tobytes()).hexdigest()[:12]
    print(
        f"\nDN_RESULT case={idx} variant={variant} pcc={pcc:.6f} rel_rms={rrms:.5f} hash={h} bsh={len(_PD.BSH_APPLIED)}"
    )
    assert knobs or pcc >= 0.999, (pcc, rrms)


@pytest.mark.parametrize("idx", _CASES)
def test_plan(device, idx):
    """Prints the plan (no op call)."""
    import torch  # local: no global torch import under ttnn/

    case = LOOSE_CASES[idx]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=case["dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=case["weight_dtype"], layout=ttnn.TILE_LAYOUT, device=device)
    out_shape = list(a_shape[:-1]) + [b_shape[-1]]
    out = ttnn.from_torch(
        torch.zeros(out_shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    geom, grid, blk, _ = _PD.plan([a], b, out, True, device, math_fidelity=case["extras"]["math_fidelity"])
    print(f"\nDN_PLAN case={idx} grid={grid}\nblk={blk}\nr1a_split={_PD.r1a_split(geom, grid, blk)}")
