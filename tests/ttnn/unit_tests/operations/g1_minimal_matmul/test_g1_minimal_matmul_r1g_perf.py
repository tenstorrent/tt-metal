# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf probe for Refinement 4 (R1g, the B-resident R1a M-block walk): the non-LOOSE cells whose plan R1g changes,
next to the PERF FOCUS 2 shape. Run under `scripts/run_safe_pytest.sh --profile` and read DEVICE KERNEL DURATION per
op from the ops CSV; one g1_minimal_matmul call per test, in CASES order. No numerics here (the golden suite and
test_g1_minimal_matmul_r1g.py gate them).

Knob sweep: G1MM_PD_SET="R1G_RESIDENT_WALK=False,TAIL_NC_PCT=25" overrides descriptor module constants for the run.
G1MM_R1G_ONLY=<id>,<id> runs a subset.
"""

import ast
import os
import sys

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor  # noqa: F401  (module handle below)

_PD = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor"]

BF16, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat4_b, ttnn.float32
LOFI, HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi4

# (id, M, K, N, A dtype, B dtype, fidelity, bias, activation)
CASES = [
    ("qwen_out_proj_4096", 4096, 1536, 5120, BF16, BFP4, LOFI, False, None),
    ("qwen_out_proj_4096_aFP32", 4096, 1536, 5120, FP32, BFP4, LOFI, False, None),
    ("golden_I1_none", 384, 4096, 1024, BF16, BF16, HIFI4, False, None),
    ("golden_I1_bias_silu", 384, 4096, 1024, BF16, BFP4, HIFI4, True, ttnn.UnaryOpType.SILU),
]
_ONLY = {s for s in os.environ.get("G1MM_R1G_ONLY", "").split(",") if s.strip()}
CASES = [c for c in CASES if not _ONLY or c[0] in _ONLY]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_r1g_perf(device, case, monkeypatch):
    for kv in filter(None, os.environ.get("G1MM_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    _, m, k, n, adt, bdt, fid, bias, act = case
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a = tt(torch.randn(1, m, k), adt)
    b = tt(torch.randn(k, n) / k**0.5, bdt)
    row = tt(torch.randn(1, n), bdt) if bias else None
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True)
    out = g1_minimal_matmul(a, b, row, fused_activation=act, compute_kernel_config=cfg)
    ttnn.synchronize_device(device)
    assert out.shape[-1] == n
