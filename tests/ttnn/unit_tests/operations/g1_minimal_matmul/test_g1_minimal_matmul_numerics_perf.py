# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf probe for the Refinement 2 numerics paths (16-bit DEST, bfp8 / bfp4 / fp32 A, fp32 B), each next to its
fp32-DEST / bf16-A twin. Run under `scripts/run_safe_pytest.sh --profile` and read DEVICE KERNEL DURATION per op
from the ops CSV; one g1_minimal_matmul call per test, in CASES order. No numerics here (the golden suite gates them).

Knob sweep (perf tooling): G1MM_DEST16_BLOCK_K_MAX=<n> overrides the descriptor's DEST16_BLOCK_K_MAX for the run;
G1MM_DEST16_NO_RELOAD=0|1 overrides DEST16_NO_RELOAD; G1MM_R1E_EXACT_PRICE=0|1 overrides R1E_EXACT_PRICE.
G1MM_NUMERICS_ONLY=<id>,<id> runs a subset.
"""

import os
import sys

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor  # noqa: F401  (module handle below)

_PD = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor"]

BF16, BFP8, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
LOFI, HIFI2, HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4

# (id, M, K, N, A dtype, B dtype, fidelity, fp32_dest_acc_en, swiglu (True) / bias ("bias") / neither, output dtype)
CASES = [
    ("qwen_gate_up_acc32", 512, 5120, 8704, BF16, BFP4, LOFI, True, False, BF16),
    ("qwen_gate_up_acc16", 512, 5120, 8704, BF16, BFP4, LOFI, False, False, BF16),
    ("qwen_gate_up_aBFP8", 512, 5120, 8704, BFP8, BFP4, LOFI, True, False, BF16),
    ("qwen_gate_up_aFP32", 512, 5120, 8704, FP32, BFP4, LOFI, True, False, BF16),
    ("qwen_out_proj_acc32", 4096, 1536, 5120, BF16, BFP4, LOFI, True, False, BF16),
    ("qwen_out_proj_acc16", 4096, 1536, 5120, BF16, BFP4, LOFI, False, False, BF16),
    ("qwen_out_proj_aFP32", 4096, 1536, 5120, FP32, BFP4, LOFI, True, False, BF16),
    ("sq2048_bf16_acc32", 2048, 4096, 2048, BF16, BF16, HIFI2, True, False, None),
    ("sq2048_bf16_acc16", 2048, 4096, 2048, BF16, BF16, HIFI2, False, False, None),
    ("sq2048_bfp8_acc16", 2048, 4096, 2048, BFP8, BFP8, HIFI2, False, False, None),
    ("sq2048_bFP32_acc32", 2048, 4096, 2048, BF16, FP32, HIFI2, True, False, None),
    ("ff1_swiglu_acc32", 256, 6144, 18432, BF16, BF16, HIFI2, True, True, None),
    ("ff1_swiglu_acc16", 256, 6144, 18432, BF16, BF16, HIFI2, False, True, None),
    ("feature_out_bfp8", 512, 256, 1024, BF16, BF16, HIFI4, False, True, BFP8),
    # R1e exact pricing (l1_ledger.md fold-in): the two plans it changes, plus the bf16 R1e guard twin.
    ("flux_proj_out", 2048, 3072, 128, BF16, BF16, HIFI2, True, False, None),
    ("vae_to_out_bias_bFP32", 16384, 512, 256, BF16, FP32, HIFI2, True, "bias", None),
    ("vae_to_out_bias_bf16", 16384, 512, 256, BF16, BF16, HIFI2, True, "bias", None),
]
_ONLY = {i.strip() for i in os.environ.get("G1MM_NUMERICS_ONLY", "").split(",") if i.strip()}
CASES = [c for c in CASES if not _ONLY or c[0] in _ONLY]


@pytest.mark.parametrize("cid,m,k,n,adt,bdt,fid,acc,swiglu,odt", CASES, ids=[c[0] for c in CASES])
def test_numerics_perf(device, cid, m, k, n, adt, bdt, fid, acc, swiglu, odt, monkeypatch):
    if os.environ.get("G1MM_DEST16_BLOCK_K_MAX"):
        monkeypatch.setattr(_PD, "DEST16_BLOCK_K_MAX", int(os.environ["G1MM_DEST16_BLOCK_K_MAX"]))
    if os.environ.get("G1MM_R1E_EXACT_PRICE"):
        monkeypatch.setattr(_PD, "R1E_EXACT_PRICE", os.environ["G1MM_R1E_EXACT_PRICE"] == "1")
    if os.environ.get("G1MM_DEST16_NO_RELOAD"):
        monkeypatch.setattr(_PD, "DEST16_NO_RELOAD", os.environ["G1MM_DEST16_NO_RELOAD"] == "1")
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a = tt(torch.randn(1, m, k), adt)
    b = tt(torch.randn(k, n) / k**0.5, bdt)
    bias = tt(torch.randn(1, n), bdt) if swiglu == "bias" else None
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=acc)
    out = g1_minimal_matmul(
        a,
        b,
        bias,
        compute_kernel_config=cfg,
        fuse_swiglu=swiglu is True,
        dtype=odt,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.synchronize_device(device)
    assert out.shape[-1] == (n // 2 if swiglu is True else n)
