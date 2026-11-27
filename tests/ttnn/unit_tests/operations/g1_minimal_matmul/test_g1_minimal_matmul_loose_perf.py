# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf baseline over every feature_spec LOOSE_CASE at the model's own config (verifier, Phase 0).

Run under `scripts/run_safe_pytest.sh --profile` and read DEVICE KERNEL DURATION per op from the ops CSV; each test
makes exactly one g1_minimal_matmul call, in LOOSE_CASES order (the test id carries the index and shape). No numerics
here (the golden suite gates them). Filter with G1MM_LOOSE_ONLY="0,1" (comma-separated case indices).

Ablation (perf tooling): G1_MINIMAL_MATMUL_KNOBS="SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE" (DM-only),
"GM_ABLATE_A+GM_ABLATE_B" (R1b: no operand reads), ... sets the descriptor's ABLATE_DEFINES for the run (see its
comment). The outputs are garbage under an ablation; only the device time is meaningful.

Knob sweep (perf tooling): G1MM_PD_SET="ACT_STREAM_DEPTH=3,BLOCK_K_FLOOR=12" overrides descriptor module constants
for the run (each value is a Python literal), so a knob-turn is measured without editing the descriptor.
"""

import ast
import os

import pytest
import torch
import ttnn

from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor  # noqa: F401  (module handle below)
import sys

_PD = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor"]

_ONLY = {int(i) for i in os.environ.get("G1MM_LOOSE_ONLY", "").split(",") if i.strip()}


def _id(i, c):
    a = "x".join(map(str, c["inputs"][0]))
    b = "x".join(map(str, c["inputs"][1]))
    tag = "_swiglu" if c["activation"] == "swiglu" else ""
    tag += "_bias" if c["bias"] == "bias" else ""
    tag += "_seg" if len(c["inputs"]) > 2 else ""
    return f"{i:02d}_A{a}_B{b}{tag}"


CASES = [(i, c) for i, c in enumerate(LOOSE_CASES) if not _ONLY or i in _ONLY]


@pytest.mark.parametrize("idx,case", CASES, ids=[_id(i, c) for i, c in CASES])
def test_loose_perf(device, idx, case, monkeypatch):
    monkeypatch.setattr(_PD, "ABLATE_DEFINES", os.environ.get("G1_MINIMAL_MATMUL_KNOBS", ""))
    for kv in filter(None, os.environ.get("G1MM_PD_SET", "").split(",")):
        k, v = kv.split("=", 1)
        assert hasattr(_PD, k.strip()), k
        monkeypatch.setattr(_PD, k.strip(), ast.literal_eval(v.strip()))
    ex = case["extras"]
    a_shape, b_shape = case["inputs"][0], case["inputs"][1]
    tt = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    if len(case["inputs"]) > 2:
        kp, ks = case["inputs"][2]
        a = [tt(torch.randn(*a_shape[:-1], kp), case["dtype"]), tt(torch.randn(*a_shape[:-1], ks), case["dtype"])]
    else:
        a = tt(torch.randn(a_shape), case["dtype"])
    b = tt(torch.randn(b_shape) / b_shape[-2] ** 0.5, case["weight_dtype"])
    bias = tt(torch.randn(1, b_shape[-1]), case["weight_dtype"]) if case["bias"] == "bias" else None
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
    out = g1_minimal_matmul(a, b, bias, compute_kernel_config=cfg, fuse_swiglu=case["activation"] == "swiglu", **kw)
    ttnn.synchronize_device(device)
    assert out.shape[-1] == (b_shape[-1] // 2 if case["activation"] == "swiglu" else b_shape[-1])
