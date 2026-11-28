# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""w_injector_rebalance bake-off (perf tournament round 2): the PDL W pass's A-line injector cores, run through a
SNAPSHOT of g1_matmul (perf_experiments/w_injector_rebalance/wi_op) whose descriptor carries the candidate knobs.

  G1_MATMUL_KNOBS     'NAME=value;...' knobs set on the snapshot descriptor (e.g. "INJ_NC_PCT=100").
  G1_MATMUL_NOCHECK=1 skips the accuracy check.

test_perf: one op per case (profile it). test_bitexact: snapshot defaults (= the op today) vs the env knobs,
torch.equal, plus the accuracy check.
"""
from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path

import pytest
import torch
import ttnn

HERE = Path(__file__).resolve().parents[7] / "ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance"
sys.path.insert(0, str(HERE))
import importlib  # noqa: E402

_op = importlib.import_module(os.environ.get("WI_OP", "wi_op"))
g1_matmul = _op.g1_matmul
pd = importlib.import_module(os.environ.get("WI_OP", "wi_op") + ".g1_matmul_program_descriptor")

from eval.golden_tests.g1_matmul.helpers import (  # noqa: E402
    LOW_FIDELITY_TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)

BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b
HIFI2, LOFI = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


def _knobs():
    out = {}
    for item in filter(None, os.environ.get("G1_MATMUL_KNOBS", "").split(";")):
        name, _, value = item.partition("=")
        try:
            out[name.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            out[name.strip()] = value.strip()
    return out


# (id, A shape, B shape, dtype, fidelity, A / B / out memory)
CASES = [
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),  # focus: LOOSE_CASES[1]
    ("w_pass_bf16", (1, 32, 128, 256), (1, 1, 256, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("w_pass_ragged_l1", (1, 32, 125, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),
    ("bf16_dram_ragged_n", (1, 16, 128, 256), (1, 1, 256, 704), BF16, LOFI, DRAM, DRAM, DRAM),
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
]
IDS = [c[0] for c in CASES]


def _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    return A, B, ta, tb


def _check(out, A, B, dtype):
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    return check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_perf(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    for k, v in _knobs().items():
        assert hasattr(pd, k), k
        monkeypatch.setattr(pd, k, v)
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    if os.environ.get("G1_MATMUL_NOCHECK"):
        return
    print(f"WI_ACC {name}: {_check(out, A, B, dtype)}")


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_bitexact(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    """Snapshot defaults (the op's current plan) vs the env knobs: torch.equal; plus the accuracy check."""
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    ref = ttnn.to_torch(g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    for k, v in _knobs().items():
        assert hasattr(pd, k), k
        monkeypatch.setattr(pd, k, v)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    got = ttnn.to_torch(out)
    assert torch.equal(got, ref)
    print(f"WI_ACC {name}: {_check(out, A, B, dtype)}")


@pytest.mark.parametrize("split", [True, False], ids=["split", "no_split"])
@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_grad_vs_base(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc, split):
    """The graduation form (grad_op: kernel-only patch, grad.patch) vs the op's current kernels (wi_op defaults),
    with and without the serving write split on the writer-read walk: torch.equal; plus the accuracy check."""
    import wi_op
    import grad_op

    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    monkeypatch.setattr(wi_op.g1_matmul_program_descriptor, "OUT_SPLIT_R1A_WRITER_READS", split)
    monkeypatch.setattr(grad_op.g1_matmul_program_descriptor, "OUT_SPLIT_R1A_WRITER_READS", split)
    ref = ttnn.to_torch(wi_op.g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg))
    out = grad_op.g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    assert torch.equal(ttnn.to_torch(out), ref)
    print(f"WI_ACC {name}: {_check(out, A, B, dtype)}")
