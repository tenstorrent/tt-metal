# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf experiment b_mcast_batch_group: B pair half-exchange on the R1d batched walk (vs the op's per-core B reads).

variant "base" = the op as shipped (unpatched); "pair" = the op with the experiment's host copy (pd_exp.py) + reader
(g1_matmul_reader_exp.cpp). Perf: one op per test id under `scripts/run_safe_pytest.sh --profile --no-py-zones`.
Correctness: test_b_pair_bitexact runs both and requires bit-identical outputs (and the torch accuracy check).
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    LOW_FIDELITY_TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)

ROOT = Path(__file__).resolve().parents[7]
EXP = ROOT / "ttnn/ttnn/operations/g1_matmul/perf_experiments/b_mcast_batch_group/pd_exp.py"
_spec = importlib.util.spec_from_file_location("g1_matmul_pd_exp_b_pair", EXP)
pd_exp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pd_exp
_spec.loader.exec_module(pd_exp)
op_mod = importlib.import_module("ttnn.operations.g1_matmul.g1_matmul")

BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b
HIFI2, LOFI = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

CASES = [
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("h_pass_bf16_l1w", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, L1, DRAM),
    # batched, ragged M (10 tiles over row regions), weight / act residency variety, fp32 acc
    ("ragged_batched", (1, 7, 300, 128), (1, 7, 128, 320), BF16, ttnn.MathFidelity.HiFi4, DRAM, DRAM, DRAM),
    # multi-K-block walk (K = 1024: several K-blocks per delivery sequence)
    ("multi_kblock", (1, 2, 256, 2048), (1, 2, 2048, 256), BF8, ttnn.MathFidelity.HiFi4, DRAM, DRAM, DRAM),
    # non-aligned K (K-tail mask on the half reads), batched
    ("k_tail", (1, 8, 256, 200), (1, 8, 200, 512), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("k_tail_tall", (1, 4, 1024, 200), (1, 4, 200, 128), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("k_tail_tall_bf8", (1, 2, 2048, 72), (1, 2, 72, 96), BF8, LOFI, DRAM, L1, DRAM),
]
IDS = [c[0] for c in CASES]


def _run(variant, monkeypatch, ta, tb, o_mc, cfg):
    if variant == "pair":
        monkeypatch.setattr(op_mod, "create_program_descriptor", pd_exp.create_program_descriptor)
    else:
        monkeypatch.setattr(op_mod, "create_program_descriptor", op_mod.create_program_descriptor)
    out = op_mod.g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    monkeypatch.undo()
    return out


def _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    return A, B, ta, tb


def _cfg(fidelity, fp32):
    return ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32, math_approx_mode=True)


def _fp32(name):
    return name == "ragged_batched"


@pytest.mark.parametrize("variant", ["base", "pair"])
@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_b_pair_perf(device, monkeypatch, variant, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    n0 = len(pd_exp.B_PAIR_LOG)
    out = _run(variant, monkeypatch, ta, tb, o_mc, _cfg(fidelity, _fp32(name)))
    if variant == "pair":
        print(f"B_PAIR plan {name}: {pd_exp.B_PAIR_LOG[n0:]}")
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=IDS)
def test_b_pair_bitexact(device, monkeypatch, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    A, B, ta, tb = _inputs(device, a_shape, b_shape, dtype, a_mc, b_mc)
    cfg = _cfg(fidelity, _fp32(name))
    # Poison: a run on different B values first leaves the walk's CB slots holding WRONG B data, so a half that the
    # exchange failed to deliver cannot pass as stale-but-identical data.
    tb_poison = create_ttnn_input_tensor(
        torch.randn(b_shape) * 3.0 + 1.0, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc
    )
    _run("base", monkeypatch, ta, tb_poison, o_mc, cfg).deallocate()
    n0 = len(pd_exp.B_PAIR_LOG)
    got_t = _run("pair", monkeypatch, ta, tb, o_mc, cfg)
    ref = ttnn.to_torch(_run("base", monkeypatch, ta, tb, o_mc, cfg))
    log = pd_exp.B_PAIR_LOG[n0:]
    print(f"B_PAIR plan {name}: {log}")
    got = ttnn.to_torch(got_t)
    assert torch.equal(got, ref), f"max abs diff {(got.float() - ref.float()).abs().max()}"
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        got_t,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )
