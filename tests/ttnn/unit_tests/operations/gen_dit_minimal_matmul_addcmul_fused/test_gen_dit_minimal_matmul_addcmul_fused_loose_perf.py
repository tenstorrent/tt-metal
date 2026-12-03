# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf probe over the model calls (feature_spec LOOSE_CASES): one call per case at the model's config, for
`scripts/run_safe_pytest.sh --profile --no-py-zones` (device kernel time in the profiler CSV). Correctness is the golden
suite's job; this only runs the op.

GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS="NAME=VALUE;NAME=VALUE" overrides program-descriptor module knobs for the
run (perf tooling: e.g. ABLATE_DEFINES=CKL_ELTWISE_CHAIN_SKIP_COMPUTE, EPILOGUE_CYCLES_PER_TILE=400). The op itself
never reads the environment.
"""

import ast
import os

import pytest
import torch
import ttnn

from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)
from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.feature_spec import LOOSE_CASES

KNOBS_ENV = "GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS"


def _case_id(case):
    a, b, _ = case["inputs"]
    return f"M{a[-2] * (a[0] if len(a) > 2 else 1)}_K{a[-1]}_N{b[-1]}"


@pytest.fixture
def knobs(monkeypatch):
    for item in filter(None, os.environ.get(KNOBS_ENV, "").split(";")):
        name, value = item.split("=", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass  # a bare string (ABLATE_DEFINES)
        assert hasattr(pd, name), name
        monkeypatch.setattr(pd, name, value)


@pytest.mark.parametrize("case", LOOSE_CASES, ids=[_case_id(c) for c in LOOSE_CASES])
def test_loose_perf(device, knobs, case):
    a_shape, b_shape, g_shape = case["inputs"]
    ex = case["extras"]
    n = b_shape[-1]
    to = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    A = to(torch.randn(a_shape))
    B = to(torch.randn(b_shape) / 64.0, case["weight_dtype"])
    R = to(torch.randn(list(a_shape[:-1]) + [n]), case["weight_dtype"])
    G = to(torch.randn(g_shape), case["gate_dtype"])
    Z = to(torch.randn(1, n), case["weight_dtype"]) if case["bias"] == "bias" else None
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ex["math_fidelity"],
        math_approx_mode=ex.get("math_approx_mode", False),
        fp32_dest_acc_en=case["fp32_dest_acc_en"],
        packer_l1_acc=True,
    )
    out = gen_dit_minimal_matmul_addcmul_fused(A, B, ex.get("scalar", 1.0), R, G, Z, compute_kernel_config=ckc)
    ttnn.synchronize_device(device)
    geom, grid, blk, _ = pd.plan(A, B, out, case["fp32_dest_acc_en"], device, R, G, Z, ex["math_fidelity"])
    print(
        f"PERFCASE {_case_id(case)} roofline_ns={ex.get('roofline_ns')} stock_ns={ex.get('achievable_ns')} "
        f"grid={grid.grid_m}x{grid.grid_n}/{grid.placement} core={grid.core_m_tiles}x{grid.core_n_tiles} "
        f"blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w} "
        f"rows={blk.rows_resident} mode={pd.operand_mode(geom, grid, blk)} r1g={blk.r1g} split={pd.r1a_split(geom, grid, blk)}"
    )
