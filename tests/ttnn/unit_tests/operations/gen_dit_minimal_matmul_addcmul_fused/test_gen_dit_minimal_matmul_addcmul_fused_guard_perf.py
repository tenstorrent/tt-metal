# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf guard set (Refinement 3): one call per kernel path x layout x placement the perf refinements must not regress,
for `scripts/run_safe_pytest.sh --profile --no-py-zones` (device kernel time in the profiler CSV, one op per case).
Each case prints its plan (regime, blocking, split lines) and checks PCC against torch, so a knob setting that changes
a plan is also a correctness run.

GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS="NAME=VALUE;NAME=VALUE" overrides program-descriptor module knobs for the
run (as in test_gen_dit_minimal_matmul_addcmul_fused_loose_perf.py). The op itself never reads the environment.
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

KNOBS_ENV = "GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS"
_L1 = ttnn.L1_MEMORY_CONFIG
_LOFI, _HIFI2, _HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4

# (id, M, K, N, fidelity, fp32_dest_acc_en, gate kind, bias, A memory config)
GUARD = [
    ("wo_dest16", 4096, 4096, 4096, _LOFI, False, "broadcast", False, None),  # R1a, 16-bit DEST
    ("wo_full_gate", 4096, 4096, 4096, _LOFI, True, "full", False, None),  # R1a, full gate streams with the residual
    ("a_l1_1024", 1024, 4096, 4096, _HIFI2, True, "broadcast", True, _L1),  # R1a, A L1-interleaved, bias
    ("mid_full_bias", 1024, 2048, 2048, _HIFI4, True, "full", True, None),  # R1a mid M, HiFi4
    ("r1b_bank", 256, 6144, 3072, _HIFI2, True, "broadcast", False, None),  # R1b bank-local (FLUX prompt)
    ("r1e_tall", 16384, 512, 128, _HIFI2, True, "broadcast", True, None),  # R1e tall, N <= 4 tiles
    ("r1g_shortk", 4096, 256, 4096, _HIFI2, True, "broadcast", False, None),  # R1g short K, output-heavy
    # Refinement 7 (OVERLAP_EPILOGUE): multi-M-block walks re-blocked so each block's residual and output fit L1
    ("overlap_fixed", 16384, 2560, 2560, _HIFI2, True, "broadcast", True, None),  # fixed lines, 4 x 12-row blocks
    ("overlap_split", 12288, 5120, 2560, _HIFI2, True, "broadcast", True, None),  # split lines, 5 x 7-row blocks
]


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


@pytest.mark.parametrize("case", GUARD, ids=[c[0] for c in GUARD])
def test_guard_perf(device, knobs, case):
    cid, m, k, n, fidelity, fp32_dest, gate_kind, has_bias, a_mc = case
    torch.manual_seed(0)
    a = torch.randn(1, m, k)
    b = torch.randn(k, n) / 64.0
    r = torch.randn(1, m, n)
    g = torch.randn(1, m, n) if gate_kind == "full" else torch.randn(1, 1, n)
    z = torch.randn(1, n) if has_bias else None
    to = lambda t, mc=None: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG
    )
    A, B, R, G = to(a, a_mc), to(b), to(r), to(g)
    Z = to(z) if has_bias else None
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, fp32_dest_acc_en=fp32_dest, packer_l1_acc=True
    )
    out = gen_dit_minimal_matmul_addcmul_fused(A, B, 0.5, R, G, Z, compute_kernel_config=ckc)
    ttnn.synchronize_device(device)
    geom, grid, blk, _ = pd.plan(A, B, out, fp32_dest, device, R, G, Z, fidelity)
    print(
        f"GUARDCASE {cid} grid={grid.grid_m}x{grid.grid_n}/{grid.placement} "
        f"blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} "
        f"sb={blk.sb_h}x{blk.sb_w} rows={blk.rows_resident} mode={pd.operand_mode(geom, grid, blk)} r1g={blk.r1g} "
        f"split={pd.r1a_split(geom, grid, blk)} prefetch={pd.r1a_prefetch(geom, grid, blk)} out_depth={blk.out_depth}"
    )
    y = a.float() @ b.float()
    if has_bias:
        y = y + z.float()
    ref = r.float() + 0.5 * y * g.float()
    got = ttnn.to_torch(out).float().reshape(ref.shape)
    pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
    assert pcc > 0.999, f"{cid}: PCC {pcc}"
