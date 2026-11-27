# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf tooling (not a gate): run one model shape under host-knob variants, one dispatch each, for
`run_safe_pytest.sh --profile` (device kernel time per variant in the CSV, in parametrization order)."""

from __future__ import annotations

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

CASES = {
    "vae": ((1, 1, 16384, 512), (512, 768), 3, True),
}
VARIANTS = {
    "default": {},
    "no_r1a": {"OPERAND_MCAST": False},
    "no_r1a_no_bmcast": {"OPERAND_MCAST": False, "R1_B_MCAST": False},
}


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("case", list(CASES))
def test_variant(device, monkeypatch, case, variant):
    for k, v in VARIANTS[variant].items():
        monkeypatch.setattr(pd, k, v)
    a_shape, b_shape, chunks, bias = CASES[case]
    torch.manual_seed(0)
    a = ttnn.from_torch(torch.randn(a_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.randn(b_shape) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    kw = dict(
        chunks=chunks,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
        ),
    )
    if bias:
        kw["bias_tensor"] = ttnn.from_torch(
            torch.randn(1, b_shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
    outs = g1_minimal_matmul_split(a, b, **kw)
    ttnn.synchronize_device(device)
    geom, grid, blk = None, None, None
    print("VARIANT", case, variant, [o.shape for o in outs][:1])
