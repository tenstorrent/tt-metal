# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PDL bilinear-upsample perf bench + guard (Refinement 3: PERF FOCUS 1, the H pass).

Every case runs the model call at the model's config and checks accuracy (helpers.LOW_FIDELITY_TOLERANCES), so the
file is a correctness test in the normal suite and a perf bench under `scripts/run_safe_pytest.sh --profile`
(device kernel ns in the profiler CSV, one op per case).

Perf tooling (environment):
  G1_MATMUL_KNOBS   'NAME=value;NAME=value' -- program-descriptor module knobs set for the run (values are Python
                    literals, else strings), e.g. "ABLATE_DEFINES='GM_ABLATE_DM+GM_ABLATE_MM';OUT_BANK_RUNS=False".
  G1_MATMUL_NOCHECK =1 skips the accuracy check (ablations produce garbage by design).
"""

from __future__ import annotations

import ast
import math
import os

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    LOW_FIDELITY_TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    quantize,
)
from ttnn.operations.g1_matmul import g1_matmul
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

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


@pytest.fixture(autouse=True)
def _apply_knobs(monkeypatch):
    for name, value in _knobs().items():
        assert hasattr(pd, name), f"unknown knob {name}"
        monkeypatch.setattr(pd, name, value)


# (id, A shape, B shape, dtype, fidelity, A / B / out memory)
CASES = [
    # PERF FOCUS 1 (feature_spec LOOSE_CASES[0]): B (the W pass output) in L1, A and the output in DRAM.
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("h_pass_bf16_l1w", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, L1, DRAM),
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),
    ("w_pass_bf16", (1, 32, 128, 256), (1, 1, 256, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
]


@pytest.mark.parametrize("name,a_shape,b_shape,dtype,fidelity,a_mc,b_mc,o_mc", CASES, ids=[c[0] for c in CASES])
def test_pdl_upsample_perf(device, name, a_shape, b_shape, dtype, fidelity, a_mc, b_mc, o_mc):
    torch.manual_seed(42)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-1])
    ta = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=a_mc)
    tb = create_ttnn_input_tensor(B, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=b_mc)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=False, math_approx_mode=True)
    out = g1_matmul(ta, tb, memory_config=o_mc, compute_kernel_config=cfg)
    if os.environ.get("G1_MATMUL_NOCHECK"):
        return
    expected = torch.matmul(quantize(A, dtype), quantize(B, dtype))
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=LOW_FIDELITY_TOLERANCES[(dtype, False)],
    )
