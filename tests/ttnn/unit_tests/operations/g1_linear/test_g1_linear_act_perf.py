# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2 perf probe: the bias-free activation on a multi-K-block, compute-bound split, fused into the raw
K-walk's streamed last-K-block copy (`raw`) vs the helper `Out` walk fallback (`helper`: NONE_RAW_WALK off for the
call). Run under `scripts/run_safe_pytest.sh --profile --no-py-zones` and read the GenericOpDeviceOperation rows in
test order. Correctness is sanity-checked (relative RMS); the acceptance tests own correctness."""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from ttnn.operations.g1_linear import g1_linear
from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

_ACT = {"none": lambda t: t, "relu": torch.relu, "silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu}


@pytest.mark.parametrize("walk", ["raw", "helper"])
@pytest.mark.parametrize("act", ["none", "relu", "silu", "gelu"])
@pytest.mark.parametrize("m,k,n", [pytest.param(4096, 3072, 3072, id="flux_like_4096x3072x3072")])
def test_act_walk_perf(device, m, k, n, act, walk, monkeypatch):
    if walk == "helper":
        monkeypatch.setattr(pd, "NONE_RAW_WALK", False)
    torch.manual_seed(0)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(B, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
    )
    y = ttnn.to_torch(g1_linear(a, b, activation=None if act == "none" else act, compute_kernel_config=cfg)).float()
    ref = _ACT[act](A.float() @ ttnn.to_torch(b).float())
    rrms = ((y - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    assert rrms < 0.02, rrms
