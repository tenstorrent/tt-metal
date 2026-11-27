# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""a_round_latency correctness: the proposed posted send (perf_experiments/a_round_latency/proposed) must produce a
BIT-IDENTICAL output to the real op (A rounds are a pure copy)."""
import math

import pytest
import ttnn

from ttnn.operations.g1_linear import g1_linear as real_op
from ttnn.operations.g1_linear.perf_experiments.a_round_latency.proposed import g1_linear as prop_op


@pytest.mark.parametrize(
    "m,k,n,a_l1,wdt",
    [
        (128, 5120, 8704, True, ttnn.bfloat4_b),
        (128, 4352, 5120, True, ttnn.bfloat4_b),
        (128, 5120, 3584, False, ttnn.bfloat4_b),
        (256, 5120, 8704, False, ttnn.bfloat4_b),
        (256, 6144, 9216, False, ttnn.bfloat8_b),
    ],
)
def test_bitexact(device, m, k, n, a_l1, wdt):
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(1)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    mc = ttnn.L1_MEMORY_CONFIG if a_l1 else ttnn.DRAM_MEMORY_CONFIG
    a = ttnn.from_torch(A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    b = ttnn.from_torch(B, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    r = ttnn.to_torch(real_op(a, b, dtype=ttnn.bfloat16, compute_kernel_config=cfg))
    p = ttnn.to_torch(prop_op(a, b, dtype=ttnn.bfloat16, compute_kernel_config=cfg))
    ndiff = (r != p).sum().item()
    print(f"BITEXACT {m}x{k}x{n} a_l1={a_l1}: mismatches={ndiff}")
    assert torch.equal(r, p)
