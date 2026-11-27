# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf probes: one call per LOOSE_CASES focus shape, run under `scripts/run_safe_pytest.sh --profile` to read
DEVICE KERNEL DURATION from the per-op CSV. Correctness is the acceptance test's job; this only runs the model's
call pattern (Qwen3.8 prefill: bf16 A, bfp4 B, LoFi, fp32 DEST, memory_config=DRAM, dtype=bf16)."""

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

QWEN = [
    (512, 5120, 8704),  # PERF FOCUS 1: MLP gate_up at 512 tokens
    (4096, 1536, 5120),  # PERF FOCUS 2: out_proj at 4096 tokens
    (512, 1536, 5120),
    (2048, 5120, 8704),
]


@pytest.mark.parametrize("m,k,n", QWEN, ids=[f"{m}x{k}x{n}" for m, k, n in QWEN])
def test_qwen_prefill(device, m, k, n):
    a = ttnn.from_torch(torch.randn(1, m, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.randn(k, n) / k**0.5, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
    )
    out = g1_minimal_matmul(a, b, compute_kernel_config=cfg, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
    ttnn.synchronize_device(device)
    assert list(out.shape) == [1, m, n]
