# SPDX-License-Identifier: Apache-2.0
"""Test helpers (pcc, bf4 expert rounding) copied from the smanoj/glm_5.3_flash branch's tests/test_kda_block.py,
without that file's kda_block / ds_v4 imports."""

from __future__ import annotations

import torch

import ttnn

EXPERT_DTYPE = ttnn.bfloat4_b  # routed experts as deployed (precision.WEIGHT_DTYPES["routed_expert"])


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def bf16_round(t: torch.Tensor) -> torch.Tensor:
    return t.bfloat16().float()


def bf4_round_experts(module: torch.nn.Module) -> torch.nn.Module:
    """Make every routed-expert tensor exactly bfloat4_b-representable in the device layout ([E, in, out],
    16-wide shared-exponent blocks along out), so the test grades the module, not the 4-bit storage."""
    with torch.no_grad():
        for name, w in module.named_parameters():
            if name.endswith(("experts.gate_up_proj", "experts.down_proj")):
                for e in range(w.shape[0]):
                    t = w[e].detach().float().t().contiguous()
                    q = ttnn.to_torch(ttnn.from_torch(t, dtype=EXPERT_DTYPE, layout=ttnn.TILE_LAYOUT)).float()
                    w[e].copy_(q.t())
    return module
