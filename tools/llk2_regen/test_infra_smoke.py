# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Small 1.0 ttnn ops on one device: the base-build smoke test and the kernel set of the byte-identical check.

Usage: pytest tools/llk2_regen/test_infra_smoke.py [-k add|matmul|sdpa|sum|exp|gelu]

Covers eltwise binary (add), matmul, SDPA, a reduce (sum) and SFPU unaries (exp, gelu); each is compared to torch.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def to_tt(t, device, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def test_add(device):
    torch.manual_seed(0)
    a, b = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16), torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    out = ttnn.to_torch(ttnn.add(to_tt(a, device), to_tt(b, device)))
    assert_with_pcc(a.float() + b.float(), out.float(), 0.9999)


def test_matmul(device):
    torch.manual_seed(0)
    a, b = torch.randn(1, 1, 128, 256, dtype=torch.bfloat16), torch.randn(1, 1, 256, 192, dtype=torch.bfloat16)
    out = ttnn.to_torch(ttnn.matmul(to_tt(a, device), to_tt(b, device)))
    assert_with_pcc(a.float() @ b.float(), out.float(), 0.999)


def test_sdpa(device):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 128, 64, dtype=torch.bfloat16) for _ in range(3))
    cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(), q_chunk_size=64, k_chunk_size=64
    )
    out = ttnn.transformer.scaled_dot_product_attention(
        to_tt(q, device), to_tt(k, device), to_tt(v, device), is_causal=True, program_config=cfg
    )
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
    assert_with_pcc(expected, ttnn.to_torch(out).float(), 0.998)


def test_sum(device):
    torch.manual_seed(0)
    a = torch.randn(1, 1, 64, 256, dtype=torch.bfloat16)
    out = ttnn.to_torch(ttnn.sum(to_tt(a, device), dim=-1, keepdim=True))
    assert_with_pcc(a.float().sum(dim=-1, keepdim=True), out.float(), 0.999)


@pytest.mark.parametrize("op", ["exp", "gelu"])
def test_unary(device, op):
    torch.manual_seed(0)
    a = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    out = ttnn.to_torch(getattr(ttnn, op)(to_tt(a, device)))
    expected = torch.exp(a.float()) if op == "exp" else torch.nn.functional.gelu(a.float())
    assert_with_pcc(expected, out.float(), 0.999)
