# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt.sparse_moe import (
    pad_sparse_expert_indices,
    pad_sparse_inputs,
    padded_sparse_tokens,
)


@pytest.mark.parametrize("n", [1000, 1025])
def test_sparse_moe_device_padding(n, device):
    """Verify sparse MoE padding values on a TTNN device."""
    padded_n = padded_sparse_tokens(n)
    h, k, e = 64, 10, 512

    x = torch.randn(1, 1, n, h, dtype=torch.bfloat16)
    w = torch.randn(1, 1, n, k, dtype=torch.bfloat16)
    ids = torch.randint(0, e, (1, 1, n, k), dtype=torch.int16)

    x_tt = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)
    w_tt = ttnn.from_torch(w, device=device, layout=ttnn.TILE_LAYOUT)
    ids_tt = ttnn.from_torch(ids, device=device, layout=ttnn.TILE_LAYOUT)

    xp, wp = pad_sparse_inputs(x_tt, w_tt, n, padded_n)
    ip = pad_sparse_expert_indices(ids_tt, n, padded_n, e)

    assert xp.shape[-2] == padded_n
    assert wp.shape[-2] == padded_n
    assert ip.shape[-2] == padded_n

    xp_cpu = ttnn.to_torch(xp)
    wp_cpu = ttnn.to_torch(wp)
    ip_cpu = ttnn.to_torch(ip)

    assert torch.equal(xp_cpu[:, :, :n, :], x)
    assert torch.equal(wp_cpu[:, :, :n, :], w)
    assert torch.equal(
        ip_cpu[:, :, :n, :].to(torch.int32),
        ids.to(torch.int32),
    )

    assert torch.count_nonzero(xp_cpu[:, :, n:, :]) == 0
    assert torch.count_nonzero(wp_cpu[:, :, n:, :]) == 0
    assert torch.all(ip_cpu[:, :, n:, :] == e)
