# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the MLP Walsh-Hadamard transform (models/ttt_compat/tt/wht.py)."""

import pytest
import torch

from models.ttt_compat.tt.wht import hadamard_rotation, transform_mlp_weight


@pytest.mark.parametrize("block", [4, 16, 64])
def test_rotation_is_orthonormal(block):
    H = hadamard_rotation(256, block)
    assert torch.allclose(H @ H.T, torch.eye(256, dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("block", [4, 16, 64])
def test_transformed_mlp_matches_original(block):
    torch.manual_seed(0)
    dim, hidden = 128, 256
    x = torch.randn(8, dim)
    w1, w3, w2 = torch.randn(dim, hidden), torch.randn(dim, hidden), torch.randn(hidden, dim)

    def mlp(x, w1, w3, w2):
        return (torch.nn.functional.silu(x @ w1) * (x @ w3)) @ w2

    H = hadamard_rotation(dim, block).float()
    out = mlp(x @ H, *(transform_mlp_weight(n, w, block) for n, w in (("w1", w1), ("w3", w3), ("w2", w2)))) @ H.T
    assert torch.allclose(out, mlp(x, w1, w3, w2), rtol=1e-3, atol=1e-3)
