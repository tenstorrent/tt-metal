# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab smoke: the fan-out runner's chip, its grid, a generic rms_norm."""
import os

import torch
import ttnn


def test_lab_smoke(device):
    g = device.compute_with_storage_grid_size()
    print(f"LAB chip={os.environ.get('TT_METAL_VISIBLE_DEVICES')} slow={os.environ.get('TT_METAL_SLOW_DISPATCH_MODE')} "
          f"grid={g.x}x{g.y}")
    x = torch.randn(1, 1, 64, 8192)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.to_torch(ttnn.rms_norm(tx, epsilon=1e-6)).float()
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(y, ref, atol=0.05, rtol=0.05)
