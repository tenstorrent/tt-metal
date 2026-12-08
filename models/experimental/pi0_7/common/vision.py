# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Vision helpers shared by π0.7 code and tests."""
import torch


def interp_pos(pos: torch.Tensor, size: int, patch: int = 14) -> torch.Tensor:
    """Resize a square SigLIP position table [N_old, D] to [(size/patch)^2, D].

    Bicubic, align_corners=False: identical to HF SiglipVisionEmbeddings.interpolate_pos_encoding
    (checked on Gemma3-4B at 448 px: PCC 1.0, max abs diff 0).
    """
    n_old, d = pos.shape
    g_old, g_new = int(n_old**0.5), size // patch
    if g_new == g_old:
        return pos
    grid = pos.reshape(1, g_old, g_old, d).permute(0, 3, 1, 2).float()
    grid = torch.nn.functional.interpolate(grid, size=(g_new, g_new), mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(g_new * g_new, d).to(pos.dtype)
