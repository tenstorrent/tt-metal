# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The OpenVDN linear branch's pieces on one chip vs the CPU reference (`reference_hybrid_openvdn.py`): the features
(K/V short conv, SiLU, L2 norm), the per-frame decay alpha and the text state. The whole branch runs inside the
hybrid attention, tested on the mesh (`test_mesh_openvdn.py`).

Full model width (hidden 5376, heads of 128) with 8 heads, the per-device head count of a TP 4 x SP 2 split; random
weights rounded to bf16 (the checkpoint's dtype); 17 latent frames of a 6 x 16 grid (non-square, so a swapped conv
axis shows) and a 64-token prompt. The reference runs in fp32.

Run: pytest models/tt_dit/tests/models/openvdn/test_modules_openvdn.py
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.tt_dit.models.transformers.openvdn.linear_branch_openvdn import OpenVDNLinearBranch
from models.tt_dit.tests.models.minimax_h3.common import REAL_BLOCK_CONFIG
from models.tt_dit.tests.models.openvdn import reference_hybrid_openvdn as ref_h
from models.tt_dit.tests.models.openvdn.common import (
    BF16_PCC,
    BF16_RMSE,
    FP32_PCC,
    FP32_RMSE,
    bf16,
    check,
    round_params,
)
from models.tt_dit.utils import tensor

HIDDEN = REAL_BLOCK_CONFIG["hidden_size"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
HEADS = 8
CHANNELS = HEADS * HEAD_DIM
NUM_TEXT = 64
NUM_FRAMES = 17
GRID = (6, 16)
PER_FRAME = GRID[0] * GRID[1]
NUM_VIDEO = NUM_FRAMES * PER_FRAME

ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


def _branch() -> ref_h.BidirectionalLinearBranch:
    torch.manual_seed(0)
    branch = ref_h.BidirectionalLinearBranch(HIDDEN, HEADS, HEAD_DIM)
    branch.norm.weight.data = 1.0 + 0.5 * torch.randn(HEAD_DIM)
    return round_params(branch).eval()


def _tt_branch(mesh_device, branch: ref_h.BidirectionalLinearBranch) -> OpenVDNLinearBranch:
    tt = OpenVDNLinearBranch(
        hidden_size=HIDDEN, num_heads=HEADS, head_dim=HEAD_DIM, mesh_device=mesh_device, head_split=(1, 1)
    )
    tt.load_torch_state_dict(branch.state_dict())
    return tt


def _rows(x: torch.Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """`[rows, ...]` -> `[1, 1, rows, prod(...)]` on device."""
    return tensor.from_torch(x.reshape(1, 1, x.shape[0], -1), device=device, dtype=dtype)


def _raw(rows: int, gen: torch.Generator, scale: float = 0.5) -> torch.Tensor:
    """bf16-valued raw projections `[rows, H, d]` at the scale of `to_q/k/v(x)`."""
    return bf16(scale * torch.randn(rows, HEADS, HEAD_DIM, generator=gen))


def _hidden(rows: int, gen: torch.Generator) -> torch.Tensor:
    return bf16(torch.randn(rows, HIDDEN, generator=gen))


def _to_torch(x: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float()


@ONE_CHIP
@pytest.mark.parametrize("proj", ["q", "k", "v"])
def test_linear_features(mesh_device: ttnn.MeshDevice, proj: str) -> None:
    """SiLU [+ L2 norm] of the raw projection; K and V through the 5x5 spatial + 5-tap temporal depthwise conv
    (q, which has no conv, through a unit tap)."""
    gen = torch.Generator().manual_seed(1)
    branch = _branch()
    tokens = _raw(NUM_VIDEO, gen)
    with torch.no_grad():
        expected = branch.feature(tokens, proj, NUM_FRAMES, GRID, use_conv=proj != "q")
    expected = expected.view(NUM_FRAMES, PER_FRAME, HEADS, HEAD_DIM).permute(0, 2, 1, 3)

    tt = _tt_branch(mesh_device, branch)
    out = tt.features(_rows(tokens, mesh_device), proj, NUM_FRAMES, GRID, use_conv=proj != "q")
    check(f"linear_features_{proj}", _to_torch(out), expected, pcc=BF16_PCC, rmse=BF16_RMSE)


@ONE_CHIP
def test_linear_alpha(mesh_device: ttnn.MeshDevice) -> None:
    """Per-frame decay `exp(-exp(A_log) * softplus(up(down(frame mean)) + dt_bias))`, fp32 as in the reference."""
    gen = torch.Generator().manual_seed(2)
    branch = _branch()
    xv = _hidden(NUM_VIDEO, gen)
    with torch.no_grad():
        expected = branch.frame_alpha(xv, NUM_FRAMES, PER_FRAME).reshape(NUM_FRAMES, CHANNELS)
    frame_mean = xv.view(NUM_FRAMES, PER_FRAME, HIDDEN).mean(dim=1, dtype=torch.float32)

    tt = _tt_branch(mesh_device, branch)
    out = _to_torch(tt.alpha(_rows(frame_mean, mesh_device, ttnn.float32))).reshape(NUM_FRAMES, CHANNELS)
    check("linear_alpha", out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)
    # alpha compounds over the clip, so also compare the log decay the bridge sums.
    check("linear_log_alpha", out.log(), expected.log(), pcc=FP32_PCC, rmse=FP32_RMSE)


@ONE_CHIP
def test_linear_text_state(mesh_device: ttnn.MeshDevice) -> None:
    """Half the prompt written into a zero state as one delta-rule chunk: `0.5 * B (I + A)^-1`, A and B over all
    prompt rows (no conv)."""
    gen = torch.Generator().manual_seed(3)
    branch = _branch()
    text_x, text_k, text_v = _hidden(NUM_TEXT, gen), _raw(NUM_TEXT, gen), _raw(NUM_TEXT, gen)
    with torch.no_grad():
        expected = branch.text_state(text_x, (None, text_k, text_v))
        beta = torch.sigmoid(branch.beta_proj(text_x))

    tt = _tt_branch(mesh_device, branch)
    out = tt.text_state(_rows(text_k, mesh_device), _rows(text_v, mesh_device), _rows(beta, mesh_device))
    check("linear_text_state", _to_torch(out).reshape(expected.shape), expected, pcc=BF16_PCC, rmse=BF16_RMSE)
