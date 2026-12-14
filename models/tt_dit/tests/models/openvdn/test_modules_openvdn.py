# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The OpenVDN linear branch on one chip vs the CPU reference (the released code, `common.py`), as the released
checkpoints run it: anchor frames skipped, both scans from the text state. Its pieces are tested in
`test_ops_openvdn.py`; inside the hybrid attention it runs on the mesh (`test_mesh_openvdn.py`).

Full model width (hidden 5376, heads of 128) with 2 heads, the per-device head count of the 4x8 split; random weights
rounded to bf16 (the checkpoint's dtype); 17 latent frames of a 6 x 14 grid (non-square, so a swapped conv axis
shows; 84 tokens in 96-row slots) and a 64-token prompt, laid out as the frame-aligned sequence: the prompt rows,
then one slot per frame, at two placements of the frames. The reference runs in fp32.

Run: pytest models/tt_dit/tests/models/openvdn/test_modules_openvdn.py
"""

from __future__ import annotations

import pytest
import torch
from src.models.linear_attention import BidirectionalLinearBranch
from src.models.softmax_attention.window import window_bounds

import ttnn
from models.tt_dit.models.transformers.openvdn.linear_branch_openvdn import OpenVDNLinearBranch, RowInputs
from models.tt_dit.tests.models.minimax_h3.common import REAL_BLOCK_CONFIG
from models.tt_dit.tests.models.openvdn.common import (
    BF16_PCC,
    BF16_RMSE,
    CHUNK,
    LINEAR_BRANCH,
    RADIUS,
    bf16,
    check,
    round_params,
)
from models.tt_dit.utils import tensor

HIDDEN = REAL_BLOCK_CONFIG["hidden_size"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
HEADS = 2
NUM_TEXT = 64
NUM_FRAMES = 17
GRID = (6, 14)
PER_FRAME = GRID[0] * GRID[1]
SLOT = 96
NUM_VIDEO = NUM_FRAMES * PER_FRAME
# Rows between the prompt and the first frame (the audio rows in the model) in the second placement; the first puts
# them after the last frame instead, so both have the same row count, like two prompts padding to one length.
GAP = 64
ROWS = NUM_TEXT + GAP + NUM_FRAMES * SLOT

ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)


def _branch() -> BidirectionalLinearBranch:
    torch.manual_seed(0)
    branch = BidirectionalLinearBranch(HIDDEN, HEADS, HEAD_DIM, **LINEAR_BRANCH)
    branch.norm.weight.data = 1.0 + 0.5 * torch.randn(HEAD_DIM)
    return round_params(branch).eval()


def _rows(x: torch.Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """`[rows, ...]` -> `[1, 1, rows, prod(...)]` on device."""
    return tensor.from_torch(x.reshape(1, 1, x.shape[0], -1), device=device, dtype=dtype)


def _aligned(text: torch.Tensor, video: torch.Tensor, video_row: int) -> torch.Tensor:
    """Prompt rows `[T, ...]` and video rows `[F S, ...]` -> the frame-aligned rows `[ROWS, ...]`: the prompt first,
    the frame slots from `video_row`, every other row zero."""
    out = text.new_zeros(ROWS, *text.shape[1:])
    out[:NUM_TEXT] = text
    slots = out[video_row : video_row + NUM_FRAMES * SLOT].view(NUM_FRAMES, SLOT, *text.shape[1:])
    slots[:, :PER_FRAME] = video.view(NUM_FRAMES, PER_FRAME, *text.shape[1:])
    return out


@ONE_CHIP
def test_linear_branch(mesh_device: ttnn.MeshDevice) -> None:
    """The whole branch from the raw q/k/v rows and the per-row inputs the hybrid attention computes (beta, the
    frame means and gate_down(x), here on the host) to the gated readout.

    Run twice on the same rows placed two ways with the same row count (frames right after the prompt, then `GAP`
    rows later), as two requests whose prompts pad to the same length: the second must not see the first's readout
    rows, which would land in its first (anchor) frame."""
    gen = torch.Generator().manual_seed(4)
    branch = _branch()
    x = bf16(torch.randn(NUM_TEXT + NUM_VIDEO, HIDDEN, generator=gen))
    qkv = tuple(bf16(0.5 * torch.randn(NUM_TEXT + NUM_VIDEO, HEADS, HEAD_DIM, generator=gen)) for _ in range(3))
    text_x, xv = x[:NUM_TEXT], x[NUM_TEXT:]
    bounds = window_bounds(NUM_FRAMES, RADIUS, CHUNK)
    with torch.no_grad():
        expected = branch(
            xv,
            NUM_FRAMES,
            PER_FRAME,
            bounds,
            tuple(t[NUM_TEXT:] for t in qkv),
            GRID,
            skip_ends=True,
            text_x=text_x,
            text_qkv_raw=(None, qkv[1][:NUM_TEXT], qkv[2][:NUM_TEXT]),
        )
        beta = torch.sigmoid(branch.beta_proj(x))
        gate_down = branch.output_gate.down(x)
    frame_mean = xv.view(NUM_FRAMES, PER_FRAME, HIDDEN).mean(dim=1, dtype=torch.float32)

    tt = OpenVDNLinearBranch(
        hidden_size=HIDDEN, num_heads=HEADS, head_dim=HEAD_DIM, mesh_device=mesh_device, head_split=(1, 1)
    )
    tt.load_torch_state_dict(branch.state_dict())
    for video_row in (NUM_TEXT, NUM_TEXT + GAP):
        frames = slice(video_row, video_row + NUM_FRAMES * SLOT)
        rows = RowInputs(
            beta=_rows(_aligned(beta[:NUM_TEXT], beta[NUM_TEXT:], video_row)[frames], mesh_device),
            frame_mean=_rows(frame_mean, mesh_device, ttnn.float32),
            gate_down=_rows(_aligned(gate_down[:NUM_TEXT], gate_down[NUM_TEXT:], video_row), mesh_device),
            text_beta=_rows(beta[:NUM_TEXT], mesh_device),
        )
        q_heads, k_heads, v_heads = (_rows(_aligned(t[:NUM_TEXT], t[NUM_TEXT:], video_row), mesh_device) for t in qkv)
        out = tt(
            q_heads,
            k_heads,
            v_heads,
            video_row=video_row,
            frame_stride=SLOT,
            num_frames=NUM_FRAMES,
            frame_size=GRID,
            bounds=bounds,
            text=(0, NUM_TEXT),
            rows=rows,
        )
        out = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(ROWS, -1)
        name = f"linear_branch[video_row{video_row}]"
        outside = torch.cat([out[: frames.start], out[frames.stop :]])
        assert torch.count_nonzero(outside) == 0, f"{name}: rows outside the frames must stay zero"
        video = out[frames].view(NUM_FRAMES, SLOT, -1)[:, :PER_FRAME].reshape(NUM_VIDEO, -1)
        anchors = torch.cat([video[:PER_FRAME], video[-PER_FRAME:]])
        assert torch.count_nonzero(anchors) == 0, f"{name}: anchor frames must read out exactly zero"
        check(name, video, expected, pcc=BF16_PCC, rmse=BF16_RMSE)
