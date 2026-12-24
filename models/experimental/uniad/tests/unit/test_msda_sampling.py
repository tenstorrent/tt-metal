# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Known-answer test for where multi-scale deformable attention samples.

The PCC tests compare the device helper against the reference helper, so a
bug in both (such as normalizing the sampling locations twice, #69676) would
still pass them. Here both helpers sample an 8x8 map whose channel 0 holds
each pixel's column and channel 1 its row, so the output is the sampled
position, checked against values worked out by hand.
"""

import pytest
import torch
import ttnn

from models.experimental.uniad.reference.utils import (
    multi_scale_deformable_attn_pytorch as ref_msda,
)
from models.experimental.uniad.tt.ttnn_utils import multi_scale_deformable_attn_pytorch as tt_msda

H = W = 8
HEAD_DIM = 32

# Sampling locations in [0, 1] (x, y) and the (column, row) they should read.
# With align_corners=False, pixel position = location * size - 0.5.
LOCATIONS = [
    ((0.5, 0.5), (3.5, 3.5)),
    ((0.25, 0.75), (1.5, 5.5)),
    ((0.875, 0.125), (6.5, 0.5)),
]


def _inputs(num_queries):
    rows, cols = torch.meshgrid(
        torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij"
    )
    value = torch.zeros(1, H * W, 1, HEAD_DIM)
    value[0, :, 0, 0] = cols.flatten()
    value[0, :, 0, 1] = rows.flatten()

    locs = torch.tensor([loc for loc, _ in LOCATIONS])
    expected = torch.tensor([pos for _, pos in LOCATIONS])
    idx = torch.arange(num_queries) % len(LOCATIONS)
    # (bs, queries, heads, levels, points, 2), one point with weight 1.
    sampling_locations = locs[idx].view(1, num_queries, 1, 1, 1, 2)
    attention_weights = torch.ones(1, num_queries, 1, 1, 1)
    return value, sampling_locations, attention_weights, expected[idx]


def test_reference_msda_samples_expected_positions():
    value, sampling_locations, attention_weights, expected = _inputs(len(LOCATIONS))
    spatial_shapes = torch.tensor([[H, W]])
    out = ref_msda(value, spatial_shapes, torch.tensor([0]), sampling_locations, attention_weights, 64)
    torch.testing.assert_close(out[0, :, :2], expected, atol=1e-5, rtol=0)


# 32 queries takes the grid_sample path; 1024 takes the fused
# multi_scale_deformable_attn op (_MSDA_FUSED_MIN_NQ).
@pytest.mark.parametrize("num_queries", [32, 1024], ids=["grid_sample", "fused"])
def test_ttnn_msda_samples_expected_positions(device, num_queries):
    value, sampling_locations, attention_weights, expected = _inputs(num_queries)

    def to_device(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    spatial_shapes = torch.tensor([[H, W]])
    out = tt_msda(
        to_device(value),
        spatial_shapes,
        torch.tensor([0]),
        to_device(sampling_locations),
        to_device(attention_weights),
        64,
        device,
        value_spatial_shapes_list=[(H, W)],
    )
    out = ttnn.to_torch(out).float()
    # All positions and the column/row values are exact in bfloat16.
    torch.testing.assert_close(out[0, :, :2], expected, atol=0.02, rtol=0)
