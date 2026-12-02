# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side vision input prep (no device): the grid-derived index tables equal HF's.

- bilinear position-embedding corners / weights == transformers.vision_utils.get_vision_bilinear_indices_and_weights
- rotary (row, col) positions == get_vision_position_ids
- segments (packed extents) reproduce get_vision_cu_seqlens
- rotary tables gathered at those positions == HF's cos / sin (bit-exact, fp32), and the bf16 hi + lo
  split reproduces fp32 tables to < 2^-16 relative
"""

import pytest
import torch

from models.demos.pplx_embed_v2_context.tests.vision_common import VISION_SETS
from models.demos.pplx_embed_v2_context.tt.vision.config import max_patches_per_image
from models.demos.pplx_embed_v2_context.tt.vision.inputs import (
    bilinear_indices_and_weights,
    plan_segments,
    rotary_positions,
)
from models.demos.pplx_embed_v2_context.tt.vision.position import DEFAULT_MAX_SIDE, rotary_tables, split_hi_lo

GRIDS = [
    [[1, 8, 8]],
    [[1, 32, 32]],
    [[1, 68, 50]],
    [[1, 68, 102]],
    [[1, 30, 40], [1, 4, 16]],
    [[1, 2, 1186]],
    [[1, 48, 48]],
]


@pytest.mark.parametrize("grid", GRIDS, ids=lambda g: "+".join(f"{h}x{w}" for _, h, w in g))
def test_vision_index_tables_match_hf(grid, vision_cfg):
    from transformers.vision_utils import (
        get_vision_bilinear_indices_and_weights,
        get_vision_cu_seqlens,
        get_vision_position_ids,
    )

    g = torch.tensor(grid)
    hi, hw = get_vision_bilinear_indices_and_weights(g, vision_cfg.grid_per_side, vision_cfg.spatial_merge_size)
    hpos = get_vision_position_ids(g, vision_cfg.spatial_merge_size)
    parts = [bilinear_indices_and_weights(vision_cfg, t, h, w) for t, h, w in grid]
    assert torch.equal(torch.cat([p[0] for p in parts], 1).long(), hi.long())
    assert torch.equal(torch.cat([p[1] for p in parts], 1), hw)
    pos = [rotary_positions(vision_cfg, t, h, w) for t, h, w in grid]
    assert torch.equal(torch.stack([torch.cat([p[0] for p in pos]), torch.cat([p[1] for p in pos])], -1), hpos)
    segs = plan_segments(g, vision_cfg, max_patches_per_image(vision_cfg) * 4)
    cu = get_vision_cu_seqlens(g)
    assert [s.n for s in segs] == (cu[1:] - cu[:-1]).tolist()
    assert all(s.offset % 32 == 0 and s.s_pad % 32 == 0 and s.s_pad >= s.n for s in segs)


@pytest.mark.parametrize("set_name", ["dog_512", "batch2"])
def test_vision_rotary_tables_match_hf(set_name, vision_cfg, vision_reference_for):
    ref = vision_reference_for(VISION_SETS[set_name])
    tabs = rotary_tables(vision_cfg, DEFAULT_MAX_SIDE)
    pos = [rotary_positions(vision_cfg, t, h, w) for t, h, w in ref.grid_thw.tolist()]
    row = torch.cat([p[0] for p in pos])
    col = torch.cat([p[1] for p in pos])
    cos = tabs["row_cos"][row] + tabs["col_cos"][col]
    sin = tabs["row_sin"][row] + tabs["col_sin"][col]
    assert torch.equal(cos, ref.cos), (cos - ref.cos).abs().max()
    assert torch.equal(sin, ref.sin), (sin - ref.sin).abs().max()
    for t in tabs.values():
        hi, lo = split_hi_lo(t)
        recon = hi + lo.to(torch.bfloat16).float()
        assert (recon - t).abs().max() <= 2**-16 * t.abs().max()
