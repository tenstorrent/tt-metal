# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    group_grid,
    group_rows,
    largest_group,
    observation,
    reference_embeddings,
    to_device,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.patch_embed import TtPatchEmbed


@torch.no_grad()
def test_vision_patch_embed(device):
    pixel_values = group_rows(observation()[0])
    expected = group_rows(reference_embeddings())

    tt_model = TtPatchEmbed(device, vision_config(), visual_state_dict())
    positions = tt_model.position_embeddings(group_grid(), largest_group().seq_len)
    out = tt_model(to_device(pixel_values, device), positions)

    assert_pcc(expected, to_host(out, expected.shape[0]))
