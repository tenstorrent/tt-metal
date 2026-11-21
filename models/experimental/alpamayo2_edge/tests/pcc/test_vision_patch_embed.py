# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    observation,
    reference_embeddings,
    seq_len,
    to_device,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.patch_embed import TtPatchEmbed


@torch.no_grad()
def test_vision_patch_embed(device):
    pixel_values, grid_thw = observation()
    expected = reference_embeddings()

    tt_model = TtPatchEmbed(device, vision_config(), visual_state_dict())
    out = tt_model(to_device(pixel_values, device), tt_model.position_embeddings(grid_thw, seq_len()))

    assert_pcc(expected, to_host(out, expected.shape[0]))
