# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    VISION_TOKENS_PCC,
    vision_inputs,
    projector_state_dict,
    reference_tower,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


@torch.no_grad()
def test_vision_tower(device):
    pixel_values, grid_thw = vision_inputs()
    expected = reference_tower()(pixel_values, grid_thw)

    tt_model = TtVisionTower(device, vision_config(), visual_state_dict(), projector_state_dict())
    groups = tt_model.prepare_inputs(pixel_values, grid_thw)
    out = tt_model.tokens_to_torch(tt_model(groups), grid_thw)

    assert out.shape == expected.shape
    assert_pcc(expected, out, VISION_TOKENS_PCC)
