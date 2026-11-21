# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    observation,
    projector_state_dict,
    reference_tower,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


@torch.no_grad()
def test_vision_model(device):
    pixel_values, grid_thw = observation()
    expected = reference_tower()(pixel_values, grid_thw)

    tt_model = TtVisionTower(device, vision_config(), visual_state_dict(), projector_state_dict())
    inputs = tt_model.prepare_inputs(pixel_values, grid_thw)
    out = tt_model(inputs)

    assert inputs.num_tokens == expected.shape[0]
    assert_pcc(expected, to_host(out, inputs.num_tokens))
