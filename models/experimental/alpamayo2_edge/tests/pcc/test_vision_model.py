# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    VISION_MODEL_PCC,
    GROUP_IDS,
    group_grid,
    group_layout,
    group_rows,
    group_to_device,
    group_to_host,
    groups,
    reference_visual_output,
    vision_inputs,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.model import GroupInputs, TtVisionModel


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_model(device, group):
    """Patches to post-LayerNorm features."""
    expected = group_rows(reference_visual_output(), group)

    tt_model = TtVisionModel(device, vision_config(), visual_state_dict())
    inputs = GroupInputs(
        patches=group_to_device(group_rows(vision_inputs()[0], group), group, device),
        position_embeddings=tt_model.embeddings.position_embeddings(group_grid(group)),
        layout=group_layout(group, device),
    )
    out = tt_model(inputs)

    assert_pcc(expected, group_to_host(out, group), VISION_MODEL_PCC)
