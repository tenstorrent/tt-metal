# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    group_rows,
    groups,
    reference_patch_embeddings,
    reference_tower,
    group_to_host,
    group_to_residual,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.model_config import FC1_MATMUL, FC2_MATMUL, residual_grid
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtVisionMLP


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_mlp(device, group):
    layer = reference_tower().visual.encoder.layers[0]
    x = layer.layer_norm2(group_rows(reference_patch_embeddings(), group))
    expected = layer.mlp(x)

    tt_model = TtVisionMLP(
        device,
        visual_state_dict(),
        fc1="encoder.layers.0.mlp.fc1",
        fc2="encoder.layers.0.mlp.fc2",
        hidden_features=round_up_to_tile(vision_config().intermediate_size),
        fc1_config=FC1_MATMUL,
        fc2_config=FC2_MATMUL,
        residual=residual_grid(device, vision_config().hidden_size),
    )
    out = tt_model(group_to_residual(x, group, device))

    assert_pcc(expected, group_to_host(out, group), MODULE_PCC)
