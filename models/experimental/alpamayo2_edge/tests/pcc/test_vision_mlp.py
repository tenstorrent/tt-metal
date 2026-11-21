# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    group_rows,
    reference_embeddings,
    reference_tower,
    to_device,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtMLP


@torch.no_grad()
def test_vision_mlp(device):
    layer = reference_tower().visual.encoder.layers[0]
    x = layer.layer_norm2(group_rows(reference_embeddings()))
    expected = layer.mlp(x)

    tt_model = TtMLP(
        device,
        visual_state_dict(),
        fc1="encoder.layers.0.mlp.fc1",
        fc2="encoder.layers.0.mlp.fc2",
        hidden_features=round_up_to_tile(vision_config().intermediate_size),
    )
    out = tt_model(to_device(x, device))

    assert_pcc(expected, to_host(out, x.shape[0]))
