# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    group_rows,
    reference_embeddings,
    reference_tower,
    to_residual,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtLayerNorm


@torch.no_grad()
def test_vision_layernorm(device):
    x = group_rows(reference_embeddings())
    expected = reference_tower().visual.encoder.layers[0].layer_norm1(x)

    tt_model = TtLayerNorm(device, visual_state_dict(), "encoder.layers.0.layer_norm1.", vision_config().layer_norm_eps)
    out = tt_model(to_residual(x, device))

    assert_pcc(expected, to_host(out, x.shape[0]))
