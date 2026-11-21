# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    group_rows,
    reference_cu_seqlens,
    reference_embeddings,
    reference_tower,
    to_residual,
    to_host,
    vision_config,
    visual_state_dict,
    window_bounds,
)
from models.experimental.alpamayo2_edge.tt.vision.attention import TtVisionAttention


@torch.no_grad()
def test_vision_attention(device):
    layer = reference_tower().visual.encoder.layers[0]
    x = layer.layer_norm1(group_rows(reference_embeddings()))
    expected = layer.self_attn(x, reference_cu_seqlens())

    tt_model = TtVisionAttention(device, vision_config(), visual_state_dict(), "encoder.layers.0.self_attn.")
    out = tt_model(to_residual(x, device), window_bounds(device))

    assert_pcc(expected, to_host(out, x.shape[0]))
