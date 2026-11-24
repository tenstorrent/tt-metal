# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    group_layout,
    group_rows,
    groups,
    reference_cu_seqlens,
    reference_patch_embeddings,
    reference_tower,
    group_to_host,
    group_to_residual,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.attention import TtVisionAttention


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_attention(device, group):
    layer = reference_tower().visual.encoder.layers[0]
    x = layer.layer_norm1(group_rows(reference_patch_embeddings(), group))
    expected = layer.self_attn(x, reference_cu_seqlens(group))

    tt_model = TtVisionAttention(device, vision_config(), visual_state_dict(), "encoder.layers.0.self_attn.")
    out = tt_model(group_to_residual(x, group, device), group_layout(group, device))

    assert_pcc(expected, group_to_host(out, group), MODULE_PCC)
