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
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_layernorm(device, group):
    x = group_rows(reference_patch_embeddings(), group)
    expected = reference_tower().visual.encoder.layers[0].layer_norm1(x)

    tt_model = TtVisionLayerNorm(
        device, visual_state_dict(), "encoder.layers.0.layer_norm1.", vision_config().layer_norm_eps
    )
    out = tt_model(group_to_residual(x, group, device))

    assert_pcc(expected, group_to_host(out, group), MODULE_PCC)
