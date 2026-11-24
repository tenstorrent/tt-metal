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
from models.experimental.alpamayo2_edge.tt.vision.encoder_layer import TtVisionEncoderLayer


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_encoder_layer(device, group):
    x = group_rows(reference_patch_embeddings(), group)
    expected = reference_tower().visual.encoder.layers[0](x, reference_cu_seqlens(group))

    tt_model = TtVisionEncoderLayer(device, vision_config(), visual_state_dict(), "encoder.layers.0.")
    out = tt_model(group_to_residual(x, group, device), group_layout(group, device))

    assert_pcc(expected, group_to_host(out, group), MODULE_PCC)
