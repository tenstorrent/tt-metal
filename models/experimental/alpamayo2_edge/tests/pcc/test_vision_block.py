# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    group_layout,
    group_rows,
    groups,
    reference_cu_seqlens,
    reference_embeddings,
    reference_tower,
    to_host,
    to_residual,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.block import TtVisionBlock


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_block(device, group):
    x = group_rows(reference_embeddings(), group)
    expected = reference_tower().visual.encoder.layers[0](x, reference_cu_seqlens(group))

    tt_model = TtVisionBlock(device, vision_config(), visual_state_dict(), "encoder.layers.0.")
    out = tt_model(to_residual(x, group, device), group_layout(group, device))

    assert_pcc(expected, to_host(out, group), MODULE_PCC)
