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
    group_layout,
)
from models.experimental.alpamayo2_edge.tt.vision.block import TtVisionBlock


@torch.no_grad()
def test_vision_block(device):
    x = group_rows(reference_embeddings())
    expected = reference_tower().visual.encoder.layers[0](x, reference_cu_seqlens())

    tt_model = TtVisionBlock(device, vision_config(), visual_state_dict(), "encoder.layers.0.")
    out = tt_model(to_residual(x, device), group_layout(device))

    assert_pcc(expected, to_host(out))
