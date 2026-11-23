# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.vision_common import (
    ENCODER_PCC,
    GROUP_IDS,
    group_layout,
    group_rows,
    groups,
    reference_embeddings,
    reference_visual_output,
    to_device,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_encoder(device, group):
    x = group_rows(reference_embeddings(), group)
    # Frames never attend to each other, so the group's rows of the full output are the group's own output.
    expected = group_rows(reference_visual_output(), group)

    tt_model = TtVisionEncoder(device, vision_config(), visual_state_dict())
    out = tt_model(to_device(x, group, device), group_layout(group, device))

    assert_pcc(expected, to_host(out, group), ENCODER_PCC)
