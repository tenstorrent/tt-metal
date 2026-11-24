# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    ENCODER_PCC,
    GROUP_IDS,
    group_layout,
    group_rows,
    groups,
    reference_patch_embeddings,
    reference_encoder_output,
    group_to_residual,
    group_to_host,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_encoder(device, group):
    x = group_rows(reference_patch_embeddings(), group)
    # Frames never attend to each other, so the group's rows of the full output are the group's own output.
    expected = group_rows(reference_encoder_output(), group)

    tt_model = TtVisionEncoder(device, vision_config(), visual_state_dict(), "encoder.")
    out = tt_model(group_to_residual(x, group, device), group_layout(group, device))

    assert_pcc(expected, group_to_host(out, group), ENCODER_PCC)
