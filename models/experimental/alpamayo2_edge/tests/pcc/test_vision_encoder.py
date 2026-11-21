# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    group_rows,
    reference_embeddings,
    reference_visual_output,
    to_device,
    to_host,
    vision_config,
    visual_state_dict,
    window_bounds,
)
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder


@torch.no_grad()
def test_vision_encoder(device):
    x = group_rows(reference_embeddings())
    # Frames never attend to each other, so the group's rows of the full output are the group's own output.
    expected = group_rows(reference_visual_output())

    tt_model = TtVisionEncoder(device, vision_config(), visual_state_dict())
    out = tt_model(to_device(x, device), window_bounds(device))

    assert_pcc(expected, to_host(out, x.shape[0]))
