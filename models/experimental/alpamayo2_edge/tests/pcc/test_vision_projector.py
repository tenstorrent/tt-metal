# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    PROJECTOR_PCC,
    group_rows,
    groups,
    projector_state_dict,
    reference_tower,
    reference_visual_output,
    to_device,
    to_host,
    vision_config,
)
from models.experimental.alpamayo2_edge.tt.vision.projector import TtProjector


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_projector(device, group):
    x = group_rows(reference_visual_output(), group)
    expected = reference_tower().projector(x)

    tt_model = TtProjector(device, vision_config(), projector_state_dict())
    out = tt_model(to_device(x, group, device))

    assert_pcc(expected, to_host(out, group, merge=4), PROJECTOR_PCC)
