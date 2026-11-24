# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    PATCH_MERGER_PCC,
    group_rows,
    groups,
    projector_state_dict,
    reference_tower,
    reference_visual_output,
    group_to_device,
    group_to_host,
)
from models.experimental.alpamayo2_edge.tt.vision.patch_merger import TtPatchMerger


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_patch_merger(device, group):
    x = group_rows(reference_visual_output(), group)
    expected = reference_tower().projector(x)

    tt_model = TtPatchMerger(device, vision_config(), projector_state_dict(), "")
    out = tt_model(group_to_device(x, group, device))

    assert_pcc(expected, group_to_host(out, group, vision_config().patches_per_token), PATCH_MERGER_PCC)
