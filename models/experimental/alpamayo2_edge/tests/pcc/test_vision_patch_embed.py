# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    group_grid,
    group_rows,
    groups,
    observation,
    reference_embeddings,
    to_device,
    to_host,
    vision_config,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.patch_embed import TtVisionPatchEmbed


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_patch_embed(device, group):
    expected = group_rows(reference_embeddings(), group)

    tt_model = TtVisionPatchEmbed(device, vision_config(), visual_state_dict())
    patches = to_device(group_rows(observation()[0], group), group, device)
    out = tt_model(patches, tt_model.position_embeddings(group_grid(group)))

    assert_pcc(expected, to_host(out, group), MODULE_PCC)
