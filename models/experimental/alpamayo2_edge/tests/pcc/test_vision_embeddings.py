# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc, vision_config
from models.experimental.alpamayo2_edge.tests.vision_common import (
    GROUP_IDS,
    group_grid,
    group_rows,
    groups,
    vision_inputs,
    reference_patch_embeddings,
    group_to_device,
    group_to_host,
    visual_state_dict,
)
from models.experimental.alpamayo2_edge.tt.vision.embeddings import TtVisionEmbeddings


@torch.no_grad()
@pytest.mark.parametrize("group", groups(), ids=GROUP_IDS)
def test_vision_embeddings(device, group):
    expected = group_rows(reference_patch_embeddings(), group)

    tt_model = TtVisionEmbeddings(device, vision_config(), visual_state_dict(), "embeddings.")
    patches = group_to_device(group_rows(vision_inputs()[0], group), group, device)
    out = tt_model(patches, tt_model.position_embeddings(group_grid(group)))

    assert_pcc(expected, group_to_host(out, group), MODULE_PCC)
