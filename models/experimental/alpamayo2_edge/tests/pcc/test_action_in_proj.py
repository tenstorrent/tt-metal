# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.reference.expert import flow_times
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc
from models.experimental.alpamayo2_edge.tests.expert_common import (
    action_config,
    expert_config,
    in_proj_state_dict,
    reference_expert,
)
from models.experimental.alpamayo2_edge.tt.expert.action_in_proj import TtActionInProj
from models.experimental.alpamayo2_edge.tt.expert.model_config import ACTION_DTYPE, EXPERT_MEMORY_CONFIG

# Noise, as the flow starts, and actions three times wider, the largest Fourier arguments the flow
# reaches.
SCALES = {"noise": 1.0, "wide": 3.0}


@torch.no_grad()
@pytest.mark.parametrize("scale", SCALES.values(), ids=SCALES.keys())
def test_action_in_proj(device, scale):
    config = action_config()
    torch.manual_seed(0)
    x = torch.randn(config.n_waypoints, config.action_dim) * scale
    reference = reference_expert().action_in_proj

    tt_model = TtActionInProj(device, config, expert_config().hidden_size, in_proj_state_dict())
    tt_x = ttnn.from_torch(
        x[None, None], dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT, device=device, memory_config=EXPERT_MEMORY_CONFIG
    )
    for step, t in enumerate(flow_times(config.flow_steps)[:-1]):
        out = tt_model(tt_x, step)
        assert_pcc(reference(x, float(t)), ttnn.to_torch(out)[0, 0].float(), MODULE_PCC)
        ttnn.deallocate(out)
