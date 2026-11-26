# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.host.expert_inputs import flow_noise
from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.expert_common import (
    ACTIONS_PCC,
    FLOW_ACTION_SCALE,
    action_config,
    device_caches,
    expert_config,
    reference_chain_of_thought,
    reference_expert,
)
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.weights import expert_state_dicts


@torch.no_grad()
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_expert_flow(device):
    """The whole flow over the reference's chain-of-thought cache: run op by op, captured, then replayed for
    a second noise. The reference's actions also stay as wide as ``test_action_in_proj`` covers."""
    config, actions = expert_config(), action_config()
    cache, prefix_len, rope_delta, _ = reference_chain_of_thought()
    reference = reference_expert()
    widest = []
    hook = reference.action_in_proj.register_forward_pre_hook(lambda _, args: widest.append(float(args[0].abs().max())))

    caches = device_caches(device, config, cache.keys, cache.values)
    flow = TtTracedFlow(
        device, TtActionExpert(device, config, actions, *expert_state_dicts(config)), config, actions, caches
    )
    try:
        for seed in (0, 0, 1):
            noise = flow_noise(actions, seed)
            widest.clear()
            expected = reference.sample(noise, cache, prefix_len, rope_delta)
            scale = max(widest) / float(noise.abs().max())
            logger.info(f"largest action {scale:.2f}x the noise's")
            assert scale <= FLOW_ACTION_SCALE, f"the flow's actions reach {scale:.2f}x the noise's"
            assert_pcc(expected, flow(noise, prefix_len, rope_delta), ACTIONS_PCC)
    finally:
        hook.remove()
        flow.release()
