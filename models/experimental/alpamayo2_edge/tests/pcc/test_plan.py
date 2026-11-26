# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.config import ActionSpaceConfig
from models.experimental.alpamayo2_edge.host.trajectory import action_to_trajectory
from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    driving_observation,
    driving_prompt,
    text_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tests.expert_common import (
    ACTIONS_PCC,
    action_config,
    reference_chain_of_thought,
    reference_expert,
)
from models.experimental.alpamayo2_edge.tt.model import TtAlpamayo2Edge
from models.experimental.alpamayo2_edge.weights import load_hf_config

SEED = 0


@torch.no_grad()
@pytest.mark.timeout(1500)
# Headroom for the prefill's, the decode step's and the flow's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 512 << 20}], indirect=True)
def test_plan(device):
    """The whole model on the driving prompt at temperature 0: the reference's chain of thought, then its
    actions and trajectory from the same noise. The first plan compiles every program, the second replays
    the prefill, decode and flow traces."""
    observation = driving_observation()
    history_xyz, history_rot = observation.ego_history_xyz, observation.history_rotations()
    cache, prefix_len, rope_delta, tokens = reference_chain_of_thought()
    actions = action_config()
    noise = torch.randn(actions.n_waypoints, actions.action_dim, generator=torch.Generator().manual_seed(SEED))
    expected_actions = reference_expert().sample(noise, cache, prefix_len, rope_delta)
    space = ActionSpaceConfig.from_hf_config(load_hf_config())
    expected_xyz, _ = action_to_trajectory(expected_actions, history_xyz, history_rot, space)

    with TtAlpamayo2Edge.from_checkpoint(device, vision_config(), text_config()) as model:
        for run in ("compile", "replay"):
            plan = model.plan(driving_prompt(), history_xyz, history_rot, temperature=0, seed=SEED)
            assert plan.chain_of_thought.tokens == tokens, f"{run}: chain of thought {plan.chain_of_thought.tokens}"
            assert_pcc(expected_actions, plan.actions, ACTIONS_PCC)
            assert_pcc(expected_xyz, plan.xyz, ACTIONS_PCC)
            logger.info(f"{run}: largest position error {float((plan.xyz - expected_xyz).abs().max()):.3f} m")
