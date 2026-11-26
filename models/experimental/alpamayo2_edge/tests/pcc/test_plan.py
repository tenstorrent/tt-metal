# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.tests.common import (
    assert_pcc,
    driving_observation,
    driving_prompt,
    text_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tests.expert_common import (
    ACTIONS_PCC,
    reference_alpamayo,
)
from models.experimental.alpamayo2_edge.tt.model import TtAlpamayo2Edge

SEED = 0


@torch.no_grad()
@pytest.mark.timeout(1500)
# Headroom for the prefill's, the decode step's and the flow's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 512 << 20}], indirect=True)
def test_plan(device):
    """The whole model on the driving prompt at temperature 0 against the reference's: the same chain of
    thought, then the actions and trajectory from the same noise. The first plan compiles every program and
    captures the decode trace, the second captures the prefill and flow traces."""
    observation = driving_observation()
    history_xyz, history_rot = observation.ego_history_xyz, observation.history_rotations()
    try:
        expected = reference_alpamayo().plan(driving_prompt(), history_xyz, history_rot, temperature=0, seed=SEED)
    except ValueError as error:
        # At reduced depth the chain of thought need not end; the flow test still covers the expert's kernels.
        pytest.skip(f"reference: {error}")

    with TtAlpamayo2Edge.from_checkpoint(device, vision_config(), text_config()) as model:
        for run in ("compile", "capture"):
            plan = model.plan(driving_prompt(), history_xyz, history_rot, temperature=0, seed=SEED)
            assert (
                plan.chain_of_thought.tokens == expected.chain_of_thought.tokens
            ), f"{run}: chain of thought {plan.chain_of_thought.tokens}"
            assert_pcc(expected.actions, plan.actions, ACTIONS_PCC)
            # The positions only integrate the actions on the host, so they keep the actions' gate.
            assert_pcc(expected.xyz, plan.xyz, ACTIONS_PCC)
            logger.info(f"{run}: largest position error {float((plan.xyz - expected.xyz).abs().max()):.3f} m")
