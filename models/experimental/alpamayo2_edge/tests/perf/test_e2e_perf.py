# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Wall time of the whole model on the driving observation, stage by stage.

Two plans compile every program and capture the prefill, decode and flow traces. Then ``TIMED_PLANS`` plans
run from the traces and their mean wall time is the end-to-end figure. The stages are timed once more each,
from the same traces: the host's prompt from the observation, the prefill's input write and its replay, the
chain of thought (prefill, then one decode step per token), the flow's inputs built and written and its
replay, and the trajectory on the host. The plans run at temperature 0, so each draws the same chain of
thought.
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.host.expert_inputs import flow_noise
from models.experimental.alpamayo2_edge.host.prompt import build_prompt
from models.experimental.alpamayo2_edge.host.trajectory import action_to_trajectory
from models.experimental.alpamayo2_edge.tests.common import (
    driving_observation,
    prompt_config,
    text_config,
    vision_config,
)
from models.experimental.alpamayo2_edge.tt.model import TtAlpamayo2Edge
from models.experimental.alpamayo2_edge.weights import load_tokenizer

UNTIMED_PLANS = 2
TIMED_PLANS = 3
SEED = 0


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


@torch.no_grad()
@pytest.mark.timeout(1500)
# Headroom for the prefill's, the decode step's and the flow's recorded commands, not a measured size.
@pytest.mark.parametrize("device_params", [{"trace_region_size": 512 << 20}], indirect=True)
def test_e2e_perf(device):
    observation = driving_observation()
    history_xyz, history_rot = observation.ego_history_xyz, observation.history_rotations()
    tokenizer = load_tokenizer()
    prompt, prompt_s = timed(lambda: build_prompt(observation, vision_config(), prompt_config(), tokenizer))

    with TtAlpamayo2Edge.from_checkpoint(device, vision_config(), text_config()) as model:

        def plan():
            return model.plan(prompt, history_xyz, history_rot, temperature=0, seed=SEED)

        for _ in range(UNTIMED_PLANS):
            expected = plan()
        assert expected.chain_of_thought.finished, "the chain of thought must reach the expert's anchor"
        plan_s = []
        for _ in range(TIMED_PLANS):
            result, seconds = timed(plan)
            assert result.chain_of_thought.tokens == expected.chain_of_thought.tokens
            plan_s.append(seconds)

        # The prefill's host part writes the prompt's inputs; the trace replay runs the device and reads back
        # the logits.
        prefill = model.vlm.prefill_step
        _, prefill_write_s = timed(lambda: prefill.write(prompt))
        _, prefill_replay_s = timed(prefill.trace)
        chain, chain_s = timed(lambda: model.vlm.generate(prompt, temperature=0, seed=SEED))
        prefix_len = len(prompt) + len(chain.tokens)
        noise = flow_noise(model.action_config, SEED)
        flow = model.flow
        host_inputs, flow_host_s = timed(lambda: flow.host_inputs(noise, prefix_len, prompt.rope_delta))

        def write_flow_inputs():
            for host, device_tensor in zip(host_inputs, flow.inputs.tensors()):
                ttnn.copy_host_to_device_tensor(host, device_tensor)

        _, flow_write_s = timed(write_flow_inputs)
        actions, flow_replay_s = timed(flow.trace)
        _, trajectory_s = timed(
            lambda: action_to_trajectory(actions, history_xyz, history_rot, model.action_space_config)
        )

    tokens = len(chain.tokens)
    logger.info(f"prompt: {len(prompt)} tokens; chain of thought: {tokens} tokens")
    logger.info(f"host prompt          {prompt_s * 1e3:8.1f} ms")
    logger.info(f"prefill input write  {prefill_write_s * 1e3:8.1f} ms (host)")
    logger.info(f"prefill replay       {prefill_replay_s * 1e3:8.1f} ms (device, logits read back)")
    decode_s = chain_s - prefill_write_s - prefill_replay_s
    logger.info(f"chain of thought     {chain_s * 1e3:8.1f} ms (prefill and {tokens} decode steps)")
    logger.info(f"decode steps         {decode_s * 1e3:8.1f} ms ({decode_s / tokens * 1e3:.2f} ms per token)")
    logger.info(f"flow inputs, host    {flow_host_s * 1e3:8.1f} ms (mask, rotary and noise built)")
    logger.info(f"flow inputs, write   {flow_write_s * 1e3:8.1f} ms")
    logger.info(f"flow replay          {flow_replay_s * 1e3:8.1f} ms (device, actions read back)")
    logger.info(f"trajectory           {trajectory_s * 1e3:8.1f} ms")
    logger.info(
        f"plan, mean of {TIMED_PLANS}     {sum(plan_s) / len(plan_s) * 1e3:8.1f} ms "
        f"(min {min(plan_s) * 1e3:.1f}, max {max(plan_s) * 1e3:.1f})"
    )
