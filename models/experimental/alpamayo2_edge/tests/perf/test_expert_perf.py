# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Tracy harness for the action expert's flow over the reference's cache of the driving prompt's chain
of thought.

The first flow runs op by op, compiling the kernels, and is the PCC gate; the second captures the trace.
One replay runs between Tracy's ``start`` and ``stop`` signposts, so the ops report covers every Euler
step of one plan's flow, already compiled and with no host dispatch in between; its actions are checked
after the signposted region.

Run under ``python -m tracy -p -r -v -m pytest ...`` and report the ops CSV with
``tt-perf-report --tracing-mode``.
"""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.host.expert_inputs import flow_noise
from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.expert_common import (
    ACTIONS_PCC,
    action_config,
    device_caches,
    expert_config,
    reference_chain_of_thought,
    reference_expert,
)
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.weights import expert_state_dicts

SEED = 0


@torch.no_grad()
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_expert_perf(device):
    # Imported here: only the perf harness runs under Tracy.
    from tracy import signpost

    config, actions = expert_config(), action_config()
    cache, prefix_len, rope_delta, _ = reference_chain_of_thought()
    noise = flow_noise(actions, SEED)
    expected = reference_expert().sample(noise, cache, prefix_len, rope_delta)
    caches = device_caches(device, config, cache.keys, cache.values)
    flow = TtTracedFlow(
        device, TtActionExpert(device, config, actions, *expert_state_dicts(config)), config, actions, caches
    )
    try:
        assert_pcc(expected, flow(noise, prefix_len, rope_delta), ACTIONS_PCC)
        flow(noise, prefix_len, rope_delta)
        ttnn.synchronize_device(device)
        # Empties the device profiler buffers so the signposted replay starts from a clean budget.
        ttnn.ReadDeviceProfiler(device)
        signpost("start")
        replayed = flow(noise, prefix_len, rope_delta)
        signpost("stop")
        assert_pcc(expected, replayed, ACTIONS_PCC)
    finally:
        flow.release()
