# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.expert_common import (
    ACTIONS_PCC,
    action_config,
    expert_config,
    reference_chain_of_thought,
    reference_expert,
)
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN
from models.experimental.alpamayo2_edge.weights import expert_state_dicts


@torch.no_grad()
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
def test_expert_flow(device):
    """The whole flow over the reference's chain-of-thought cache: run op by op, captured, then replayed for
    a second noise."""
    config, actions = expert_config(), action_config()
    cache, prefix_len, rope_delta, _ = reference_chain_of_thought()
    reference = reference_expert()

    caches = []
    for layer_keys, layer_values in zip(cache.keys, cache.values):
        tt_cache = TtLayerKVCache(device, config, MAX_CACHE_LEN)
        for host, device_tensor in ((layer_keys, tt_cache.keys), (layer_values, tt_cache.values)):
            padded = torch.nn.functional.pad(host, (0, 0, 0, MAX_CACHE_LEN - prefix_len))[None]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), device_tensor
            )
        caches.append(tt_cache)
    flow = TtTracedFlow(
        device, TtActionExpert(device, config, actions, *expert_state_dicts(config)), config, actions, caches
    )
    try:
        for seed in (0, 0, 1):
            noise = torch.randn(actions.n_waypoints, actions.action_dim, generator=torch.Generator().manual_seed(seed))
            expected = reference.sample(noise, cache, prefix_len, rope_delta)
            assert_pcc(expected, flow(noise, prefix_len, rope_delta), ACTIONS_PCC)
    finally:
        flow.release()
