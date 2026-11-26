# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.reference.expert import expert_positions, flow_times
from models.experimental.alpamayo2_edge.reference.text import KVCache
from models.experimental.alpamayo2_edge.tests.common import assert_pcc
from models.experimental.alpamayo2_edge.tests.expert_common import (
    VELOCITY_PCC,
    action_config,
    expert_config,
    reference_expert,
)
from models.experimental.alpamayo2_edge.tt.expert.inputs import host_expert_mask, host_expert_rotary
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.model_config import ACTION_DTYPE, EXPERT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN
from models.experimental.alpamayo2_edge.weights import expert_state_dicts

# The driving prompt's cache after its chain of thought, and its rope delta.
PREFIX_LEN, ROPE_DELTA = 3262, -2556


@torch.no_grad()
@pytest.mark.parametrize("step", [0, 5])
def test_action_expert_velocity(device, step):
    """One flow step's velocity at noisy actions, over every layer's cache prefix of random keys and values."""
    config, actions = expert_config(), action_config()
    n = actions.n_waypoints
    torch.manual_seed(0)
    shape = (config.num_hidden_layers, config.num_key_value_heads, PREFIX_LEN, config.head_dim)
    keys, values = torch.randn(shape), torch.randn(shape)
    x = torch.randn(n, actions.action_dim)
    reference_cache = KVCache(config.num_hidden_layers)
    reference_cache.keys, reference_cache.values = list(keys), list(values)
    cos, sin = mrope_cos_sin(config, expert_positions(PREFIX_LEN, ROPE_DELTA, n))
    t = float(flow_times(actions.flow_steps)[step])
    expected = reference_expert().velocity(x, t, reference_cache, PREFIX_LEN, cos, sin)

    caches = []
    for layer_keys, layer_values in zip(keys, values):
        cache = TtLayerKVCache(device, config, MAX_CACHE_LEN)
        for host, device_tensor in ((layer_keys, cache.keys), (layer_values, cache.values)):
            padded = torch.nn.functional.pad(host, (0, 0, 0, MAX_CACHE_LEN - PREFIX_LEN))[None]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), device_tensor
            )
        caches.append(cache)
    tt_model = TtActionExpert(device, config, actions, *expert_state_dicts(config))
    tt_cos, tt_sin = (ttnn.to_device(t, device) for t in host_expert_rotary(config, PREFIX_LEN, ROPE_DELTA, n))
    mask = ttnn.to_device(host_expert_mask(PREFIX_LEN, MAX_CACHE_LEN, n), device)
    tt_x = ttnn.from_torch(
        x[None, None], dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT, device=device, memory_config=EXPERT_MEMORY_CONFIG
    )
    out = tt_model.velocity(tt_x, step, tt_cos, tt_sin, mask, caches)

    assert_pcc(expected, ttnn.to_torch(out)[0, 0].float(), VELOCITY_PCC)
