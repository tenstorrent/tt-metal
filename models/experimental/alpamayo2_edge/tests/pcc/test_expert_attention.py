# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.host.mrope import mrope_cos_sin
from models.experimental.alpamayo2_edge.reference.expert import expert_positions
from models.experimental.alpamayo2_edge.tests.common import MODULE_PCC, assert_pcc
from models.experimental.alpamayo2_edge.tests.expert_common import action_config, expert_config, reference_expert
from models.experimental.alpamayo2_edge.tt.expert.attention import TtExpertAttention
from models.experimental.alpamayo2_edge.tt.expert.inputs import host_expert_mask, host_expert_rotary
from models.experimental.alpamayo2_edge.tt.expert.model_config import EXPERT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN
from models.experimental.alpamayo2_edge.weights import expert_state_dicts

# The driving prompt's cache after its chain of thought, and its rope delta.
PREFIX_LEN, ROPE_DELTA = 3262, -2556


@torch.no_grad()
def test_expert_attention(device):
    """The action tokens over a cache prefix of random keys and values: the attention output, and the
    cache rows of the chain of thought left as they were."""
    config, n = expert_config(), action_config().n_waypoints
    torch.manual_seed(0)
    keys = torch.randn(config.num_key_value_heads, MAX_CACHE_LEN, config.head_dim)
    values = torch.randn(config.num_key_value_heads, MAX_CACHE_LEN, config.head_dim)
    x = torch.randn(n, config.hidden_size)
    cos, sin = mrope_cos_sin(config, expert_positions(PREFIX_LEN, ROPE_DELTA, n))
    expected = reference_expert().layers[0].self_attn(x, cos, sin, (keys[:, :PREFIX_LEN], values[:, :PREFIX_LEN]))

    cache = TtLayerKVCache(device, config, MAX_CACHE_LEN)
    for host, device_tensor in ((keys, cache.keys), (values, cache.values)):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(host[None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), device_tensor
        )
    tt_model = TtExpertAttention(device, config, expert_state_dicts(config)[0], "layers.0.self_attn.")
    tt_cos, tt_sin = (ttnn.to_device(t, device) for t in host_expert_rotary(config, PREFIX_LEN, ROPE_DELTA, n))
    mask = ttnn.to_device(host_expert_mask(PREFIX_LEN, MAX_CACHE_LEN, n), device)
    out = tt_model(
        ttnn.from_torch(
            x[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=EXPERT_MEMORY_CONFIG,
        ),
        tt_cos,
        tt_sin,
        mask,
        cache,
    )

    assert_pcc(expected, ttnn.to_torch(out)[0, 0].float(), MODULE_PCC)
    for host, device_tensor in ((keys, cache.keys), (values, cache.values)):
        cached = ttnn.to_torch(device_tensor)[0, :, :PREFIX_LEN].float()
        assert torch.equal(
            cached, host[:, :PREFIX_LEN].bfloat16().float()
        ), "the expert wrote over the chain of thought"
