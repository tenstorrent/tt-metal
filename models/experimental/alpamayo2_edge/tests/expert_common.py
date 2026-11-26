# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared setup of the action expert tests: its configs, weights, reference and caches.

The expert has as many layers as the language model, whose cache it reads, so
``ALPAMAYO_TEXT_NUM_LAYERS`` shortens both.
"""

from functools import lru_cache

import torch

from models.experimental.alpamayo2_edge.config import ActionConfig, ActionSpaceConfig, TextConfig
from models.experimental.alpamayo2_edge.host.generation import MAX_NEW_TOKENS, Generation, generate
from models.experimental.alpamayo2_edge.reference.expert import ActionExpert
from models.experimental.alpamayo2_edge.reference.model import Alpamayo2Edge
from models.experimental.alpamayo2_edge.reference.text import KVCache
from models.experimental.alpamayo2_edge.tests.common import _num_layers, driving_prompt, prompt_config, reference_model
from models.experimental.alpamayo2_edge.tests.text_common import fill_cache
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN
from models.experimental.alpamayo2_edge.weights import expert_state_dicts, load_hf_config

# The velocity compounds every expert layer, as the logits compound the language model's; the actions
# compound every flow step on top.
VELOCITY_PCC = 0.99
ACTIONS_PCC = 0.99
# The flow's actions stay within this multiple of its noise's largest magnitude, which bounds the
# Fourier arguments of the input projection; test_expert_flow checks it on the reference.
FLOW_ACTION_SCALE = 3.0
# The driving prompt's cache rows after its full-depth chain of thought, and its rope delta: the
# conditioning the expert tests on random caches take.
PREFIX_LEN, ROPE_DELTA = 3262, -2556


@lru_cache
def expert_config() -> TextConfig:
    return TextConfig.expert_from_hf_config(load_hf_config(), num_hidden_layers=_num_layers("ALPAMAYO_TEXT_NUM_LAYERS"))


@lru_cache
def action_config() -> ActionConfig:
    return ActionConfig.from_hf_config(load_hf_config())


@lru_cache
def action_space_config() -> ActionSpaceConfig:
    return ActionSpaceConfig.from_hf_config(load_hf_config())


def in_proj_state_dict() -> dict:
    return expert_state_dicts(expert_config())[1]


@lru_cache
def reference_expert() -> ActionExpert:
    return ActionExpert.from_checkpoint(expert_config(), action_config())


def reference_alpamayo() -> Alpamayo2Edge:
    return Alpamayo2Edge(reference_model(), reference_expert(), prompt_config(), action_space_config())


@lru_cache
@torch.no_grad()
def reference_chain_of_thought() -> tuple[KVCache, int, int, Generation]:
    """The reference's cache after the driving prompt and its greedy chain of thought, with the cache length,
    the prompt's rope delta and the chain. The chain stops at ``MAX_NEW_TOKENS`` if it does not end, as at
    reduced depth; its cache still conditions the expert like a finished one."""
    reference = reference_model()
    chain = generate(
        reference.prefill(driving_prompt()),
        reference.decode,
        prompt_config(),
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0,
    )
    return reference.cache, reference.cache.length(), reference.rope_delta, chain


def device_caches(device, config: TextConfig, keys: list[torch.Tensor], values: list[torch.Tensor]) -> list:
    """One ``MAX_CACHE_LEN``-row ``TtLayerKVCache`` per layer, its first rows holding that layer's
    ``[kv_heads, rows, head_dim]`` keys and values."""
    caches = []
    for layer_keys, layer_values in zip(keys, values, strict=True):
        cache = TtLayerKVCache(device, config, MAX_CACHE_LEN)
        fill_cache(cache, layer_keys, layer_values)
        caches.append(cache)
    return caches
