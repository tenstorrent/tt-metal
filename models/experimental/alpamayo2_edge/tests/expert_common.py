# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared setup of the action expert tests: its configs, weights and reference.

The expert has as many layers as the language model, whose cache it reads, so
``ALPAMAYO_TEXT_NUM_LAYERS`` shortens both.
"""

from functools import lru_cache

import torch

from models.experimental.alpamayo2_edge.config import ActionConfig, TextConfig
from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.reference.expert import ActionExpert
from models.experimental.alpamayo2_edge.reference.text import KVCache
from models.experimental.alpamayo2_edge.tests.common import _num_layers, driving_prompt, prompt_config, reference_model
from models.experimental.alpamayo2_edge.weights import expert_state_dicts, load_hf_config

# The velocity compounds every expert layer, as the logits compound the language model's; the actions
# compound every flow step on top.
VELOCITY_PCC = 0.99
ACTIONS_PCC = 0.99


@lru_cache
def expert_config() -> TextConfig:
    return TextConfig.expert_from_hf_config(load_hf_config(), num_hidden_layers=_num_layers("ALPAMAYO_TEXT_NUM_LAYERS"))


@lru_cache
def action_config() -> ActionConfig:
    return ActionConfig.from_hf_config(load_hf_config())


def in_proj_state_dict() -> dict:
    return expert_state_dicts(expert_config())[1]


@lru_cache
def reference_expert() -> ActionExpert:
    return ActionExpert.from_checkpoint(expert_config(), action_config())


@lru_cache
@torch.no_grad()
def reference_chain_of_thought() -> tuple[KVCache, int, int, list[int]]:
    """The reference's cache after the driving prompt and its greedy chain of thought, the anchor decoded
    too, with the cache length, the prompt's rope delta and the chain's tokens: the expert's conditioning."""
    reference = reference_model()
    logits = reference.prefill(driving_prompt())
    tokens = []
    while True:
        tokens.append(int(mask_logits(logits, prompt_config()).argmax()))
        logits = reference.decode(tokens[-1])
        if tokens[-1] == prompt_config().future_start_id:
            return reference.cache, reference.cache.length(), reference.rope_delta, tokens
