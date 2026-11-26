# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared setup of the action expert tests: its configs, weights and reference.

The expert has as many layers as the language model, whose cache it reads, so
``ALPAMAYO_TEXT_NUM_LAYERS`` shortens both.
"""

from functools import lru_cache

from models.experimental.alpamayo2_edge.config import ActionConfig, TextConfig
from models.experimental.alpamayo2_edge.reference.expert import ActionExpert
from models.experimental.alpamayo2_edge.tests.common import _num_layers
from models.experimental.alpamayo2_edge.weights import expert_state_dicts, load_hf_config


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
