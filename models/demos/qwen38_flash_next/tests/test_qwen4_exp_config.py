# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The qwen4_exp config shim fills in what the official Qwen4ExpTextConfig derives from the checkpoint."""

from models.demos.qwen38_flash_next.tt.decoder_layer import SUPPORTED_LAYER_TYPES
from models.demos.qwen38_flash_next.tt.qwen4_exp_config import Qwen4ExpTextConfig

# As in the checkpoint: no seed / norm_topk_prob, indexer layers tagged "full_attention".
CHECKPOINT_LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]


def test_shim_applies_the_official_defaults():
    cfg = Qwen4ExpTextConfig(num_hidden_layers=4, layer_types=CHECKPOINT_LAYER_TYPES)

    assert cfg.seed == 1234
    assert cfg.norm_topk_prob is True


def test_shim_renames_indexer_layers_to_indexed_attention():
    cfg = Qwen4ExpTextConfig(num_hidden_layers=4, layer_types=CHECKPOINT_LAYER_TYPES)

    assert cfg.layer_types == ["linear_attention"] * 3 + ["indexed_attention"]
    assert set(cfg.layer_types) <= set(SUPPORTED_LAYER_TYPES)


def test_shim_keeps_values_the_checkpoint_sets():
    cfg = Qwen4ExpTextConfig(num_hidden_layers=4, layer_types=CHECKPOINT_LAYER_TYPES, seed=7)

    assert cfg.seed == 7
    # A config round trip (vLLM re-creates it in the engine process) keeps the rename.
    assert Qwen4ExpTextConfig.from_dict(cfg.to_dict()).layer_types == cfg.layer_types
