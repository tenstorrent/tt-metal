# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge checkpoint access: config, tokenizer and per-submodule state dicts with HF key names.

Only the files a caller needs are downloaded: the config and index up front, then the
shards that hold the requested tensors. A config with fewer layers than the checkpoint
reads only its own layers.
"""

import json
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from models.experimental.alpamayo2_edge.config import TextConfig, VisionConfig

HF_REPO = "nvidia/Alpamayo2-Edge"
VISION_PREFIX = "vlm.model.visual."
PROJECTOR_PREFIX = "vlm.model.projector."
TEXT_PREFIX = "vlm.model.language_model."
LM_HEAD_PREFIX = "vlm.lm_head."
# The action expert's decoder: the expert module's submodule, also named ``expert``.
EXPERT_PREFIX = "expert.expert."
ACTION_IN_PROJ_PREFIX = "expert.action_in_proj."
ACTION_OUT_PROJ_PREFIX = "expert.action_out_proj."
_INDEX = "model.safetensors.index.json"


def _download(patterns: list[str]) -> Path:
    return Path(snapshot_download(HF_REPO, allow_patterns=patterns))


@lru_cache
def _metadata_dir() -> Path:
    return _download(["config.json", _INDEX])


def load_hf_config() -> dict:
    return json.loads((_metadata_dir() / "config.json").read_text())


@lru_cache
def load_tokenizer():
    """The checkpoint's tokenizer, with its chat template."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        _download(["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])
    )


def checkpoint_state_dict(
    prefix: str, layer_prefix: str | None = None, num_layers: int | None = None
) -> dict[str, torch.Tensor]:
    """All tensors under ``prefix``, with the prefix stripped. With ``num_layers``, the layers whose keys
    continue ``layer_prefix`` with an index of ``num_layers`` or more are not read."""

    def wanted(key: str) -> bool:
        if not key.startswith(prefix):
            return False
        key = key[len(prefix) :]
        return (
            num_layers is None
            or not key.startswith(layer_prefix)
            or int(key[len(layer_prefix) :].split(".")[0]) < num_layers
        )

    weight_map = json.loads((_metadata_dir() / _INDEX).read_text())["weight_map"]
    shards = sorted({shard for key, shard in weight_map.items() if wanted(key)})
    assert shards, f"no tensors under {prefix!r}"
    root = _download(shards)
    state_dict = {}
    for shard in shards:
        with safe_open(root / shard, framework="pt") as f:
            for key in f.keys():
                if wanted(key):
                    state_dict[key[len(prefix) :]] = f.get_tensor(key)
    return state_dict


@lru_cache
def vision_state_dicts(config: VisionConfig) -> tuple[dict, dict]:
    """The vision tower's and the projector's state dicts, down to ``config``'s encoder layers."""
    visual = checkpoint_state_dict(VISION_PREFIX, "encoder.layers.", config.num_hidden_layers)
    return visual, checkpoint_state_dict(PROJECTOR_PREFIX)


@lru_cache
def text_state_dicts(config: TextConfig) -> tuple[dict, dict]:
    """The language model's and ``lm_head``'s state dicts, down to ``config``'s decoder layers."""
    text = checkpoint_state_dict(TEXT_PREFIX, "layers.", config.num_hidden_layers)
    return text, checkpoint_state_dict(LM_HEAD_PREFIX)


@lru_cache
def expert_state_dicts(config: TextConfig) -> tuple[dict, dict, dict]:
    """The action expert's decoder, action input projection and action output projection state dicts,
    down to ``config``'s decoder layers."""
    decoder = checkpoint_state_dict(EXPERT_PREFIX, "layers.", config.num_hidden_layers)
    return decoder, checkpoint_state_dict(ACTION_IN_PROJ_PREFIX), checkpoint_state_dict(ACTION_OUT_PROJ_PREFIX)
