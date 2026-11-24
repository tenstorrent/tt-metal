# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge checkpoint access: config, tokenizer and per-submodule state dicts with HF key names.

Only the files a caller needs are downloaded: the config and index up front, then the
shards that hold the requested tensors. A config with fewer layers than the checkpoint
loads only its own layers.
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


def checkpoint_state_dict(prefix: str) -> dict[str, torch.Tensor]:
    """All tensors under ``prefix``, with the prefix stripped."""
    weight_map = json.loads((_metadata_dir() / _INDEX).read_text())["weight_map"]
    shards = sorted({shard for key, shard in weight_map.items() if key.startswith(prefix)})
    assert shards, f"no tensors under {prefix!r}"
    root = _download(shards)
    state_dict = {}
    for shard in shards:
        with safe_open(root / shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state_dict[key[len(prefix) :]] = f.get_tensor(key)
    return state_dict


def _first_layers(state_dict: dict, layers_prefix: str, num_layers: int) -> dict:
    """``state_dict`` without the layers under ``layers_prefix`` from index ``num_layers`` on."""
    return {
        k: v
        for k, v in state_dict.items()
        if not k.startswith(layers_prefix) or int(k[len(layers_prefix) :].split(".")[0]) < num_layers
    }


@lru_cache
def vision_state_dicts(config: VisionConfig) -> tuple[dict, dict]:
    """The vision tower's and the projector's state dicts, down to ``config``'s encoder layers."""
    visual = _first_layers(checkpoint_state_dict(VISION_PREFIX), "encoder.layers.", config.num_hidden_layers)
    return visual, checkpoint_state_dict(PROJECTOR_PREFIX)


@lru_cache
def text_state_dicts(config: TextConfig) -> tuple[dict, dict]:
    """The language model's and ``lm_head``'s state dicts, down to ``config``'s decoder layers."""
    text = _first_layers(checkpoint_state_dict(TEXT_PREFIX), "layers.", config.num_hidden_layers)
    return text, checkpoint_state_dict(LM_HEAD_PREFIX)
