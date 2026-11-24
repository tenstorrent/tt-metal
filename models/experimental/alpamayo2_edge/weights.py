# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge checkpoint access: config, tokenizer and per-submodule state dicts with HF key names.

Only the files a caller needs are downloaded: the config and index up front, then the
shards that hold the requested tensors.
"""

import json
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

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
