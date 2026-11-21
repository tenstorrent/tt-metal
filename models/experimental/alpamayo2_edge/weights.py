# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge checkpoint access: config and per-submodule state dicts with HF key names."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HF_REPO = "nvidia/Alpamayo2-Edge"
VISION_PREFIX = "vlm.model.visual."
PROJECTOR_PREFIX = "vlm.model.projector."


@lru_cache
def checkpoint_dir() -> Path:
    # The vision tower and projector live entirely in the first shard.
    return Path(
        snapshot_download(
            HF_REPO,
            allow_patterns=[
                "config.json",
                "processor_config.json",
                "model.safetensors.index.json",
                "00000.safetensors",
            ],
        )
    )


def load_hf_config() -> dict:
    return json.loads((checkpoint_dir() / "config.json").read_text())


def load_state_dict(prefix: str) -> dict[str, torch.Tensor]:
    """All tensors under ``prefix``, with the prefix stripped."""
    root = checkpoint_dir()
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({shard for key, shard in weight_map.items() if key.startswith(prefix)})
    assert shards, f"no tensors under {prefix!r}"
    state_dict = {}
    for shard in shards:
        with safe_open(root / shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state_dict[key[len(prefix) :]] = f.get_tensor(key)
    return state_dict
