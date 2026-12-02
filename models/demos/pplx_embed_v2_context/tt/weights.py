# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint access and setup-time weight conversion (host side, never called inside a forward).

The HF checkpoint stores the text tower under `language_model.`; `load_text_state_dict` strips that
prefix so module code sees HF `Qwen3_5TextModel` names (`layers.0.linear_attn.in_proj_qkv.weight`, ...).
Every helper here returns `LazyWeight`s: the torch -> TTNN conversion happens once, when a module
first materializes its device weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.demos.pplx_embed_v2_context.tt.config import HF_MODEL_ID, HF_REVISION, TextConfig

TEXT_PREFIX = "language_model."


def resolve_snapshot(model_id: str = HF_MODEL_ID, revision: str = HF_REVISION) -> Path:
    """Local path of the pinned HF snapshot (downloads only if it is not cached yet)."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(model_id, revision=revision, local_files_only=True))
    except Exception:
        return Path(snapshot_download(model_id, revision=revision))


def load_text_config(snapshot: Path) -> TextConfig:
    with open(snapshot / "config.json") as f:
        return TextConfig.from_hf(json.load(f)["text_config"])


def load_text_state_dict(snapshot: Path) -> dict[str, torch.Tensor]:
    """Text-tower tensors with the `language_model.` prefix stripped (fp32, as stored)."""
    from safetensors.torch import load_file

    state = {}
    for shard in sorted(snapshot.glob("model*.safetensors")):
        for k, v in load_file(str(shard)).items():
            if k.startswith(TEXT_PREFIX):
                state[k[len(TEXT_PREFIX) :]] = v
    if not state:
        raise FileNotFoundError(f"no {TEXT_PREFIX}* tensors under {snapshot}")
    return state


def substate(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    p = prefix + "."
    return {k[len(p) :]: v for k, v in state.items() if k.startswith(p)}


def require(state: dict[str, torch.Tensor], key: str, scope: str = "") -> torch.Tensor:
    if key not in state:
        raise KeyError(f"missing checkpoint tensor '{scope}{key}'")
    return state[key]


def cache_name(cache_dir: Path | None, name: str):
    return None if cache_dir is None else (Path(cache_dir), name)


def linear_weight(
    weight: torch.Tensor, device, dtype, cache_dir: Path | None = None, name: str = "", mem=None
) -> LazyWeight:
    """HF [out, in] linear weight -> TTNN [1, 1, in, out] TILE (ttnn.linear layout)."""
    return LazyWeight(
        source=weight.T.contiguous().reshape(1, 1, weight.shape[1], weight.shape[0]),
        dtype=dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=mem or ttnn.DRAM_MEMORY_CONFIG,
        cache_dir_weight_name=cache_name(cache_dir, name),
    )


def norm_weight(
    weight: torch.Tensor, device, dtype, *, zero_centered: bool, cache_dir: Path | None = None, name: str = ""
) -> LazyWeight:
    """RMSNorm gamma -> ROW_MAJOR [1, 1, dim/32, 32] (the ttnn.rms_norm gamma layout).

    zero_centered: Qwen3.5 `Qwen3_5RMSNorm` multiplies by (1 + weight); the +1 is folded in here
    (in fp32, before any dtype conversion). The GDN gated norm uses the raw weight.
    """
    w = weight.float() + 1.0 if zero_centered else weight.float()
    dim = w.shape[-1]
    return LazyWeight(
        source=w.reshape(1, 1, dim // 32, 32).contiguous(),
        dtype=dtype,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_dir_weight_name=cache_name(cache_dir, name),
    )


def row_vector(
    vec: torch.Tensor, device, dtype=ttnn.float32, cache_dir: Path | None = None, name: str = ""
) -> LazyWeight:
    """1-D per-channel parameter -> TILE [1, 1, 1, n] for broadcasting over rows."""
    return LazyWeight(
        source=vec.float().reshape(1, 1, 1, -1).contiguous(),
        dtype=dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_dir_weight_name=cache_name(cache_dir, name),
    )
