# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 weights for the prefill device path: checkpoint -> layer state dict -> TTNN weight cache.

Host side: ``layer_state_dict`` reads one decoder layer through the ML4 checkpoint reader
(``reference/mistral_large_4/checkpoint.py``: Mistral-native names, fp8 block-128 dequantization, HF names) and
hands it out in the ``TtPrefillBlock`` state-dict layout the shared modules read (the reader refuses a tensor set that
differs from the layer's schedule). The routed experts stay lazy: one expert is read when it is indexed.

The shared TtPrefillBlock writer and runtime completeness check use MistralLarge4Config.MOE_BLOCK_ONLY:
only the routed experts need tensorbins. The adapter supplies the router and shared expert from the checkpoint.
Preparation also checks for the replicated MLA weights so a resumed build avoids runtime gathers.
LeRoPE has no per-layer weight (``ML4Checkpoint.lerope_alpha`` is model-level; the adapter puts it on the config).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, pattern_exists, report_and_clear

# The reader's HF names whose TtIndexer state-dict key differs; every other attention name is already the key.
_INDEXER_KEYS = {"indexer.k_norm.bias": "indexer.k_norm_bias.weight"}

# Bump whenever conversion, dtypes or tensorbin layout change the cached weights.
CACHE_VERSION = 1
# This published cache predates the identity file. Only this directory can serve that exact download and
# format without one. Never extend or relabel it. The identity includes the consolidated index SHA-256.
_PUBLISHED_CACHE = Path(
    "/mnt/weka/model-cache/scratch/mistralai/Mistral-Large-4-Cache/prefill/mistral_large_4_bh_16dev/4x4"
)
_PUBLISHED_SOURCE = (
    "hf:f12dabdc0c1e99e7f7924461a6f308859b05af4d:dda188a5487ea7eaf23d71c8eee21d83cf1c88b3558a8198e00a5a1507d62b70"
)


def check_cache_identity(
    checkpoint: ML4Checkpoint, cache_path: Path, mesh_device, sp_axis: int, *, initialize: bool = False
) -> None:
    """Require one source and layout for the whole mesh directory, even during a partial build."""
    identity = {
        "checkpoint": checkpoint.identity,
        "version": CACHE_VERSION,
        "arch": str(mesh_device.arch()),
        "mesh": list(mesh_device.shape),
        "sp_axis": sp_axis,
    }
    marker = cache_path / "identity.json"
    if cache_path.resolve() == _PUBLISHED_CACHE and not marker.exists():
        stored = {
            "checkpoint": _PUBLISHED_SOURCE,
            "version": 1,
            "arch": str(ttnn.Arch.BLACKHOLE),
            "mesh": [4, 4],
            "sp_axis": 0,
        }
    elif initialize and not marker.exists() and not any(cache_path.iterdir()):
        # Claim an empty directory before the first tensorbin. A racing writer cannot replace this claim.
        with marker.open("x") as stream:
            json.dump(identity, stream)
        return
    else:
        try:
            stored = json.loads(marker.read_text())
        except (FileNotFoundError, ValueError) as exc:
            raise RuntimeError(
                f"Missing or invalid ML4 cache identity at {cache_path}. Use a new --cache-root."
            ) from exc
    if stored != identity:
        raise RuntimeError(
            f"ML4 cache identity mismatch at {cache_path}: expected {identity}, found {stored}. "
            "Select the matching checkpoint or prepare a new --cache-root."
        )


def _require_writable(cache_path: Path) -> None:
    if cache_path.resolve() == _PUBLISHED_CACHE:
        raise RuntimeError(f"Published ML4 cache {cache_path} is read-only. Use a new --cache-root.")


def mla_weights(attention: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The reader's attention tensors (HF names relative to ``self_attn``) under the keys ttMLA and TtIndexer read.

    The model's own tensors with no shared key keep the reader's names: ``indexer.q_input_norm.*`` and the SSMax
    ``softmax_scaling.*`` / ``indexer.softmax_scaling.*``."""
    return {_INDEXER_KEYS.get(name, name): tensor for name, tensor in attention.items()}


def layer_state_dict(checkpoint: ML4Checkpoint, layer_idx: int) -> dict:
    """One decoder layer in the ``TtPrefillBlock`` state-dict layout; the routed experts are read when indexed."""
    layer = checkpoint.layer(layer_idx)
    state_dict = {
        "attn_norm_weight": layer["input_layernorm"],
        "ffn_norm_weight": layer["post_attention_layernorm"],
        "mla_weights": mla_weights(layer["attention"]),
    }
    if "moe" in layer:
        state_dict.update(layer["moe"])  # gate_weights {"weight"}, shared_expert_weights, routed_expert_weights
    else:
        state_dict["ffn_weights"] = layer["ffn"]
    return state_dict


def layer_cache_complete(cache_path: Path, layer_idx: int, mesh_device, hf_config, *, sp_axis: int = 0) -> bool:
    """Check the runtime's required files plus the MLA replicas written for this mesh."""
    cache_path = Path(cache_path)
    if not cache_path.is_dir():
        return False
    rows, cols = mesh_device.shape
    init_checker(cache_path)
    try:
        return TtPrefillBlock.check_cache_complete(
            cache_path,
            layer_idx,
            layer_idx < hf_config.first_k_dense_replace,
            ExpertMapping.local_expert_count(hf_config.n_routed_experts, rows * cols),
            model_cfg=MistralLarge4Config,
            hf_config=hf_config,
        ) and all(
            pattern_exists(f"layer_{layer_idx}.mla_repl.{name}*.tensorbin", "MLA")
            for name in ttMLA.replicated_weight_names(
                hf_config, mesh_device, 1 - sp_axis, resolve_has_indexer(hf_config)
            )
        )
    finally:
        report_and_clear()


def build_missing_embedding_cache(
    checkpoint: ML4Checkpoint, cache_path: Path, mesh_device, hf_config, *, sp_axis: int = 0
) -> bool:
    """Write a missing first-stage token-embedding table host-side. Return whether it was built."""
    from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

    check_cache_identity(checkpoint, cache_path, mesh_device, sp_axis, initialize=True)
    if embedding_cache_complete(cache_path):
        return False
    _require_writable(cache_path)
    weight = checkpoint.tensor("tok_embeddings.weight")
    TtParallelEmbedding.build_ttnn_cache(
        weight, hf_config.vocab_size, hf_config.hidden_size, mesh_device, Path(cache_path), tp_axis=1 - sp_axis
    )
    if not embedding_cache_complete(cache_path):
        raise RuntimeError(f"embedding: cache still incomplete at {cache_path} after the build")
    return True


def embedding_cache_complete(cache_path: Path) -> bool:
    """Whether the embedding tensorbin is in ``cache_path`` (``TtParallelEmbedding.check_cache_complete``)."""
    from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding

    cache_path = Path(cache_path)
    if not cache_path.is_dir():
        return False
    init_checker(cache_path)
    try:
        return TtParallelEmbedding.check_cache_complete(cache_path)
    finally:
        report_and_clear()


def build_missing_layer_caches(
    checkpoint: ML4Checkpoint,
    layers: Sequence[int],
    cache_path: Path,
    mesh_device,
    hf_config,
    *,
    sp_axis: int = 0,
) -> list[int]:
    """Build the cache of every layer in ``layers`` whose cache is incomplete, one layer in host memory at a time.
    Returns the layers built."""
    check_cache_identity(checkpoint, cache_path, mesh_device, sp_axis, initialize=True)
    built = []
    for layer_idx in layers:
        if layer_cache_complete(cache_path, layer_idx, mesh_device, hf_config, sp_axis=sp_axis):
            logger.info(f"layer {layer_idx}: cache complete at {cache_path}")
            continue
        logger.info(f"layer {layer_idx}: reading the checkpoint and building the cache at {cache_path}")
        _require_writable(cache_path)
        TtPrefillBlock.build_ttnn_cache(
            state_dict=layer_state_dict(checkpoint, layer_idx),
            layer_idx=layer_idx,
            cache_path=cache_path,
            mesh_device=mesh_device,
            config=hf_config,
            model_cfg=MistralLarge4Config,
            sp_axis=sp_axis,
            tp_axis=1 - sp_axis,
        )
        if not layer_cache_complete(cache_path, layer_idx, mesh_device, hf_config, sp_axis=sp_axis):
            raise RuntimeError(f"layer {layer_idx}: cache still incomplete at {cache_path} after the build")
        built.append(layer_idx)
    return built
