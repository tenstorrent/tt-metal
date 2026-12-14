# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 weights for the prefill device path: checkpoint -> layer state dict -> TTNN weight cache.

Host side: ``layer_state_dict`` reads one decoder layer through the ML4 checkpoint reader
(``reference/mistral_large_4/checkpoint.py``: Mistral-native names, fp8 block-128 dequantization, HF names) and
hands it out in the ``TtPrefillBlock`` state-dict layout the shared modules read (the reader refuses a tensor set that
differs from the layer's schedule). The routed experts stay lazy: one expert is read when it is indexed.

Device side: ``_build_layer_cache`` writes the layer's tensorbins through the shared modules' own converters, under
the same stems as ``TtPrefillBlock.build_ttnn_cache`` and placed for the stage mesh; ``layer_cache_complete`` checks
them with the runtime's own start-up check (``TtPrefillBlock.check_cache_complete`` given the config), so the build
and the start-up cannot disagree. ``build_missing_embedding_cache`` writes the token-embedding table a first stage loads.
What is cached is what the model's device path reads from a cache today:

    embed_weight                              TtParallelEmbedding (first stage)

    layer_{i}.attn_norm / ffn_norm            TtDistributedRmsNorm
    layer_{i}.mla.*  (+ mla_repl.*)           ttMLA: q_proj, the KV branch when the layer owns its KV, wkv_b1/2,
                                              o_proj, the SSMax weight (ttMLA.weight_names)
    layer_{i}.mla.indexer_*                   TtIndexer, on a ``full`` indexer layer (TtIndexer.cache_globs)
    layer_{i}.ffn.*                           TtFfn, the dense layer 0
    layer_{i}.routed_expert.local_{le}_*      TtRoutedExpert at bfloat4_b, which the MoE block reads (moe_block_ffn)

It differs from ``TtPrefillBlock.build_ttnn_cache`` in two ways, each because of what the model is:

* ttMLA's weights are converted without ``ttMLA.check_supported``, which refuses only layer configurations the forward
  cannot run (it accepts every layer of this model's config); the weights it converts do not depend on them.
* No TtMoe gate or shared-expert tensorbins: the MoE block takes the router and the shared expert from the checkpoint
  (``MistralLarge4Adapter.moe_block_nonrouted_weights``), as GLM-5.3's does, and the TtMoe gate cache needs a score
  correction bias this router does not have.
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
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer, indexer_layer_is_reused, resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE, TtRoutedExpert
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, pattern_exists, report_and_clear

# D4: the routed experts are bfloat4_b, as GLM-5.3's; the MoE block copies their bfp4 faces (moe_block_ffn).
ROUTED_EXPERT_WEIGHTS_DTYPE = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE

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


def experts_per_chip(hf_config, mesh_shape) -> int:
    """Routed experts each chip holds: the experts spread evenly over every chip of the stage mesh."""
    chips = int(mesh_shape[0]) * int(mesh_shape[1])
    if hf_config.n_routed_experts % chips:
        raise ValueError(f"{hf_config.n_routed_experts} routed experts do not divide over {chips} chips")
    return hf_config.n_routed_experts // chips


def _mla_flags(hf_config, mesh_device, tp_axis: int) -> dict:
    """ttMLA's layout choices for the layer, as ``ttMLA.build_ttnn_cache`` derives them (sparse model, no q_a norm)."""
    tp = mesh_device.shape[tp_axis]
    has_indexer = resolve_has_indexer(hf_config)
    return {
        "replicate_wkv_b1": ttMLA.replicates_wkv_b1(hf_config, tp, has_indexer),
        "replicate_wkv_b2": ttMLA.uses_all_to_all_matmul(
            hf_config, tp, has_indexer, mesh_device.arch() == ttnn.Arch.BLACKHOLE
        ),
    }


def _build_layer_cache(
    state_dict: dict,
    layer_idx: int,
    cache_path: Path,
    mesh_device,
    hf_config,
    *,
    sp_axis: int = 0,
) -> None:
    """Write the layer's tensorbins (see the module docstring) host-side, without touching device memory."""
    tp_axis = 1 - sp_axis
    cache_path = Path(cache_path)
    prefix = f"layer_{layer_idx}"
    for norm in ("attn_norm", "ffn_norm"):
        TtDistributedRmsNorm.build_ttnn_cache(
            torch_weight=state_dict[f"{norm}_weight"],
            emb_dim=hf_config.hidden_size,
            mesh_device=mesh_device,
            cache_path=cache_path,
            cache_name_prefix=f"{prefix}.{norm}",
            cluster_axis=tp_axis,
        )
    ttMLA._convert_and_cache_weights(
        state_dict["mla_weights"],
        mesh_device,
        hf_config,
        layer_idx,
        sp_axis,
        tp_axis,
        cache_path,
        device=None,
        **_mla_flags(hf_config, mesh_device, tp_axis),
    )
    if resolve_has_indexer(hf_config) and not indexer_layer_is_reused(hf_config, layer_idx):
        TtIndexer.build_ttnn_cache(
            TtIndexer.extract_host_weights(state_dict["mla_weights"]),
            cache_path,
            mesh_device,
            hf_config,
            layer_idx,
            sp_axis,
            tp_axis,
        )
    if layer_idx < hf_config.first_k_dense_replace:
        TtFfn.build_ttnn_cache(
            torch_weights=state_dict["ffn_weights"],
            mesh_device=mesh_device,
            cache_path=cache_path,
            cache_name_prefix=f"{prefix}.ffn",
            emb_dim=hf_config.hidden_size,
            hidden_dim=hf_config.intermediate_size,
            tp_axis=tp_axis,
        )
    else:
        TtRoutedExpert.build_ttnn_cache(
            state_dict["routed_expert_weights"],
            experts_per_chip(hf_config, tuple(mesh_device.shape)),
            mesh_device,
            ROUTED_EXPERT_WEIGHTS_DTYPE,
            cache_path,
            f"{prefix}.routed_expert",
            sp_axis=sp_axis,
        )


def layer_cache_complete(cache_path: Path, layer_idx: int, mesh_device, hf_config, *, sp_axis: int = 0) -> bool:
    """Whether the layer's cache is complete, from one listing: what the runtime's start-up check
    (``TtPrefillBlock.check_cache_complete`` with the config) asks for, which is the one rule for this cache, plus the
    ``mla_repl.*`` replicas ``_build_layer_cache`` writes beside the TP-sharded wkv_b files."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock

    cache_path = Path(cache_path)
    if not cache_path.is_dir():
        return False
    prefix = f"layer_{layer_idx}"
    flags = _mla_flags(hf_config, mesh_device, 1 - sp_axis)
    init_checker(cache_path)
    try:
        return TtPrefillBlock.check_cache_complete(
            cache_path,
            layer_idx,
            layer_idx < hf_config.first_k_dense_replace,
            experts_per_chip(hf_config, tuple(mesh_device.shape)),
            model_cfg=MistralLarge4Config,
            routed_expert_weights_dtype=ROUTED_EXPERT_WEIGHTS_DTYPE,
            hf_config=hf_config,
        ) and all(
            pattern_exists(f"{prefix}.mla_repl.{name}*.tensorbin", "MLA")
            for name in ("wkv_b1", "wkv_b2")
            if flags[f"replicate_{name}"]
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
        state_dict = layer_state_dict(checkpoint, layer_idx)
        _build_layer_cache(state_dict, layer_idx, cache_path, mesh_device, hf_config, sp_axis=sp_axis)
        del state_dict
        if not layer_cache_complete(cache_path, layer_idx, mesh_device, hf_config, sp_axis=sp_axis):
            raise RuntimeError(f"layer {layer_idx}: cache still incomplete at {cache_path} after the build")
        built.append(layer_idx)
    return built
