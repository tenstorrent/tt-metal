# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3 checkpoint keys, in the shape the TT modules read.

`utils/transformer_helpers.py::extract_layer_state_dict` cannot be extended to K3 and has to be
replaced for it: it is written against DeepSeek's `layers.{i}.mlp.*` / `layers.{i}.self_attn.*`
layout, assumes every layer is MLA, and emits none of `latent_weights`, `g_proj`, the KDA tensors or
the AttnRes queries. K3 renames the MoE module (`block_sparse_moe`), renames the routed experts
(`w1`/`w3`/`w2` rather than gate/up/down), adds a low-rank latent pair around them, and puts a
different attention in 69 of its 93 layers.

**Two checkpoints, two key roots.** The published MXFP4 checkpoint is a multimodal wrapper and
spells everything `language_model.model.…`; the dequantized export strips the wrapper and uses
`model.…`. Only the dequantized one loads end to end — nothing in this repo dequantizes MXFP4 — but
the quantized one is the right source for anything `quantization_config.ignore` covers (all of
`self_attn`, the shared expert, layer 0's dense MLP, `lm_head`), which is why both must work. The
root is read off the index rather than guessed, and `language_model.model.` is tried first because
`model.` is its suffix and would otherwise match the wrapped keys too.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config, kimi_k3_kda_config
from models.demos.deepseek_v3_d_p.tests.kda.checkpoint_utils import load_kda_layer_state_dict, resolve_model_root
from models.demos.deepseek_v3_d_p.tt.kda.config import KIMI_K3_PROJECTION_DTYPE
from models.demos.deepseek_v3_d_p.tt.kda.weights import current_cache_globs as kda_current_cache_globs
from models.demos.deepseek_v3_d_p.tt.kimi_k3.cache_layout import checkpoint_cache_key
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import gate_bias_cache_name, gate_bias_centered
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_enabled
from models.demos.deepseek_v3_d_p.utils.checkpoint import load_tensors
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import FastCacheChecker

# What each TT module reads out of a layer's state dict. Kept here rather than inline so the map
# from checkpoint name to TT name is in one place and can be read against the modules.
LAYER_NORM_KEYS = {
    "attn_norm_weight": "input_layernorm.weight",
    "ffn_norm_weight": "post_attention_layernorm.weight",
}

# `TtFfn` (layer 0's dense MLP) and `TtSharedExpert` both take gate/up/down under these names.
DENSE_FFN_KEYS = {
    "gate_proj": "mlp.gate_proj.weight",
    "up_proj": "mlp.up_proj.weight",
    "down_proj": "mlp.down_proj.weight",
}

# ttMLA's seven dense weights, plus `g_proj` — K3 sets `mla_use_output_gate`, and `ttMLA` only looks
# for `g_proj` when it does. `TtPrefillBlock.check_cache_complete` does NOT pass has_output_gate, so
# a K3 cache missing g_proj reports complete and the layer silently loads a placeholder; the K3
# stack has to check it itself.
MLA_KEYS = {
    "q_a_proj.weight": "self_attn.q_a_proj.weight",
    "q_a_layernorm.weight": "self_attn.q_a_layernorm.weight",
    "q_b_proj.weight": "self_attn.q_b_proj.weight",
    "kv_a_proj_with_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight": "self_attn.kv_a_layernorm.weight",
    "kv_b_proj.weight": "self_attn.kv_b_proj.weight",
    "o_proj.weight": "self_attn.o_proj.weight",
    "g_proj.weight": "self_attn.g_proj.weight",
}

# K3.1's DSA indexer, on every attention layer, under `TtIndexer.WEIGHT_NAMES`. The checkpoint stores the
# LayerNorm key's bias as `k_norm.bias`; `TtIndexer` reads it from its own `k_norm_bias.weight` slot. The
# checkpoint's [out, in] shapes are the host shapes `TtIndexer` transposes itself: wq_b [32*128, 1536],
# wk [128, 7168], weights_proj [32, 7168], k_norm weight and bias [128].
INDEXER_KEYS = {
    "indexer.wq_b.weight": "self_attn.indexer.wq_b.weight",
    "indexer.wk.weight": "self_attn.indexer.wk.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "indexer.k_norm_bias.weight": "self_attn.indexer.k_norm.bias",
    "indexer.weights_proj.weight": "self_attn.indexer.weights_proj.weight",
}

GATE_KEYS = {
    "weight": "block_sparse_moe.gate.weight",
    "e_score_correction_bias": "block_sparse_moe.gate.e_score_correction_bias",
}

SHARED_EXPERT_KEYS = {
    "gate_proj": "block_sparse_moe.shared_experts.gate_proj.weight",
    "up_proj": "block_sparse_moe.shared_experts.up_proj.weight",
    "down_proj": "block_sparse_moe.shared_experts.down_proj.weight",
}

# LatentMoE's low-rank pair around the routed experts. `down_proj` takes 7168 -> 3584 on the way in
# and `up_proj` 3584 -> 7168 on the way out, so the checkpoint's [3584, 7168] and [7168, 3584] are
# already in torch's (out, in) convention and need no transpose.
LATENT_KEYS = {
    "down_proj": "block_sparse_moe.routed_expert_down_proj.weight",
    "up_proj": "block_sparse_moe.routed_expert_up_proj.weight",
    "norm": "block_sparse_moe.routed_expert_norm.weight",
}

# The checkpoint's routed experts are w1/w3/w2, not gate/up/down. `KimiBlockSparseMLP.forward` is
# `w2(act(w1(h)) * w3(h))`, so w1 is the gate, w3 the up and w2 the down.
ROUTED_EXPERT_KEYS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


def layer_prefix(checkpoint_dir: Path, layer_idx: int) -> str:
    return f"{resolve_model_root(Path(checkpoint_dir))}layers.{layer_idx}."


def has_indexer(model_cfg: type) -> bool:
    """Whether the model's attention layers carry a DSA indexer (K3.1, not K3)."""
    return getattr(model_cfg, "INDEX_N_HEADS", None) is not None


def load_attention_weights(
    checkpoint_dir: Path, layer_idx: int, *, model_cfg: type = KimiK3Config, kda_checkpoint_dir: Path | None = None
) -> dict:
    """The layer's attention weights: `{"mla_weights": ...}` (with the indexer when the model has one) or
    `{"kda_weights": ...}`."""
    if layer_idx not in model_cfg.mla_layer_ids():
        return {
            "kda_weights": load_kda_layer_state_dict(
                Path(kda_checkpoint_dir or checkpoint_dir), layer_idx, kimi_k3_kda_config()
            )
        }
    keys = MLA_KEYS | INDEXER_KEYS if has_indexer(model_cfg) else MLA_KEYS
    prefix = layer_prefix(Path(checkpoint_dir), layer_idx)
    return {"mla_weights": load_tensors(checkpoint_dir, {alias: prefix + key for alias, key in keys.items()})}


def load_layer_state_dict(
    checkpoint_dir: Path,
    layer_idx: int,
    *,
    model_cfg: type = KimiK3Config,
    kda_checkpoint_dir: Path | None = None,
) -> dict:
    """One Kimi-K3 layer in the shape `TtKimiK3Block` reads.

    `kda_checkpoint_dir` exists because the two checkpoints are not interchangeable per-tensor: the
    routed experts are MXFP4 in the published one and only the dequantized export has them as bf16,
    while everything `quantization_config.ignore` covers is bf16 in both. A caller with both on the
    box can take the attention from whichever is closer to hand.
    """
    checkpoint_dir = Path(checkpoint_dir)
    prefix = layer_prefix(checkpoint_dir, layer_idx)
    is_moe = layer_idx >= model_cfg.NUM_DENSE_LAYERS

    wanted = {alias: prefix + key for alias, key in LAYER_NORM_KEYS.items()}
    if is_moe:
        wanted.update({f"gate::{alias}": prefix + key for alias, key in GATE_KEYS.items()})
        wanted.update({f"shared::{alias}": prefix + key for alias, key in SHARED_EXPERT_KEYS.items()})
        wanted.update({f"latent::{alias}": prefix + key for alias, key in LATENT_KEYS.items()})
    else:
        wanted.update({f"ffn::{alias}": prefix + key for alias, key in DENSE_FFN_KEYS.items()})

    flat = load_tensors(checkpoint_dir, wanted)

    def group(tag: str) -> dict[str, torch.Tensor]:
        return {alias.split("::", 1)[1]: tensor for alias, tensor in flat.items() if alias.startswith(f"{tag}::")}

    state_dict: dict = {
        "attn_norm_weight": flat["attn_norm_weight"],
        "ffn_norm_weight": flat["ffn_norm_weight"],
    }
    state_dict.update(
        load_attention_weights(checkpoint_dir, layer_idx, model_cfg=model_cfg, kda_checkpoint_dir=kda_checkpoint_dir)
    )
    if is_moe:
        state_dict["gate_weights"] = group("gate")
        state_dict["shared_expert_weights"] = group("shared")
        state_dict["latent_weights"] = group("latent")
    else:
        state_dict["ffn_weights"] = group("ffn")
    return state_dict


def load_routed_expert_weights(checkpoint_dir: Path, layer_idx: int, num_experts: int) -> list[dict]:
    """The layer's routed experts, renamed from the checkpoint's `w1`/`w3`/`w2`.

    Held apart from `load_layer_state_dict` because this is the whole cost of a K3 layer: 896
    experts at 33.0 M parameters each is ~59 GB of bf16 for ONE layer, against a few hundred MB for
    everything else in the layer put together. A caller converting layer by layer wants to decide
    when to pay it.
    """
    prefix = layer_prefix(Path(checkpoint_dir), layer_idx)
    wanted = {
        f"{expert}::{alias}": f"{prefix}block_sparse_moe.experts.{expert}.{ckpt}.weight"
        for expert in range(num_experts)
        for alias, ckpt in ROUTED_EXPERT_KEYS.items()
    }
    flat = load_tensors(Path(checkpoint_dir), wanted)
    return [{alias: flat[f"{expert}::{alias}"] for alias in ROUTED_EXPERT_KEYS} for expert in range(num_experts)]


# --- TTNN weight cache -----------------------------------------------------------------------
#
# Building a Kimi-K3 layer from the checkpoint costs ~59 GB of host reads for its 896 routed experts
# plus a bfloat4_b conversion of 28 experts per chip, and the depth ladder pays it again at every
# rung: L12 spends over an hour on weights before the first token moves. Every component in the
# stack already accepts `weight_cache_path` and already writes its tensorbins when given one, so the
# only missing piece is knowing whether a layer's cache is COMPLETE — and therefore whether the
# checkpoint needs opening at all.
#
# The obvious implementation, composing each component's own `check_cache_complete`, is the one to
# avoid. Those checks are per-component and easy to get subtly wrong, and being wrong is not a
# failure but a silently wrong model: a cache missing MLA's `g_proj` reports complete and the layer
# loads a `torch.empty` placeholder. That exact bug was already found once in this bring-up.
#
# So completeness is recorded rather than inferred. A layer's marker is written only after the layer
# has been built end to end from real weights, which is the only moment its cache is known good. The
# marker path carries the checkpoint identity and the mesh geometry, so a different checkpoint, mesh
# or TP axis simply misses and rebuilds instead of loading someone else's tensors.

_CACHE_ENV = "TT_KIMI_K3_PREFILL_TTNN_CACHE"

# On the Weka scratch share, under the vendor prefix like every other model cache there and
# alongside Kimi-K2.7's `Kimi-K2_7-Code-Cache/`. This is a DEFAULT rather than a requirement: the
# point of a cache is that every run benefits without anyone remembering an environment variable,
# and `$TT_KIMI_K3_PREFILL_TTNN_CACHE` still relocates it (or disables it, if set empty).
_DEFAULT_CACHE = Path("/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3-Cache/Kimi-K3-Cache-prefill")


def cache_root(checkpoint_dir: Path, mesh_shape: tuple[int, int], tp_axis: int) -> Path | None:
    """Where this (checkpoint, mesh, tp_axis) keeps its tensorbins, or None if caching is off.

    Defaults to the models share so runs pick it up with no configuration; set
    `$TT_KIMI_K3_PREFILL_TTNN_CACHE` to relocate it, or to the empty string to disable caching. A
    None return is always safe to pass straight through as `weight_cache_path`.
    """
    override = os.getenv(_CACHE_ENV)
    if override == "":
        return None  # explicitly empty disables caching, for a run that must build from weights
    root = Path(override) if override else _DEFAULT_CACHE
    rows, columns = mesh_shape
    path = root / f"kimi_k3_bh_{rows * columns}dev" / checkpoint_cache_key(checkpoint_dir, mesh_shape, tp_axis)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        # An unwritable share should slow a run down, not fail it.
        logger.warning(f"KDA/K3 weight cache unavailable at {path} ({error}); building from the checkpoint")
        return None
    return path


def _marker(root: Path, layer_idx: int) -> Path:
    return root / f".layer_{layer_idx}.complete"


def _marker_exists(root: Path | None, layer_idx: int) -> bool:
    return root is not None and _marker(root, layer_idx).is_file()


def _attention_cache_globs(layer_idx: int, model_cfg: type) -> tuple[str, ...]:
    """One glob per attention tensorbin of the layer in its current format: a KDA layer's in the current KDA cache
    format (projections at `KIMI_K3_PROJECTION_DTYPE`), and an attention layer's indexer (dtype-pinned by
    `TtIndexer`) when the model has one."""
    if layer_idx not in model_cfg.mla_layer_ids():
        return kda_current_cache_globs(f"layer_{layer_idx}.kda", kimi_k3_kda_config(), KIMI_K3_PROJECTION_DTYPE)
    return TtIndexer.cache_globs(f"layer_{layer_idx}.mla") if has_indexer(model_cfg) else ()


def layer_is_stale(
    root: Path | None, layer_idx: int, model_cfg: type = KimiK3Config, *, listing: FastCacheChecker | None = None
) -> bool:
    """A marked layer whose attention tensorbins are not all present in their current format.

    Its marker predates a KDA cache format change, was written for an attention layer before its indexer was
    built (it would otherwise load `torch.empty` placeholders as indexer weights), or a rebuild was interrupted.
    Every other tensorbin of the layer is still good, so only the attention weights need rebuilding.

    `listing` is a `FastCacheChecker` over `root` that a caller checking many layers lists once and passes to every
    call; it must not outlive a write to `root`. Without one, this lists `root` itself, only if the layer is marked.
    """
    if not _marker_exists(root, layer_idx):
        return False
    listing = listing if listing is not None else FastCacheChecker(root)
    return not all(
        listing.pattern_exists(pattern, "K3 attention") for pattern in _attention_cache_globs(layer_idx, model_cfg)
    )


def _ttmoe_only_cache_globs(layer_idx: int, model_cfg: type) -> tuple[str, ...]:
    """One glob per tensorbin TtMoe loads and the MoE block neither writes nor reads: the router, the shared expert and
    the latent projections (what TtMoe.check_cache_complete asks for besides the routed experts)."""
    if layer_idx < model_cfg.NUM_DENSE_LAYERS:
        return ()
    prefix = f"layer_{layer_idx}"
    return (
        f"{prefix}.gate.weight*.tensorbin",
        f"{prefix}.gate.{gate_bias_cache_name(gate_bias_centered(model_cfg))}_dtype*.tensorbin",
        *(f"{prefix}.shared_expert.{proj}*.tensorbin" for proj in ("gate_proj", "up_proj", "down_proj")),
        *(f"{prefix}.latent_proj.{proj}*.tensorbin" for proj in ("down_proj", "up_proj")),
        *([f"{prefix}.latent_proj.norm_weight*.tensorbin"] if model_cfg.LATENT_MOE_USE_NORM else []),
    )


def _lacks_ttmoe_files(
    root: Path | None, layer_idx: int, model_cfg: type, moe_impl: str | None, listing: FastCacheChecker | None
) -> bool:
    """A marked layer asked for with TtMoe that the MoE block built: the marker does not record which MoE wrote it, and
    TtMoe would load `torch.empty` placeholders for the files the block does not write. `moe_impl` None is the model's
    default, as for the build."""
    if moe_block_enabled(model_cfg, moe_impl) or not _marker_exists(root, layer_idx):
        return False
    listing = listing if listing is not None else FastCacheChecker(root)
    return not all(listing.pattern_exists(glob, "K3 TtMoe") for glob in _ttmoe_only_cache_globs(layer_idx, model_cfg))


def _lacks_expert_files(
    root: Path | None, layer_idx: int, model_cfg: type, experts_per_chip: int, dtype, listing: FastCacheChecker | None
) -> bool:
    """A marked layer without all its routed experts at `dtype` (None: the default, bfp4). The marker does not record a
    precision. Another one's files are all looked for. For the default the marker is enough, unless the layer has any
    expert file at another precision: it may have been built at that one alone, so every expert's bfp4 files are
    looked for too."""
    default = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE
    dtype = default if dtype is None else dtype
    if layer_idx < model_cfg.NUM_DENSE_LAYERS or not _marker_exists(root, layer_idx):
        return False
    listing = listing if listing is not None else FastCacheChecker(root)

    def has(le: int, proj: str, d) -> bool:
        name = f"layer_{layer_idx}.routed_expert.local_{le}_{proj}_dtype_{d.name}_*.tensorbin"
        return listing.pattern_exists(name, "K3 experts")

    projections = ("gate", "up", "down")
    if dtype != default:
        assert experts_per_chip > 0, f"checking a layer's {dtype.name} expert files needs experts_per_chip"
        return not all(has(le, proj, dtype) for le in range(experts_per_chip) for proj in projections)
    # The local index is the glob's one "*", so an expert missing at both precisions does not hide the ones after it.
    others = [d for d in (ttnn.bfloat4_b, ttnn.bfloat8_b) if d != default]
    if not any(
        listing.pattern_exists(
            f"layer_{layer_idx}.routed_expert.local_*_{proj}_dtype_{d.name}_layout_TILE.tensorbin", "K3 experts"
        )
        for d in others
        for proj in projections
    ):
        return False
    # Without `experts_per_chip` the last experts could be missing unnoticed: count the layer as incomplete.
    return experts_per_chip <= 0 or not all(
        has(le, proj, default) for le in range(experts_per_chip) for proj in projections
    )


def layer_is_cached(
    root: Path | None,
    layer_idx: int,
    model_cfg: type = KimiK3Config,
    *,
    listing: FastCacheChecker | None = None,
    moe_impl: str | None = None,
    experts_per_chip: int = 0,
    routed_expert_weights_dtype=None,
) -> bool:
    """Whether the layer can be built from the cache alone with this MoE (tt/moe_impl.py; None: the model's default) and
    expert precision (None: bfp4; another one needs `experts_per_chip` to know its files)."""
    return (
        _marker_exists(root, layer_idx)
        and not layer_is_stale(root, layer_idx, model_cfg, listing=listing)
        and not _lacks_ttmoe_files(root, layer_idx, model_cfg, moe_impl, listing)
        and not _lacks_expert_files(root, layer_idx, model_cfg, experts_per_chip, routed_expert_weights_dtype, listing)
    )


def mark_layer_cached(root: Path | None, layer_idx: int) -> None:
    """Record that this layer's cache is complete. Call ONLY after building it from real weights."""
    if root is not None:
        _marker(root, layer_idx).touch()


def load_layer_state_dict_cached(
    checkpoint_dir: Path,
    layer_idx: int,
    root: Path | None,
    *,
    model_cfg: type = KimiK3Config,
    num_routed_experts: int | None = None,
    moe_impl: str | None = None,
    experts_per_chip: int = 0,
    routed_expert_weights_dtype=None,
) -> dict:
    """This layer's weights, or an empty dict when its cache is already complete for the MoE and the expert precision
    the layer will be built with (`layer_is_cached`). A layer that lacks only its attention files or only its experts at
    that precision gets just those.

    An empty dict is the whole mechanism: every component reads its weights with
    `state_dict.get(...)`, and each falls back to its tensorbins when the entry is missing and a
    `weight_cache_path` is set. Nothing in the stack needed changing for this.
    """
    listing = FastCacheChecker(root) if root is not None else None  # lazy: lists only for a marked layer
    experts = num_routed_experts if num_routed_experts is not None else model_cfg.NUM_ROUTED_EXPERTS
    dtype = routed_expert_weights_dtype
    dtype = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE if dtype is None else dtype
    if layer_is_cached(
        root,
        layer_idx,
        model_cfg,
        listing=listing,
        moe_impl=moe_impl,
        experts_per_chip=experts_per_chip,
        routed_expert_weights_dtype=dtype,
    ):
        logger.info(f"layer {layer_idx}: cache hit, not opening the checkpoint")
        return {}
    if _lacks_ttmoe_files(root, layer_idx, model_cfg, moe_impl, listing):
        logger.info(f"layer {layer_idx}: built by the MoE block, without TtMoe's own files; reading the whole layer")
    elif _marker_exists(root, layer_idx):
        # Rebuild only what is missing; every other component still loads from its tensorbins.
        state_dict = {}
        if layer_is_stale(root, layer_idx, model_cfg, listing=listing):
            logger.info(f"layer {layer_idx}: cache hit, rebuilding its attention weights")
            state_dict.update(load_attention_weights(checkpoint_dir, layer_idx, model_cfg=model_cfg))
        if _lacks_expert_files(root, layer_idx, model_cfg, experts_per_chip, dtype, listing):
            logger.info(f"layer {layer_idx}: cache hit, reading {experts} routed experts for their {dtype.name} files")
            state_dict["routed_expert_weights"] = load_routed_expert_weights(checkpoint_dir, layer_idx, experts)
        return state_dict
    state_dict = load_layer_state_dict(checkpoint_dir, layer_idx, model_cfg=model_cfg)
    if layer_idx >= model_cfg.NUM_DENSE_LAYERS:
        logger.info(f"layer {layer_idx}: cache miss, reading {experts} routed experts (~59 GB)")
        state_dict["routed_expert_weights"] = load_routed_expert_weights(checkpoint_dir, layer_idx, experts)
    return state_dict
