# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
import math
import os
from pathlib import Path
from typing import Callable, Optional

import torch
from loguru import logger
from transformers.configuration_utils import PretrainedConfig

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.kda import tp_gather_mux_buffers, tp_gather_resources
from models.demos.deepseek_v3_d_p.tt.mla.indexer import (
    NullIndexer,
    ReuseIndexer,
    TtIndexer,
    indexer_layer_is_reused,
    resolve_has_indexer,
)
from models.demos.deepseek_v3_d_p.tt.mla.mla_config import MLA_AGMM_CONFIG, MLA_MATMUL_CONFIG, MLA_SDPA_CONFIG
from models.demos.deepseek_v3_d_p.tt.mla.rope import (
    has_ssmax,
    identity_rope_tensors_indexed,
    ssmax_position_terms_host,
    ssmax_weight_host,
)
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import (
    SAME_CHUNK_NEXT_LAYER,
    DispatchStep,
    PresendStep,
    SparseKvDispatchPart,
    sparse_kv_dispatch_supported,
)
from models.demos.deepseek_v3_d_p.tt.mla.utils import block_norm_program_config, l1_if_fits, llama4_scale_host
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import get_sp_mesh_composer
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl, per_axis_topology, resolve_per_axis_topology
from models.demos.deepseek_v3_d_p.utils import kv_sharing
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCache,
    MlaKvCacheFormat,
    MlaKvCacheGeometry,
    declared_seq_shard_factor,
    is_tp_deduped_kv_cache,
    striped_cache_to_host,
)
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

# Axis 0 is N/S (mesh rows), axis 1 is E/W (mesh cols) -- the same convention high_bw_all_gather uses.


class ttMLA:
    MLA_WEIGHT_NAMES = [
        "q_a_layernorm",
        "kv_a_layernorm",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "wkv_b1",
        "wkv_b2",
        "o_proj",
    ]
    # The KV branch, all a kv_only layer loads (_convert_and_cache_weights).
    KV_WEIGHT_NAMES = ("kv_a_layernorm", "kv_a_proj_with_mqa")

    # The q_lora query path's weights. A direct-Q model (q_lora_rank None) has one ``q_proj`` in their place.
    Q_LORA_WEIGHT_NAMES = ("q_a_layernorm", "q_a_proj", "q_b_proj")

    @staticmethod
    def weight_names(
        has_output_gate: bool = False, *, direct_q: bool = False, ssmax: bool = False, owns_kv: bool = True
    ) -> list[str]:
        """Cache-file stems for this MLA flavour. ``g_proj`` is appended only for gated MLA (Kimi-K3):
        adding it to ``MLA_WEIGHT_NAMES`` unconditionally would make every existing non-gated cache
        report itself incomplete via ``check_cache_complete`` and get rebuilt. ``direct_q`` (Mistral Large 4)
        names ``q_proj`` instead of the q_lora weights, ``ssmax`` adds the layer's SSMax weight, and ``owns_kv``
        False (see ``owns_kv``) drops the KV branch. ``direct_q``, ``ssmax`` and ``owns_kv`` are keyword-only: a positional flag
        meant for one must never land in the other."""
        names = ttMLA.MLA_WEIGHT_NAMES
        if direct_q:
            names = [name for name in names if name not in ttMLA.Q_LORA_WEIGHT_NAMES] + ["q_proj"]
        if not owns_kv:
            names = [name for name in names if name not in ttMLA.KV_WEIGHT_NAMES]
        return names + (["g_proj"] if has_output_gate else []) + (["ssmax"] if ssmax else [])

    @staticmethod
    def kv_a_proj_dtype(config) -> ttnn.DataType:
        """The dtype ``kv_a_proj_with_mqa`` is cached and loaded at: bfloat16 when the config sets
        ``mla_kv_a_proj_bf16`` (Mistral Large 4: its kv_a_layernorm weight is near zero except on a few channels, so
        bfloat8_b's shared block exponent on those channels' small weight columns becomes the whole latent's error),
        else bfloat8_b. ``as_tensor`` stamps the dtype into the tensorbin name, so both files share one stem and a file
        at the other dtype is never read as this one. ``config`` None (no model config at hand) is bfloat8_b."""
        return ttnn.bfloat16 if getattr(config, "mla_kv_a_proj_bf16", False) else ttnn.bfloat8_b

    @staticmethod
    def kv_weight_suffixes(kv_a_proj_dtype: ttnn.DataType) -> dict[str, str]:
        """The KV branch's tensorbin suffixes, each pinned to the dtype and layout it loads at."""
        return {
            "kv_a_layernorm": f"_dtype_{ttnn.bfloat16.name}_layout_{ttnn.ROW_MAJOR_LAYOUT.name}.tensorbin",
            "kv_a_proj_with_mqa": f"_dtype_{kv_a_proj_dtype.name}_layout_{ttnn.TILE_LAYOUT.name}.tensorbin",
        }

    # False for a layer the config's ``kv_source_layers`` points at another layer (Mistral Large 4's KV sharing): it
    # attends to that layer's latent KV and has no KV branch weights (kv_a_proj_with_mqa, kv_a_layernorm) of its own.
    # One definition, kv_sharing's, which the transformer, runtime and adapter checks also read.
    owns_kv = staticmethod(kv_sharing.owns_kv)

    @staticmethod
    def is_nope_layer(config, layer_idx: int) -> bool:
        """True for a layer the config's per-layer schedule marks NoPE (Mistral Large 4: ``no_rope_layers``, one
        entry per layer, 1 = RoPE, the HF convention). A model-wide ``mla_use_nope`` (Kimi K3) is not a schedule."""
        uses_rope = getattr(config, "no_rope_layers", None)
        return uses_rope is not None and not uses_rope[layer_idx]

    @staticmethod
    def layer_config(config, layer_idx: int):
        """The config layer ``layer_idx`` is built from: ``config`` itself, except for a per-layer NoPE layer.

        Such a layer (HF MistralLarge4TextAttention with use_rope false) has no rotary part: all of q's
        qk_nope + qk_rope columns go through kv_b_proj, and kv_a_proj_with_mqa gives the kv_lora_rank latent only.
        It is built in Kimi K3's NoPE layout, which the forward already runs: the nope width is qk_nope + qk_rope,
        the qk_rope "rope" columns stay as an unrotated channel, and the indexer has no RoPE. Those columns are zero
        for this layer (pad_nope_layer_weights), so they add nothing to a score and the layer's KV record is as wide
        as a RoPE layer's. The softmax scale is not this copy's qk width: ttMLA takes it from the model's config."""
        if not ttMLA.is_nope_layer(config, layer_idx):
            return config
        layer = copy.copy(config)
        layer.mla_use_nope = True
        layer.qk_nope_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        layer.index_rope_dim = 0
        layer.no_rope_layers = None  # resolved: the copy describes this one layer
        return layer

    @staticmethod
    def pad_nope_layer_weights(config, state_dict: dict) -> dict:
        """A per-layer NoPE layer's host weights in the layout of ``layer_config``: zero columns where a RoPE layer
        has its rope part. q_proj [heads * qk, hidden] gets qk_rope zero rows after each head's qk rows, and
        kv_a_proj_with_mqa [kv_lora_rank, hidden] gets qk_rope zero rows at the end. ``config`` is the model's.
        Returns a new dict; a dict without these weights (a cache-only load) is returned as it is."""
        if not state_dict or "q_proj.weight" not in state_dict:
            return state_dict
        num_heads = config.num_attention_heads
        qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        rope = config.qk_rope_head_dim
        q_proj = state_dict["q_proj.weight"]
        hidden_size = q_proj.shape[-1]
        assert q_proj.shape == (
            num_heads * qk_head_dim,
            hidden_size,
        ), f"NoPE layer q_proj.weight {tuple(q_proj.shape)} is not [{num_heads} heads * {qk_head_dim}, hidden]"
        q_heads = q_proj.reshape(num_heads, qk_head_dim, hidden_size)
        padded = dict(state_dict)
        padded["q_proj.weight"] = torch.cat([q_heads, q_heads.new_zeros(num_heads, rope, hidden_size)], dim=1).reshape(
            num_heads * (qk_head_dim + rope), hidden_size
        )
        if "kv_a_proj_with_mqa.weight" not in state_dict:  # a layer that owns no KV (owns_kv) has no kv_a
            return padded
        kv_a_proj = state_dict["kv_a_proj_with_mqa.weight"]
        assert kv_a_proj.shape == (config.kv_lora_rank, hidden_size), (
            f"NoPE layer kv_a_proj_with_mqa.weight {tuple(kv_a_proj.shape)} is not [{config.kv_lora_rank}, hidden]: "
            "a NoPE layer's latent has no rope part"
        )
        padded["kv_a_proj_with_mqa.weight"] = torch.cat([kv_a_proj, kv_a_proj.new_zeros(rope, hidden_size)], dim=0)
        return padded

    @staticmethod
    def check_supported(config, layer_idx: int, has_indexer: bool, tp_factor: int) -> None:
        """Refuse a layer whose config asks for something this class does not compute, so it cannot run as a
        different layer without an error."""
        source = kv_sharing.kv_shared_source(config)
        if source is not None and (layer_idx == source or not ttMLA.owns_kv(config, layer_idx)):
            # Only the sparse cache write honors kvpe_borrowed. Direct Q bypasses the fused q_a/kv_a
            # projection and kv_stem_beside, which writes and frees its own KV values.
            if not has_indexer or config.q_lora_rank is not None:
                raise ValueError(f"ttMLA layer {layer_idx}: KV sharing requires sparse attention with direct Q")
        if ttMLA.is_nope_layer(config, layer_idx) and config.q_lora_rank is not None:
            # pad_nope_layer_weights pads q_proj, the direct-Q weight; a q latent's q_b_proj would stay unpadded.
            raise ValueError(f"ttMLA layer {layer_idx}: a per-layer NoPE layer (no_rope_layers) needs direct Q")
        if config.q_lora_rank is None and tp_factor == 1:
            # Direct Q: q_proj maps the hidden state straight to the heads, TP-sharded.
            raise ValueError(f"ttMLA layer {layer_idx}: direct Q (q_lora_rank None) needs tp_factor > 1")

    @staticmethod
    def reshards_heads_to_seq(tp_factor: int) -> bool:
        """Sparse attention runs TP-sharded on sequence at every TP > 1: each token's top-k KV rows are then
        gathered once, not once per TP chip."""
        return tp_factor > 1

    @staticmethod
    def replicates_wkv_b1(config, tp_factor: int, has_indexer: bool) -> bool:
        """Layers on the early-Q path run wkv_b1 over every head, so they load it replicated."""
        return has_indexer and ttMLA.reshards_heads_to_seq(tp_factor)

    @staticmethod
    def uses_all_to_all_matmul(config, tp_factor: int, has_indexer: bool, is_blackhole: bool) -> bool:
        """Early-Q sparse layers on a TP group of 4 on Blackhole run the early-Q stem and wkv_b2 as
        ttnn.experimental.all_to_all_matmul (a 4-chip group over 2 fabric links); every other layer runs the TTNN chain.
        Those layers load wkv_b2 replicated (every head on every chip, no TP shard): the converse call applies it to
        this chip's tokens for every head before the exchange. DRAM: one full copy a chip instead of the TP shard, net
        +3/4 of the full bfloat8_b weight per layer: +6.4 MiB for GLM-5.3 (64 x 512 x 256), +4.8 MiB for Kimi K3.1
        (96 x 512 x 128)."""
        return is_blackhole and tp_factor == 4 and ttMLA.replicates_wkv_b1(config, tp_factor, has_indexer)

    @staticmethod
    def replicated_weight_names(config, mesh_device, tp_axis: int, has_indexer: bool) -> tuple[str, ...]:
        """Head weights the offline cache stores replicated alongside their TP shards."""
        tp = mesh_device.shape[tp_axis]
        names = []
        if ttMLA.replicates_wkv_b1(config, tp, has_indexer):
            names.append("wkv_b1")
        if ttMLA.uses_all_to_all_matmul(config, tp, has_indexer, mesh_device.arch() == ttnn.Arch.BLACKHOLE):
            names.append("wkv_b2")
        return tuple(names)

    @staticmethod
    def merges_qkv_a(config, tp_factor: int, kv_only: bool, has_indexer: bool) -> bool:
        """True when q_a and kv_a run as one merged projection with a TP all-reduce."""
        return (
            bool(getattr(config, "mla_merge_qkv_a", False))
            and tp_factor > 1
            and not kv_only
            and not has_indexer
            and not getattr(config, "mla_use_output_gate", False)
        )

    @staticmethod
    def uses_qkv_a_rows(tp_factor: int, kv_only: bool, has_indexer: bool) -> bool:
        """True when the a-projections run as one row reduce-scatter over [q_a_proj | kv_a_proj_with_mqa]: each TP rank
        gets its own rows of the q_a latent (normalized locally, read by the indexer, then gathered for _q_stem) and of
        kv_a (gathered for the KV stem)."""
        return tp_factor > 1 and has_indexer and not kv_only

    @staticmethod
    def uses_q_distnorm(config, tp_factor: int, kv_only: bool, has_indexer: bool, use_fused_rmsnorm: bool) -> bool:
        """True when each chip normalizes its q_a slice with the fused distributed RMSNorm before the TP gather."""
        rope_scaling = getattr(config, "rope_scaling", None) or {}
        return (
            tp_factor > 1
            and config.q_lora_rank is not None  # direct Q has no q_a slice
            and not kv_only
            and not has_indexer
            and not ttMLA.merges_qkv_a(config, tp_factor, kv_only, has_indexer)
            and rope_scaling.get("llama_4_scaling_beta") is None
            and use_fused_rmsnorm
        )

    @staticmethod
    def check_cache_complete(
        cache_path: Path,
        cache_name_prefix: str,
        has_indexer: bool = False,
        has_output_gate: bool = False,
        kv_only: bool = False,
        indexer_key_only: bool = False,
        *,
        direct_q: bool = False,
        ssmax: bool = False,
        owns_kv: bool = True,
        kv_a_proj_dtype: ttnn.DataType = ttnn.bfloat8_b,
    ) -> bool:
        """Check that the dense MLA weight cache files exist, plus the indexer tensorbins when sparse.

        Dense by default (preserves existing callers). When ``has_indexer=True`` the indexer cache
        (``{prefix}.indexer_*``) must also be complete — a disjoint prefix space from the dense MLA
        names, so the dense loop here never matches indexer files and vice versa
        (see ``TtIndexer.check_cache_complete``). ``has_output_gate=True`` additionally requires
        ``g_proj`` (Kimi-K3). ``kv_only`` checks only the KV branch a kv_only build loads; ``indexer_key_only`` checks
        only the indexer's key side (a layer built with ``indexer_key_only``). ``direct_q`` (config.q_lora_rank is
        None) requires ``q_proj`` in place of the q_lora weights, ``ssmax`` (config.ssmax_scaling) the SSMax
        weight, and ``owns_kv`` False (``owns_kv``) no KV branch. ``kv_a_proj_dtype`` (``kv_a_proj_dtype``) pins
        kv_a_proj_with_mqa's file to the dtype it loads at, so a file at the other dtype does not count."""
        from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import pattern_exists

        kv_suffixes = ttMLA.kv_weight_suffixes(kv_a_proj_dtype)
        if kv_only:
            globs = kv_suffixes
        else:
            names = ttMLA.weight_names(has_output_gate, direct_q=direct_q, ssmax=ssmax, owns_kv=owns_kv)
            globs = {name: "*.tensorbin" for name in names}
            if owns_kv:
                globs["kv_a_proj_with_mqa"] = kv_suffixes["kv_a_proj_with_mqa"]
        for name, suffix in globs.items():
            if not pattern_exists(f"{cache_name_prefix}.{name}{suffix}", "MLA"):
                logger.debug(f"TTNN cache missing: {cache_name_prefix}.{name}{suffix}")
                return False
        if has_indexer and not TtIndexer.check_cache_complete(
            cache_path, cache_name_prefix, key_only=indexer_key_only, direct_q=direct_q, ssmax=ssmax
        ):
            return False
        return True

    @staticmethod
    def _convert_and_cache_weights(
        state_dict: dict | None,
        mesh_device: ttnn.MeshDevice,
        config,
        layer_idx: int,
        sp_axis: int = 0,
        tp_axis: int = 1,
        cache_path: Path | None = None,
        device: ttnn.MeshDevice | None = None,
        kv_only: bool = False,
        replicate_wkv_b1: bool = False,
        replicate_wkv_b2: bool = False,
        tp_shard_q_a_norm: bool = False,
    ) -> dict | None:
        """
        Shared logic for converting MLA weights to ttnn with caching.

        Args:
            state_dict: Weight dict, or None/empty for cache-only loading.
            mesh_device: Mesh device reference
            config: Model config with attention dimensions
            layer_idx: Layer index for cache file naming
            sp_axis: Sequence parallel axis
            tp_axis: Tensor parallel axis
            cache_path: Cache directory path
            device: None for cache-only (build cache), mesh_device for load to device
            replicate_wkv_b1: every head's wkv_b1 on every chip (see replicates_wkv_b1), cached as
                ``layer_{i}.mla_repl.wkv_b1``. A cache build writes it beside the TP-sharded file.
            replicate_wkv_b2: every head's wkv_b2 on every chip instead of the TP shard (see uses_all_to_all_matmul),
                cached as ``layer_{i}.mla_repl.wkv_b2`` beside the TP-sharded file, as wkv_b1.
            tp_shard_q_a_norm: add each chip's TP slice of q_a_layernorm, cached as ``layer_{i}.mla_tp.q_a_layernorm``.

        Returns:
            Dict of ttnn.Tensor if device is not None, else None
        """
        # A layer attending to another layer's KV (owns_kv) has no KV branch: nothing of it is read, cached or loaded.
        # A kv_only consumer then loads nothing here: it writes its source's KV record (_forward_kv_only).
        owns_kv = ttMLA.owns_kv(config, layer_idx)
        if ttMLA.is_nope_layer(config, layer_idx):
            state_dict = ttMLA.pad_nope_layer_weights(config, state_dict)
            config = ttMLA.layer_config(config, layer_idx)
        num_heads = config.num_attention_heads
        kv_lora_rank = config.kv_lora_rank
        qk_nope_head_dim = config.qk_nope_head_dim
        qk_rope_head_dim = config.qk_rope_head_dim
        v_head_dim = config.v_head_dim
        q_lora_rank = config.q_lora_rank
        hidden_size = config.hidden_size
        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        use_gate = bool(getattr(config, "mla_use_output_gate", False))
        # Direct Q (Mistral Large 4): q_proj [hidden, heads * qk_head_dim] instead of q_a_proj / q_a_layernorm / q_b_proj.
        direct_q = q_lora_rank is None
        ssmax = has_ssmax(config)
        has_host_weights = bool(state_dict) and ("q_proj.weight" if direct_q else "q_a_layernorm.weight") in state_dict

        def _cache_name(name, prefix="mla"):
            return str(cache_path / f"layer_{layer_idx}.{prefix}.{name}") if cache_path else None

        # Prepare tensors — real weights or placeholders
        if has_host_weights:
            if direct_q:
                q_proj = state_dict["q_proj.weight"].transpose(-2, -1)
            else:
                q_a_ln = state_dict["q_a_layernorm.weight"].reshape(1, 1, -1, ttnn.TILE_SIZE)
                q_a_proj = state_dict["q_a_proj.weight"].transpose(-2, -1)
                q_b_proj = state_dict["q_b_proj.weight"].transpose(-2, -1)
            if owns_kv:
                kv_a_ln = state_dict["kv_a_layernorm.weight"].reshape(1, 1, -1, ttnn.TILE_SIZE)
                kv_a_proj = state_dict["kv_a_proj_with_mqa.weight"].transpose(-2, -1)
            kv_b = state_dict["kv_b_proj.weight"].reshape(1, num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
            wkv_b1 = kv_b[..., :qk_nope_head_dim, :].transpose(-2, -1).transpose(-2, -1)
            wkv_b2 = kv_b[..., qk_nope_head_dim:, :].transpose(-2, -1)
            o_proj = state_dict["o_proj.weight"].transpose(-2, -1)
            # Kimi-K3 output gate: [hidden, num_heads * v_head_dim], same size as o_proj transposed.
            g_proj = state_dict["g_proj.weight"].transpose(-2, -1) if use_gate else None
            if ssmax:
                ssmax_weight = ssmax_weight_host(
                    state_dict["softmax_scaling.scale"], state_dict["softmax_scaling.bias"], qk_head_dim
                )
        else:
            if direct_q:
                q_proj = torch.empty(hidden_size, num_heads * qk_head_dim)
            else:
                q_a_ln = torch.empty(1, 1, q_lora_rank // ttnn.TILE_SIZE, ttnn.TILE_SIZE)
                q_a_proj = torch.empty(hidden_size, q_lora_rank)
                q_b_proj = torch.empty(q_lora_rank, num_heads * qk_head_dim)
            kv_a_ln = torch.empty(1, 1, kv_lora_rank // ttnn.TILE_SIZE, ttnn.TILE_SIZE)
            kv_a_proj = torch.empty(hidden_size, kv_lora_rank + qk_rope_head_dim)
            wkv_b1 = torch.empty(1, num_heads, qk_nope_head_dim, kv_lora_rank)
            wkv_b2 = torch.empty(1, num_heads, kv_lora_rank, v_head_dim)
            o_proj = torch.empty(num_heads * v_head_dim, hidden_size)
            g_proj = torch.empty(hidden_size, num_heads * v_head_dim) if use_gate else None
            ssmax_weight = torch.empty(1, 1, 2, num_heads * qk_head_dim)

        # Mesh mappers
        shard_dims_tp0 = [None, None]
        shard_dims_tp0[tp_axis] = 0
        mapper_tp0 = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims_tp0)
        shard_dims_tp1 = [None, None]
        shard_dims_tp1[tp_axis] = 1
        shard_dims_tp1[sp_axis] = None
        mapper_tp1 = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims_tp1)
        shard_dims_tp3 = [None, None]
        shard_dims_tp3[tp_axis] = 3
        mapper_tp3 = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims_tp3)

        mem = ttnn.DRAM_MEMORY_CONFIG if device else None

        def _head_weight_as(weight, mapper, name, on_device=True):
            return ttnn.as_tensor(
                weight,
                device=device if on_device else None,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                memory_config=mem if on_device else None,
                mesh_mapper=mapper,
                cache_file_name=name,
                cache_dump_mode=weight_cache_dump_mode(),
            )

        def _head_weight(weight, wname, replicate):
            """wkv_b1 / wkv_b2 [1, heads, ...]: TP-sharded over the heads, or every head on every chip (`replicate`)."""
            if not replicate:
                return _head_weight_as(weight, mapper_tp1, _cache_name(wname))

            def _tensorbin(name):
                return name and Path(f"{name}_dtype_{ttnn.bfloat8_b.name}_layout_{ttnn.TILE_LAYOUT.name}.tensorbin")

            repl_name = _cache_name(wname, "mla_repl")
            repl_file = _tensorbin(repl_name)
            tp1_file = _tensorbin(_cache_name(wname))
            if device is None or has_host_weights or (repl_file and repl_file.exists()):
                if (device is None or (has_host_weights and cache_path)) and not (tp1_file and tp1_file.exists()):
                    # Any write of the cache keeps the TP-sharded file too: check_cache_complete looks for
                    # it. Written host-side only, so a load from host weights uploads just the replica;
                    # skipped when the file is already there, since as_tensor would only read it back.
                    _head_weight_as(weight, mapper_tp1, _cache_name(wname), on_device=False)
                return _head_weight_as(weight, ttnn.ReplicateTensorToMesh(mesh_device), repl_name)
            # A cache holding only the TP-sharded file: gather the TP shards once, at load. Loading
            # the placeholder through as_tensor would write it to the cache as the weights.
            logger.info(f"{repl_name}: no replicated {wname} in the cache, gathering TP shards (rebuild to skip)")
            shard = _head_weight_as(weight, mapper_tp1, _cache_name(wname))
            full = ttnn.all_gather(shard, dim=1, cluster_axis=tp_axis, memory_config=mem)
            ttnn.deallocate(shard)
            return full

        def _q_a_layernorm_tp(replicated):
            tp_name = _cache_name("q_a_layernorm", "mla_tp")
            tp_file = tp_name and Path(f"{tp_name}_dtype_{ttnn.bfloat16.name}_layout_{ttnn.TILE_LAYOUT.name}.tensorbin")
            cached = device is None or (tp_file and tp_file.exists())
            if cached or has_host_weights:
                return ttnn.as_tensor(
                    q_a_ln.reshape(1, 1, 1, q_lora_rank),
                    device=device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=mem,
                    mesh_mapper=mapper_tp3,
                    cache_file_name=tp_name if cached else None,
                    cache_dump_mode=weight_cache_dump_mode(),
                )
            local = ttnn.mesh_partition(replicated, dim=2, cluster_axis=tp_axis)
            row = ttnn.reshape(local, (1, 1, 1, q_lora_rank // mesh_device.shape[tp_axis]))
            tiled = ttnn.to_layout(row, ttnn.TILE_LAYOUT)
            ttnn.deallocate(row)
            ttnn.deallocate(local)
            return tiled

        # KV-branch weights (loaded whenever the layer owns its KV). The kv-only forward path only
        # needs these; the rest are gated below on `kv_only`.
        result = {}
        if owns_kv:
            result["kv_a_layernorm"] = ttnn.as_tensor(
                kv_a_ln,
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=mem,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                cache_file_name=_cache_name("kv_a_layernorm"),
                cache_dump_mode=weight_cache_dump_mode(),
            )
            result["kv_a_proj_with_mqa"] = ttnn.as_tensor(
                kv_a_proj,
                device=device,
                dtype=ttMLA.kv_a_proj_dtype(config),
                layout=ttnn.TILE_LAYOUT,
                memory_config=mem,
                mesh_mapper=mapper_tp0,
                cache_file_name=_cache_name("kv_a_proj_with_mqa"),
                cache_dump_mode=weight_cache_dump_mode(),
            )
        if not kv_only and direct_q:
            # K-sharded over TP like q_a_proj: _q_direct reduce-scatters the partial products over the head columns.
            result["q_proj"] = ttnn.as_tensor(
                q_proj,
                device=device,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                memory_config=mem,
                mesh_mapper=mapper_tp0,
                cache_file_name=_cache_name("q_proj"),
                cache_dump_mode=weight_cache_dump_mode(),
            )
        elif not kv_only:
            result.update(
                {
                    "q_a_layernorm": ttnn.as_tensor(
                        q_a_ln,
                        device=device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        memory_config=mem,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                        cache_file_name=_cache_name("q_a_layernorm"),
                        cache_dump_mode=weight_cache_dump_mode(),
                    ),
                    "q_a_proj": ttnn.as_tensor(
                        q_a_proj,
                        device=device,
                        dtype=ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=mem,
                        mesh_mapper=mapper_tp0,
                        cache_file_name=_cache_name("q_a_proj"),
                        cache_dump_mode=weight_cache_dump_mode(),
                    ),
                    "q_b_proj": ttnn.as_tensor(
                        q_b_proj,
                        device=device,
                        dtype=ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=mem,
                        mesh_mapper=mapper_tp1,
                        cache_file_name=_cache_name("q_b_proj"),
                        cache_dump_mode=weight_cache_dump_mode(),
                    ),
                }
            )
        if not kv_only:
            result.update(
                {
                    "wkv_b1": _head_weight(wkv_b1, "wkv_b1", replicate_wkv_b1),
                    "wkv_b2": _head_weight(wkv_b2, "wkv_b2", replicate_wkv_b2),
                    "o_proj": ttnn.as_tensor(
                        o_proj,
                        device=device,
                        dtype=ttnn.bfloat8_b,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=mem,
                        mesh_mapper=mapper_tp0,
                        cache_file_name=_cache_name("o_proj"),
                        cache_dump_mode=weight_cache_dump_mode(),
                    ),
                }
            )
            if use_gate:
                # Kimi-K3 output gate. mapper_tp1 N-shards the 12288 onto the same contiguous head
                # ranges q_b_proj uses, so the gate multiply after nlp_concat_heads needs no reshape.
                result["g_proj"] = ttnn.as_tensor(
                    g_proj,
                    device=device,
                    dtype=ttnn.bfloat8_b,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=mem,
                    mesh_mapper=mapper_tp1,
                    cache_file_name=_cache_name("g_proj"),
                    cache_dump_mode=weight_cache_dump_mode(),
                )
            if tp_shard_q_a_norm:
                result["q_a_layernorm_tp"] = _q_a_layernorm_tp(result["q_a_layernorm"])
            if ssmax:
                # N-sharded over TP onto the head ranges of _q_direct's output columns. bf16, the dtype HF holds
                # the scale and bias in when it combines them with ln(pos + 1).
                result["ssmax"] = ttnn.as_tensor(
                    ssmax_weight,
                    device=device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=mem,
                    mesh_mapper=mapper_tp3,
                    cache_file_name=_cache_name("ssmax"),
                    cache_dump_mode=weight_cache_dump_mode(),
                )

        if device is None:
            for v in result.values():
                del v
            return None
        return result

    @staticmethod
    def build_ttnn_cache(
        state_dict: dict,
        cache_path: Path,
        mesh_device: ttnn.MeshDevice,
        config,
        layer_idx: int,
        seq_len: int,
        sp_axis: int = 0,
        tp_axis: int = 1,
        kv_only: bool = False,
        has_indexer: bool | None = None,
        use_fused_rmsnorm: bool = False,
    ):
        """Build TTNN cache for MLA weights using device=None (no device copy). For DSA-sparse
        variants also writes the indexer tensorbins. Fails fast if sparse mode is resolved but the
        host indexer weights are missing — never silently builds a dense-only cache for a sparse layer."""
        resolved_has_indexer = resolve_has_indexer(config, state_dict=state_dict, explicit=has_indexer)
        ttMLA.check_supported(config, layer_idx, resolved_has_indexer, mesh_device.shape[tp_axis])
        replicas = ttMLA.replicated_weight_names(config, mesh_device, tp_axis, resolved_has_indexer)
        ttMLA._convert_and_cache_weights(
            state_dict,
            mesh_device,
            config,
            layer_idx,
            sp_axis,
            tp_axis,
            cache_path,
            device=None,
            kv_only=kv_only,
            replicate_wkv_b1="wkv_b1" in replicas,
            replicate_wkv_b2="wkv_b2" in replicas,
            tp_shard_q_a_norm=ttMLA.uses_q_distnorm(
                config, mesh_device.shape[tp_axis], kv_only, resolved_has_indexer, use_fused_rmsnorm
            ),
        )
        # GLM-5.3 shared layers are sparse but own no indexer weights (they reuse a prior full layer's
        # top-k) -> build the MLA cache only, skip the indexer tensorbins.
        if resolved_has_indexer and not indexer_layer_is_reused(config, layer_idx):
            if not TtIndexer.has_host_weights(state_dict):
                raise ValueError(
                    f"Sparse MLA cache build for layer {layer_idx} resolved has_indexer=True but the "
                    f"state dict is missing indexer weights {TtIndexer.WEIGHT_NAMES}. Provide them or "
                    f"pass has_indexer=False."
                )
            TtIndexer.build_ttnn_cache(
                TtIndexer.extract_host_weights(state_dict), cache_path, mesh_device, config, layer_idx, sp_axis, tp_axis
            )

    def __init__(
        self,
        config: PretrainedConfig,  # TODO: figure out how to use this for GLM and DSv32
        state_dict: dict[str, torch.Tensor],
        mesh_device: ttnn.MeshDevice,
        layer_idx: int = 0,
        seq_len: int = 1024,
        sp_axis: int = 0,
        tp_axis: int = 1,
        is_balanced: bool = False,
        topology=ttnn.Topology.Linear,
        weight_cache_path: Optional[Path] = None,
        is_chunked: bool = False,
        slot_num: int = 1,
        layer_num: int = 61,
        kv_only: bool = False,
        next_kv_only: bool = False,
        indexer_key_only: bool = False,
        has_indexer: bool | None = None,
        sparse_kv_cache_format: MlaKvCacheFormat = MlaKvCacheFormat.BF16_RM,
        active_seq_len: Optional[int] = None,
        first_layer_idx: Optional[int] = None,
        llama4_scale_cache: Optional[dict] = None,
        sparse_mla_overlap_profile: Optional[str] = None,
        tp_shard_kv: Optional[bool] = None,
        use_fused_rmsnorm: bool = False,
    ):
        # DSA indexer weights (v3.2 / GLM): extract NON-mutating, so the caller's state_dict survives
        # repeated construction / cache build+load (the old pop() emptied it on the first pass). Dense
        # v3.1 has none. Sparse capability is resolved below via resolve_has_indexer (config DSA fields /
        # host weights / complete cache) — never from the mere presence of these keys — so cache-only
        # construction stays sparse instead of silently going dense.
        idx_host = TtIndexer.extract_host_weights(state_dict)
        # A per-layer NoPE layer (no_rope_layers) is built from its own config, in Kimi K3's NoPE layout; for every
        # other layer layer_config returns the model's config itself.
        model_config = config
        config = ttMLA.layer_config(model_config, layer_idx)
        self.config = config
        self.mesh_device = mesh_device
        self._is_blackhole = mesh_device.arch() == ttnn.Arch.BLACKHOLE
        # Optional segmented-trace controller. Sparse MLA uses it to split capture around the
        # top-k/KV-gather sub-device-manager load and clear, which cannot occur inside one trace.
        self._trace_controller = None
        self.layer_idx = layer_idx
        self._first_layer_idx = first_layer_idx or 0  # this pipeline stage's first layer
        self.kv_only = kv_only
        assert not indexer_key_only or kv_only, "indexer_key_only needs a kv_only layer (only write_k runs)"
        self.is_balanced = is_balanced
        self.weight_cache_path = weight_cache_path
        self.is_chunked = is_chunked
        self.max_seq_len = seq_len
        # In chunked mode ``seq_len`` is the KV-cache capacity, while ``active_seq_len`` is the fixed
        # physical activation slab.  Logical ISL may be shorter, but callers zero-pad it in this slab;
        # keeping that shape fixed is what permits init-time high-BW-gather scratch allocation and
        # program-cache reuse across rotated/partial chunks.
        if is_chunked:
            assert active_seq_len is not None, "chunked ttMLA requires the fixed physical active_seq_len"
        self.active_seq_len = active_seq_len if active_seq_len is not None else seq_len
        assert (
            self.active_seq_len <= self.max_seq_len
        ), f"active_seq_len ({self.active_seq_len}) exceeds max_seq_len ({self.max_seq_len})"
        # self.tp_shard_kv (KV dedup) is DERIVED further down, once _has_indexer and tp_factor are known --
        # it is not a constructor argument. See the note at its assignment.
        self.slot_num = slot_num
        self.layer_num = layer_num
        self.sparse_kv_cache_format = MlaKvCacheFormat(sparse_kv_cache_format or MlaKvCacheFormat.BF16_RM)
        self.kv_cache_geometry = MlaKvCacheGeometry.from_config(config)

        # DSA indexer (v3.2 / GLM): resolve sparse mode EXPLICITLY — config DSA fields, then live host
        # weights, then a complete indexer cache — never from bool(idx_host), which silently went dense
        # for cache-only construction. Resolved here (before buffer alloc + rope/attention binding) so all
        # three can key off it. Inert for dense v3.1.
        self._has_indexer = resolve_has_indexer(
            config,
            state_dict=state_dict,
            explicit=has_indexer,
            weight_cache_path=self.weight_cache_path,
            cache_name_prefix=f"layer_{layer_idx}.mla",
        )
        ttMLA.check_supported(model_config, layer_idx, self._has_indexer, mesh_device.shape[tp_axis])
        # KV sharing (kv_sharing.py): a layer that attends to another layer's KV has no KV stem; it writes that
        # layer's KV record (forward's kv_record) into its own slot. A layer other layers attend to packs its chunk's
        # record once, writes its own slot from it and leaves it in last_kv_record for the consumer layers of its stack.
        self._owns_kv = kv_sharing.owns_kv(model_config, layer_idx)
        self.is_kv_source = layer_idx == kv_sharing.kv_shared_source(model_config)
        self.last_kv_record = None

        # The RoPE op is fixed by the configured mode. It is bound AFTER self._has_indexer is resolved
        # (below), because sparse always runs the block-cyclic path (single-shot is one full-seq chunk at
        # offset 0) and so needs the indexed op even when not chunked. Dense keeps: chunked -> indexed,
        # single-shot -> rotary_embedding_llama.

        self.sp_axis = sp_axis
        self.tp_axis = tp_axis

        # Store per-matmul and SDPA config dicts keyed by local seq_len for runtime lookup
        self.mm_configs = {
            name: MLA_MATMUL_CONFIG.get(name, {})
            for name in [
                "q_a_proj",
                "q_b_proj",
                "wkv_b1",
                "kv_a_proj_with_mqa",
                "wkv_b2",
                "o_proj",
                "g_proj",  # Kimi-K3; listed unconditionally, _resolve_mm_cfg indexes with a bare []
            ]
        }
        self.sdpa_configs = MLA_SDPA_CONFIG

        # Extract dimensions from config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = config.q_lora_rank
        # Direct Q (Mistral Large 4): q_proj maps the hidden state straight to the heads (_q_direct); there is no
        # q latent, so none of the q_a / q_b weights, buffers or steps below exist for this layer.
        self._direct_q = self.q_lora_rank is None
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        # Kimi-K3 flags; both absent (-> False) on every other variant, so those paths stay identical.
        self._use_nope = bool(getattr(config, "mla_use_nope", False))
        self._use_gate = bool(getattr(config, "mla_use_output_gate", False))

        # YaRN mscale, keyed on the PRESENCE of "factor", not on `rope_scaling is not None`:
        # transformers >= 5 synthesizes a factor-less rope_scaling dict for configs that omit it (K3's
        # case), so an is-not-None guard would pass and then KeyError. Getting this wrong is a silent
        # 2x SDPA-scale error, not a crash.
        rope_scaling = getattr(config, "rope_scaling", None) or {}
        rope_factor = rope_scaling.get("factor")

        # Not every YaRN model folds the mscale amplitude into the softmax scale. Mistral Small 4
        # carries a full YaRN block (factor=128) but its own implementation uses the bare
        # qk_head_dim**-0.5 and reports attention_scaling = 1.0, so no mscale is applied anywhere.
        # Applying DeepSeek's correction anyway multiplies the attention logits by mscale^2 (2.2058
        # at factor=128): no crash, just a wrong softmax temperature. Absent (-> False) on every
        # other variant, so those paths are byte-identical.
        # The scale's width is the model's qk_nope + qk_rope on every layer: a per-layer NoPE layer keeps it (HF
        # qk_head_dim), although its q rows are wider here by the zero rope columns. Same value for every other layer.
        unscaled = (model_config.qk_nope_head_dim + model_config.qk_rope_head_dim) ** -0.5
        self.scale = unscaled
        if rope_factor is not None and rope_factor > 1.0 and not getattr(config, "mla_disable_yarn_mscale", False):
            mscale = rope_scaling["mscale"]
            mscale = 0.1 * mscale * math.log(rope_factor) + 1.0
            self.scale = self.scale * mscale * mscale
        assert not (self._use_nope and self.scale != unscaled), (
            f"mla_use_nope=True but rope_scaling carries a YaRN factor ({rope_factor}) that scaled "
            f"softmax to {self.scale}; a NoPE model has no positional scaling to compensate for"
        )

        # Mistral's query temperature. Only Mistral's rope_scaling carries it, so absent (-> None)
        # leaves every other variant's op graph byte-identical.
        self._llama4_beta = rope_scaling.get("llama_4_scaling_beta")
        self._llama4_orig_max = rope_scaling.get("original_max_position_embeddings")
        # Shared across layers when the caller threads one dict down (TtPrefillTransformer does);
        # a bare ttMLA keeps its own. Contents are layer-invariant -- see _llama4_scale.
        self._llama4_cache: dict = llama4_scale_cache if llama4_scale_cache is not None else {}
        # SSMax (Mistral Large 4): Q rows times the per-head scale * ln(pos + 1) + bias (_ssmax_scale). Its
        # position terms use the same per-chunk buffer and cache as the llama4 scale (_llama4_scale); a model
        # has one or the other (check_supported).
        self._ssmax = has_ssmax(config)
        assert not (self._ssmax and is_balanced), "SSMax positions are not derived for the balanced row order"

        self.default_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

        # SSMax's multiplier matmul (_ssmax_scale): exact products, one rounding.
        self._ssmax_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # Same HiFi2 fidelity with an fp32 dest, for tuned matmuls that set fp32_dest_acc. A wide
        # in0_block_w accumulates that much more K in dest before the packer spills; in bf16 dest that
        # costs precision (Mistral q_a_proj at in0_block_w=8: 1.4% rel. error vs 0.86% default), in fp32
        # it is both faster and more accurate than the default (0.44%).
        self.hifi2_fp32_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        # fp32 dest at HiFi3, for entries with math_fidelity=HiFi3 (K3 kv_a_proj).
        self.hifi3_fp32_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        self.hifi4_fp32_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        self.ring_sdpa_compute_grid = (
            mesh_device.compute_with_storage_grid_size().x - 1,
            mesh_device.compute_with_storage_grid_size().y,
        )
        sdpa_fidelity = getattr(config, "mla_chunked_sdpa_matmul_fidelity", None)
        self.sdpa_matmul_fidelity = getattr(ttnn.MathFidelity, sdpa_fidelity) if sdpa_fidelity and is_chunked else None
        self.clamp_attention_to_valid_end = bool(getattr(config, "mla_chunked_clamp_attention_to_valid_end", False))

        # Create CCL object for semaphore management
        self.tt_ccl = get_tt_ccl(mesh_device)
        self.tp_factor = mesh_device.shape[self.tp_axis]
        self.sp_factor = mesh_device.shape[self.sp_axis]
        assert (
            self.active_seq_len % self.sp_factor == 0
        ), f"active_seq_len ({self.active_seq_len}) must divide SP factor ({self.sp_factor})"
        self.active_seq_len_local = self.active_seq_len // self.sp_factor

        self.ccl_num_links = 2 if self._is_blackhole else 1  # Blackhole trains 2 fabric routing planes, others 1

        # The TP high-bandwidth all-gathers operate on the fixed prefill chunk, never on the full
        # growing KV-cache. Allocate their worst-case outputs once at construction and share them
        # across serial MLA layers through TT_CCL; forward only reuses these stable addresses.
        self._q_a_latent_gather_output = None
        self._kv_stem_gather_output = None
        self._output_gate_gather_output = None
        self._gate_agmm_kwargs = None
        self._sdpa_out_slot = None  # sparse_sdpa's reserved L1 output, from the q stem to sparse_sdpa
        # q_a and kv_a as one matmul + one all-reduce over [q_a_proj | kv_a_proj_with_mqa | pad].
        self._merge_qkv_a = ttMLA.merges_qkv_a(config, self.tp_factor, self.kv_only, self._has_indexer)
        # Direct Q has no q_a to concatenate with kv_a. Its KV projection still gathers TP partials.
        self._qkv_a_rows = not self._direct_q and ttMLA.uses_qkv_a_rows(self.tp_factor, self.kv_only, self._has_indexer)
        self._qkv_a_pad = 0
        if self._merge_qkv_a:
            qkv_a_width = self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
            self._qkv_a_pad = -qkv_a_width % (self.tp_factor * ttnn.TILE_SIZE)
            self._qkv_a_gather_output = self.tt_ccl.get_mla_high_bw_all_gather_buffer(
                name="qkv_a",
                shape=[1, 1, self.active_seq_len_local, qkv_a_width + self._qkv_a_pad],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
        if self.tp_factor > 1:
            ready_semaphore, data_valid_semaphore = self.tt_ccl.get_mla_high_bw_gather_semaphores()
            self._tp_gather_semaphores = dict(
                ready_semaphore=ready_semaphore, data_valid_semaphore=data_valid_semaphore
            )
            if not self.kv_only and not self._merge_qkv_a and not self._direct_q:
                self._q_a_latent_gather_output = self.tt_ccl.get_mla_high_bw_all_gather_buffer(
                    name="q_a_latent",
                    shape=[1, 1, self.active_seq_len_local, self.q_lora_rank],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                )
            # The KV stem gathers the TP ranks' kv_a rows (_qkv_a_rows) or their kv_a partials (summed after the gather).
            self._kv_stem_gather_output = self.tt_ccl.get_mla_high_bw_all_gather_buffer(
                name="kv_stem",
                shape=[
                    1,
                    1 if self._qkv_a_rows else self.tp_factor,
                    self.active_seq_len_local,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                ],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )

        # Per-axis CCL topology, named symmetrically by axis. The q/kv/wo collectives run on the TP
        # axis (cluster_axis=tp_axis) and use tp_ccl_topology; the ring-attention SDPA (ring_mla /
        # ring_joint_sdpa) runs on the SP axis (cluster_axis=sp_axis) and MUST use sp_ccl_topology.
        # Conflating them deadlocks the SDPA when the two axes differ: e.g. under FABRIC_2D_TORUS_X the
        # TP axis is Ring but the SP axis has no physical wrap, so a TP-Ring topology on the SP-axis
        # SDPA waits forever on a missing wrap link. See tt_ccl.resolve_per_axis_topology, which the V4
        # attention blocks and compressors share with this.
        self.sp_ccl_topology, self.tp_ccl_topology = resolve_per_axis_topology(topology, self.sp_axis, self.tp_axis)

        # Ring-attention persistent buffers. Chunked prefill (ring_mla) and the standard ring
        # joint SDPA use disjoint buffer sets, so allocate only the one the configured mode needs --
        # holding both would waste DRAM. Both sets are owned once per model by TT_CCL and shared by
        # every layer's MLA (uniform across layers, scratch / no per-layer state) instead of
        # re-allocated per layer.
        #
        # kv_only (last layer) never reaches SDPA, so it needs no ring/gather buffers. Sparse (DSA) uses
        # sparse_sdpa + the transient _gather_kvpe_prefix gather — neither the ring_mla chunked scratch nor
        # the ring-joint-SDPA buffers — so it allocates none of these regardless of is_chunked.
        if kv_only or self._has_indexer:
            pass
        elif self.is_chunked:
            # Single combined gathered-KV scratch buffer for ring_mla: K and V both come from the
            # latent kvpe cache, so one (1, 1, seq_len, kvpe_dim) buffer replaces the separate
            # per-K/per-V ring-SDPA buffers (and the dummy joint tensors) used in the other mode.
            # ring_mla's single-slot gather (kv_cache_batch_idx) writes only the active cache slot
            # into gathered slot 0, so the scratch is batch-1 regardless of slot_num * layer_num.
            self._chunked_kv_buf = self.tt_ccl.get_mla_chunked_kv_buffer(
                cache_batch=1,
                seq_len=seq_len,
                kvpe_dim=self.kv_lora_rank + self.qk_rope_head_dim,
            )
        else:
            # All-gather K/V outputs + dummy joint_q/kv/v placeholders are uniform across layers
            # (config + seq_len + mesh), so they're owned once per model by TT_CCL and shared by every
            # layer's MLA instead of re-allocated per layer. forward() reads them off self exactly as
            # before. See TT_CCL.get_mla_ring_attention_buffers.
            ring_buffers = self.tt_ccl.get_mla_ring_attention_buffers(
                seq_len=seq_len,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                qk_head_dim=self.qk_head_dim,
                v_head_dim=self.v_head_dim,
                num_heads=self.num_heads,
                tp_axis=self.tp_axis,
            )
            self.persistent_k_output_buffer = ring_buffers["persistent_k_output_buffer"]
            self.persistent_v_output_buffer = ring_buffers["persistent_v_output_buffer"]
            self.joint_q = ring_buffers["joint_q"]
            self.joint_kv = ring_buffers["joint_kv"]
            self.joint_v = ring_buffers["joint_v"]

        # Normalize each chip's q_a slice with the fused distributed RMSNorm before the TP all-gather, when the block
        # norms use it (use_fused_rmsnorm). This needs q_a split over TP: TP > 1, a Q path (not kv_only), and q_a
        # apart from kv_a (not _merge_qkv_a). _llama4_beta is Mistral's query temperature (rope_scaling): _q_stem
        # frees the latent after it scales it, and on this path the latent is the persistent gather buffer.
        self._q_distnorm = ttMLA.uses_q_distnorm(config, self.tp_factor, kv_only, self._has_indexer, use_fused_rmsnorm)

        # Load weights to TT device. In kv_only mode the returned dict only
        # contains kv_a_layernorm / kv_a_proj_with_mqa; the Q-side / V / wo
        # weights are skipped entirely (saves DRAM + cache reads).
        weights = self._convert_and_cache_weights(
            state_dict,
            mesh_device,
            model_config,  # a NoPE layer's host weights are padded to its layer config there
            layer_idx,
            sp_axis,
            tp_axis,
            self.weight_cache_path,
            device=mesh_device,
            kv_only=kv_only,
            replicate_wkv_b1=ttMLA.replicates_wkv_b1(config, self.tp_factor, self._has_indexer),
            replicate_wkv_b2=ttMLA.uses_all_to_all_matmul(
                config, self.tp_factor, self._has_indexer, self._is_blackhole
            ),
            tp_shard_q_a_norm=self._q_distnorm,
        )
        if self._owns_kv:
            self.kv_a_layernorm_weight = weights["kv_a_layernorm"]
            self.kv_a_proj_with_mqa_weight = weights["kv_a_proj_with_mqa"]
        if not kv_only:
            if self._direct_q:
                self.q_proj_weight = weights["q_proj"]
                if self._ssmax:
                    self.ssmax_weight = weights["ssmax"]
            else:
                self.q_a_layernorm_weight = weights["q_a_layernorm"]
                self.q_a_proj_weight = weights["q_a_proj"]
                self.q_b_proj_weight = weights["q_b_proj"]
            self.wkv_b1_weight = weights["wkv_b1"]
            self.wkv_b2_weight = weights["wkv_b2"]
            self.o_proj_weight = weights["o_proj"]
            if self._use_gate:
                self.g_proj_weight = weights["g_proj"]
                self._setup_output_gate(mesh_device)
            if self._q_distnorm:
                self._q_a_norm_weight_tp = weights["q_a_layernorm_tp"]
                self._q_a_norm_resources_memo = [None, None, None]  # see TT_CCL.get_fused_rmsnorm_resources
                self.tt_ccl.preallocate_fused_rmsnorm_resources(
                    [1, 1, self.active_seq_len_local, self.q_lora_rank // self.tp_factor],
                    ttnn.bfloat16,
                    self._q_a_norm_weight_tp,
                    self.tp_axis,
                    self.ccl_num_links,
                )
        logger.info(f"Loaded {len(weights)} weights in MLA layer {layer_idx} (kv_only={kv_only})")
        # Fixed per layer: the fused all_to_all_matmul sites or the TTNN chain (uses_all_to_all_matmul). The op runs
        # Ring only over a wrap link and Linear only without one, so it takes the fabric's TP-axis topology: the
        # caller's `topology` (tp_ccl_topology) can be Linear on an axis the fabric wraps, which the op refuses.
        self._use_a2amm = not kv_only and ttMLA.uses_all_to_all_matmul(
            config, self.tp_factor, self._has_indexer, self._is_blackhole
        )
        if self._use_a2amm:
            self._a2amm_topology = per_axis_topology(mesh_device=mesh_device)[self.tp_axis]
        if self._merge_qkv_a:
            self.qkv_a_proj_weight = self._concat_qkv_a_weight()
        elif self._qkv_a_rows:
            self._qkv_a_rows_compute_config = self._qkv_a_rows_math()
            self.qkv_a_proj_weight = self._concat_qkv_a_weight()
            ttnn.deallocate(self.q_a_proj_weight)
            ttnn.deallocate(self.kv_a_proj_with_mqa_weight)
            self.q_a_proj_weight = self.kv_a_proj_with_mqa_weight = None

        # DSA indexer (v3.2 / GLM): self._has_indexer was resolved above (before the buffer alloc). The
        # TtIndexer owns the indexer stems / RoPE tables / device key-cache and reuses this MLA's q_a stem
        # + collectives. Inert for dense v3.1.
        # DSA *family* (config carries the indexer fields), independent of whether the indexer is active
        # this layer. V3.1's dense config lacks them; V3.2's config has them even when a benchmark forces
        # the attention dense (has_indexer=False). Dense-path tuning gates that must tell V3.1 from a
        # dense-run V3.2 key on this, not _has_indexer (see _get_sdpa_program_config).
        self._is_dsa_family = TtIndexer.matches_config(config)
        self._sparse_kv_gather_buffer = None

        self.set_tp_shard_kv(tp_shard_kv)
        if self._has_indexer:
            assert self.tp_factor > 1, (
                f"the sparse (DSA) path requires tp_factor > 1 (got {self.tp_factor}): its KV and indexer-key "
                "caches are deduped across SP*TP and the full-mesh gather has no TP leg to reassemble at tp=1"
            )
            # 2D fabric, checked HERE as well as in the gather. The deduped KVPE gather is one snake across
            # both mesh axes, so only a 2D fabric can route it -- a narrowing introduced when the SP-only
            # (single-axis, 1D-routable) gather was removed. The gather asserts this too, but that fires on
            # the first chunk, which on a deep model is a long weight load later; fail at construction.
            _fabric = ttnn.get_fabric_config(mesh_device)
            assert _fabric in (
                ttnn.FabricConfig.FABRIC_2D,
                ttnn.FabricConfig.FABRIC_2D_TORUS_X,
                ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
                ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            ), (
                f"the sparse (DSA) path requires a 2D fabric config, got {_fabric}: its only KVPE gather is "
                "the full-mesh snake, which spans both mesh axes. Open the mesh with FABRIC_2D (or a 2D "
                "torus variant)."
            )
        # KV dedup shards the cache over BOTH axes, so its gather needs the scratch even at sp == 1.
        if self._has_indexer and not self.kv_only:
            kvpe_row_width = self.sparse_kv_cache_format.storage_width(self.kv_cache_geometry)
            self._sparse_kv_gather_buffer = self.tt_ccl.get_mla_sparse_kv_gather_buffer(
                seq_len=seq_len,
                row_width=kvpe_row_width,
                dtype=self.sparse_kv_cache_format.storage_dtype,
                layout=self.sparse_kv_cache_format.storage_layout,
            )
        # Shared layers (fed another layer's top-k) receive only the KV rows they reference, sent by sparse_kv_dispatch
        # (sparse_kv_dispatch.py), on meshes it can route and caches whose blocks it fits; elsewhere they gather the
        # whole prefix. Only a shared layer, a layer whose successor in this stage is one (its pre-send), and a full
        # layer with the model's full-layer dispatch cutoff need the planner.
        self._dispatch = None
        # The model's full-layer dispatch cutoff when this full layer takes it (top-k || gather before it, top-k then
        # the dispatch from it, chunk by chunk on device); None: it always gathers.
        self._full_layers_from = None
        full_layers_from = getattr(config, "sparse_kv_full_layers_from", None)
        # One chip's rows of a chunk: the cache's block-cyclic block.
        dispatch_stripe_chunk = self.active_seq_len_local // self.tp_factor
        next_layer = layer_idx + 1
        next_in_stage = self.layer_num is not None and next_layer - self._first_layer_idx < self.layer_num
        next_is_shared = next_in_stage and not next_kv_only and indexer_layer_is_reused(config, next_layer)
        own_is_shared = not self.kv_only and indexer_layer_is_reused(config, layer_idx)
        own_is_full = (
            self._has_indexer
            and not self.kv_only
            and not indexer_layer_is_reused(config, layer_idx)
            and full_layers_from is not None
        )
        if (
            self._sparse_kv_gather_buffer is not None
            and (own_is_shared or next_is_shared or own_is_full)
            and sparse_kv_dispatch_supported(
                mesh_device, dispatch_stripe_chunk, self._sparse_kv_gather_buffer.shape[2], self.ccl_num_links
            )
        ):
            dense = self._sparse_kv_gather_buffer
            self._dispatch = self.tt_ccl.get_sparse_kv_dispatch_planner(self.ccl_num_links)
            self._dispatch.full_layers_from = full_layers_from
            if own_is_full:
                # The gather copies nothing from the cutoff on, and the plan and dispatch do nothing before it. The
                # dispatch lands rows where the gather would (on SP axis 0 its owner order is the gather's), so
                # attention reads the same buffer with the same indices either way.
                assert self.sp_axis == 0, "full-layer KV dispatch needs SP on mesh axis 0"
                assert full_layers_from > 0, "the full-layer dispatch cutoff is a positive cache length"
                self._full_layers_from = full_layers_from
            self._dispatch_stripe_chunk = dispatch_stripe_chunk
            _, _, query_rows, topk = self.indexer_indices_shape()
            self._dispatch_geometry = dict(
                distinct_rows=query_rows * topk, max_rows=dense.shape[2], stripe_chunk=self._dispatch_stripe_chunk
            )
            # (its persistent words, made here: never inside a trace capture)
            for single_program in (False, True):
                self._dispatch.dispatch_semaphores(grid_key=(single_program, query_rows))
            # The dense buffer is idle in shared layers and the compact buffer (at most every cache row) fits in it, so
            # it serves as one parity. The compact buffer is created on the first dispatch (the warm pass, before any
            # trace capture).
            # Which buffer a layer reads depends only on the config, so pick it once for this layer and the next (whose
            # prefix this layer sends).
            self._dispatch_buffer_parity = {layer: self._dispatch_parity(layer) for layer in (layer_idx, layer_idx + 1)}
        # GLM-5.3 indexer reuse: a "shared" layer is sparse but owns no indexer weights — it reuses the
        # most recent "full" layer's top-k indices, injected at forward, and binds a weight-less
        # ReuseIndexer (never computes). Absent indexer_types (v3.1 / v3.2) every layer is
        # "full" -> current behavior, unchanged.
        self._indexer_reuse = indexer_layer_is_reused(config, layer_idx)
        requested_overlap_profile = sparse_mla_overlap_profile
        if requested_overlap_profile is None:
            requested_overlap_profile = os.getenv("TT_SPARSE_MLA_OVERLAP_PROFILE")
        # A model-config "auto" runs serial on SP=1; an explicit argument / env request there still raises.
        overlap_from_model_default = requested_overlap_profile is None
        if requested_overlap_profile is None:
            requested_overlap_profile = getattr(config, "sparse_mla_overlap_profile", None)
        if requested_overlap_profile is not None and requested_overlap_profile.lower() in ("", "0", "off", "none"):
            requested_overlap_profile = None

        self._sparse_mla_overlap = None
        # A layer whose successor reuses its top-k sends the successor's prefix rows on a sub-device beside its own
        # sparse_sdpa, leaving the successor only its own chunk's rows. Prefetch when the next layer runs in this
        # pipeline stage (layer_num counts the stage's layers) and reuses this layer's top-k, so its rows are known now.
        # A kv_only successor (next_kv_only) fills its cache and stops before attention, so it reads nothing.
        # In a packed forward a shared layer also sends its own next chunk's prefix (PresendStep).
        self._dispatch_next_layer = self._dispatch is not None and next_is_shared
        self._dispatch_own_layer = self._dispatch is not None and own_is_shared
        if self._dispatch_next_layer or self._dispatch_own_layer:
            self._dispatch_prefetch_manager = self._dispatch.prefetch_manager(self.indexer_indices_shape()[2])
            # Its sub-devices: attention (0) and the dispatch (1), on these cores.
            self._attention_cores, self._dispatch_cores = self._dispatch.grids(self.indexer_indices_shape()[2])
        # The pre-send's sub-device manager while loaded from the Q stem's all-to-all (_stems_beside_attention): closing
        # it clears the manager (_beside_loaded) and then frees the deferred tensors.
        self._beside_manager: Optional[contextlib.ExitStack] = None
        self._beside_loaded: Optional[contextlib.ExitStack] = None
        self._beside_frees: list[ttnn.Tensor] = []  # see _free_after_join
        if requested_overlap_profile is not None:
            if not self._has_indexer or self.kv_only or self._indexer_reuse:
                # Only a non-kv-only full indexer layer can launch the two independent branches. Shared
                # layers receive already-finalized indices; dense and kv-only layers never select locally.
                pass
            else:
                if self.sp_factor == 1:
                    if not (overlap_from_model_default and requested_overlap_profile.lower() == "auto"):
                        raise ValueError("sparse MLA overlap requires SP > 1; SP=1 uses an unconstrained slice path")
                else:
                    self._sparse_mla_overlap = self.tt_ccl.get_sparse_mla_overlap_resources(requested_overlap_profile)
        if self._has_indexer:
            # The indexer assumes natural-order SP sharding (contiguous per-chip query blocks: its
            # device RoPE and the indexer_score per-device causal offset both index positions as
            # start_pos + sp_rank*S_local). The balanced chunk reorder breaks that, so guard it.
            assert not self.is_balanced, "DSA indexer requires is_balanced=False (natural-order SP sharding)"
            if self._indexer_reuse:
                self._indexer = ReuseIndexer()  # shared layer: reused indices injected at forward
            else:
                # TtIndexer warns (does not raise) if given neither host weights nor a complete cache —
                # mirroring dense MLA's lenient placeholder load, but loudly. The layer still stays sparse
                # (binds TtIndexer), so it never silently falls back to dense.
                self._indexer = TtIndexer(
                    idx_host if idx_host else None,  # None → TtIndexer loads cache-only placeholders
                    config=config,
                    mesh_device=self.mesh_device,
                    sp_axis=self.sp_axis,
                    tp_axis=self.tp_axis,
                    default_compute_kernel_config=self.default_compute_kernel_config,
                    hifi4_fp32_compute_kernel_config=self.hifi4_fp32_compute_kernel_config,
                    weight_cache_path=self.weight_cache_path,
                    layer_idx=self.layer_idx,
                    tt_ccl=self.tt_ccl,
                    ccl_num_links=self.ccl_num_links,
                    sp_ccl_topology=self.sp_ccl_topology,
                    tp_ccl_topology=self.tp_ccl_topology,
                    seq_len=seq_len,
                    active_seq_len=self.active_seq_len,
                    slot_num=slot_num,
                    layer_num=self.layer_num,
                    first_layer_idx=first_layer_idx,
                    output_tp_sequence_sharded=self._needs_head_to_seq_reshard,
                    # Opt-in for a kv_only layer, which only writes index keys (_forward_kv_only -> write_k).
                    key_only=indexer_key_only,
                )
        else:
            self._indexer = NullIndexer()  # dense v3.1: forward calls .forward() -> None (dense path)
            self._indexer_reuse = False

        # Bind the RoPE op now that self._has_indexer is known: sparse always uses the indexed
        # (block-cyclic) op — single-shot is folded onto the block-cyclic path as one full-seq chunk at
        # offset 0 — so its key cache persists layer-stacked (migratable to decode). Dense: chunked ->
        # indexed, single-shot -> rotary_embedding_llama.
        # NoPE (Kimi-K3) binds a pass-through: the op is dropped but the nope/rope slices stay (they
        # are dimension-driven), so the cached latent is still 576 wide and rope_tensors goes unused.
        self._use_indexed_rope = not self._use_nope and (self.is_chunked or self._has_indexer)
        if self._use_nope:
            # NoPE has no rope tables, so a DSA indexer must be NoPE too (Kimi-K3.1).
            assert not self._has_indexer or getattr(config, "index_rope_dim", None) == 0, (
                "mla_use_nope with a DSA indexer requires index_rope_dim == 0: under NoPE there are no rope "
                "tables for the indexer's q/k"
            )
            self._apply_rope = self._apply_rope_none
            # Early-Q still uses rotary_embedding_indexed for its fused concat + row-major write: identity tables.
            self._identity_rope_tensors = (
                identity_rope_tensors_indexed(
                    mesh_device,
                    sp_axis=self.sp_axis,
                    chunk_size_global=self.active_seq_len,
                    rope_dim=self.qk_rope_head_dim,
                )
                if self._early_q_reshard and not self.kv_only
                else None
            )
        else:
            self._apply_rope = self._apply_rope_padded if self._use_indexed_rope else self._apply_rope_one_shot

        # Bind the attention core once, by config. Sparse ALWAYS uses the block-cyclic
        # _sparse_chunked_attn (single-shot = one full-seq chunk); dense splits by chunking. forward()
        # then calls self._attention(...) with no mode ladder: the decision is made here, not per call.
        if self._has_indexer:
            self._attention = self._sparse_chunked_attn
        else:
            self._attention = self._dense_chunked_attn if self.is_chunked else self._dense_single_attn
        if self._use_a2amm:
            self._a2amm_q_stem_args = self._build_a2amm_args("q_stem", mesh_device)
            self._a2amm_wkv_b2_args = self._build_a2amm_args("wkv_b2", mesh_device)
            if self._dispatch_next_layer or self._dispatch_own_layer:
                # The Q stem's beside the KV stem (_stems_beside_attention): on the attention sub-device's cores.
                self._a2amm_q_stem_beside_args = self._build_a2amm_args(
                    "q_stem", mesh_device, core_grid=self._attention_cores
                )

    def release_sparse_mla_overlap_manager(self) -> None:
        """Forward shared sparse-MLA overlap teardown to the model-wide TT_CCL owner."""
        self.tt_ccl.release_sparse_mla_overlap_manager()

    def set_trace_controller(self, controller) -> None:
        """Route overlap-manager boundaries through a segmented trace controller when attached."""
        self._trace_controller = controller

    @staticmethod
    def kv_cache_to_host(kvpe_cache: MlaKvCache, mesh_device: ttnn.MeshDevice, sp_axis: int = 0):
        """Read and decode the logical KVPE cache in natural sequence order.

        Which reassembly applies is read off the cache's OWN declared distribution rather than passed in,
        because that is what the writer and the gathers key on too: init_kvpe_cache stamps a rank-2 dim-2
        sharding when the rows are striped over every mesh coordinate (KV dedup via tp_axis, or full_mesh
        -- the same striping by two names) and a rank-1 Replicate otherwise. Under the rank-2 topology the
        second axis holds DISTINCT rows, so collapsing it as a replica would return seq_len/tp of the cache.
        """
        storage = kvpe_cache.storage
        if len(list(storage.tensor_topology().distribution_shape())) == 2:
            # SP-major stripe order, as ring_mla writes it.
            host = striped_cache_to_host(storage, mesh_device, sp_axis).unsqueeze(1)
        else:
            # SP shards concatenate on the sequence dim; only one TP replica is read back.
            host = ttnn.to_torch(storage, mesh_composer=get_sp_mesh_composer(mesh_device, sp_axis, concat_dim=2))
        return kvpe_cache.unpack_host(host)

    # Default output dtypes per weight, used when no tuned config exists for the seq_len_local
    MM_DEFAULT_DTYPES = {
        "q_a_proj": ttnn.bfloat16,
        "q_b_proj": ttnn.bfloat16,
        "wkv_b1": ttnn.bfloat16,
        "kv_a_proj_with_mqa": ttnn.bfloat16,
        "wkv_b2": ttnn.bfloat8_b,
        "o_proj": ttnn.bfloat16,
        "g_proj": ttnn.bfloat16,  # Kimi-K3; this dict is a KeyError not a fallback (see _get_mm_kwargs)
    }

    # Matmul dimensions for batched matmuls (wkv_b1 / wkv_b2) keyed by weight name.
    # Each entry: (K_attr, N_attr) where values are attribute names on self.
    _BATCHED_MM_DIMS = {
        "wkv_b1": ("qk_nope_head_dim", "kv_lora_rank"),
        "wkv_b2": ("kv_lora_rank", "v_head_dim"),
    }

    def _cfg_matches(self, cfg: dict, kt: int | None = None) -> bool:
        """Do this tuned config's declared gating tags match this live ttMLA?

        Tags are declared in mla_config.py; only the match is resolved here, because it depends on this
        instance (``chunked_only`` especially -- the static config can't know it). Shared by the matmul
        and SDPA resolvers so a new tag can't be honoured by one and ignored by the other.
        """
        # Some tuned configs are head-count specific (the chunked-prefill 640 set was tuned for Kimi's
        # 64 heads; several program_configs overflow the grid at DeepSeek's 128). A config may declare
        # the num_heads it was tuned for; when it doesn't match this model, fall back so a different
        # variant at the same seq_len_local doesn't pick up a dimensionally-invalid program_config.
        if cfg.get("num_heads") not in (None, self.num_heads):
            return False
        # Some of those configs are additionally q_lora_rank-specific: the 640 set's program_configs are
        # dimensionally valid at Kimi's q_lora_rank (1536) but overflow the grid at GLM-5.3's (2048), even
        # though both have 64 heads. When a config declares a q_lora_rank that doesn't match this model,
        # fall back so a same-heads/same-seq variant doesn't pick up an invalid program_config.
        if cfg.get("q_lora_rank") not in (None, self.q_lora_rank):
            return False
        # Per-device K/N follow the TP split, so a tiling sized for TP=4 overflows the grid at TP=1
        # (Mistral's PP=4 stages run [8,1] at the same 640-row seq_len_local as its 8x4 single rank).
        if cfg.get("tp_factor") not in (None, self.tp_factor):
            return False
        # The chunked-prefill 640 set is only dimensionally valid in chunked mode (e.g. wkv_b1/wkv_b2
        # are true batched per-head matmuls over the per-head SDPA output; the single-shot path applies
        # them to a batch=1 latent). Fall back to defaults when this ttMLA was not built for chunked.
        if cfg.get("chunked_only") and not self.is_chunked:
            return False
        # Dense-path head ceiling: above dense_head_cap_non_dsa, non-DSA models fall back rather than
        # use this tiling. Empirically derived (V3.1 at 128 heads); DSA-family models are exempt.
        cap = cfg.get("dense_head_cap_non_dsa")
        if cap is not None and self.num_heads > cap and not self._is_dsa_family:
            return False
        # K. The table is keyed on (weight_name, seq_len_local), so one slot is shared by variants
        # with different K. A tiling whose in0_block_w does not divide this model's per-device Kt
        # cannot run here at all -- the matmul dies with "Kt (32) must be divisible by in0_block_w
        # (14)" -- so reject it like any other tag and let a later candidate, e.g. one tuned for this
        # variant, be chosen. kt is None on the SDPA path, which has no weight to size against.
        if kt is not None:
            in0_block_w = getattr(cfg.get("program_config"), "in0_block_w", None)
            if in0_block_w is not None and kt % in0_block_w != 0:
                return False
        return True

    def _select_cfg(self, entry, weight_name: str | None = None) -> dict | None:
        """Pick the first tuned config whose tags match, from a single dict or a list of candidates.

        A slot holds several candidates when variants share a seq_len (Kimi-K2.7 at 64 heads and K3 at
        96 both want ``640``), because the tags only reject -- they cannot choose. List order is
        priority order; most specific first.
        """
        if entry is None:
            return None
        candidates = entry if isinstance(entry, (list, tuple)) else (entry,)
        kt = self._weight_kt(weight_name) if weight_name is not None else None
        return next((cfg for cfg in candidates if self._cfg_matches(cfg, kt)), None)

    def _resolve_mm_cfg(self, weight_name: str, seq_len_local: int) -> dict | None:
        """Resolve the tuned matmul config for this weight/seq_len, applying the gating tags.
        Returns None when no tuned config applies (caller falls back to defaults)."""
        if not self._is_blackhole:
            return None
        return self._select_cfg(self.mm_configs[weight_name].get(seq_len_local), weight_name)

    def _weight_kt(self, weight_name: str) -> int | None:
        """This model's per-device K for one weight, in tiles, or None if the weight is absent.

        Weights are [K, N] and ``mapper_tp0`` shards K across the TP axis, so ``shape[-2]`` is
        already the per-device extent the matmul program consumes.
        """
        weight = getattr(self, f"{weight_name}_weight", None)
        return None if weight is None else weight.shape[-2] // ttnn.TILE_SIZE

    def _get_act_mem_config(self, weight_name: str, seq_len_local: int) -> ttnn.MemoryConfig:
        """Memory config for the activation (in0) feeding this weight's matmul, as tuned in the mm
        config (act_mem_config). Defaults to DRAM when no tuned config applies."""
        cfg = self._resolve_mm_cfg(weight_name, seq_len_local)
        return cfg["act_mem_config"] if cfg is not None else ttnn.DRAM_MEMORY_CONFIG

    def _get_mm_kwargs(self, weight_name: str, seq_len_local: int) -> dict:
        """Get matmul kwargs from config, falling back to defaults.

        Always carries compute_kernel_config (see _tuned_compute_kernel_config): a program_config with no explicit
        compute config silently drops the matmul to LoFi.
        """
        cfg = self._resolve_mm_cfg(weight_name, seq_len_local)
        if cfg is None:
            if weight_name in self._BATCHED_MM_DIMS:
                return self._make_batched_mm_kwargs(weight_name, seq_len_local)
            return {
                "memory_config": ttnn.DRAM_MEMORY_CONFIG,
                "dtype": self.MM_DEFAULT_DTYPES[weight_name],
                "compute_kernel_config": self.default_compute_kernel_config,
            }
        return {
            "memory_config": cfg["out_mem_config"],
            "program_config": cfg["program_config"],
            "dtype": cfg["out_dtype"],
            "compute_kernel_config": self._tuned_compute_kernel_config(cfg),
        }

    def _tuned_compute_kernel_config(self, cfg: dict):
        """HiFi2 bf16 dest by default; ``fp32_dest_acc`` -> fp32 dest; ``math_fidelity`` HiFi3 (fp32 dest only)."""
        fidelity = cfg.get("math_fidelity", ttnn.MathFidelity.HiFi2)
        if not cfg.get("fp32_dest_acc"):
            assert fidelity == ttnn.MathFidelity.HiFi2, "math_fidelity overrides are only wired up with fp32_dest_acc"
            return self.default_compute_kernel_config
        if fidelity == ttnn.MathFidelity.HiFi3:
            return self.hifi3_fp32_compute_kernel_config
        assert fidelity == ttnn.MathFidelity.HiFi2, f"no fp32-dest compute config for {fidelity}"
        return self.hifi2_fp32_compute_kernel_config

    def _early_q_wkv_b1_kwargs(self, seq_len_local: int) -> dict:
        """wkv_b1 on the early-Q path ([1, all heads, rows / tp, qk_nope]): a model-tagged tuned entry, else one head
        x up to 10 row tiles per core so the heads spread over the grid."""
        m_tiles = seq_len_local // self.tp_factor // ttnn.TILE_SIZE
        cfg = self._resolve_mm_cfg("wkv_b1", seq_len_local)
        if cfg is not None and cfg.get("num_heads") is not None and m_tiles % cfg["program_config"].per_core_M == 0:
            return self._get_mm_kwargs("wkv_b1", seq_len_local)
        k_tiles = self.qk_nope_head_dim // ttnn.TILE_SIZE
        n_tiles = self.kv_lora_rank // ttnn.TILE_SIZE
        out_bytes = self.num_heads * m_tiles * n_tiles * ttnn.TILE_SIZE * ttnn.TILE_SIZE * 2
        return {
            # L1 up to DeepSeek-V3.2's TP=2 640-row case (40 MiB, measured), DRAM beyond.
            "memory_config": ttnn.L1_MEMORY_CONFIG if out_bytes <= 40 << 20 else ttnn.DRAM_MEMORY_CONFIG,
            "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                compute_with_storage_grid_size=self.ring_sdpa_compute_grid,
                # The batched default's K block: bf16 partials accumulate in L1, so the blocking sets the rounding.
                in0_block_w=max(w for w in range(1, 5) if k_tiles % w == 0),
                out_subblock_h=1,
                out_subblock_w=max(w for w in range(1, 9) if n_tiles % w == 0),
                per_core_M=max(m for m in range(1, 11) if m_tiles % m == 0),
                per_core_N=n_tiles,
            ),
            "dtype": ttnn.bfloat16,
            "compute_kernel_config": self.default_compute_kernel_config,
        }

    def _make_batched_mm_kwargs(self, weight_name: str, seq_len_local: int) -> dict:
        """Build MatmulMultiCoreReuseMultiCast1DProgramConfig for batched matmuls (wkv_b1/wkv_b2).

        These matmuls require fuse_batch=False and mcast_in0=False to support
        batch broadcasting (in0 batch=1, in1 batch=num_heads).
        """
        k_attr, n_attr = self._BATCHED_MM_DIMS[weight_name]
        K_tiles = getattr(self, k_attr) // ttnn.TILE_SIZE
        N_tiles = getattr(self, n_attr) // ttnn.TILE_SIZE
        M_tiles = seq_len_local // ttnn.TILE_SIZE

        num_cores = self.ring_sdpa_compute_grid[0] * self.ring_sdpa_compute_grid[1]
        per_core_M = max(1, -(-M_tiles // num_cores))  # ceil division
        while M_tiles % per_core_M != 0:
            per_core_M += 1

        # out_subblock: h * w <= 8, h divides per_core_M, w divides N_tiles
        out_subblock_w = min(N_tiles, 8)
        while N_tiles % out_subblock_w != 0:
            out_subblock_w -= 1
        out_subblock_h = min(per_core_M, 8 // out_subblock_w)
        while per_core_M % out_subblock_h != 0:
            out_subblock_h -= 1

        # in0_block_w: factor of K_tiles, capped for L1 pressure
        in0_block_w = min(4, K_tiles)
        while K_tiles % in0_block_w != 0:
            in0_block_w -= 1

        return {
            "memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "dtype": self.MM_DEFAULT_DTYPES[weight_name],
            "compute_kernel_config": self.default_compute_kernel_config,
            "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=self.ring_sdpa_compute_grid,
                in0_block_w=in0_block_w,
                out_subblock_h=out_subblock_h,
                out_subblock_w=out_subblock_w,
                per_core_M=per_core_M,
                per_core_N=N_tiles,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=False,
            ),
        }

    def _get_sdpa_program_config(self, seq_len_local: int) -> ttnn.SDPAProgramConfig:
        """Get SDPA program config, falling back to default chunk sizes."""
        # Same gating tags as the matmul configs, via the shared _cfg_matches. dense_head_cap_non_dsa
        # is consumed only here (sparse V3.2/GLM go through sparse_sdpa), and keys on the DSA family
        # because V3.1 and V3.2 are dimensionally identical. It is an EMPIRICAL guard -- V3.1 OOMs L1 at
        # k=640 above it -- NOT "L1 scales with head count": the program factory sizes every CB from
        # Sq_chunk_t / Sk_chunk_t / DHt with no num_heads term. Do not extend it to a new model on that
        # reasoning; measure it (test_ring_joint_sdpa.py's k_chunk_sizes sweeps).
        cfg = self._select_cfg(self.sdpa_configs.get(seq_len_local))
        q_chunk_size = cfg["q_chunk_size"] if cfg else 32
        k_chunk_size = cfg["k_chunk_size"] if cfg else 32
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.ring_sdpa_compute_grid,
            q_chunk_size=q_chunk_size,
            k_chunk_size=k_chunk_size,
            exp_approx_mode=False,
            matmul_math_fidelity=self.sdpa_matmul_fidelity,
        )

    def _apply_rope_padded(
        self,
        t: ttnn.Tensor,
        rope_tensors: dict,
        kv_actual_isl: int,
        metadata: Optional[ttnn.Tensor] = None,
        concat_prefix: Optional[ttnn.Tensor] = None,
        seq_subshard_axis: Optional[int] = None,
        row_major_output: bool = False,
        compute_kernel_config: Optional[ttnn.DeviceComputeKernelConfig] = None,
        memory_config: Optional[ttnn.MemoryConfig] = None,
        sub_core_grids: Optional[ttnn.CoreRangeSet] = None,
    ) -> ttnn.Tensor:
        """Chunked rotated RoPE via the indexed op. rope_tensors carry the whole-cache,
        block-cyclic-sharded cos/sin (or NoPE's one-slab identity tables, read at start 0); the op
        derives this chunk's per-chip shard offset on-device from kv_actual_global -- the same
        update_idxt math the KV-cache writer uses, keeping rotation and cache write consistent.

        Per-element-tensor (trace-safe) path: `metadata` is a 3-tuple of 1-element uint32 tensors
        (slot_id, actual_start, actual_end); rope reads kv_actual_global = actual_start = metadata[1].
        """
        return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            t,
            rope_tensors["cos_matrix"],
            rope_tensors["sin_matrix"],
            rope_tensors["trans_matrix"],
            kv_actual_global=metadata[1] if metadata is not None else kv_actual_isl,
            cluster_axis=self.sp_axis,
            concat_prefix=concat_prefix,
            seq_subshard_axis=seq_subshard_axis,
            row_major_output=row_major_output,
            compute_kernel_config=compute_kernel_config,
            memory_config=memory_config,
            sub_core_grids=sub_core_grids,
        )

    def _apply_rope_none(
        self,
        t: ttnn.Tensor,
        rope_tensors: dict,
        kv_actual_isl: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        sub_core_grids: Optional[ttnn.CoreRangeSet] = None,
    ) -> ttnn.Tensor:
        """NoPE (Kimi-K3): identity -- position comes from the KDA layers, so the 64 'rope' columns are
        a non-positional key channel. Signature must track _apply_rope_padded / _apply_rope_one_shot:
        _q_stem / _kv_stem call whichever is bound with the full arg list, so a new kwarg there has to
        be accepted and ignored here or a NoPE forward raises TypeError."""
        return t

    def _apply_rope_one_shot(
        self,
        t: ttnn.Tensor,
        rope_tensors: dict,
        kv_actual_isl: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        sub_core_grids: Optional[ttnn.CoreRangeSet] = None,
    ) -> ttnn.Tensor:
        """Single-shot RoPE: natural-order rope_tensors + rotary_embedding_llama. (metadata unused --
        single-shot has no chunked rotation; accepted so callers can pass it uniformly.)"""
        assert sub_core_grids is None, "single-shot RoPE runs on every core"
        return ttnn.experimental.rotary_embedding_llama(
            t,
            rope_tensors["cos_matrix"],
            rope_tensors["sin_matrix"],
            rope_tensors["trans_matrix"],
            is_decode_mode=False,
        )

    def _chunked_attn(
        self,
        *,
        tt_q: ttnn.Tensor,
        tt_kvpe: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        kv_actual_isl: int,
        cache_batch_idx: int,
        cache_layer_idx: int,
        cache_user_id: int,
        seq_len_local: int,
        actual_end: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        """Chunked-prefill attention via update_padded_kv_cache + ring_mla.

        Unified path for both rotated (kv_actual_isl mid-slab) and chunk-aligned prefill: the
        chunk-aligned case is the degenerate kv_actual_isl = n * chunk_size_global, where
        update_padded_kv_cache reduces to a uniform per-chip write and the indexed rope/SDPA reduce
        to natural order. K and V both come from the single latent kvpe cache -- ring_mla reads V as
        the first kv_lora_rank columns of KV and materializes it in-op, so wkv_b2 is applied to the
        compact (kv_lora_rank-wide) attention output afterwards. Returns attn_out in v_head_dim space.
        """
        assert not self.is_balanced, "chunked prefill currently requires is_balanced=False"

        tile_size = ttnn.TILE_SIZE
        chunk_size_global = seq_len_local * self.sp_factor
        assert chunk_size_global % (tile_size * self.sp_factor) == 0, (
            f"chunk_size_global ({chunk_size_global}) must be a multiple of "
            f"TILE_SIZE * sp_factor ({tile_size * self.sp_factor})"
        )
        # Metadata path: kv_actual_isl is read on-device from metadata[1] and may be omitted host-side.
        assert (
            metadata is not None or kv_actual_isl % tile_size == 0
        ), f"kv_actual_isl ({kv_actual_isl}) must be tile-aligned"

        # Write this chunk into the cache. update_padded_kv_cache derives each chip's local write
        # offset on-device from kv_actual_global (chunk-aligned kv_actual -> uniform per-chip write).
        # Metadata (trace-safe) path reads slot_idx/kv_actual_global on-device from the metadata tensor.
        self._update_kv_cache(
            kvpe_cache,
            tt_kvpe,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            kv_actual_isl=kv_actual_isl,
            actual_end=actual_end,
            metadata=metadata,
            tp_axis=self.tp_shard_kv_axis,  # KV dedup: write only this chip's 1/tp window
        )

        # K and V are the single latent kvpe cache (V = first kv_lora_rank columns, materialized
        # in-op). logical_n = prior valid length + this chunk; cache_batch_idx selects this
        # user/layer's slot; kv_actual_isl drives the on-device rotation/causality offset.
        #
        # Trace-safe metadata path: ring_mla reads its per-chunk scalars on-device -- the all-gather +
        # SDPA readers take the cache slot from metadata[0] and derive logical_nt / masks from
        # kv_actual_isl = metadata[1]. Every kernel derives logical_n on-device on this path, so the host
        # logical_n is a placeholder = global cache capacity. metadata[0] holds only the user slot, so pass
        # the per-layer factor (kv_cache_num_layers/kv_cache_layer_idx) so the readers recompute the full
        # (user, layer) slot on-device -- otherwise every layer would read layer 0's KV cache.
        assert is_tp_deduped_kv_cache(kvpe_cache.storage, (self.sp_factor, self.tp_factor)) == self.tp_shard_kv, (
            f"KVPE cache is {'not ' if self.tp_shard_kv else ''}TP-deduped but this layer has tp_shard_kv="
            f"{self.tp_shard_kv}; allocate the cache to match (set_tp_shard_kv does not re-layout it)"
        )
        # Dedup splits the per-chip depth over both axes.
        cache_rows_global = kvpe_cache.storage.shape[2] * self.sp_factor * (self.tp_factor if self.tp_shard_kv else 1)
        if metadata is not None:
            meta_slot_kwargs = {
                "slot_id": metadata[0],
                "kv_actual_isl_tensor": metadata[1],
                "kv_cache_num_layers": self.layer_num,
                "kv_cache_layer_idx": cache_layer_idx,
            }
            if self.clamp_attention_to_valid_end:
                meta_slot_kwargs["kv_valid_end_tensor"] = metadata[2]
            ring_logical_n = cache_rows_global  # global cache capacity
        else:
            meta_slot_kwargs = {"kv_cache_batch_idx": cache_batch_idx, "kv_actual_isl": kv_actual_isl}
            # Capped at the capacity ring_mla accepts: the last chunk's pad rows can sit past the cache
            # end, and only pad rows read them.
            ring_logical_n = min(kv_actual_isl + chunk_size_global, cache_rows_global)
        if self.tp_shard_kv:
            self._declare_q_sequence_topology(tt_q, seq_len_local)
        attn_out, _ = ttnn.transformer.ring_mla(
            tt_q,
            kvpe_cache.storage,
            persistent_output_buffer_kv=self._chunked_kv_buf,
            head_dim_v=self.kv_lora_rank,
            logical_n=ring_logical_n,
            program_config=self._get_sdpa_program_config(seq_len_local),
            scale=self.scale,
            compute_kernel_config=self.default_compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=self.tt_ccl.ring_attention_ccl_semaphore_handles,
            num_links=self.ccl_num_links,
            cluster_axis=None if self.tp_shard_kv else self.sp_axis,
            mesh_device=self.mesh_device,
            # Full mesh asks for a ring; the route decides whether it closes.
            topology=ttnn.Topology.Ring if self.tp_shard_kv else self.sp_ccl_topology,
            ccl_core_grid_offset=self.tt_ccl.ring_attention_ccl_core_grid_offset,
            use_column_major_ccl=True,
            is_balanced=self.is_balanced,
            **meta_slot_kwargs,
        )

        # ring_mla output is in kv_lora_rank (latent V) space; expand to v_head_dim per head. Unlike the
        # single-shot path this in0 is the per-head SDPA output (batch=local_heads), so the tuned 640
        # config is a true batched MatmulMultiCoreReuse. When no tuned config matches (non-Kimi variant
        # or non-blackhole) _get_mm_kwargs falls back to the 1D batched default.
        # NOTE: Input is ideally L1 but DRAM comes from SDPA
        attn_out = ttnn.linear(
            attn_out,
            self.wkv_b2_weight,
            **self._get_mm_kwargs("wkv_b2", seq_len_local),
        )
        return attn_out

    def _q_a_latent(
        self, hidden_states: ttnn.Tensor, seq_len_local: int, norm_memory_config: ttnn.MemoryConfig
    ) -> ttnn.Tensor:
        """q_a projection + TP all-reduce + q_a_layernorm → the q_a latent (qr). Computed once per
        layer and shared: _q_stem consumes it for q_b_proj, and (when present) TtIndexer.forward reads
        it for the indexer queries — so the sparse path no longer recomputes the q_a stem."""
        # NOTE: input is ideally L1 for chunked, but hidden states memory config is set outside the module
        if self.tp_factor > 1:
            qr = ttnn.experimental.matmul_reduce_scatter_prefill(
                hidden_states,
                self.q_a_proj_weight,
                cluster_axis=self.tp_axis,
                scatter_dim=-1,
                topology=self.tp_ccl_topology,
                num_links=self.ccl_num_links,
            )
            if self._q_distnorm:
                qr = self._q_a_latent_distnorm(qr, seq_len_local)
                if norm_memory_config.buffer_type == ttnn.BufferType.L1:
                    qr = ttnn.to_memory_config(qr, norm_memory_config)
                return qr
            qr = self._tp_all_gather(qr, self._q_a_latent_gather_output, seq_len_local)
        else:
            qr = ttnn.linear(
                hidden_states,
                self.q_a_proj_weight,
                **self._get_mm_kwargs("q_a_proj", seq_len_local),
            )
        return self._q_a_norm(qr, norm_memory_config)

    def _qkv_a_rows_math(self) -> ttnn.ComputeConfigDescriptor:
        """The fused [q_a | kv_a] call's math (the op always accumulates in fp32): HiFi2, as q_a alone ran, or kv_a's tuned
        fidelity when that is higher. kv_a feeds the KV cache, so Kimi-K3's pins HiFi3 for accuracy at depth (see
        test_k3_accuracy_pinned_blocking)."""
        kv = self._get_mm_kwargs("kv_a_proj_with_mqa", self.active_seq_len_local)["compute_kernel_config"]
        descriptor = self._compute_descriptor(kv)
        descriptor.math_fidelity = max(ttnn.MathFidelity.HiFi2, kv.math_fidelity, key=lambda m: m.value)
        return descriptor

    def _qkv_a_latent_tp_rows(self, hidden_states: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """[q_a | kv_a] projection + TP reduce-scatter over rows (_qkv_a_rows), as one call that writes the two parts
        apart: this TP rank's q_a and kv_a rows, un-normalized. The indexer scores its own TP rank's query rows
        straight from the normalized local rows (no all-gather + mesh_partition before it); the full q_a rows are
        gathered for _q_stem only after the indexer is issued, while the device runs it. A layer fed another layer's
        top-k (ReuseIndexer, which never reads qr) builds qr exactly as the layer that computed them."""
        rows = self.active_seq_len_local // self.tp_factor
        assert (
            self.active_seq_len_local % self.tp_factor == 0 and rows % ttnn.TILE_SIZE == 0
        ), f"qkv_a row reduce-scatter needs tile-aligned TP rows: {self.active_seq_len_local} local rows over TP={self.tp_factor}"
        assert (
            hidden_states.shape[2] == self.active_seq_len_local
        ), f"qkv_a row path needs {self.active_seq_len_local} local rows, got {hidden_states.shape[2]}"
        q_rows, kv_rows = ttnn.experimental.matmul_reduce_scatter_prefill_split(
            hidden_states,
            self.qkv_a_proj_weight,
            self.q_lora_rank,
            cluster_axis=self.tp_axis,
            scatter_dim=-2,
            topology=self.tp_ccl_topology,
            num_links=self.ccl_num_links,
            compute_kernel_config=self._qkv_a_rows_compute_config,
            # The norm reads the q_a rows right away; the KV stem's TP gather streams the kv_a rows from DRAM.
            memory_config=l1_if_fits((rows, self.q_lora_rank), 2, self._Q_A_NORM_L1_MAX_BYTES),
            split_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return q_rows, kv_rows

    def _gather_tp_rows(self, qr_local: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        """All-gather the TP ranks' normalized q_a rows: the same qr _q_a_latent returns, in the persistent (borrowed)
        gather buffer."""
        assert (
            seq_len_local == self.active_seq_len_local
        ), f"TP gather was preallocated for {self.active_seq_len_local} local tokens, got {seq_len_local}"
        return ttnn.experimental.high_bw_all_gather(
            qr_local,
            dim=2,
            output_tensor=self._q_a_latent_gather_output,
            cluster_axis=self.tp_axis,
            num_links=self.ccl_num_links,
            **self._tp_gather_semaphores,
        )

    def _is_q_gather_buffer(self, qr: ttnn.Tensor) -> bool:
        """True when qr is the persistent q_a gather buffer, shared across layers: borrowed, never deallocated."""
        gather = self._q_a_latent_gather_output
        # Addresses are per buffer type: an L1 tensor can share the DRAM gather buffer's numeric address.
        return (
            gather is not None
            and qr.memory_config().buffer_type == gather.memory_config().buffer_type
            and qr.buffer_address() == gather.buffer_address()
        )

    def _tp_all_reduce(self, x: ttnn.Tensor, gather_output: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        x = ttnn.experimental.reduce_scatter_minimal_async(
            x,
            persistent_output_buffers=None,
            dim=3,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
            num_links=self.ccl_num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.tp_ccl_topology,
            cluster_axis=self.tp_axis,
            num_workers_per_link=8,
        )
        return self._tp_all_gather(x, gather_output, seq_len_local)

    def _tp_all_gather(self, x: ttnn.Tensor, gather_output: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        assert (
            seq_len_local == self.active_seq_len_local
        ), f"TP gather was preallocated for {self.active_seq_len_local} local tokens, got {seq_len_local}"
        return ttnn.experimental.high_bw_all_gather(
            x,
            dim=3,
            output_tensor=gather_output,
            cluster_axis=self.tp_axis,
            num_links=self.ccl_num_links,
            **self._tp_gather_semaphores,
        )

    def _q_a_latent_distnorm(self, x: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        """Distributed RMSNorm of this chip's q_a slice, then TP all-gather; returns the persistent gather buffer."""
        semaphores, stats = self.tt_ccl.get_fused_rmsnorm_resources(
            x, self._q_a_norm_weight_tp, self.tp_axis, self.ccl_num_links, memo=self._q_a_norm_resources_memo
        )
        normed = ttnn.experimental.dit_fused_distributed_rmsnorm(
            x,
            self.tp_axis,
            self.mesh_device,
            semaphores,
            topology=self.tp_ccl_topology,
            epsilon=self.config.rms_norm_eps,
            weight=self._q_a_norm_weight_tp,
            persistent_output_buffer=stats,
            num_preferred_links=self.ccl_num_links,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(x)
        out = self._tp_all_gather(normed, self._q_a_latent_gather_output, seq_len_local)
        ttnn.deallocate(normed)
        return out

    # Up to this many bytes of q_a rows per chip, the reduce-scatter writes them to L1 for the norm.
    _Q_A_NORM_L1_MAX_BYTES = 4 << 20
    # Up to this many bytes of o_proj input (heads concatenated) per chip, it sits in L1 (sized as bf16).
    _O_PROJ_INPUT_L1_MAX_BYTES = 8 << 20
    # Largest sparse_sdpa output (per chip) written to L1 (K3.1 warm: 15 MiB).
    _SDPA_OUT_L1_MAX_BYTES = 16 << 20
    # Largest sequence-sharded q (per chip) RoPE writes to L1 for sparse_sdpa (K3.1's 160-row case: 16.9 MiB).
    _Q_L1_MAX_BYTES = 18 << 20

    def _q_a_norm_rows(self, qr: ttnn.Tensor) -> ttnn.Tensor:
        """_q_a_norm of this TP rank's q_a rows, into DRAM (the TP gather streams from DRAM). The interleaved program
        runs one core per row tile (5 for GLM-5.3's 160 local rows, about 30 us); the sharded program over the same
        interleaved tensors splits the width as well (40 cores, about 6 us)."""
        return ttnn.rms_norm(
            qr,
            weight=self.q_a_layernorm_weight,
            epsilon=self.config.rms_norm_eps,
            program_config=self._block_norm_config(qr.shape),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.default_compute_kernel_config,
        )

    def _block_norm_config(self, shape, cores=None) -> "ttnn.LayerNormShardedMultiCoreProgramConfig | None":
        """cores: the cores to keep the program on, every worker core by default. The program's blocks start at the
        grid's origin, so None (no block config) unless cores are one rectangle there."""
        if cores is None:
            grid = self.mesh_device.compute_with_storage_grid_size()
        else:
            ranges = cores.ranges()
            if len(ranges) != 1 or (ranges[0].start.x, ranges[0].start.y) != (0, 0):
                return None
            grid = ttnn.CoreCoord(ranges[0].end.x + 1, ranges[0].end.y + 1)
        cache = self.__dict__.setdefault("_block_norm_config_cache", {})
        key = (tuple(shape), grid.x, grid.y)
        if key not in cache:
            cache[key] = block_norm_program_config(shape, grid)
        return cache[key]

    def _q_a_norm(self, qr: ttnn.Tensor, norm_memory_config: ttnn.MemoryConfig) -> ttnn.Tensor:
        return ttnn.rms_norm(
            qr,
            weight=self.q_a_layernorm_weight,
            epsilon=self.config.rms_norm_eps,
            memory_config=norm_memory_config,
            compute_kernel_config=self.default_compute_kernel_config,
        )

    def _concat_qkv_a_weight(self) -> ttnn.Tensor:
        # Both parts are whole tiles wide, so the bf8 round trip keeps every shared-exponent block intact.
        q, kv = self.q_a_proj_weight, self.kv_a_proj_with_mqa_weight
        parts = [ttnn.typecast(q, ttnn.bfloat16), ttnn.typecast(kv, ttnn.bfloat16)]
        if self._qkv_a_pad:
            parts.append(
                ttnn.from_torch(
                    torch.zeros(q.shape[-2], self._qkv_a_pad),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                )
            )
        merged = ttnn.concat(parts, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in parts:
            ttnn.deallocate(t)
        weight = ttnn.typecast(merged, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(merged)
        return weight

    def _qkv_a_latent(
        self, hidden_states: ttnn.Tensor, seq_len_local: int, norm_memory_config: ttnn.MemoryConfig
    ) -> tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor]]:
        """Merged _q_a_latent + the kv_a projection: returns (qr, (kv_nope, kv_rope))."""
        x = ttnn.linear(
            hidden_states,
            self.qkv_a_proj_weight,
            compute_kernel_config=self.default_compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x = self._tp_all_reduce(x, self._qkv_a_gather_output, seq_len_local)
        nope_start = self.q_lora_rank
        rope_start = nope_start + self.kv_lora_rank
        rope_end = rope_start + self.qk_rope_head_dim
        qr = ttnn.slice(x, [0, 0, 0, 0], [1, 1, seq_len_local, nope_start])
        kv_nope = ttnn.slice(x, [0, 0, 0, nope_start], [1, 1, seq_len_local, rope_start])
        kv_rope = ttnn.slice(x, [0, 0, 0, rope_start], [1, 1, seq_len_local, rope_end])
        qr_normed = self._q_a_norm(qr, norm_memory_config)
        ttnn.deallocate(qr)
        return qr_normed, (kv_nope, kv_rope)

    def _q_stem(
        self,
        qr: ttnn.Tensor,
        rope_tensors: dict,
        kv_actual_isl: Optional[int],
        seq_len_local: int,
        metadata: Optional[ttnn.Tensor] = None,
        qr_borrowed: bool = False,
        before_all_to_all: Optional[Callable[[], dict]] = None,
        before_rope: Optional[Callable[[], ttnn.CoreRangeSet]] = None,
    ) -> ttnn.Tensor:
        """Absorbed-Q stem from the q_a latent: q_b_proj, then _q_heads. Consumes qr (the indexer, if any, has
        already read it by this point) unless it is borrowed: the persistent q_a gather buffer, which must stay
        allocated."""
        if self._llama4_beta is not None:
            # Mistral's per-position query temperature, applied to the normed q_a latent rather than to
            # Q: every step from here to Q (q_b_proj, head split, wkv_b1, RoPE) is linear or a per-row
            # rotation, so s * f(qr) == f(s * qr), and the latent is [S, 1024] in L1 against Q's
            # [8, S, 320] in DRAM. 8.2 us vs 27.1 at 8x4, and a 2.5x smaller scale buffer.
            scaled = ttnn.multiply(
                qr, self._llama4_scale(kv_actual_isl, seq_len_local, metadata), memory_config=qr.memory_config()
            )
            if not qr_borrowed:
                ttnn.deallocate(qr)
            qr, qr_borrowed = scaled, False
        q_slot = self._reserve_attention_l1(seq_len_local) if self._early_q_reshard else None
        tt_q = ttnn.linear(
            qr,
            self.q_b_proj_weight,
            **self._get_mm_kwargs("q_b_proj", seq_len_local),
        )
        if not qr_borrowed:
            ttnn.deallocate(qr)
        return self._q_heads(
            tt_q,
            rope_tensors,
            kv_actual_isl,
            seq_len_local,
            metadata,
            q_slot,
            before_all_to_all=before_all_to_all,
            before_rope=before_rope,
        )

    def _q_direct(self, hidden_states: ttnn.Tensor) -> ttnn.Tensor:
        """Direct Q (q_lora_rank None): q_proj + TP reduce-scatter over the head columns in one op. hidden_states and
        q_proj are K-sharded over TP, so each rank's partial product is summed and rank j keeps the columns of its
        own heads: [1, 1, S/sp, H/tp * qk_head_dim], what q_b_proj returns on the q_lora path."""
        return ttnn.experimental.matmul_reduce_scatter_prefill(
            hidden_states,
            self.q_proj_weight,
            cluster_axis=self.tp_axis,
            scatter_dim=-1,
            topology=self.tp_ccl_topology,
            num_links=self.ccl_num_links,
        )

    def _ssmax_scale(
        self, tt_q: ttnn.Tensor, kv_actual_isl: Optional[int], seq_len_local: int, metadata
    ) -> ttnn.Tensor:
        """SSMax (HF MistralLarge4TextSoftmaxScaling): every query row of head h at position pos times
        ``scale_h * ln(pos + 1) + bias_h``. Consumes tt_q, the projected rows [1, 1, S/sp, H/tp * qk_head_dim].

        Applied here, before the head split, although HF scales the assembled query after RoPE: the factor is one
        scalar per (head, position), wkv_b1 is linear per head and RoPE rotates within a head's row, so it commutes
        with both, and these rows are the narrowest form of Q (and the one the sparse stem also starts from).

        Two ops. The chunk's position terms [S/sp, 2] = [ln(pos + 1), 1] are the same for every layer
        (_llama4_scale: one buffer per chunk, or the trace's metadata buffer); this layer's weight [2, H/tp * qk]
        holds each column's head scale and bias, so their matmul is the multiplier for every (row, column). HiFi4
        with an fp32 accumulator, so the sum is formed before the result is rounded to bf16; HF's bf16 arithmetic
        rounds the product and then the sum. The two differ where a head's factor nearly cancels (a negative
        scale at ln(pos + 1) near bias / -scale): there HF's bf16 result is itself far from the exact sum.
        """
        multiplier = ttnn.matmul(
            self._llama4_scale(kv_actual_isl, seq_len_local, metadata),
            self.ssmax_weight,
            compute_kernel_config=self._ssmax_compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        scaled = ttnn.multiply(tt_q, multiplier, memory_config=tt_q.memory_config())
        ttnn.deallocate(multiplier)
        ttnn.deallocate(tt_q)
        return scaled

    def _q_heads(
        self,
        tt_q: ttnn.Tensor,
        rope_tensors: dict,
        kv_actual_isl: Optional[int],
        seq_len_local: int,
        metadata: Optional[ttnn.Tensor] = None,
        q_slot: Optional[ttnn.Tensor] = None,
        before_all_to_all: Optional[Callable[[], dict]] = None,
        before_rope: Optional[Callable[[], ttnn.CoreRangeSet]] = None,
    ) -> ttnn.Tensor:
        """The Q stem from the projected rows [1, 1, S/sp, H/tp * qk_head_dim] (q_b_proj's output, or _q_direct's):
        heads → split → wkv_b1(nope) → RoPE(rope) → query assembly. Consumes tt_q. q_slot: q's L1, reserved before
        the projection (_reserve_attention_l1) on the early-reshard path, else None."""
        num_heads_local = self.num_heads // self.tp_factor
        if self._early_q_reshard:
            return self._q_stem_seq_sharded(
                tt_q,
                rope_tensors,
                kv_actual_isl,
                seq_len_local,
                metadata,
                q_slot,
                before_all_to_all=before_all_to_all,
                before_rope=before_rope,
            )
        assert before_all_to_all is None and before_rope is None, "the Q stem runs beside only with the early reshard"

        # The Q stem uses interleaved head creation. Write the two channel regions directly.
        tt_q_nope, tt_q_rope = ttnn.experimental.nlp_create_q_heads_split(
            tt_q,
            num_heads=num_heads_local,
            split_head_dim=self.qk_nope_head_dim,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(tt_q)

        tt_q_nope = ttnn.linear(
            tt_q_nope,
            self.wkv_b1_weight,
            **self._get_mm_kwargs("wkv_b1", seq_len_local),
        )

        if self._use_indexed_rope:
            # The indexed RoPE writer copies the absorbed channels into the same output.
            tt_q = self._apply_rope_padded(
                tt_q_rope, rope_tensors, kv_actual_isl, metadata=metadata, concat_prefix=tt_q_nope
            )
        else:
            rotated_q_rope = self._apply_rope(tt_q_rope, rope_tensors, kv_actual_isl, metadata=metadata)
            tt_q = ttnn.concat([tt_q_nope, rotated_q_rope], dim=-1)
            if rotated_q_rope is not tt_q_rope:
                ttnn.deallocate(rotated_q_rope)
        ttnn.deallocate(tt_q_nope)
        ttnn.deallocate(tt_q_rope)
        return tt_q

    def _attention_l1_shapes(self, seq_len_local: int):
        """Per-chip shapes of the sequence-sharded q and of sparse_sdpa's output, each None when it goes to DRAM.
        q in L1: sparse_sdpa reads it one (head, token) row at a time, and from DRAM those reads stall its start (up
        to K3.1's 160-row case, measured; above _Q_L1_MAX_BYTES it stays in DRAM). The output goes to L1 when it fits
        (_SDPA_OUT_L1_MAX_BYTES)."""
        rows = seq_len_local // self.tp_factor
        q_shape = [1, self.num_heads, rows, self.kv_lora_rank + self.qk_rope_head_dim]
        out_shape = [1, self.num_heads, rows, self.kv_lora_rank]
        return (
            q_shape if math.prod(q_shape) * 2 <= self._Q_L1_MAX_BYTES else None,
            out_shape if math.prod(out_shape) * 2 <= self._SDPA_OUT_L1_MAX_BYTES else None,
        )

    def _reserve_attention_l1(self, seq_len_local: int) -> Optional[ttnn.Tensor]:
        """Reserve the L1 of q and sparse_sdpa's output before the q stem; returns q's slot.

        L1 is allocated top down. Built in place, q lands below the live RoPE prefix it is made from, and the output
        below that once the prefix is freed: sparse_sdpa's circular buffers, which only use L1 below the lowest tensor,
        lose the stem's whole working set. Reserved first, q and the output sit at the top; RoPE and sparse_sdpa take
        their slots back when these are freed right before each runs. The output's slot is kept in
        self._sdpa_out_slot until _sparse_mla (a forward that raised before then leaves it to the next forward)."""
        self._release_sdpa_out_slot()
        q_shape, out_shape = self._attention_l1_shapes(seq_len_local)

        def slot(shape):
            if shape is None:
                return None
            return ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, ttnn.L1_MEMORY_CONFIG
            )

        q_slot = slot(q_shape)
        self._sdpa_out_slot = slot(out_shape)
        return q_slot

    def _release_sdpa_out_slot(self):
        if self._sdpa_out_slot is not None:
            ttnn.deallocate(self._sdpa_out_slot)
            self._sdpa_out_slot = None

    @property
    def _early_q_reshard(self) -> bool:
        """Resharding sparse layers move q to sequence sharding before the wkv_b1 absorption, while it is
        qk_nope + qk_rope wide instead of 576; RoPE writes it row-major for sparse_sdpa. Needs wkv_b1 replicated."""
        return ttMLA.replicates_wkv_b1(self.config, self.tp_factor, self._has_indexer)

    def _q_stem_seq_sharded(
        self,
        tt_q,
        rope_tensors,
        kv_actual_isl,
        seq_len_local,
        metadata,
        q_slot,
        before_all_to_all=None,
        before_rope=None,
    ):
        """_q_stem after q_b_proj, for _early_q_reshard: one all-to-all heads -> sequence on the projected rows, the
        head split over all heads, wkv_b1 over all heads on this chip's 1/tp of the rows, then RoPE with the
        prefix, row-major (into L1 when it fits). Returns [1, H, S/(sp*tp), 576]. The all-to-all, head split and
        wkv_b1 are one all_to_all_matmul call on layers that use it (uses_all_to_all_matmul)."""
        if self._use_a2amm:
            args = self._a2amm_q_stem_args if before_all_to_all is None else before_all_to_all()
            prefix, rope_seq = ttnn.experimental.all_to_all_matmul(tt_q, self.wkv_b1_weight, **args)
            self._free_after_join(tt_q)
        else:
            assert (
                before_all_to_all is None and before_rope is None
            ), "the Q stem runs beside only with all_to_all_matmul"
            # [1, 1, S/sp, H/tp*qk] -> [1, 1, S/(sp*tp), H*qk]: each TP rank's head columns are contiguous, so the
            # concatenation is in global head order.
            q_seq = ttnn.experimental.all_to_all_async_generic(
                tt_q,
                in_dim=3,
                out_dim=2,
                num_links=self.ccl_num_links,
                # It and its head split live for one op each: L1 when small (GLM-5.3 640 rows: 5.2 MB).
                memory_config=(q_stem_mem := l1_if_fits(tt_q.shape, 2, 16 << 20)),
                cluster_axis=self.tp_axis,
            )
            ttnn.deallocate(tt_q)
            nope_seq, rope_seq = ttnn.experimental.nlp_create_q_heads_split(
                q_seq,
                num_heads=self.num_heads,
                split_head_dim=self.qk_nope_head_dim,
                memory_config=q_stem_mem,
            )
            ttnn.deallocate(q_seq)
            # wkv_b1 holds every head here (replicate_wkv_b1).
            prefix = ttnn.linear(nope_seq, self.wkv_b1_weight, **self._early_q_wkv_b1_kwargs(seq_len_local))
            ttnn.deallocate(nope_seq)
        if self._use_nope:
            # Identity rotation: the scalar start 0 indexes the one-slab table on every chunk, so no metadata.
            rope_kwargs = dict(
                rope_tensors=self._identity_rope_tensors,
                kv_actual_isl=0,
                metadata=None,
                compute_kernel_config=self.default_compute_kernel_config,  # HiFi2: identity is exact (LoFi is not)
            )
        else:
            rope_kwargs = dict(rope_tensors=rope_tensors, kv_actual_isl=kv_actual_isl, metadata=metadata)
        q_shape, _ = self._attention_l1_shapes(seq_len_local)
        assert q_shape is None or q_shape == [
            1,
            rope_seq.shape[1],
            rope_seq.shape[2],
            prefix.shape[-1] + rope_seq.shape[-1],
        ]
        q_memory_config = ttnn.L1_MEMORY_CONFIG if q_shape is not None else ttnn.DRAM_MEMORY_CONFIG
        # Before q's slot is freed, so the KV stem's tensors cannot take it.
        rope_sub_core_grids = before_rope() if before_rope is not None else None
        if q_slot is not None:
            ttnn.deallocate(q_slot)  # RoPE writes q into it (see _reserve_attention_l1)
        tt_q = self._apply_rope_padded(
            rope_seq,
            concat_prefix=prefix,
            seq_subshard_axis=self.tp_axis,
            row_major_output=True,
            memory_config=q_memory_config,
            sub_core_grids=rope_sub_core_grids,
            **rope_kwargs,
        )
        self._free_after_join(prefix, rope_seq)
        return tt_q

    def _free_after_join(self, *tensors: ttnn.Tensor) -> None:
        """Frees tensors a program just enqueued still reads. While the beside manager is loaded the other
        sub-device's programs run at the same time and could be given their memory, so the frees wait for the join
        before attention (_beside_prefetch) or, in an indexer layer, the switch to the top-k's manager
        (_sub_device_manager)."""
        if self._beside_manager is None:
            for tensor in tensors:
                ttnn.deallocate(tensor)
        else:
            self._beside_frees.extend(tensors)

    def _free_beside_frees(self) -> None:
        """Frees the tensors _free_after_join deferred."""
        frees, self._beside_frees = self._beside_frees, []
        for tensor in frees:
            ttnn.deallocate(tensor)

    def _llama4_scale(self, kv_actual_isl: Optional[int], seq_len_local: int, metadata) -> ttnn.Tensor:
        """Per-position query temperature for this chunk, shaped like tt_q, SP-sharded.

        For an SSMax model the tensor holds that chunk's position terms instead, [1, 1, S/sp, 2] =
        [ln(pos + 1), 1] (rope.ssmax_position_terms_host; _ssmax_scale combines them with the layer's weight).
        They are layer-invariant too, so everything below about the two paths and the shared cache holds for
        them, with 2 columns in place of q_lora_rank.

        Metadata/traced path reads ChunkMetadata.llama4_scale -- a captured graph can only read device
        memory, and write_chunk_metadata refreshes it alongside the scalars. Building a host tensor
        there would bake one chunk's offset into the capture. The host-scalar path builds it fresh and
        caches on (start, seq_len_local) in a dict shared by all layers, since the same offsets recur
        on every layer.

        The geometry is re-derived from this object's own axes rather than through
        rope._llama4_scale_geometry: that helper reads mesh_device.shape[1 - sp_axis] where this reads
        self.tp_factor, which are the same value on a 2-D mesh but reached from different state. Keep
        the two in step by hand -- a divergence shows up only as a copy/shape failure at runtime.

        NOTE ON RESIDENCY: the cache holds one [1, 1, chunk, q_lora_rank] bf16 tensor per distinct
        offset -- 1.31 MB per entry at 8x4 at the production chunk (3.28 MB before the scale moved from Q onto the
        q_a latent; the figures below were measured at that size), freed only with the model. Growth is linear in
        context depth, since an offset is visited once per request and never repeats.
        TtPrefillTransformer builds ONE dict and threads it down, so the layers pay that once. Measured
        at 102,400 tokens (20 offsets, L36 chunked): 20 tensors / 0.07 GB per device against 700 /
        2.30 GB per-layer, i.e. 2.23 GB per device off allocated DRAM. 700 and not 720 because chunked
        prefill builds the last layer kv_only and it never reaches _q_stem. Extrapolated, 1,048,576
        (MAX_POSITION_EMBEDDINGS, 204 offsets) is 0.67 GB shared against 23.4 GB, which left no room
        for weights and KV cache. Sharing is sound because every input to the tensor (offset, sp_factor,
        seq_len_local, heads_local, width, beta, orig_max) comes from the chunk, the config or the mesh;
        none varies by layer. The traced path never had the x36 problem: RotarySetup.make_llama4_scale_buffer
        allocates one buffer per runtime and all layers read that single ChunkMetadata.llama4_scale.
        It cannot fill it with rope.refresh_llama4_scale, which builds a host tensor -- a capture
        cannot -- so TtPrefillRuntime._prepare_llama4_scale_offsets pre-builds one buffer per
        chunk-aligned offset at compile() and device-to-device copies the right one in per chunk
        (#55126).

        A shared per-offset SET, not one buffer refreshed in place: an entry is never mutated, so "is
        another layer's enqueued multiply still reading this?" never arises. That is settled only for a
        device-to-device refresh (copy and replay both on cq 0) and open for a host write, which is why
        the sharing stops here.

        An LRU cap is NOT the answer: offsets never repeat within a request, so every chunk would
        miss and rebuild a 21 MB host tensor ([1, 1, chunk, 1024] fp32; 52 MB in the Q-shaped layout
        it was measured with), which measured 3x slower at long context.

        BUILDING THESE AT WARM-UP instead of lazily is the natural next step, and the transformer is
        already the owner that would do it. One entry costs 71.5 ms at 8x4 (11.3 ms host build +
        60.2 ms sharded from_torch, measured over 23 offsets), so the full set is 1.4 s at 102,400
        tokens and 14.6 s at 1,048,576. That is a relocation, not an addition: the same misses are
        paid today at one per chunk on whichever layer runs first. It buys fixed allocation addresses,
        which is what tracing the eager path and closing op2op gaps will need.

        Prebuild only covers the chunk-aligned offsets k * chunk_size_global, though. _q_stem asks
        only for tile alignment (see the assert in _chunked_attn), and a rotated mid-slab start -- a
        continued request resuming at the previous turn's real token count -- is a key no warm-up loop
        can enumerate. Those still miss lazily, so a prebuild pass caps the common case without
        bounding the cache. Computing the scale on device from the offset scalar, the other option
        raised in review, is the one that would.

        Full width rather than [1, 1, S, 1] + broadcast: a width-1 TILE_LAYOUT operand is tile-padded
        to 32, and relying on bcast to read only column 0 is not worth the risk.
        """
        if metadata is not None:
            buf = getattr(metadata, "llama4_scale", None)
            assert buf is not None, (
                "llama4 query scale on the metadata path needs ChunkMetadata.llama4_scale (allocate "
                "with RotarySetup.make_llama4_scale_buffer, refresh via write_chunk_metadata)"
            )
            return buf

        start = kv_actual_isl or 0
        key = (start, seq_len_local)
        cached = self._llama4_cache.get(key)
        if cached is not None:
            return cached

        if self._ssmax:
            scale = ssmax_position_terms_host(start, self.sp_factor, seq_len_local)
        else:
            scale = llama4_scale_host(
                start,
                self.sp_factor,
                seq_len_local,
                1,  # the q_a latent's shape; see rope._llama4_scale_geometry
                self.q_lora_rank,
                self._llama4_beta,
                self._llama4_orig_max,
            )
        shard_dims = [None, None]
        shard_dims[self.sp_axis] = 2
        tensor = ttnn.from_torch(
            scale.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=shard_dims
            ),
        )
        self._llama4_cache[key] = tensor
        return tensor

    def _kv_a_proj(self, hidden_states: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        # NOTE: input is ideally L1 for chunked, but hidden states memory config is set outside the module
        kv_mm_kwargs = self._get_mm_kwargs("kv_a_proj_with_mqa", seq_len_local)
        # high_bw_all_gather directly streams its source from DRAM. Kimi's 640-token
        # matmul tune otherwise returns L1, while the fixed-slab TP path is active.
        # Request DRAM from the producer instead of adding a forward-time conversion
        # or falling back to the legacy all-gather.
        if self.tp_factor > 1:
            kv_mm_kwargs["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
        return ttnn.linear(
            hidden_states,
            self.kv_a_proj_with_mqa_weight,
            **kv_mm_kwargs,
        )

    def _kv_stem(
        self,
        hidden_states: ttnn.Tensor,
        rope_tensors: dict,
        kv_actual_isl: Optional[int],
        seq_len_local: int,
        return_kv_intermediates: bool,
        kvpe_cache: MlaKvCache,
        metadata: Optional[ttnn.Tensor] = None,
        kv_a: Optional[tuple[ttnn.Tensor, ttnn.Tensor]] = None,
        kv_a_rows: Optional[ttnn.Tensor] = None,
        kv_gathered: Optional[ttnn.Tensor] = None,
        beside_attention: bool = False,
    ) -> tuple[ttnn.Tensor | tuple[ttnn.Tensor, ...], Optional[ttnn.Tensor], dict | None]:
        """Shared KV stem. kv_a is the already-reduced (kv_nope, kv_rope) from _qkv_a_latent, if merged; kv_a_rows is
        this TP rank's kv_a rows from _qkv_a_latent_tp_rows (_qkv_a_rows), gathered here unless kv_gathered is their
        _gather_kv_rows. beside_attention: from kv_gathered, on the dispatch sub-device of the loaded manager (see
        _stems_beside_attention).

        Returns packed cache values, or separate fields for fused sparse BF16/scaled-FP8
        cache writes. Sparse attention consumes the written cache; dense attention consumes packed values.
        """
        tt_kv = kv_a_rows
        if kv_a is None and kv_a_rows is None and kv_gathered is None:
            tt_kv = self._kv_a_proj(hidden_states, seq_len_local)
        kv_cores = self._dispatch_cores if beside_attention else None
        # Beside attention in DRAM: an L1 buffer is placed on every core, and one made while the all-to-all runs on the
        # attention cores is checked against no circular buffer of that program (only a program's enqueue checks).
        # A KV source also needs DRAM: its packed record is shared across layers.
        kv_mem = (
            ttnn.L1_MEMORY_CONFIG
            if self._has_indexer and not return_kv_intermediates and kv_cores is None and not self.is_kv_source
            else ttnn.DRAM_MEMORY_CONFIG
        )
        assert kv_cores is None or (
            kv_gathered is not None and not return_kv_intermediates
        ), "the KV stem runs beside attention only from gathered kv_a rows"
        if kv_a is not None:
            tt_kv_nope, tt_kv_rope = kv_a
            kv_intermediates = (
                {"tt_kv": ttnn.concat([tt_kv_nope, tt_kv_rope], dim=-1)} if return_kv_intermediates else None
            )
        # All reduce (skip for single-device TP)
        elif self.tp_factor > 1:
            tt_kv = kv_gathered if kv_gathered is not None else self._gather_kv_rows(tt_kv, seq_len_local)
            # Reduce the TP partials (or copy the gathered rows) directly into the two consumer tensors.
            tt_kv_nope, tt_kv_rope = ttnn.experimental.fast_reduce_nc_split(
                tt_kv,
                dim=1,
                split_output_width=self.kv_lora_rank,
                memory_config=kv_mem,
                compute_kernel_config=self.hifi4_fp32_compute_kernel_config,
                sub_core_grids=kv_cores,
            )
            # tt_kv aliases model-owned gather scratch; keep that buffer alive.
            kv_intermediates = (
                {"tt_kv": ttnn.concat([tt_kv_nope, tt_kv_rope], dim=-1)} if return_kv_intermediates else None
            )
        else:
            # TP=1 has no reduction producer into which to fuse the split.
            kv_intermediates = {"tt_kv": ttnn.clone(tt_kv)} if return_kv_intermediates else None
            tt_kv_nope = ttnn.slice(tt_kv, [0, 0, 0, 0], [1, 1, seq_len_local, self.kv_lora_rank])
            tt_kv_rope = ttnn.slice(
                tt_kv, [0, 0, 0, self.kv_lora_rank], [1, 1, seq_len_local, self.kv_lora_rank + self.qk_rope_head_dim]
            )
            ttnn.deallocate(tt_kv)

        norm_config = self._block_norm_config(tt_kv_nope.shape, kv_cores)
        assert kv_cores is None or norm_config is not None, "the KV norm's blocks must fit the dispatch cores"
        tt_kv_nope = ttnn.rms_norm(
            tt_kv_nope,
            weight=self.kv_a_layernorm_weight,
            epsilon=self.config.rms_norm_eps,
            # the scaled-FP8 cache write quantizes it straight from L1
            memory_config=l1_if_fits(tt_kv_nope.shape, 2, 4 << 20) if kv_mem == ttnn.L1_MEMORY_CONFIG else kv_mem,
            program_config=norm_config,
            compute_kernel_config=self.default_compute_kernel_config,
        )

        tt_kv_rope = self._apply_rope(
            tt_kv_rope, rope_tensors, kv_actual_isl, metadata=metadata, sub_core_grids=kv_cores
        )

        if return_kv_intermediates:
            # post-RMSNorm latent ([.., 512]) and post-RoPE k_pe ([.., 64]); clone before concat.
            kv_intermediates["tt_kv_nope"] = ttnn.clone(tt_kv_nope)
            kv_intermediates["tt_kv_rope"] = ttnn.clone(tt_kv_rope)

        if self._has_indexer and not return_kv_intermediates and not self.is_kv_source:
            # Keep separate fields alive until the cache writer packs them directly into storage. A KV source
            # packs them below instead: the packed record is what it writes and what its consumers write.
            if kvpe_cache.format in (MlaKvCacheFormat.BF16_RM, MlaKvCacheFormat.SCALED_FP8):
                return (tt_kv_nope, tt_kv_rope), None, None
        tt_kvpe = kvpe_cache.pack(tt_kv_nope, tt_kv_rope, intermediates=kv_intermediates)
        ttnn.deallocate(tt_kv_rope)
        if self._has_indexer:
            # Sparse attention reads latent V from the cache; only dense attention needs this standalone tensor.
            ttnn.deallocate(tt_kv_nope)
            tt_kv_nope = None

        return tt_kvpe, tt_kv_nope, kv_intermediates

    def _kv_stem_or_record(
        self,
        hidden_states,
        rope_tensors,
        kv_actual_isl,
        seq_len_local,
        return_kv_intermediates,
        kvpe_cache,
        *,
        metadata=None,
        kv_a=None,
        kv_record=None,
        **stem_kwargs,
    ):
        """This chunk's cache values: the KV record of the layer this one attends to, or this layer's own KV stem.
        A KV source's stem output is its packed record (_kv_stem), kept in last_kv_record for its consumers.
        Returns (values to write, the unpacked latent or None, kv_intermediates or None)."""
        if kv_record is not None:
            # The record is the source's packed row of the same cache format (the source's take_kv_record).
            assert kvpe_cache.format == self.sparse_kv_cache_format and (
                kv_record.dtype,
                kv_record.layout,
                kv_record.shape[-1],
            ) == (kvpe_cache.storage.dtype, kvpe_cache.storage.layout, kvpe_cache.storage.shape[-1]), (
                f"ttMLA layer {self.layer_idx}: KV record {kv_record.dtype} {kv_record.layout} {kv_record.shape} "
                f"does not match its {kvpe_cache.format} cache (layer built for {self.sparse_kv_cache_format})"
            )
            return kv_record, None, ({} if return_kv_intermediates else None)
        tt_kvpe, tt_kv_nope, kv_intermediates = self._kv_stem(
            hidden_states,
            rope_tensors,
            kv_actual_isl,
            seq_len_local,
            return_kv_intermediates,
            kvpe_cache,
            metadata=metadata,
            kv_a=kv_a,
            **stem_kwargs,
        )
        if self.is_kv_source:
            assert not isinstance(tt_kvpe, tuple), "a KV source's stem returns its packed record"
            self.last_kv_record = tt_kvpe
        return tt_kvpe, tt_kv_nope, kv_intermediates

    def take_kv_record(self) -> Optional[ttnn.Tensor]:
        """Hand this KV source's last chunk record (last_kv_record) to the caller, which then owns it; None when
        the last forward left none."""
        record, self.last_kv_record = self.last_kv_record, None
        return record

    def _gather_kv_rows(self, tt_kv: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        """The KV stem's all-gather over TP (into model-owned scratch): the TP ranks' kv_a rows (gathered on the row
        dim, the stem's sum is over one slab) or their kv_a partials. Consumes tt_kv."""
        assert seq_len_local == self.active_seq_len_local, (
            f"KV stem gather was preallocated for {self.active_seq_len_local} local tokens, " f"got {seq_len_local}"
        )
        gathered = ttnn.experimental.high_bw_all_gather(
            tt_kv,
            dim=2 if self._qkv_a_rows else 1,
            output_tensor=self._kv_stem_gather_output,
            cluster_axis=self.tp_axis,
            num_links=self.ccl_num_links,
            **self._tp_gather_semaphores,
        )
        ttnn.deallocate(tt_kv)
        return gathered

    def _apply_wkv_b2(self, t: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        return ttnn.linear(
            t,
            self.wkv_b2_weight,
            **self._get_mm_kwargs("wkv_b2", seq_len_local),
        )

    @staticmethod
    def _compute_descriptor(kernel_config) -> ttnn.ComputeConfigDescriptor:
        descriptor = ttnn.ComputeConfigDescriptor()
        descriptor.math_fidelity = kernel_config.math_fidelity
        descriptor.fp32_dest_acc_en = kernel_config.fp32_dest_acc_en
        descriptor.math_approx_mode = kernel_config.math_approx_mode
        return descriptor

    def _build_a2amm_args(self, site: str, mesh_device, core_grid: Optional[ttnn.CoreRangeSet] = None) -> dict:
        """The all_to_all_matmul arguments of a call site, built once with the layer for its chunk
        (active_seq_len_local rows per chip; the layer's other preallocated buffers fix it too): output placement, dtype
        and math follow the chain's matmul. The resources (the op's global semaphores, kept for the model's life and
        shared by every layer through TT_CCL) are made here from an input of the call's shape, as
        preallocate_fused_rmsnorm_resources does: made at construction they sit at the top of L1, while made on a first
        call mid-forward they land in whatever gap the live tensors leave, and a later program's circular buffers clash
        with them. core_grid: the cores its calls run on (every worker core by default)."""
        rows = self.active_seq_len_local
        if site == "q_stem":
            # q_b_proj's output; the untuned early-Q wkv_b1 carries no compute config (LoFi): the op takes HiFi2.
            cols = self.num_heads // self.tp_factor * (self.qk_nope_head_dim + self.qk_rope_head_dim)
            shape, layout = [1, 1, rows, cols], ttnn.TILE_LAYOUT
            weight, mm = self.wkv_b1_weight, self._early_q_wkv_b1_kwargs(rows)
            op_args = dict(qk_rope_head_dim=self.qk_rope_head_dim)
            call_only = dict(rope_memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            # sparse_sdpa's output, [1, H, rows / tp, kv_lora_rank] row-major
            shape, layout = [1, self.num_heads, rows // self.tp_factor, self.kv_lora_rank], ttnn.ROW_MAJOR_LAYOUT
            weight, mm = self.wkv_b2_weight, self._get_mm_kwargs("wkv_b2", rows)
            op_args = dict(in_dim=2, out_dim=1)
            # o_proj's input straight away, (1, 1, rows, H/tp * v_head_dim): placed as _o_proj_epilogue places it
            v_out_shape = (rows, self.num_heads // self.tp_factor * self.v_head_dim)
            mm = {**mm, "memory_config": l1_if_fits(v_out_shape, 2, self._O_PROJ_INPUT_L1_MAX_BYTES)}
            call_only = dict(concat_heads=True)
        op_args.update(
            cluster_axis=self.tp_axis,
            topology=self._a2amm_topology,
            num_links=self.ccl_num_links,
            memory_config=mm["memory_config"],
            compute_kernel_config=self._compute_descriptor(
                mm.get("compute_kernel_config", self.default_compute_kernel_config)
            ),
        )
        x = ttnn.empty(
            shape, dtype=ttnn.bfloat16, layout=layout, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        resources = self.tt_ccl.get_all_to_all_matmul_resources(
            (site, tuple(shape), tuple(weight.shape), None if core_grid is None else str(core_grid)),
            x,
            weight,
            core_grid=core_grid,
            **op_args,
        )
        ttnn.deallocate(x)
        return {**op_args, **call_only, "resources": resources}

    def _write_kvpe(self, kvpe_cache: MlaKvCache, tt_kvpe: ttnn.Tensor, cache_layer_idx: int) -> None:
        """DENSE single-shot cache fill: write this layer's whole kvpe slot (bf8/TILE, already in the
        cache's dtype/layout via MlaKvCache.pack). Chunked modes (dense + sparse) and sparse single-shot
        write through update_padded_kv_cache instead; only dense single-shot still uses this TILE-only
        fill_cache_for_user_ primitive.

        TODO: unify dense single-shot onto update_padded_kv_cache too (one write op model-wide, drop this
        helper). Blocked on the single-chip case: test_prefill_block_loop[mesh-1x1] runs dense single-shot
        on a (1,1) mesh, where fill_cache_for_user_ is mesh-agnostic but update_padded_kv_cache's SP
        cluster_axis / block-cyclic / tile-aligned-kv_actual_global path is not yet validated. Confirm
        update_padded handles 1x1 (and sp=1), then switch _dense_single_attn onto it too (the sparse path
        already folded its single-shot onto the block-cyclic update_padded write)."""
        declared_topology = kvpe_cache.storage.tensor_topology()
        ttnn.kv_cache.fill_cache_for_user_(kvpe_cache.storage, tt_kvpe, cache_layer_idx)
        kvpe_cache.storage.update_tensor_topology(declared_topology)

    def _update_kv_cache(
        self,
        cache: MlaKvCache,
        values: ttnn.Tensor | tuple[ttnn.Tensor, ...],
        *,
        cache_user_id: int,
        cache_layer_idx: int,
        kv_actual_isl: int,
        actual_end: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        tp_axis: Optional[int] = None,
        sub_core_grids: Optional[ttnn.CoreRangeSet] = None,
    ) -> None:
        """``actual_end`` (end of this chunk's real tokens) clamps the write to them, so a chunk padding
        past the cache end needs only its real tokens to fit. Omitted, the whole padded slab is written."""
        # TP-sharded writes used to be scalar-only: the reader derived its 1/tp source window from the
        # HOST kv_actual_global, which the metadata path leaves at 0. The reader now reads that value
        # on-device from metadata[1] -- the same tensor the writer reads -- so the two cannot disagree and
        # the combination is supported. The op still validates that the tensor is present.
        # Metadata (trace-safe) path: slot_idx (metadata[0]) + kv_actual_global (metadata[1]) read
        # on-device, each its own 1-element tensor. Scalar path passes host slot/kv_actual_global.
        rope = None
        if isinstance(values, tuple):
            values, rope = values
        if metadata is not None:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache.storage,
                values,
                metadata[0],  # slot_idx tensor
                metadata[1],  # kv_actual_global tensor
                layer_idx=cache_layer_idx,
                num_layers=self.layer_num,
                cluster_axis=self.sp_axis,
                valid_global=metadata[2],  # actual_end tensor
                tp_axis=tp_axis,
                rope=rope,
                sub_core_grids=sub_core_grids,
            )
        else:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache.storage,
                values,
                slot_idx=cache_user_id,
                layer_idx=cache_layer_idx,
                num_layers=self.layer_num,
                kv_actual_global=kv_actual_isl,
                cluster_axis=self.sp_axis,
                valid_global=actual_end,
                tp_axis=tp_axis,
                rope=rope,
                sub_core_grids=sub_core_grids,
            )

    def _setup_output_gate(self, mesh_device) -> None:
        """Fuse the output gate's TP all-gather into g_proj (all_gather_minimal_matmul_async, gathering K, sigmoid fused)
        when a tuned MLA_AGMM_CONFIG entry applies, a column beside its grid is free for the fabric muxes, and the
        fabric is 2D; else allocate the standalone gather's output. The fused gather shares its input buffer and
        semaphores with KDA and the dense FFN (tp_gather_resources)."""
        if self.tp_factor == 1:
            return
        cfg = None
        if self._is_blackhole:
            cfg = self._select_cfg(MLA_AGMM_CONFIG["g_proj"].get(self.active_seq_len_local), "g_proj")
        grid = mesh_device.compute_with_storage_grid_size()
        topology = ttnn.get_usable_topology(self.g_proj_weight, self.tp_ccl_topology, self.tp_axis)
        fuse = False
        if cfg is not None:
            mm = cfg["config"]
            matmul_grid = ttnn.CoreCoord(*mm["compute_with_storage_grid_size"])
            local_k_tiles = self.g_proj_weight.shape[-2] // self.tp_factor // ttnn.TILE_SIZE
            fuse = (
                matmul_grid.x < grid.x
                and ttnn.get_fabric_config(mesh_device).name.startswith("FABRIC_2D")
                and mm["K_block_size"] <= local_k_tiles
                # A Ring needs the K block to divide the local K shard (no tail block).
                and (topology == ttnn.Topology.Linear or local_k_tiles % mm["K_block_size"] == 0)
            )
        if not fuse:
            self._output_gate_gather_output = self.tt_ccl.get_mla_high_bw_all_gather_buffer(
                name="output_gate",
                shape=[1, 1, self.active_seq_len_local, self.hidden_size],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            return
        links = max(1, min(self.ccl_num_links, matmul_grid.y // 2))
        self._gate_agmm_kwargs = dict(
            tp_gather_resources(mesh_device, self.active_seq_len_local, self.hidden_size),
            config=ttnn.MinimalMatmulConfig(**{**mm, "compute_with_storage_grid_size": matmul_grid}),
            fused_activation=cfg["fused_activation"],
            compute_kernel_config=self._tuned_compute_kernel_config(cfg),
            memory_config=cfg["out_mem_config"],
            dtype=cfg["out_dtype"],
            topology=topology,
            cluster_axis=self.tp_axis,
            num_links=links,
            num_workers_per_link=-(-matmul_grid.y // links),
            num_buffers_per_channel=tp_gather_mux_buffers(mesh_device),
            force_transpose=False,
            use_mcast=True,
        )

    def _output_gate(self, hidden_states: ttnn.Tensor, seq_len_local: int) -> ttnn.Tensor:
        """Kimi-K3 gated MLA: sigmoid(g_proj(hidden_states)), head-sharded to match concat_heads.

        hidden_states is TP-fractured and g_proj is full-rank, so one collective is unavoidable.
        All-gathering the activation and N-sharding the weight beats K-sharding + reduce-scattering the
        12288-wide partial: less traffic, no wide intermediate, and g is complete per device so sigmoid
        can fuse into the matmul (measured ~292 us less collective at FABRIC_2D).
        """
        if self._gate_agmm_kwargs is not None:
            assert seq_len_local == self.active_seq_len_local, (
                f"output-gate gather was preallocated for {self.active_seq_len_local} local tokens, "
                f"got {seq_len_local}"
            )
            assert hidden_states.dtype == ttnn.bfloat16, f"the fused gate gathers BF16, got {hidden_states.dtype}"
            rows, width = seq_len_local, hidden_states.shape[-1]
            g = ttnn.experimental.all_gather_minimal_matmul_async(
                input_tensor=ttnn.reshape(hidden_states, (1, rows, width)),
                weight_tensor=self.g_proj_weight,
                **self._gate_agmm_kwargs,
            )[0]
            return ttnn.reshape(g, (1, 1, rows, g.shape[-1]))
        if self.tp_factor > 1:
            assert self._output_gate_gather_output is not None
            assert seq_len_local == self.active_seq_len_local, (
                f"output-gate gather was preallocated for {self.active_seq_len_local} local tokens, "
                f"got {seq_len_local}"
            )
            h = ttnn.experimental.high_bw_all_gather(
                hidden_states,
                dim=3,
                output_tensor=self._output_gate_gather_output,
                cluster_axis=self.tp_axis,
                num_links=self.ccl_num_links,
                **self._tp_gather_semaphores,
            )
        else:
            h = hidden_states
        g = ttnn.linear(
            h,
            self.g_proj_weight,
            **self._get_mm_kwargs("g_proj", seq_len_local),
        )
        # The TP gather aliases a construction-time persistent output buffer shared across serial MLA
        # instances/layers. Keep it allocated; deallocating the returned wrapper invalidates later users.
        # Fused only when a tuned config supplied fused_activation; otherwise a standalone sigmoid.
        # Keyed off the resolved config so the two paths can't silently drift into double-sigmoid.
        if not self._gate_sigmoid_fused(seq_len_local):
            g = ttnn.sigmoid(g, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return g

    def _gate_sigmoid_fused(self, seq_len_local: int) -> bool:
        """True when the tuned g_proj config already applies sigmoid via fused_activation. getattr, not
        attribute access: only the multicast program-config classes expose ``fused_activation``."""
        cfg = self._resolve_mm_cfg("g_proj", seq_len_local)
        if cfg is None:
            return False
        return getattr(cfg.get("program_config"), "fused_activation", None) is not None

    def _o_proj_epilogue(
        self, attn_out: ttnn.Tensor, seq_len_local: int, hidden_states: Optional[ttnn.Tensor] = None
    ) -> ttnn.Tensor:
        """Shared nlp_concat_heads -> (K3 gate) -> o_proj -> TP reduce-scatter epilogue. attn_out comes either per
        head or, from the converse all_to_all_matmul, with the heads already concatenated (no nlp_concat_heads).

        The gate multiply sits after nlp_concat_heads so g needs no head split, and cannot move before
        wkv_b2: it acts in v_head_dim space, and g*(attn @ W_b2) != (g*attn) @ W_b2.
        """
        # o_proj reads it right away (after K3's gate): L1 when small (GLM-5.3 640 rows, bf8: 2.6 MB; K3.1: 3.9 MB;
        # sized as bf16, an upper bound). Only for an o_proj with a fixed program: an auto-configured matmul runs an
        # L1 input on far fewer cores.
        o_proj_tuned = self.tp_factor > 1 or self._resolve_mm_cfg("o_proj", seq_len_local) is not None
        v_out_mem = (
            l1_if_fits(attn_out.shape, 2, self._O_PROJ_INPUT_L1_MAX_BYTES) if o_proj_tuned else ttnn.DRAM_MEMORY_CONFIG
        )
        if self._use_a2amm:
            assert (
                attn_out.shape[1] == 1
            ), f"the converse all_to_all_matmul concatenates the heads, got {attn_out.shape}"
            v_out = attn_out  # already concatenated, in v_out_mem (_build_a2amm_args places it so)
        else:
            v_out = ttnn.experimental.nlp_concat_heads(attn_out, memory_config=v_out_mem)
        if self._use_gate:
            assert hidden_states is not None, "gated MLA needs hidden_states to compute g_proj"
            g = self._output_gate(hidden_states, seq_len_local)
            gated = ttnn.multiply(v_out, g, memory_config=v_out_mem)
            ttnn.deallocate(v_out)
            ttnn.deallocate(g)
            v_out = gated
        if self.tp_factor > 1:
            # CCL ports in the last grid column: the matmul keeps every row (GLM-5.3: 10x10 = 100 cores instead of
            # 10x8 = 80, 12 -> 10 output tiles per core).
            return ttnn.experimental.matmul_reduce_scatter_prefill(
                v_out,
                self.o_proj_weight,
                cluster_axis=self.tp_axis,
                scatter_dim=-1,
                topology=self.tp_ccl_topology,
                num_links=self.ccl_num_links,
                use_column_major_ccl=True,
            )
        return ttnn.linear(
            v_out,
            self.o_proj_weight,
            **self._get_mm_kwargs("o_proj", seq_len_local),
        )

    # Expects activation in form of:
    # [1, batch_size == 1, seq_len // sp_factor, hidden_size // tp_factor]
    def forward(
        self,
        hidden_states: ttnn.Tensor,
        rope_tensors: dict,
        kvpe_cache: MlaKvCache,
        cache_layer_idx: int = 0,
        actual_start: Optional[int] = None,
        actual_end: Optional[int] = None,
        cache_user_id: int = 0,
        return_kv_intermediates: bool = False,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        indexer_indices: Optional[ttnn.Tensor] = None,
        return_indexer_indices: bool = False,
        metadata: Optional[ttnn.Tensor] = None,
        force_kv_only: bool = False,
        next_step: "PresendStep | str | None" = SAME_CHUNK_NEXT_LAYER,
        new_indices: Optional[bool] = None,
        attention: Optional[Callable] = None,
        kv_record: Optional[ttnn.Tensor] = None,
    ) -> "ttnn.Tensor | tuple[ttnn.Tensor, Optional[dict]]":
        # attention: an attention core to run instead of the one bound at construction (self._attention), with the
        # same keyword arguments: a model variant's own mode of this layer (GLM-5.4's loop pass 2,
        # TtGlm54LoopMLA.pass2_attention). None: the bound core.
        # next_step: the attention step after this one, whose prefix rows this step sends beside its attention when
        # that step is a dispatched (shared) one. SAME_CHUNK_NEXT_LAYER (one chunk per forward): the next layer's step
        # on this chunk. A packed forward passes its next step (PresendStep), or None for no pre-send.
        # new_indices: whether injected indices are new to the dispatch planner. A pipeline stage's first layer
        # receives new ones per forward; in a packed forward only its first step does (None: every call).
        # kv_record: this chunk's KV record of the layer this one attends to (kv_sharing.py), exactly when this layer
        # owns no KV. It is written into this layer's slot as it is and stays the caller's (not deallocated here).
        # A KV source (is_kv_source) leaves its own chunk's record in last_kv_record, replacing the previous one.
        #
        # Trace-safe metadata path: a 3-tuple of 1-element uint32 DRAM tensors (slot_id, actual_start,
        # actual_end) passed in from outside. When provided, the chunked-prefill ops (update_padded_kv_cache,
        # rotary_embedding_indexed, ring_mla) read their per-chunk scalars on-device from it instead of from
        # host actual_start/cache_user_id. Threaded through verbatim -- ttMLA never reads/reconstructs it.
        #
        # Chunked-prefill mode is fixed at construction: self.is_chunked drives buffer allocation in
        # __init__ and the rope variant, and forward honors that flag -- it does not infer the mode from
        # the arguments. actual_start is the chunk parameter, supplied iff chunked (EXCEPT the metadata
        # path, where the per-chunk scalars are read on-device and host actual_start may be None).
        assert metadata is not None or (actual_start is not None) == self.is_chunked, (
            f"actual_start ({'set' if actual_start is not None else 'None'}) does not match construction "
            f"(self.is_chunked={self.is_chunked}); pass actual_start iff built with is_chunked=True"
        )
        if kvpe_cache.geometry != self.kv_cache_geometry:
            raise ValueError(f"MLA configured for KV geometry {self.kv_cache_geometry}, got {kvpe_cache.geometry}")
        self._release_sdpa_out_slot()  # left by a forward that raised before sparse_sdpa
        assert (kv_record is None) == self._owns_kv, (
            f"ttMLA layer {self.layer_idx}: a KV record is passed exactly when the layer attends to another layer's "
            f"KV (owns_kv={self._owns_kv})"
        )
        self.last_kv_record = None

        if self.kv_only or force_kv_only:
            return self._forward_kv_only(
                hidden_states,
                rope_tensors,
                kvpe_cache,
                cache_layer_idx,
                kv_actual_isl=actual_start or 0,
                actual_end=actual_end,
                cache_user_id=cache_user_id,
                index_kv_cache=index_kv_cache,
                indexer_indices=indexer_indices,
                metadata=metadata,
                kv_record=kv_record,
            )

        seq_len_local = hidden_states.shape[2]
        kv_actual_isl = actual_start

        # Sparse always runs the block-cyclic path (indexed rope + kvpe cache read-back), which treats
        # single-shot as one full-seq chunk at offset 0. Coerce the None single-shot offset to 0 so the
        # indexed rope op, the cache write, and the indexer all get a concrete kv_actual_global.
        if self._has_indexer and kv_actual_isl is None:
            kv_actual_isl = 0

        if self._has_indexer:
            assert (
                kvpe_cache.format == self.sparse_kv_cache_format
            ), f"MLA configured for {self.sparse_kv_cache_format}, got {kvpe_cache.format} cache"

        # Preserve profiler region labels without duplicating them through Python logging.
        ttnn.tracy_message("`TT_SIGNPOST: MLA_START`")

        # q-norm output uses the tuned activation memory_config in every mode (dense and sparse);
        # the next op (q_b_proj) is the same matmul regardless of attention path.
        q_norm_mem_config = self._get_act_mem_config("q_b_proj", seq_len_local)
        # Compute the q_a latent once and share it: the DSA indexer reads it (or, on the row path, its TP rank's
        # rows) for its queries, then _q_stem consumes it for q_b_proj — so the sparse path does not recompute it.
        qr_rows = qr_local = kv_a_rows = None
        if self._direct_q:
            qr, kv_a = None, None  # no q latent: _q_direct projects hidden_states below
        elif self._merge_qkv_a:
            qr, kv_a = self._qkv_a_latent(hidden_states, seq_len_local, q_norm_mem_config)
        elif self._qkv_a_rows:
            (qr_rows, kv_a_rows), kv_a = self._qkv_a_latent_tp_rows(hidden_states), None
            qr = None  # gathered after the indexer
        else:
            qr, kv_a = self._q_a_latent(hidden_states, seq_len_local, q_norm_mem_config), None
        indexer_qr, indexer_qr_kwargs = qr, {}
        if self._ssmax and indexer_indices is None:
            # The indexer's SSMax reads the same per-chunk position terms as this layer's (_ssmax_scale).
            indexer_qr_kwargs["query_scale_terms"] = self._llama4_scale(kv_actual_isl, seq_len_local, metadata)
        if qr_rows is not None:
            # RMSNorm is per row, so each rank normalizes only its own rows: the indexer (if it runs) reads them, and the
            # same tensor is gathered for _q_stem afterwards instead of gathering raw rows and normalizing all of them.
            qr_local = self._q_a_norm_rows(qr_rows)
            ttnn.deallocate(qr_rows)
            if indexer_indices is None:
                indexer_qr, indexer_qr_kwargs = qr_local, {**indexer_qr_kwargs, "qr_tp_local": True}

        # DSA dispatch (v3.2 / GLM): the op graph is fixed by CONFIG — self._indexer and self._attention
        # are bound once at construction (sparsity × chunking), never by the runtime sequence length.
        # Host-scalar cache slot/start/length arguments are still rebound on each eager dispatch; a captured
        # device trace therefore remains specific to the values used during capture. (At seq_len <=
        # index_topk the indexer top-k simply selects all available causal keys, so sparse is numerically
        # equal to dense there.) The indexer's forward also writes its K-cache (a no-op on the dense
        # null-indexer), so no separate warm-up write is needed.
        # GLM-5.3 reuse: a shared layer receives a prior full layer's top-k indices and skips its own
        # indexer (its ReuseIndexer.forward would raise). Absent injection -> compute as usual.
        selection_state = None
        # New indices in the shared buffer drop the cached dispatch plan: this layer's indexer rewrites it, and a
        # pipeline stage's first layer receives it from the previous stage. (Sending the plan along with the indices
        # would let the next stage skip rebuilding it.)
        if self.tt_ccl.sparse_kv_dispatch_planner is not None and (
            indexer_indices is None or (self.layer_idx == self._first_layer_idx and new_indices is not False)
        ):
            self.tt_ccl.sparse_kv_dispatch_planner.invalidate()
        if indexer_indices is not None:
            indices = indexer_indices
        elif self._sparse_mla_overlap is not None:
            selection_state = self._indexer.score(
                hidden_states,
                indexer_qr,
                seq_len_local,
                start_pos=kv_actual_isl or 0,
                rope_tensors=rope_tensors,
                cache_user_id=cache_user_id,
                cache_layer_idx=cache_layer_idx,
                index_kv_cache=index_kv_cache,
                actual_end=actual_end,
                metadata=metadata,
                # Beside the gather two-level top-k costs more than single-level: only from the cutoff, where the
                # gather stops.
                two_level_from=self._full_layers_from,
                **indexer_qr_kwargs,
            )
            indices = None
        else:
            indices = self._indexer.forward(
                hidden_states,
                indexer_qr,
                seq_len_local,
                start_pos=kv_actual_isl or 0,
                rope_tensors=rope_tensors,
                cache_user_id=cache_user_id,
                cache_layer_idx=cache_layer_idx,
                index_kv_cache=index_kv_cache,
                actual_end=actual_end,
                metadata=metadata,
                **indexer_qr_kwargs,
            )

        if qr_local is not None:
            qr = self._gather_tp_rows(qr_local, seq_len_local)
            ttnn.deallocate(qr_local)
        beside = self._qkv_a_rows and self._stems_beside_attention(
            injected=indexer_indices is not None,
            own_attention=attention is None,
            metadata=metadata,
            overlapped=selection_state is not None,
            return_kv_intermediates=return_kv_intermediates,
            next_step=next_step,
            seq_len_local=seq_len_local,
        )
        # Planned before the manager load: a plan missing from the cache is built on every worker core. (An indexer
        # layer has no indices yet, and its attention reads the KV gather, not dispatched rows.)
        dispatch = (
            self._plan_dispatch(
                indices=indices,
                kvpe_cache=kvpe_cache,
                kv_actual_isl=kv_actual_isl,
                cache_layer_idx=cache_layer_idx,
                cache_user_id=cache_user_id,
                metadata=metadata,
                next_step=next_step,
            )
            if beside and selection_state is None
            else None
        )
        # (_beside_prefetch, which runs only with a pre-send, makes attention wait for this step's dispatch)
        assert (
            dispatch is None or dispatch.presend is not None
        ), "a shared layer's stems run beside only with a pre-send"
        # Before the manager load too: the gather uses the fabric, as the Q stem's all-to-all does beside it.
        kv_gathered = self._gather_kv_rows(kv_a_rows, seq_len_local) if beside else None
        kv_prefix = None  # (cache_batch_idx, populated_global) of the KV stem's cache write beside the Q stem
        with contextlib.ExitStack() as beside_stack:  # (cleared after attention, or here on an error)

            def kv_stem(**kwargs):
                return self._kv_stem_or_record(
                    hidden_states,
                    rope_tensors,
                    kv_actual_isl,
                    seq_len_local,
                    return_kv_intermediates,
                    kvpe_cache,
                    metadata=metadata,
                    kv_a=kv_a,
                    kv_record=kv_record,
                    **kwargs,
                )

            def load_beside():
                manager = beside_stack.enter_context(contextlib.ExitStack())
                manager.callback(self._free_beside_frees)  # (after the clear, or the switch to the top-k's manager)
                self._load_sub_device_manager(self._dispatch_prefetch_manager)
                self._beside_loaded = manager.enter_context(contextlib.ExitStack())
                self._beside_loaded.callback(self._clear_sub_device_manager)
                beside_stack.callback(setattr, self, "_beside_loaded", None)
                beside_stack.callback(setattr, self, "_beside_manager", None)
                self._beside_manager = manager
                return self._a2amm_q_stem_beside_args

            def kv_stem_beside():
                # The KV stem and the cache write on the dispatch sub-device, beside the all-to-all.
                nonlocal kv_prefix
                tt_kv_fields, _, _ = kv_stem(kv_gathered=kv_gathered, beside_attention=True)
                kv_prefix = self._prepare_sparse_kv_prefix(
                    tt_kvpe=tt_kv_fields,
                    kvpe_cache=kvpe_cache,
                    cache_user_id=cache_user_id,
                    cache_layer_idx=cache_layer_idx,
                    kv_actual_isl=kv_actual_isl,
                    seq_len_local=seq_len_local,
                    actual_end=actual_end,
                    metadata=metadata,
                )
                # The RoPE launches once they are done: its L1 output, made after them, could cover their circular
                # buffers, which only their enqueue checked.
                self._dispatch.join_dispatch(self.indexer_indices_shape()[2])
                return self._attention_cores

            if self._direct_q:
                q_slot = self._reserve_attention_l1(seq_len_local) if self._early_q_reshard else None
                tt_q = self._q_direct(hidden_states)
                if self._ssmax:
                    tt_q = self._ssmax_scale(tt_q, kv_actual_isl, seq_len_local, metadata)
                tt_q = self._q_heads(tt_q, rope_tensors, kv_actual_isl, seq_len_local, metadata, q_slot)
            else:
                tt_q = self._q_stem(
                    qr,
                    rope_tensors,
                    kv_actual_isl,
                    seq_len_local,
                    metadata=metadata,
                    qr_borrowed=self._is_q_gather_buffer(qr),
                    before_all_to_all=load_beside if beside else None,
                    before_rope=kv_stem_beside if beside else None,
                )
            if beside:  # the KV is in the cache
                tt_kvpe, tt_kv_nope, kv_intermediates = None, None, None
            else:
                tt_kvpe, tt_kv_nope, kv_intermediates = kv_stem(kv_a_rows=kv_a_rows)

            attention_kwargs = dict(
                tt_q=tt_q,
                tt_kvpe=tt_kvpe,
                tt_kv_nope=tt_kv_nope,
                indices=indices,
                kvpe_cache=kvpe_cache,
                cache_layer_idx=cache_layer_idx,
                cache_user_id=cache_user_id,
                seq_len_local=seq_len_local,
                kv_actual_isl=kv_actual_isl,
                actual_end=actual_end,
                metadata=metadata,
                injected=indexer_indices is not None,
                next_step=next_step,
                dispatch=dispatch,
                kvpe_borrowed=kv_record is not None or self.is_kv_source,
            )
            if selection_state is not None:
                attn_out, indices = self._sparse_chunked_attn_overlapped(
                    selection_state=selection_state,
                    kv_prefix=kv_prefix,
                    **attention_kwargs,
                )
            else:
                attn_out = (self._attention if attention is None else attention)(**attention_kwargs)

        out = self._o_proj_epilogue(attn_out, seq_len_local, hidden_states=hidden_states)
        ttnn.tracy_message("`TT_SIGNPOST: MLA_END`")
        # ``indices`` survives _sparse_mla (it deallocs only re-sharded copies), so it is safe to return
        # for a "full" layer to hand to downstream "shared" layers (GLM-5.3 reuse).
        if return_kv_intermediates and return_indexer_indices:
            return out, kv_intermediates, indices
        if return_kv_intermediates:
            return out, kv_intermediates
        if return_indexer_indices:
            return out, indices
        return out

    # Attention core variants, one bound to self._attention at construction (sparsity × chunking).
    # All four share the forward() call signature and ignore the kwargs they don't need (**_), so the
    # bound name can be invoked uniformly. Bodies are the former mode-ladder branches, unchanged.

    def _dense_single_attn(self, *, tt_q, tt_kvpe, tt_kv_nope, kvpe_cache, cache_layer_idx, seq_len_local, **_):
        # Single-shot prefill: materialize V before causal ring SDPA.
        self._write_kvpe(kvpe_cache, tt_kvpe, cache_layer_idx)
        tt_v_embedding = self._apply_wkv_b2(tt_kv_nope, seq_len_local)
        attn_out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            tt_q,
            tt_kvpe,
            tt_v_embedding,
            self.joint_q,
            self.joint_kv,
            self.joint_v,
            persistent_output_buffer_k=self.persistent_k_output_buffer,
            persistent_output_buffer_v=self.persistent_v_output_buffer,
            joint_strategy="rear",
            logical_n=seq_len_local * self.sp_factor,
            program_config=self._get_sdpa_program_config(seq_len_local),
            compute_kernel_config=self.default_compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=self.tt_ccl.ring_attention_ccl_semaphore_handles,
            num_links=self.ccl_num_links,
            cluster_axis=self.sp_axis,
            mesh_device=self.mesh_device,
            topology=self.sp_ccl_topology,
            ccl_core_grid_offset=self.tt_ccl.ring_attention_ccl_core_grid_offset,
            use_column_major_ccl=True,
            is_causal=True,
            scale=self.scale,
            is_balanced=self.is_balanced,
        )
        return attn_out

    def _cache_batch_idx(self, cache_user_id: int, cache_layer_idx: int) -> int:
        """Flat KVPE-cache slot for (user, layer). The cache batch dim is user-major: each user reserves
        self.layer_num contiguous slots, so the flat slot is cache_user_id * layer_num + cache_layer_idx.
        Shared by the dense (ring_mla) and sparse (sparse_sdpa) chunked paths."""
        assert cache_user_id < self.slot_num, f"cache_user_id {cache_user_id} >= slot_num {self.slot_num}"
        return cache_user_id * self.layer_num + cache_layer_idx

    def _dense_chunked_attn(
        self,
        *,
        tt_q,
        tt_kvpe,
        kvpe_cache,
        kv_actual_isl,
        cache_layer_idx,
        cache_user_id,
        seq_len_local,
        actual_end=None,
        metadata=None,
        **_,
    ):
        cache_batch_idx = self._cache_batch_idx(cache_user_id, cache_layer_idx)
        return self._chunked_attn(
            tt_q=tt_q,
            tt_kvpe=tt_kvpe,
            kvpe_cache=kvpe_cache,
            kv_actual_isl=kv_actual_isl,
            cache_batch_idx=cache_batch_idx,
            cache_layer_idx=cache_layer_idx,
            cache_user_id=cache_user_id,
            seq_len_local=seq_len_local,
            actual_end=actual_end,
            metadata=metadata,
        )

    def _sparse_chunked_attn(
        self,
        *,
        tt_q,
        tt_kvpe,
        indices,
        kvpe_cache,
        kv_actual_isl,
        cache_layer_idx,
        cache_user_id,
        seq_len_local,
        actual_end=None,
        metadata=None,
        injected=False,
        next_step=SAME_CHUNK_NEXT_LAYER,
        kvpe_borrowed=False,
        dispatch=None,
        **_,
    ):
        assert indices is not None, "sparse MLA forward requires indexer top-k indices"
        if injected and self._dispatch is not None:  # fed another layer's top-k: a shared layer
            return self._sparse_dispatched_attn(
                next_step=next_step,
                kvpe_borrowed=kvpe_borrowed,
                dispatch=dispatch,
                tt_q=tt_q,
                tt_kvpe=tt_kvpe,
                indices=indices,
                kvpe_cache=kvpe_cache,
                kv_actual_isl=kv_actual_isl,
                cache_layer_idx=cache_layer_idx,
                cache_user_id=cache_user_id,
                seq_len_local=seq_len_local,
                actual_end=actual_end,
                metadata=metadata,
            )
        cache_batch_idx, populated_global = self._prepare_sparse_kv_prefix(
            kvpe_borrowed=kvpe_borrowed,
            tt_kvpe=tt_kvpe,
            kvpe_cache=kvpe_cache,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            kv_actual_isl=kv_actual_isl,
            seq_len_local=seq_len_local,
            actual_end=actual_end,
            metadata=metadata,
        )
        kvpe_dev = self._gather_kvpe_prefix(
            kvpe_cache,
            cache_batch_idx,
            populated_global,
            block_cyclic_chunk_local=seq_len_local,
            metadata=metadata,
        )
        return self._finish_sparse_chunked_attn(
            tt_q=tt_q,
            kvpe_dev=kvpe_dev,
            indices=indices,
            kvpe_cache=kvpe_cache,
            seq_len_local=seq_len_local,
        )

    def _plan_dispatch(
        self, *, indices, kvpe_cache, kv_actual_isl, cache_layer_idx, cache_user_id, metadata, next_step
    ) -> "DispatchStep":
        """The plans of a dispatched step and of its pre-send (each built on device on a cache miss), on the host
        before the step's KV is written: they read only the indices and the chunk start."""
        # The plan takes this chip's query rows as they are; injected indices covering more rows would overflow the
        # compact buffer sized from them.
        expected_shape = self.indexer_indices_shape()
        if tuple(indices.shape) != expected_shape:
            raise ValueError(
                f"dispatched attention needs this chip's top-k {expected_shape}, got {tuple(indices.shape)}"
            )
        plan = self._sparse_dispatch_plan(indices, kv_actual_isl, metadata)
        # If the previous attention step sent this step's prefix beside its attention, for these same indices (the
        # same cached plan), send only the rest into that buffer; otherwise send every needed row.
        entry = self._dispatch.prefetched.pop(self.layer_idx, None)
        prefetched = entry is not None and entry[0] is plan
        parity = entry[1] if prefetched else self._dispatch_buffer_parity[self.layer_idx]
        presend = self._presend(
            next_step,
            own_indices=indices,
            own_parity=parity,
            kvpe_cache=kvpe_cache,
            cache_batch_idx=self._cache_batch_idx(cache_user_id, cache_layer_idx),
            cache_layer_idx=cache_layer_idx,
            cache_user_id=cache_user_id,
            kv_actual_isl=kv_actual_isl,
            metadata=metadata,
        )
        part = SparseKvDispatchPart.REST if prefetched else SparseKvDispatchPart.ALL
        # Made on first use; here, not between a sub-device manager's load and clear, where it could land on the
        # circular buffers of a program running on the other sub-device.
        self._dispatch_buffer(parity)
        return DispatchStep(plan=plan, parity=parity, part=part, presend=presend)

    def _sparse_dispatched_attn(
        self,
        *,
        tt_q,
        tt_kvpe,
        indices,
        kvpe_cache,
        kv_actual_isl,
        cache_layer_idx,
        cache_user_id,
        seq_len_local,
        actual_end=None,
        metadata=None,
        next_step=SAME_CHUNK_NEXT_LAYER,
        dispatch=None,
        kvpe_borrowed=False,
    ):
        """Sparse attention over only the KV rows `indices` reference, sent by their owners into a compact buffer.
        Trace-safe on the metadata path: the KV write, chunk start and dispatched slot are all read on device.
        dispatch: the step's _plan_dispatch, when made earlier (made here otherwise)."""
        if dispatch is None:
            dispatch = self._plan_dispatch(
                indices=indices,
                kvpe_cache=kvpe_cache,
                kv_actual_isl=kv_actual_isl,
                cache_layer_idx=cache_layer_idx,
                cache_user_id=cache_user_id,
                metadata=metadata,
                next_step=next_step,
            )
        if tt_kvpe is None:  # written beside the Q stem (_stems_beside_attention)
            cache_batch_idx = self._cache_batch_idx(cache_user_id, cache_layer_idx)
        else:
            cache_batch_idx, _ = self._prepare_sparse_kv_prefix(
                kvpe_borrowed=kvpe_borrowed,
                tt_kvpe=tt_kvpe,
                kvpe_cache=kvpe_cache,
                cache_user_id=cache_user_id,
                cache_layer_idx=cache_layer_idx,
                kv_actual_isl=kv_actual_isl,
                seq_len_local=seq_len_local,
                actual_end=actual_end,
                metadata=metadata,
            )
        storage = kvpe_cache.storage
        compact = self._kv_send(
            storage,
            self._dispatch_buffer(dispatch.parity),
            dispatch.plan,
            dispatch.part,
            self._sparse_dispatch_slot_kwargs(storage, cache_batch_idx, metadata),
        )
        return self._finish_sparse_chunked_attn(
            tt_q=tt_q,
            kvpe_dev=MlaKvCache(format=kvpe_cache.format, storage=compact, geometry=kvpe_cache.geometry),
            indices=dispatch.plan.compact_indices,
            kvpe_cache=kvpe_cache,
            seq_len_local=seq_len_local,
            prefetch=dispatch.presend,
            compact=True,
        )

    def _sparse_dispatch_slot_kwargs(self, storage, cache_batch_idx, metadata):
        """Cache slot of a dispatch. On the metadata path it is recomposed on device from the user id tensor, so a
        captured replay sends the live slot rather than the captured one."""
        if storage.shape[0] <= 1:
            return {"batch_index": 0}
        if metadata is not None:
            return dict(
                batch_index_tensor=metadata[0],
                batch_slot_num_layers=self.layer_num,
                batch_slot_layer_idx=cache_batch_idx % self.layer_num,
            )
        return {"batch_index": cache_batch_idx}

    def _dispatch_parity(self, layer_idx):
        """Which compact buffer `layer_idx` reads: None for the dense gather buffer, else a compact buffer's parity.
        Layer L reads its buffer while L + 1's fills, so consecutive shared layers alternate between two buffers.
        Counting from the last full layer, even layers use the dense gather buffer (idle outside full layers, so no
        extra memory) and odd layers the compact buffer."""
        # The global indexer_types keeps pipeline stages in agreement on the parity.
        last_full_layer = layer_idx
        while last_full_layer > 0 and indexer_layer_is_reused(self.config, last_full_layer):
            last_full_layer -= 1
        return None if (layer_idx - last_full_layer) % 2 == 0 else 0

    def _dispatch_buffer(self, parity):
        """The compact buffer of `parity` (see _dispatch_parity)."""
        dense = self._sparse_kv_gather_buffer
        if parity is None:
            return dense
        return self._dispatch.compact_buffer(parity, dense, **self._dispatch_geometry)

    def _sparse_dispatch_plan(self, indices, kv_actual_isl, metadata):
        """The dispatch plan for `indices`; the planner caches it across the layers that reuse them."""
        return self._dispatch.plan(
            indices,
            stripe_chunk=self._dispatch_stripe_chunk,
            max_rows=self._sparse_kv_gather_buffer.shape[2],
            chunk_start=kv_actual_isl or 0,
            chunk_start_tensor=metadata[1] if metadata is not None else None,
        )

    def _other_dispatch_parity(self, parity):
        """The buffer a step's pre-send fills while the step reads `parity`: the other of the pair (the dense gather
        buffer, None, and compact buffer 0). A full layer reads the dense buffer."""
        return 0 if parity is None else None

    def _presend(
        self,
        next_step,
        *,
        own_indices,
        own_parity,
        kvpe_cache,
        cache_batch_idx,
        cache_layer_idx,
        cache_user_id,
        kv_actual_isl,
        metadata,
    ):
        """The pre-send for `next_step` (see forward): a send of that step's prefix rows (rows of earlier chunks) on
        the dispatch sub-device, to run beside this step's attention, or None when that step is not a sent one.
        Records it in the planner's `prefetched`, so that step sends only the rest, into the same buffer."""
        if not self._presends(next_step):
            return None
        if next_step == SAME_CHUNK_NEXT_LAYER:
            # Cache slots are user-major, one per layer of the stage, so the next layer's slot is this one + 1.
            if cache_batch_idx % self.layer_num != self.layer_idx - self._first_layer_idx:
                raise ValueError(
                    f"layer {self.layer_idx} uses cache slot {cache_batch_idx}, not its stage-local slot "
                    f"{self.layer_idx - self._first_layer_idx} (of {self.layer_num}); slot + 1 would send another "
                    "layer's KV"
                )
            next_step = PresendStep(
                layer_offset=1, cache_user_id=cache_user_id, kv_actual_isl=kv_actual_isl or 0, metadata=metadata
            )
            # Consecutive layers alternate buffers by layer (see _dispatch_parity).
            parity = self._dispatch_buffer_parity[self.layer_idx + 1]
        else:
            parity = self._other_dispatch_parity(own_parity)
        target_layer_idx = cache_layer_idx + next_step.layer_offset
        if target_layer_idx >= self.layer_num:
            raise ValueError(f"layer {self.layer_idx} pre-sends for cache layer {target_layer_idx} of {self.layer_num}")
        indices = own_indices if next_step.indices is None else next_step.indices
        plan = self._sparse_dispatch_plan(indices, next_step.kv_actual_isl, next_step.metadata)
        self._dispatch.prefetched[self.layer_idx + next_step.layer_offset] = (plan, parity)
        storage = kvpe_cache.storage
        output = self._dispatch_buffer(parity)
        slot = self._sparse_dispatch_slot_kwargs(
            storage, self._cache_batch_idx(next_step.cache_user_id, target_layer_idx), next_step.metadata
        )
        return lambda: self._kv_send(storage, output, plan, SparseKvDispatchPart.PREFIX, slot)

    def _presends(self, next_step) -> bool:
        """Whether a dispatched step followed by `next_step` pre-sends that step's prefix beside its attention."""
        if (
            next_step is None
            or not (self._dispatch_next_layer or self._dispatch_own_layer)
            or not self._dispatch.presend
        ):
            return False
        if next_step == SAME_CHUNK_NEXT_LAYER:
            return self._dispatch_next_layer
        if next_step.layer_offset == 0:
            return self._dispatch_own_layer
        return next_step.layer_offset != 1 or self._dispatch_next_layer

    def _stems_beside_attention(
        self, *, injected, own_attention, metadata, overlapped, return_kv_intermediates, next_step, seq_len_local
    ) -> bool:
        """Whether this forward loads the pre-send's sub-device manager before the Q stem's all-to-all rather than
        around attention: the all-to-all and the RoPE run on the attention sub-device, the KV stem, the cache write and
        the dispatch of this step's rows on the dispatch sub-device, beside them. Enqueued: the KV gather (before the
        load: the two never use the fabric at once), the all-to-all, the KV stem and cache write, a join, the RoPE, the
        dispatch, a join, attention, then the next step's pre-send beside it. An indexer layer (overlapped) has no
        dispatch before attention: the top-k/KV gather manager loads over this one right after the RoPE
        (_sub_device_manager), which joins both sub-devices and frees the Q stem's inputs; attention then loads the
        pre-send's manager again, if it pre-sends (_beside_prefetch).

        The joins come from launch order: a program launches only once the programs before it on its sub-device have
        finished, and launches go out in enqueue order. The dispatch launches after the RoPE, so after the all-to-all.
        A join is a one-tile op on the dispatch sub-device (join_dispatch): a program enqueued after it launches once
        the dispatch sub-device's earlier work is done.

        Memory: a buffer freed or made while both sub-devices run is only safe once no running program of the other
        sub-device uses that memory, and a program's enqueue checks its circular buffers only against the buffers that
        exist then. The Q stem's frees wait for the join before attention, or the indexer layer's manager switch
        (_free_after_join); the KV stem's outputs, made while the all-to-all runs, are in DRAM, and its frees come
        before the first join, which every later program launches after; the RoPE's output in L1 is made after the KV
        programs, so it launches after that join.
        The buffers this step's and the pre-send's dispatch write are made at planning, before the load. (A join's own
        circular buffers, on one dispatch core, are the exception: a program after it may launch while it runs.)

        With a trace controller only (the capture, its warm-up runs and replays): untraced, a manager load waits for
        the device to drain, and the host then enqueues the whole layer behind it while the device idles."""
        return (
            self._trace_controller is not None
            # the chunk start read on device (untraced, the full-layer dispatch decides on the host, without this load)
            and metadata is not None
            # the bound attention core: one passed in (GLM-5.4's loop pass 2) takes this step's KV from the KV stem
            and own_attention
            # a shared layer that pre-sends, or an indexer layer with the pre-send's manager
            and (
                (injected and not overlapped and self._presends(next_step))
                or (overlapped and not injected and (self._dispatch_next_layer or self._dispatch_own_layer))
            )
            and not return_kv_intermediates
            and self._use_a2amm  # (so _early_q_reshard and the qkv_a row path)
            # the KV norm's blocks fit the dispatch sub-device's cores
            and self._block_norm_config((1, 1, seq_len_local, self.kv_lora_rank), self._dispatch_cores) is not None
        )

    def _kv_send(self, storage, output, plan, part, slot):
        """Moves the rows of `plan`'s `part` into `output` (compact layout) on the planner's dispatch grid: REST (after
        a pre-send) as one program for the mesh, the pre-send and ALL a program per chip."""
        return self._dispatch.dispatch(
            storage,
            output,
            plan,
            part,
            query_rows=self.indexer_indices_shape()[2],
            sp_axis=self.sp_axis,
            single_program=part == SparseKvDispatchPart.REST,
            **slot,
        )

    def _load_sub_device_manager(self, manager_id):
        """Through the trace controller when there is one, so a capture records it."""
        if self._trace_controller is not None:
            self._trace_controller.sub_device_load(manager_id)
        else:
            self.mesh_device.load_sub_device_manager(manager_id)

    def _clear_sub_device_manager(self):
        if self._trace_controller is not None:
            self._trace_controller.sub_device_clear()
        else:
            self.mesh_device.clear_loaded_sub_device_manager()

    @contextlib.contextmanager
    def _sub_device_manager(self, manager_id):
        """Loads a sub-device manager for the block and clears it after, even on error: clearing joins every
        sub-device's work. Loaded over the beside manager (an indexer layer's _stems_beside_attention), it switches
        managers directly, which joins that manager's sub-devices as its clear would, and saves the empty trace
        segment a clear right before the load would capture; the beside manager's deferred frees then run here."""
        # (loading the same manager again would not switch, so it would join nothing)
        assert (
            self._beside_manager is None or manager_id != self._dispatch_prefetch_manager
        ), "the beside manager is already loaded"
        self._load_sub_device_manager(manager_id)
        try:
            if self._beside_manager is not None:
                self._close_beside_manager(switched=True)
            yield
        finally:
            self._clear_sub_device_manager()

    def _close_beside_manager(self, *, switched=False):
        """Clears the beside manager, or only forgets it when a load switched it out, then frees what
        _free_after_join deferred."""
        if switched:
            self._beside_loaded.pop_all()  # no clear: the load replaced the manager
        self._beside_manager.close()
        self._beside_manager = self._beside_loaded = None

    def _beside_prefetch(self, prefetch, attention):
        """Runs attention on sub-device 0 while prefetch sends on sub-device 1; clearing the manager joins both."""
        if self._beside_manager is not None:
            # Loaded since the Q stem (_stems_beside_attention). Attention launches once this step's dispatch has
            # filled the buffer it reads (join_dispatch); the pre-send's own launch (~20 us) would delay it as the join.
            # Attention also launches after the Q stem's programs, and every later program after it, so the Q stem's
            # inputs can be freed here.
            self._dispatch.join_dispatch(self.indexer_indices_shape()[2])
            self._free_beside_frees()
            out = attention()
            prefetch()
            self._close_beside_manager()
            return out
        with self._sub_device_manager(self._dispatch_prefetch_manager):
            # The dispatch after attention: its pre-send's enqueue (per-chip programs) would delay attention, and it
            # contends less with SDPA's start.
            out = attention()
            prefetch()
            return out

    def _prepare_sparse_kv_prefix(
        self,
        *,
        tt_kvpe,
        kvpe_cache,
        cache_user_id,
        cache_layer_idx,
        kv_actual_isl,
        seq_len_local,
        actual_end=None,
        metadata=None,
        kvpe_borrowed=False,
    ):
        """Write the current KVPE chunk and return the selected slot plus populated global prefix. ``kvpe_borrowed``:
        the values are a KV record its owner still holds (forward's kv_record, or a source's last_kv_record), so they
        are not deallocated after the write."""
        cache_batch_idx = self._cache_batch_idx(cache_user_id, cache_layer_idx)
        self._update_kv_cache(
            kvpe_cache,
            tt_kvpe,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            kv_actual_isl=kv_actual_isl,
            actual_end=actual_end,
            tp_axis=self.tp_shard_kv_axis,  # KV dedup: write only this chip's 1/tp window
            # Same metadata the dense twin passes. Without it a captured replay writes EVERY chunk at the
            # captured kv_actual_isl (None -> 0), stacking all chunks on top of chunk 0's KV region.
            metadata=metadata,
            sub_core_grids=self._dispatch_cores if self._beside_manager is not None else None,
        )
        for value in () if kvpe_borrowed else tt_kvpe if isinstance(tt_kvpe, tuple) else (tt_kvpe,):
            ttnn.deallocate(value)
        # The write above is clamped to the chunk's real tokens, so on the last chunk KV is populated to
        # ceil32(actual_end), not the padded window. The gather needs only that prefix — top-k indices never
        # address the unwritten suffix, the indexer being bounded by the same prefix.
        #
        # On the METADATA path this host value is only the capture-time placeholder: actual_end lives in
        # metadata[2] and the reader derives the real extent from metadata[1], so the number computed here
        # never reaches the replayed gather.
        chunk_end_global = kv_actual_isl + seq_len_local * self.sp_factor
        populated_global = (
            chunk_end_global
            if actual_end is None
            else min(chunk_end_global, -(-actual_end // ttnn.TILE_SIZE) * ttnn.TILE_SIZE)
        )
        return cache_batch_idx, populated_global

    def _finish_sparse_chunked_attn(
        self,
        *,
        tt_q,
        kvpe_dev,
        indices,
        kvpe_cache,
        seq_len_local,
        compact=False,
        prefetch=None,
    ):
        """Consume joined/finalized branch outputs: attention, then the epilogue's ops once any sub-device manager
        is cleared."""
        # Sparse attention runs over latent V, projected to v_head_dim by _sparse_mla. The prefix is already
        # sliced to this slot (batch-1), so no cache_batch_idx.
        v = self._sparse_mla(
            tt_q,
            kvpe_dev,
            indices,
            block_cyclic_chunk_local=seq_len_local,
            cache_batch_idx=None,
            compact=compact,
            prefetch=prefetch,
        )
        # NOT deallocated: the full-mesh gather writes the model-owned persistent scratch, and freeing
        # that would take the buffer away from every later chunk and layer. (high_bw_all_gather returns a
        # fresh Python wrapper for its supplied output, so wrapper identity cannot decide this.) The old
        # sp==1 non-dedup route did produce a genuinely transient slice; with the SP-only gather gone
        # there is no transient buffer here any more.
        ttnn.deallocate(tt_q)
        return v

    def _dispatch_from_cutoff(self, indices, kvpe_cache, cache_batch_idx, metadata):
        """The gated path's send: for a chunk at or past the cutoff, every row `indices` needs into the gather
        buffer, where the gather (which copied nothing) would have put it; before the cutoff the plan and dispatch
        return at once."""
        storage, gather = kvpe_cache.storage, self._sparse_kv_gather_buffer
        # With a shared successor the plan is built on both sides of the cutoff anyway (its pre-send sends from it), so
        # share it and gate only the dispatch; otherwise the plan is gated too, and builds only the table.
        shared_plan = self._dispatch_next_layer
        plan = self._dispatch.plan(
            indices,
            stripe_chunk=self._dispatch_stripe_chunk,
            max_rows=gather.shape[2],
            chunk_start_tensor=metadata[1],
            active_from=0 if shared_plan else self._full_layers_from,
            table_only=not shared_plan,
        )
        self._dispatch.dispatch(
            storage,
            gather,
            plan,
            SparseKvDispatchPart.ALL,
            query_rows=self.indexer_indices_shape()[2],
            sp_axis=self.sp_axis,
            chunk_start_tensor=metadata[1],
            active_from=self._full_layers_from,
            natural_landing=True,
            **self._sparse_dispatch_slot_kwargs(storage, cache_batch_idx, metadata),
        )
        if shared_plan:
            # Before the cutoff this call exchanged and recorded nothing: the pre-send exchanges and records again.
            plan.sp_axis = None

    def _select_and_gather_overlapped(
        self,
        *,
        selection_state,
        kvpe_cache,
        cache_batch_idx,
        populated_global,
        seq_len_local,
        metadata=None,
        gathered_active_below=None,
    ):
        """Run the closed two-program overlap region and return joined branch outputs. gathered_active_below: the
        gather copies nothing for chunks starting at or after it (on device, from the metadata).

        Manager clear is the device-side join. Any exception restores the default manager and resets
        caller-owned semaphores only after draining, so an unknown residue is never reused.
        """
        resources = self._sparse_mla_overlap
        assert resources is not None
        loaded = False
        failed = False
        try:
            with self._sub_device_manager(resources.manager_id):
                loaded = True
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_OVERLAP_START`")
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_LOCAL_TOPK`")
                # Logits on NoC0: NoC1 reads here contend with the gather's fabric routers writing the KV prefix to
                # DRAM on NoC1, which costs more than sharing NoC0 with the gather's link-worker reads.
                local_indices = self._indexer.select_local(
                    selection_state,
                    subdevice_id=resources.topk_subdevice_id,
                    sub_core_grids=resources.topk_core_grid,
                    dram_read_noc=ttnn.NOC.NOC_0,
                )
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_KV_GATHER`")
                kvpe_dev = self._gather_kvpe_prefix(
                    kvpe_cache,
                    cache_batch_idx,
                    populated_global,
                    block_cyclic_chunk_local=seq_len_local,
                    overlap_resources=resources,
                    metadata=metadata,
                    gathered_active_below=gathered_active_below,
                )
        except Exception:
            failed = True
            raise
        finally:
            # After the manager's clear (the with block's exit): the signpost marks the join, and the semaphores are
            # reset only once both programs drained.
            if loaded:
                ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_OVERLAP_END`")
            if failed:
                self.tt_ccl.reset_sparse_mla_overlap_semaphores()

        ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_INDEX_REDISTRIBUTION`")
        indices = self._indexer.finalize_distribution(local_indices, selection_state)
        return indices, kvpe_dev

    def _sparse_chunked_attn_overlapped(
        self,
        *,
        selection_state,
        tt_q,
        tt_kvpe,
        kvpe_cache,
        cache_layer_idx,
        cache_user_id,
        seq_len_local,
        kv_actual_isl,
        actual_end=None,
        metadata=None,
        next_step=SAME_CHUNK_NEXT_LAYER,
        kvpe_borrowed=False,
        kv_prefix=None,
        **_,
    ):
        """Full-indexer sparse attention with local top-k || SP KV-prefix gather. kv_prefix is the cache write's
        (cache_batch_idx, populated_global) when the KV stem already wrote it beside the Q stem."""
        if self._full_layers_from is not None and (
            (kv_actual_isl or 0) >= self._full_layers_from if metadata is None else self._dispatch.compact_full_layers
        ):
            # From the cutoff: top-k alone, then the dispatch sends only the rows it selected (ALL) instead
            # of the gather. It keeps the overlap's top-k grid: on the whole grid, 160 rows split worse (2-5% slower on
            # real data).
            ttnn.tracy_message("`TT_SIGNPOST: SPARSE_MLA_LOCAL_TOPK`")
            local_indices = self._indexer.select_local(
                selection_state,
                sub_core_grids=self._sparse_mla_overlap.topk_core_grid,
                dram_read_noc=ttnn.NOC.NOC_0 if metadata is not None else None,
            )
            indices = self._indexer.finalize_distribution(local_indices, selection_state)
            output = self._sparse_dispatched_attn(
                next_step=next_step,
                tt_q=tt_q,
                tt_kvpe=tt_kvpe,
                indices=indices,
                kvpe_cache=kvpe_cache,
                kv_actual_isl=kv_actual_isl,
                cache_layer_idx=cache_layer_idx,
                cache_user_id=cache_user_id,
                seq_len_local=seq_len_local,
                actual_end=actual_end,
                metadata=metadata,
                kvpe_borrowed=kvpe_borrowed,
            )
            return output, indices
        cache_batch_idx, populated_global = kv_prefix or self._prepare_sparse_kv_prefix(
            kvpe_borrowed=kvpe_borrowed,
            tt_kvpe=tt_kvpe,
            kvpe_cache=kvpe_cache,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            kv_actual_isl=kv_actual_isl,
            seq_len_local=seq_len_local,
            actual_end=actual_end,
            metadata=metadata,
        )
        # Traced forwards with a chunk at or past the cutoff run the gated path; the others launch no plan or dispatch.
        gated = metadata is not None and self._full_layers_from is not None and self._dispatch.full_layers_dispatch
        indices, kvpe_dev = self._select_and_gather_overlapped(
            selection_state=selection_state,
            kvpe_cache=kvpe_cache,
            cache_batch_idx=cache_batch_idx,
            populated_global=populated_global,
            seq_len_local=seq_len_local,
            metadata=metadata,
            gathered_active_below=self._full_layers_from if gated else None,
        )
        if gated:
            self._dispatch_from_cutoff(indices, kvpe_cache, cache_batch_idx, metadata)
        # This full layer reads the dense gather buffer (parity None).
        prefetch = self._presend(
            next_step,
            own_indices=indices,
            own_parity=None,
            kvpe_cache=kvpe_cache,
            cache_batch_idx=cache_batch_idx,
            cache_layer_idx=cache_layer_idx,
            cache_user_id=cache_user_id,
            kv_actual_isl=kv_actual_isl,
            metadata=metadata,
        )
        output = self._finish_sparse_chunked_attn(
            tt_q=tt_q,
            kvpe_dev=kvpe_dev,
            indices=indices,
            kvpe_cache=kvpe_cache,
            seq_len_local=seq_len_local,
            prefetch=prefetch,
        )
        return output, indices

    def _forward_kv_only(
        self,
        hidden_states: ttnn.Tensor,
        rope_tensors: dict,
        kvpe_cache: MlaKvCache,
        cache_layer_idx: int,
        kv_actual_isl: int,
        cache_user_id: int,
        index_kv_cache: Optional[ttnn.Tensor],
        actual_end: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        indexer_indices: Optional[ttnn.Tensor] = None,
        kv_record: Optional[ttnn.Tensor] = None,
    ) -> None:
        """Last-layer fast path: fill the migratable KVPE cache, then stop before query/attention/output. A full sparse
        TP layer (force_kv_only) still runs the fused [q_a | kv_a] call and drops its q_a rows.
        A layer that attends to another layer's KV writes that layer's ``kv_record`` instead of its own stem.

        A sparse full-indexer layer also writes its index-key chunk to the caller-owned ``index_kv_cache``;
        a shared/reuse-indexer layer deliberately skips that write because it owns no indexer state. The
        enclosing block skips FFN/MoE/norm/LM head as well, so this path produces no first-token output.
        """
        ttnn.tracy_message("`TT_SIGNPOST: MLA_START`")
        seq_len_local = hidden_states.shape[2]

        # The fused row path fixes the chunk's row count; check it before any cache write.
        assert (
            not self._qkv_a_rows or seq_len_local == self.active_seq_len_local
        ), f"qkv_a row path needs {self.active_seq_len_local} local rows, got {seq_len_local}"
        # Sparse decode needs the index key cache for every full-indexer layer even though this fast path
        # skips query construction and scoring. Shared-indexer layers reuse a prior layer's selection and own no
        # indexer state, so they skip this write.
        if self._has_indexer and not self._indexer_reuse and indexer_indices is None:
            assert index_kv_cache is not None, "sparse kv_only requires the caller-owned index key cache"
            self._indexer.write_k(
                hidden_states,
                seq_len_local,
                kv_actual_isl,
                rope_tensors=rope_tensors,
                cache_user_id=cache_user_id,
                cache_layer_idx=cache_layer_idx,
                index_kbuf=index_kv_cache,
                actual_end=actual_end,
                # Under capture kv_actual_isl is None; without metadata this layer would rope and write its
                # indexer K at position 0 on every chunk -- silent corruption, not a crash.
                metadata=metadata,
            )

        # A full layer run KV-only (force_kv_only) holds kv_a only inside the fused [q_a | kv_a] weight.
        kv_a_rows = None
        if self._qkv_a_rows:
            q_rows, kv_a_rows = self._qkv_a_latent_tp_rows(hidden_states)
            ttnn.deallocate(q_rows)
        # Reuse the regular KV stem so kv_only and full attention cannot drift in normalization,
        # RoPE, quantization, or cache packing behavior.
        tt_kvpe, tt_kv_nope, _ = self._kv_stem_or_record(
            hidden_states,
            rope_tensors,
            kv_actual_isl,
            seq_len_local,
            return_kv_intermediates=False,
            kvpe_cache=kvpe_cache,
            metadata=metadata,
            kv_record=kv_record,
            kv_a_rows=kv_a_rows,
        )
        if tt_kv_nope is not None:
            ttnn.deallocate(tt_kv_nope)

        # Write the chunk via the SAME chunked path as _chunked_attn (not a single-shot fill):
        # update_padded_kv_cache writes at the per-chip offset derived from kv_actual_global.
        self._update_kv_cache(
            kvpe_cache,
            tt_kvpe,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            kv_actual_isl=kv_actual_isl,
            actual_end=actual_end,
            metadata=metadata,
            tp_axis=self.tp_shard_kv_axis,  # KV dedup: write only this chip's 1/tp window
        )
        borrowed = kv_record is not None or self.is_kv_source  # a KV record stays its owner's
        for value in () if borrowed else tt_kvpe if isinstance(tt_kvpe, tuple) else (tt_kvpe,):
            ttnn.deallocate(value)

        ttnn.tracy_message("`TT_SIGNPOST: MLA_END`")
        return None

    # ----------------------------------------------------------------------------------------
    # DSA indexer + sparse attention (v3.2 / GLM). Inert unless _has_indexer (dense v3.1 path
    # never reaches these). The full forward above shares the dense/sparse Q/KV stem and epilogue;
    # only sparse-specific gather/attention helpers live below.
    # ----------------------------------------------------------------------------------------

    def _declare_q_sequence_topology(self, tt_q: ttnn.Tensor, seq_len_local: int) -> None:
        """Restate Q (in place) as sequence-on-SP / heads-on-TP; the inherited Shard(0) is stale after the reshape."""
        heads_local = tt_q.shape[1]
        assert tt_q.shape[2] == seq_len_local, (
            f"Q slab {tt_q.shape[2]} is not this chip's chunk rows {seq_len_local}; refusing to declare "
            "a sequence distribution that does not hold"
        )
        assert heads_local * self.tp_factor == self.num_heads, (
            f"Q holds {heads_local} of {self.num_heads} heads at tp={self.tp_factor}; refusing to declare "
            "a head distribution that does not hold"
        )
        current = tt_q.tensor_topology()
        placements = [None, None]
        placements[self.sp_axis] = ttnn.PlacementShard(2)  # sequence
        placements[self.tp_axis] = ttnn.PlacementShard(1)  # heads
        tt_q.update_tensor_topology(
            ttnn.TensorTopology(current.distribution_shape(), placements, current.mesh_coords())
        )

    def set_tp_shard_kv(self, tp_shard_kv: Optional[bool]) -> None:
        """Sparse always dedups (its gather has no other mode); dense opts in via ring_mla's split-KV path.
        Weights and buffers do not depend on it, so a built model can switch layout between runs."""
        if tp_shard_kv is None:
            self.tp_shard_kv = self._has_indexer and self.tp_factor > 1
        else:
            assert tp_shard_kv or not self._has_indexer, "sparse (DSA) MLA requires a TP-deduped KV cache"
            self.tp_shard_kv = tp_shard_kv
            assert not tp_shard_kv or self.tp_factor > 1, (
                f"tp_shard_kv needs a TP axis to dedup across (tp_factor={self.tp_factor}); at tp=1 the "
                "cache has no replicas to remove"
            )
            assert (
                not tp_shard_kv or self._has_indexer or self.is_chunked
            ), "dense tp_shard_kv is the chunked ring_mla split-KV path; single-shot prefill has no striped write"
        # Checked here, not on the first chunk after a long weight load.
        if self.tp_shard_kv and not self._has_indexer:
            # Either axis works: ring_mla numbers its KV stripes SP-major, row-major over the mesh with SP
            # on axis 0 and column-major with SP on axis 1, from Q's declared sequence placement.
            assert self.tp_axis == 1 - self.sp_axis, (
                f"dense tp_shard_kv needs SP and TP on distinct mesh axes, got sp_axis={self.sp_axis} "
                f"tp_axis={self.tp_axis}"
            )
            chunk_local = self.active_seq_len // self.sp_factor
            assert self.active_seq_len % self.sp_factor == 0 and chunk_local % (self.tp_factor * ttnn.TILE_SIZE) == 0, (
                f"dense tp_shard_kv needs a tile-aligned per-chip KV region: chunk {self.active_seq_len} / "
                f"sp {self.sp_factor} / tp {self.tp_factor} is not a multiple of {ttnn.TILE_SIZE}"
            )
            assert self.max_seq_len % self.active_seq_len == 0, (
                f"dense tp_shard_kv needs the cache to hold a whole number of chunks: seq_len {self.max_seq_len} "
                f"is not a multiple of chunk {self.active_seq_len}"
            )
            _fabric = ttnn.get_fabric_config(self.mesh_device)
            assert _fabric in (
                ttnn.FabricConfig.FABRIC_2D,
                ttnn.FabricConfig.FABRIC_2D_TORUS_X,
                ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
                ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            ), (
                f"dense tp_shard_kv requires a 2D fabric config, got {_fabric}: ring_mla's full-mesh KV "
                "gather spans both mesh axes. Open the mesh with FABRIC_2D (or a 2D torus variant)."
            )

    @property
    def tp_shard_kv_axis(self) -> Optional[int]:
        """The tp_axis to hand the cache-write ops, or None when the cache is TP-replicated. Every
        update_padded_kv_cache call site takes it from here so the axis and the enabling flag cannot drift
        apart (passing tp_axis with tp_shard_kv off would write a 1/tp window into a replicated cache)."""
        return self.tp_axis if self.tp_shard_kv else None

    @property
    def _needs_head_to_seq_reshard(self) -> bool:
        """_sparse_mla moves the TP split from heads to sequence for the attention (see reshards_heads_to_seq)."""
        return self._has_indexer and ttMLA.reshards_heads_to_seq(self.tp_factor)

    def indexer_indices_shape(self) -> tuple:
        rows = self.active_seq_len // self.sp_factor
        if self._needs_head_to_seq_reshard:
            rows //= self.tp_factor
        return (1, 1, rows, min(self.config.index_topk, self.max_seq_len))

    def _sparse_mla(
        self,
        q: ttnn.Tensor,
        kvpe: MlaKvCache,
        indices: ttnn.Tensor,
        block_cyclic_chunk_local: int,
        cache_batch_idx: Optional[int] = None,
        compact: bool = False,
        prefetch=None,
    ) -> ttnn.Tensor:
        """Absorbed MQA over the top-k selected latents (FlashMLA sparse contract: no causal mask —
        ``indices`` already encode it via the 0xFFFFFFFF sentinel). Invoked SPMD on the SP×TP mesh:
        each chip runs the single-chip ``ttnn.transformer.sparse_sdpa`` over its own q shard. q arrives and the
        output leaves SP-sharded on seq (dim2) and TP-sharded on heads (dim1); at TP > 1 the attention itself
        runs TP-sharded on seq (see reshards_heads_to_seq).

        q is absorbed ``[1, H/tp, S/sp, geometry.logical_width]`` TILE bf16. ``kvpe`` carries one
        replicated ROW_MAJOR physical cache row per token; its width depends on the explicit cache format.
        Indices are uint32 query-row shards: ``[1,1,S/(sp*tp),k]`` for head-to-sequence
        redistribution, otherwise ``[1,1,S/sp,k]``. Replicated inputs are partitioned when needed.

        block_cyclic_chunk_local: when set, ``kvpe`` is the KVPE cache in its native BLOCK-CYCLIC SP layout
        (not natural order) and ``indices`` are natural positions; sparse_sdpa remaps each index to its
        physical page in-kernel (invP) over the SP mesh axis, so the host reorder is eliminated. It is the
        per-shard chunk length (chunk_size_global / sp).

        cache_batch_idx: when set, ``kvpe`` is the whole multi-user physical cache [B, 1, T, row_width] (B =
        num_users*num_layers user-major slots) and this selects the slot to attend — the op offsets its
        gather page ids by cache_batch_idx * T in-kernel, so no host slot-slice. None → ``kvpe`` is a
        single [1, 1, T, row_width] slot (single-shot path).

        compact: ``kvpe`` is a compact buffer, addressed by the rewritten slots directly (no block-cyclic
        remap). prefetch: a send to run beside the attention on the dispatch sub-device (see _beside_prefetch).

        Returns the attention output projected by wkv_b2, [1, H/tp, S/sp, v_head_dim], or with the heads concatenated,
        [1, 1, S/sp, H/tp * v_head_dim], from the converse all_to_all_matmul."""
        sp = self.sp_factor
        # A row-major q comes from _q_stem_seq_sharded, already sequence-sharded over TP.
        q_seq_ready = q.layout == ttnn.ROW_MAJOR_LAYOUT
        seq_len_local = q.shape[2] * (self.tp_factor if q_seq_ready else 1)  # per-chip query rows == S / sp

        # At TP > 1 one 2D-fabric all-to-all moves the TP split from heads to sequence (reshards_heads_to_seq);
        # it is inverted after sparse_sdpa to restore the head-sharded layout the epilogue expects.
        # The indexer emits matching TP sequence shards directly. The partition fallback below also
        # accepts SP-only or globally replicated indices from callers using the older output contract.
        transpose_head_to_seq = self._needs_head_to_seq_reshard

        q_seq_sharded = q
        if transpose_head_to_seq and not q_seq_ready:
            q_seq_sharded = ttnn.experimental.all_to_all_async_generic(
                q,
                in_dim=1,
                out_dim=2,
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cluster_axis=self.tp_axis,
            )  # [1,H,S/(sp·tp),576] — FABRIC_2D path selected at runtime; topology resolves to Linear

        # the op is ROW_MAJOR-only; q comes in TILE unless _q_stem_seq_sharded already wrote it row-major
        q_rm = q if q_seq_ready else ttnn.to_layout(q_seq_sharded, ttnn.ROW_MAJOR_LAYOUT)
        if q_seq_sharded is not q:
            ttnn.deallocate(q_seq_sharded)

        # Indices must match q_rm's sequence sharding. Direct TP sequence shards [1,1,S/(sp*tp),k]
        # already match after head-to-sequence redistribution. Partition legacy globally replicated
        # [1,1,S_global,k] or SP-only [1,1,S/sp,k] inputs over SP and TP as needed.
        idx = indices
        if sp > 1 and indices.shape[2] == seq_len_local * sp:
            # Replicated full-glob indices → reshard rows onto the SP axis (inverse of all_gather).
            idx = ttnn.mesh_partition(indices, dim=2, cluster_axis=self.sp_axis)
        if transpose_head_to_seq and idx.shape[2] != q_rm.shape[2]:
            idx_seq_sharded = ttnn.mesh_partition(
                idx, dim=2, cluster_axis=self.tp_axis
            )  # split seq across TP to match q
            if idx is not indices:
                ttnn.deallocate(idx)
            idx = idx_seq_sharded
        assert idx.shape[2] == q_rm.shape[2], (
            f"indexer indices carry {idx.shape[2]} query rows but q has {q_rm.shape[2]}; "
            "the indexer's output_tp_sequence_sharded must match this layer's reshard decision"
        )
        # k_chunk_size must be a multiple of 32 that divides TOPK. Each chunk ends in a flash rescale, so scaled-FP8
        # KV (staged in L1, see kv_stage in sparse_sdpa_common.hpp) takes 256-key chunks: 3-7% faster than 128 on
        # GLM-5.3.
        chunks = (256, 128, 64, 32) if kvpe.format == MlaKvCacheFormat.SCALED_FP8 else (128, 64, 32)
        k_chunk = next((c for c in chunks if idx.shape[-1] % c == 0), 32)
        # A compact buffer is addressed by slot directly, with no block-cyclic remap.
        block_cyclic = (
            {}
            if compact
            else dict(
                block_cyclic_sp_axis=self.sp_axis,
                block_cyclic_chunk_local=block_cyclic_chunk_local,
                block_cyclic_cache_tp_sharded=True,
            )
        )
        # Attention reads its selected KV rows from DRAM. When the all-to-all back to heads reads its output directly
        # (early Q reshard), the output goes to L1 when it fits, so that DRAM traffic is only those reads.
        out_mem = (
            l1_if_fits((q_rm.shape[1], q_rm.shape[2], self.kv_lora_rank), 2, self._SDPA_OUT_L1_MAX_BYTES)
            if self._early_q_reshard
            else ttnn.DRAM_MEMORY_CONFIG
        )
        attention = lambda: ttnn.transformer.sparse_sdpa(
            q_rm,
            kvpe.storage,
            idx,
            v_dim=self.kv_lora_rank,
            kv_format=kvpe.format.sparse_sdpa_format,
            scale=self.scale,
            k_chunk_size=k_chunk,
            cache_batch_idx=cache_batch_idx,
            memory_config=out_mem,
            **block_cyclic,
        )
        if self._sdpa_out_slot is not None:
            assert out_mem.buffer_type == ttnn.BufferType.L1, "reserved an L1 output slot for a DRAM output"
            self._release_sdpa_out_slot()  # sparse_sdpa's output takes it (see _reserve_attention_l1)
        out = attention() if prefetch is None else self._beside_prefetch(prefetch, attention)
        if q_rm is not q:  # the caller owns q
            ttnn.deallocate(q_rm)
        if idx is not indices:
            ttnn.deallocate(idx)
        if self._early_q_reshard:
            # The all-to-all back to heads reads sparse_sdpa's row-major output and tilizes it on the way.
            ret = out
        else:
            ret = ttnn.to_layout(out, ttnn.TILE_LAYOUT)  # back to TILE for the downstream wkv_b2 linear
            ttnn.deallocate(out)

        if transpose_head_to_seq:
            if self._use_a2amm:
                # wkv_b2 on this chip's rows for every head, then each chip's heads to it: one converse call.
                v = ttnn.experimental.all_to_all_matmul(ret, self.wkv_b2_weight, **self._a2amm_wkv_b2_args)
                ttnn.deallocate(ret)
                return v
            # Invert the redistribution so the result matches the head-sharded
            # [1, H/tp, S/sp, v_dim] consumed by the epilogue.
            head_sharded = ttnn.experimental.all_to_all_async_generic(
                ret,
                in_dim=2,
                out_dim=1,
                num_links=self.ccl_num_links,
                memory_config=self._get_act_mem_config("wkv_b2", seq_len_local),
                cluster_axis=self.tp_axis,
            )
            ttnn.deallocate(ret)
            ret = head_sharded
        v = self._apply_wkv_b2(ret, seq_len_local)
        ttnn.deallocate(ret)
        return v

    def _gather_kvpe_prefix(
        self,
        kvpe_cache: MlaKvCache,
        cache_batch_idx,
        populated_global: int,
        *,
        block_cyclic_chunk_local: int,
        metadata=None,
        overlap_resources=None,
        gathered_active_below=None,
    ) -> MlaKvCache:
        """On-device read-back of the chunked KVPE prefix for sparse attention, as ONE full-mesh snake
        gather. The cache is ND-sharded / block-cyclic across SP*TP in the op's format (BF16 or packed
        scaled FP8, ROW_MAJOR); sparse_sdpa consumes it replicated and remaps natural-position indices to
        physical block-cyclic pages in-kernel (invP), so the buffer is LEFT in block-cyclic order -- no
        host reorder.

        Each device holds seq_len/(sp*tp) rows in SP-major (sp_coord*tp + tp_coord) order. The snake ring
        gathers with sp_axis outermost (full_mesh_outer_axis), so it reassembles that order directly on
        either SP axis -- no TP-inner stage, no intermediate allocation, and the result lands in the
        persistent worst-case scratch rather than being transient. Same linear chip-major buffer that
        sparse_sdpa decodes with block_cyclic_cache_tp_sharded=True.

        SLOT SELECT IN THE GATHER: the persistent cache's per-chip shape is [B, 1, seq_len_local,
        row_width], B = num_users*num_layers (user-major slots). The all-gather offsets its input pages to
        the active (user, layer) cache slot and packs only that slot's valid prefix into the model-owned
        [1, 1, max_seq_len, row_width] output scratch. It never transports the other B-1 slots, avoiding
        the ~5 GB full-cache gather at 78 layers. The gathered KV is batch-1, so sparse_sdpa needs no
        cache_batch_idx.

        The prefix is rounded to a whole block-cyclic slab; sparse SDPA only dereferences current top-k
        indices, so its unwritten suffix is never consumed."""
        storage = kvpe_cache.storage
        slot_lo = cache_batch_idx if storage.shape[0] > 1 else 0
        multi_slot = storage.shape[0] > 1
        stripes = self.sp_factor * self.tp_factor
        # Block-cyclic storage is meaningful only in whole global slabs; the slab is sp-wide because
        # block_cyclic_chunk_local is the per-SP-ROW width (each chip holds 1/tp of it).
        slab_global = block_cyclic_chunk_local * self.sp_factor
        # Trace-safe extent: populated_global GROWS per chunk, so a capture would bake this chunk's value
        # into the gather's runtime args and every replay would re-gather only the captured prefix, leaving
        # later chunks attending an unpopulated tail. Hand over the chunk start instead and let the reader
        # derive the extent (and its own page partition) on-device from the same closed form the host uses.
        extent_kwargs = (
            {"gathered_prefix_tensor": metadata[1], "gathered_slab_global": slab_global}
            if metadata is not None
            else {
                "gathered_dim_size": min(
                    storage.shape[2] * stripes,
                    ((populated_global + slab_global - 1) // slab_global) * slab_global,
                )
            }
        )
        assert metadata is not None or extent_kwargs["gathered_dim_size"] > 0
        # Trace-safe slot select: hand over the 1-element slot_id (USER id) tensor instead of the host
        # scalar, and let the reader recompose user_id * layer_num + layer_idx on-device. A host
        # input_batch_index is re-patched per dispatch and a replay never re-runs that patch, so every
        # replay would gather the slot that was live at capture time -- while the KV WRITE above, being
        # metadata-driven, lands in the correct slot. Wrong-slot attention, with no error.
        # Single-slot caches keep the scalar form: there is no slot to get wrong.
        slot_meta_kwargs = (
            {
                "input_batch_index_tensor": metadata[0],
                "batch_slot_num_layers": self.layer_num,
                "batch_slot_layer_idx": cache_batch_idx % self.layer_num,
            }
            if metadata is not None and multi_slot
            else {"input_batch_index": slot_lo}
        )
        assert self._sparse_kv_gather_buffer is not None
        # Preconditions of the full-mesh gather -- wrong here means a silently misordered gather.
        # No assert_full_mesh_stripe_order: the gather below passes full_mesh_outer_axis=sp_axis, so it orders its
        # ranks by physical coordinates (SP outermost), the stripe order on either SP axis, not by the cache's
        # row-major label.
        # A cache still declaring the legacy kv-head-on-TP layout reports too few stripes and would
        # under-gather. This is the assertion that catches an allocator which forgot tp_axis.
        assert self._declared_seq_shard_factor(storage) == stripes, (
            f"TP-deduped KVPE cache declares {self._declared_seq_shard_factor(storage)} dim-2 stripes, "
            f"expected sp*tp = {stripes} -- allocate the cache with tp_axis set"
        )
        # One snake across both mesh axes, so only Fabric2D can route it. FABRIC_1D reaches the op and
        # fails its generic neighbor proof instead, which names the symptom rather than this cause.
        fabric = ttnn.get_fabric_config(self.mesh_device)
        assert fabric in (
            ttnn.FabricConfig.FABRIC_2D,
            ttnn.FabricConfig.FABRIC_2D_TORUS_X,
            ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
            ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        ), f"full-mesh KVPE gather requires a 2D fabric config, got {fabric}"
        gather_kwargs = dict(
            dim=2,
            output_tensor=self._sparse_kv_gather_buffer,
            num_links=self.ccl_num_links,
            cluster_axis=None,
            # SP-major stripes: row-major on the mesh at sp_axis=0, column-major at sp_axis=1.
            full_mesh_outer_axis=self.sp_axis,
            **slot_meta_kwargs,
            **extent_kwargs,
        )
        # Externally scheduled resources (#54740): when the caller is overlapping index selection with
        # this gather, the gather runs on its own sub-device core grid and signals through the two
        # semaphores instead of owning the whole compute rectangle. None = the standalone path.
        if gathered_active_below is not None:
            assert metadata is not None, "gathered_active_below reads the chunk start from the metadata"
            gather_kwargs.update(gathered_active_below=gathered_active_below)
        if overlap_resources is not None:
            gather_kwargs.update(
                subdevice_id=overlap_resources.gather_subdevice_id,
                sub_core_grids=overlap_resources.gather_core_grid,
                ready_semaphore=overlap_resources.ready_semaphore,
                data_valid_semaphore=overlap_resources.data_valid_semaphore,
            )
        gathered = ttnn.experimental.high_bw_all_gather(storage, **gather_kwargs)
        return MlaKvCache(
            format=kvpe_cache.format,
            storage=gathered,
            geometry=kvpe_cache.geometry,
        )

    @staticmethod
    def _declared_seq_shard_factor(t) -> int:
        """Product of mesh extents over the axes whose placement shards tensor dim 2 (mirrors the op's
        tensor_dim_shard_factor)."""
        return declared_seq_shard_factor(t)
