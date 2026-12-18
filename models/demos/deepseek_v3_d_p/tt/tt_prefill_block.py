# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
import time
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

from loguru import logger
from transformers.configuration_utils import PretrainedConfig

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.kv_ack import zero_pad_and_ack
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import (
    SAME_CHUNK_NEXT_LAYER,
    PresendStep,
    packed_presend_targets,
)
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    compute_constants,
    extract_mesh_config,
    moe_transport_arg,
    routed_expert_combine_overlap_arg,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe import TtMoe
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, PackedPadding, gate_bias_centered
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import (
    DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
    ROUTED_EXPERT_ACTIVATION_BY_NAME,
    TtRoutedExpert,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import ACTIVATION_SILU
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_enabled
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, MlaKvCacheFormat

# Optional per-layer MLA-vs-FFN host timing (rough ratio only). Gated by TT_PREFILL_BLOCK_TIMING=1.
# Host wall-clock with a device sync bracketing each region, so the syncs serialize the pipeline and
# ABSOLUTE times inflate vs an un-instrumented run — trust the MLA:FFN ratio and the per-layer shape,
# NOT the totals. When off (default) there is no sync and no timing, so normal runs are unperturbed.
# Keyed by global layer_idx -> {"mla": [seconds...], "ffn": [seconds...]} (one entry per forward call).
_BLOCK_TIMING_ENABLED = os.environ.get("TT_PREFILL_BLOCK_TIMING", "0") == "1"
_BLOCK_TIMINGS: dict[int, dict[str, list[float]]] = {}


def reset_block_timings() -> None:
    """Drop all recorded per-layer MLA/FFN samples (e.g. to exclude a warmup iteration)."""
    _BLOCK_TIMINGS.clear()


def get_block_timings() -> dict[int, dict[str, list[float]]]:
    """Per-layer {"mla": [s...], "ffn": [s...]} host-timing samples recorded since the last reset."""
    return _BLOCK_TIMINGS


# Per-axis CCL topology. A scalar applies to both mesh axes; a 2-tuple (row = SP-axis-0,
# col = TP-axis-1) configures each axis independently — e.g. (Ring, Linear) for
# FABRIC_2D_TORUS_Y, where only the SP axis is wrapped into a ring.
PerAxisTopology = Tuple[ttnn.Topology, ttnn.Topology]
TopologyArg = Union[ttnn.Topology, PerAxisTopology]


class TtPrefillBlock(LightweightModule):
    """
    Single transformer block for DeepSeek V3 prefill.

    Constructs and composes: attn_norm → MLA → residual → ffn_norm → FFN/MoE → residual

    Canonical tensor format: [1, 1, seq_len_local, emb_dim_per_tp], TILE_LAYOUT, TP-sharded on last dim.

    State dict keys:
        attn_norm_weight:       torch.Tensor [emb_dim]
        mla_weights:            dict for ttMLA (q_a_proj.weight, q_b_proj.weight, ...)
        ffn_norm_weight:        torch.Tensor [emb_dim]
        For MoE layers (layer_idx >= n_dense_layers):
            gate_weights:           dict with "weight" and "e_score_correction_bias"
            routed_expert_weights:  list[dict] with "gate_proj", "up_proj", "down_proj" per expert
            shared_expert_weights:  dict with "gate_proj", "up_proj", "down_proj"
        For dense layers (layer_idx < n_dense_layers):
            ffn_weights:            dict with "gate_proj", "up_proj", "down_proj"
    """

    @staticmethod
    def check_cache_complete(
        cache_path: Path,
        layer_idx: int,
        is_dense: bool,
        experts_per_chip: int = 8,
        *,
        model_cfg: type | None = None,
        routed_expert_weights_dtype: ttnn.DataType = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        kv_only: bool = False,
        hf_config=None,
    ) -> bool:
        """Check if block cache is complete (norms + MLA + FFN/MoE; attn_norm + MLA KV branch when ``kv_only``).

        ``model_cfg`` is optional but MUST be passed for a LatentMoE model (Kimi-K3): without it this
        cannot know to look for the latent-projection cache files, and would report a cache that is
        missing them as complete. Left optional so existing callers are unaffected.

        routed_expert_weights_dtype: dtype the routed experts were/will be BUILT at.
        as_tensor stamps it into the tensorbin filename, so the completeness check must pin the
        same value it will later request -- otherwise a stale cache at another dtype reports
        complete and the empty placeholder is loaded as the weights.

        ``hf_config`` (the runtime passes it) is the source of every MLA fact, derived as the converter derives
        them: output gate, direct Q, ssmax, kv_a_proj's dtype, no KV branch for a layer that attends to
        another layer's KV (``ttMLA.owns_kv``), and the indexer tensorbins of a sparse layer whose indexer queries come
        from the hidden state (``TtIndexer.queries_from_hidden``) and that owns an indexer (``full``, not a ``shared``
        layer that reuses another's top-k). Without it only the output gate comes from ``model_cfg``: the q_lora
        layout with a KV branch and no SSMax is assumed, and neither KV ownership nor the indexer is checked, as before. (The indexer check is limited to direct-Q
        indexers: the q-latent models' start-up check is left as it was, since DeepSeek-V3.2 has no real cache to prove
        a stricter check on.)

        A model whose MoE is the MoE block alone (``MOE_BLOCK_ONLY``) needs only its routed experts in the cache:
        the block reads the router and the shared expert from the checkpoint.
        """
        prefix = f"layer_{layer_idx}"
        if hf_config is not None:
            from models.demos.deepseek_v3_d_p.tt.mla.indexer import (
                TtIndexer,
                indexer_layer_is_reused,
                resolve_has_indexer,
            )
            from models.demos.deepseek_v3_d_p.tt.mla.rope import has_ssmax

            has_output_gate = bool(getattr(hf_config, "mla_use_output_gate", False))
            direct_q = hf_config.q_lora_rank is None
            ssmax = has_ssmax(hf_config)
            owns_kv = ttMLA.owns_kv(hf_config, layer_idx)
            kv_a_proj_dtype = ttMLA.kv_a_proj_dtype(hf_config)
            has_indexer = (
                TtIndexer.queries_from_hidden(hf_config)
                and resolve_has_indexer(hf_config)
                and not indexer_layer_is_reused(hf_config, layer_idx)
            )
        else:
            # #54836: a cache missing the MLA output gate reported complete, and `ttnn.as_tensor` then loaded a
            # `torch.empty` placeholder as the weights. Only Kimi-K3 sets USE_OUTPUT_GATE.
            has_output_gate = bool(getattr(model_cfg, "USE_OUTPUT_GATE", False))
            # Without the config, the q_lora layout with a KV branch and no SSMax (the runtime passes it; GLM-5.3's MTP
            # check does not, and is that layout).
            direct_q, ssmax, owns_kv, has_indexer, kv_a_proj_dtype = False, False, True, False, ttnn.bfloat8_b

        if not TtDistributedRmsNorm.check_cache_complete(cache_path, f"{prefix}.attn_norm"):
            return False
        if not ttMLA.check_cache_complete(
            cache_path,
            f"{prefix}.mla",
            has_output_gate=has_output_gate,
            kv_only=kv_only,
            direct_q=direct_q,
            ssmax=ssmax,
            owns_kv=owns_kv,
            kv_a_proj_dtype=kv_a_proj_dtype,
            has_indexer=has_indexer and not kv_only,
        ):
            return False
        if kv_only:  # a kv_only block loads no FFN norm and no FFN/MoE
            return True
        if not TtDistributedRmsNorm.check_cache_complete(cache_path, f"{prefix}.ffn_norm"):
            return False

        if is_dense:
            if not TtFfn.check_cache_complete(cache_path, f"{prefix}.ffn"):
                return False
        elif getattr(model_cfg, "MOE_BLOCK_ONLY", False):
            if not TtRoutedExpert.check_cache_complete(
                cache_path, f"{prefix}.routed_expert", experts_per_chip, routed_expert_weights_dtype
            ):
                return False
        else:
            if not TtMoe.check_cache_complete(
                cache_path,
                layer_idx,
                experts_per_chip,
                use_latent_moe=getattr(model_cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None)
                not in (None, getattr(model_cfg, "EMB_SIZE", None)),
                latent_use_norm=getattr(model_cfg, "LATENT_MOE_USE_NORM", True),
                routed_expert_weights_dtype=routed_expert_weights_dtype,
                gate_bias_centered=gate_bias_centered(model_cfg),
            ):
                return False

        return True

    @staticmethod
    def build_ttnn_cache(
        state_dict: dict,
        layer_idx: int,
        cache_path: Path,
        mesh_device: ttnn.MeshDevice,
        config: PretrainedConfig,
        model_cfg: type,
        seq_len: int = 1024,
        dispatch_buffer_capacity_factor: int = 2,
        num_links: int = 2,
        topology: TopologyArg = ttnn.Topology.Linear,
        sp_axis: int = 0,
        tp_axis: int = 1,
        gate_fallback_mode: GateComputeMode = GateComputeMode.HOST_ALL,
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        shared_expert_activations_dtype=ttnn.bfloat16,
        shared_expert_weights_dtype=ttnn.bfloat8_b,
        kv_only: bool = False,
        use_fused_rmsnorm: Optional[bool] = None,
    ):
        """
        Build TTNN cache for this block (norms + MLA + FFN/MoE) without device copy.

        Args:
            state_dict: Layer weights dict
            layer_idx: Layer index
            cache_path: Cache directory
            mesh_device: Mesh device reference
            config: Model config
            model_cfg: Variant static-constants class (DeepSeekV3Config | KimiK27Config)
            ... other args for sub-components
        """
        is_moe = layer_idx >= model_cfg.NUM_DENSE_LAYERS
        emb_dim = config.hidden_size

        logger.info(f"Building TTNN cache for TtPrefillBlock layer {layer_idx} ({'MoE' if is_moe else 'dense'})")

        # Build attn_norm cache
        TtDistributedRmsNorm.build_ttnn_cache(
            torch_weight=state_dict["attn_norm_weight"],
            emb_dim=emb_dim,
            mesh_device=mesh_device,
            cache_path=cache_path,
            cache_name_prefix=f"layer_{layer_idx}.attn_norm",
            cluster_axis=tp_axis,
        )

        # Build MLA cache
        if use_fused_rmsnorm is None:
            use_fused_rmsnorm = (
                getattr(model_cfg, "USE_FUSED_PREFILL_RMSNORM", False)
                and is_blackhole()
                and os.environ.get("PREFILL_FUSED_RMSNORM", "1") != "0"
            )
        ttMLA.build_ttnn_cache(
            state_dict=state_dict.get("mla_weights", {}),
            cache_path=cache_path,
            mesh_device=mesh_device,
            config=config,
            layer_idx=layer_idx,
            seq_len=seq_len,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            kv_only=kv_only,
            use_fused_rmsnorm=use_fused_rmsnorm,
        )

        if kv_only:
            # The kv-only last layer has no ffn_norm / FFN / MoE.
            logger.info(f"Cache built for layer {layer_idx} (kv_only)")
            return

        # Build ffn_norm cache
        TtDistributedRmsNorm.build_ttnn_cache(
            torch_weight=state_dict["ffn_norm_weight"],
            emb_dim=emb_dim,
            mesh_device=mesh_device,
            cache_path=cache_path,
            cache_name_prefix=f"layer_{layer_idx}.ffn_norm",
            cluster_axis=tp_axis,
        )

        # Build FFN or MoE cache
        if is_moe:
            # Use static method (no device copy!)
            mesh_config = extract_mesh_config(mesh_device, sp_axis)
            sp_factor = mesh_device.shape[sp_axis]
            seq_len_per_chip = seq_len // sp_factor
            experts_per_chip, _, _, _ = compute_constants(
                seq_len_per_chip,
                model_cfg.NUM_ROUTED_EXPERTS,
                model_cfg.NUM_EXPERTS_PER_TOKEN,
                mesh_device.get_num_devices(),
                mesh_config.dispatch_group_size,
                dispatch_buffer_capacity_factor,
            )

            # The MoE block takes its router and shared expert from the checkpoint. Keep the
            # full cache for models that also support TtMoe, even when they default to the block.
            block_only = getattr(model_cfg, "MOE_BLOCK_ONLY", False)
            TtMoe.build_ttnn_cache(
                gate_weights=None if block_only else state_dict.get("gate_weights"),
                routed_expert_weights=state_dict.get("routed_expert_weights"),
                shared_expert_weights=None if block_only else state_dict.get("shared_expert_weights"),
                experts_per_chip=experts_per_chip,
                emb_dim=emb_dim,
                hidden_dim=model_cfg.MOE_INTERMEDIATE_SIZE,
                mesh_device=mesh_device,
                routed_expert_weights_dtype=routed_expert_weights_dtype,
                shared_expert_weights_dtype=shared_expert_weights_dtype,
                cache_path=cache_path,
                layer_idx=layer_idx,
                # Must match _build_moe's reads: omitting them caches the shared expert at the wrong
                # intermediate, which regenerates as a plausible-but-wrong cache rather than an error.
                shared_hidden_dim=getattr(model_cfg, "SHARED_EXPERT_INTERMEDIATE_SIZE", None),
                routed_emb_dim=getattr(model_cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None),
                latent_weights=None if block_only else state_dict.get("latent_weights"),
                latent_use_norm=getattr(model_cfg, "LATENT_MOE_USE_NORM", True),
                gate_bias_centered=gate_bias_centered(model_cfg),
                sp_axis=sp_axis,
            )
        else:
            # Use static method (no device copy!)
            TtFfn.build_ttnn_cache(
                torch_weights=state_dict.get("ffn_weights"),
                mesh_device=mesh_device,
                cache_path=cache_path,
                cache_name_prefix=f"layer_{layer_idx}.ffn",
                tp_axis=tp_axis,
            )

        logger.info(f"Cache built for layer {layer_idx}")

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        config: PretrainedConfig,
        model_cfg: type,
        state_dict: dict,
        layer_idx: int,
        seq_len: int,
        dispatch_buffer_capacity_factor: int = 2,
        num_links: int = 1,
        topology: TopologyArg = ttnn.Topology.Linear,
        sp_axis: int = 0,
        tp_axis: int = 1,
        is_balanced: bool = False,
        gate_fallback_mode: GateComputeMode = GateComputeMode.HOST_ALL,
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        shared_expert_activations_dtype=ttnn.bfloat16,
        shared_expert_weights_dtype=ttnn.bfloat8_b,
        weight_cache_path: Optional[Path] = None,
        is_chunked: bool = False,
        slot_num: int = 1,
        layer_num: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        kv_only: bool = False,
        next_kv_only: bool = False,
        indexer_key_only: bool = False,
        routing_use_l1_small_for_semaphores: bool = False,
        tp_shard_kv: Optional[bool] = None,
        sparse_kv_cache_format: MlaKvCacheFormat = MlaKvCacheFormat.BF16_RM,
        overlap_shared_expert_with_dispatch: bool = True,
        first_layer_idx: Optional[int] = None,
        llama4_scale_cache: Optional[dict] = None,
        use_fused_rmsnorm: Optional[bool] = None,
        forward_chunks: int = 1,
        moe_impl: Optional[str] = None,
        mla_cls: Optional[type] = None,
    ):
        super().__init__()
        # Packed forward (forward_packed): `forward_chunks` chunks of `seq_len` tokens back to back. The
        # attention half runs per chunk and keeps the per-chunk sizing; the FFN half (ffn_norm, MoE / dense
        # FFN) runs once over all forward_chunks * seq_len tokens and is sized for them.
        assert forward_chunks >= 1, f"forward_chunks must be positive, got {forward_chunks}"
        self.forward_chunks = forward_chunks
        self.routing_use_l1_small_for_semaphores = routing_use_l1_small_for_semaphores
        # Overlap the shared expert with dispatch via a sub-device manager (default). Must be False
        # for ttnn trace capture: load/clear_sub_device_manager resets worker state inside forward,
        # which begin_trace_capture forbids.
        self.overlap_shared_expert_with_dispatch = overlap_shared_expert_with_dispatch
        # In chunked prefill the flat KV-cache slot is cache_user_id * layer_num + cache_layer_idx, so
        # layer_num must be the model's actual layer count — there is no safe default to fall back to.
        assert not is_chunked or layer_num is not None, "chunked prefill requires layer_num (model layer count)"
        self.mesh_device = mesh_device
        self.num_links = num_links
        # Per-axis CCL topology. A (mesh axis 0, mesh axis 1) tuple configures each mesh axis
        # independently; a scalar applies to both. The single-axis torus fabrics wrap ONLY the SP
        # axis into a ring (FABRIC_2D_TORUS_Y when SP is on mesh axis 0, FABRIC_2D_TORUS_X on a 4x4
        # stage where SP is on axis 1), so TP-axis collectives (RMS-norm, MLA, dense-FFN all-gather — all
        # on cluster_axis=tp_axis) must stay Linear even when the SP-axis MoE dispatch/combine
        # run Ring. Applying Ring to the unwrapped TP axis deadlocks: get_usable_topology keeps
        # Ring (the coords span the axis) and the all-gather waits forever on a wrap link that
        # has no physical fabric edge. MoE receives the full `topology` and splits row/col itself.
        assert (
            not isinstance(topology, tuple) or len(topology) == 2
        ), f"per-axis topology must be a 2-tuple (mesh axis 0, mesh axis 1), got {topology!r}"
        tp_topology = topology[tp_axis] if isinstance(topology, tuple) else topology
        self.topology = tp_topology  # forward()'s dense-FFN all-gather is on the TP axis
        self.tp_axis = tp_axis
        self.kv_only = kv_only
        self.is_moe = layer_idx >= model_cfg.NUM_DENSE_LAYERS

        emb_dim = config.hidden_size

        logger.info(
            f"Building TtPrefillBlock layer_idx={layer_idx} "
            f"({'MoE' if self.is_moe else 'dense'}, kv_only={kv_only})"
        )

        # A caller can enable fusion for any model or override its default.
        # Eager execution and trace capture use the same operator; the op validates shapes.
        if use_fused_rmsnorm is None:
            use_fused_rmsnorm = (
                getattr(model_cfg, "USE_FUSED_PREFILL_RMSNORM", False)
                and is_blackhole()
                and is_chunked
                and os.environ.get("PREFILL_FUSED_RMSNORM", "1") != "0"
            )

        # --- Attention norm ---
        # Mistral-Small-4 at 640 rows/device: the 2D post-all-gather split (one tile row per core) runs
        # the normalize on 80 cores instead of 20, 17.9 us vs 33.9 per norm. Bit-identical to the 1D path.
        use_mistral4_2d_post_norm = (
            is_blackhole()
            and seq_len // mesh_device.shape[sp_axis] == 640
            and config.num_attention_heads == 32
            and config.q_lora_rank == 1024
        )
        use_glm53_l1_attn_norm = (
            is_blackhole()
            and is_chunked
            and seq_len // mesh_device.shape[sp_axis] == 640
            and config.num_attention_heads == 64
            and config.q_lora_rank == 2048
            and getattr(config, "indexer_types", None) is not None
        )
        self.attn_norm = TtDistributedRmsNorm(
            mesh_device=mesh_device,
            emb_dim=emb_dim,
            torch_weight=state_dict.get("attn_norm_weight"),  # None if cache exists
            epsilon=config.rms_norm_eps,
            cluster_axis=tp_axis,
            num_links=num_links,
            topology=tp_topology,
            weight_cache_path=weight_cache_path,
            cache_name_prefix=f"layer_{layer_idx}.attn_norm",
            use_fused=use_fused_rmsnorm,
            output_memcfg=ttnn.L1_MEMORY_CONFIG if use_glm53_l1_attn_norm else None,
            post_use_2d_core_grid=use_mistral4_2d_post_norm,
        )

        # --- MLA ---
        # In chunked prefill the MLA's seq_len sizes the gathered-KV ring buffer (= full per-user
        # cache length), while the block's seq_len is the per-chunk size used by the MoE/FFN dispatch
        # buffers. They are equal in the single-shot path (max_seq_len is None).
        # mla_cls: ttMLA or a model variant's subclass of it that adds a mode of the same layer (GLM-5.4's loop
        # layers, TtGlm54LoopMLA); None means ttMLA, looked up here at call time rather than bound as the
        # default at import, so a caller (or test) that replaces this module's ttMLA reaches it.
        self.mla = (mla_cls or ttMLA)(
            config,
            state_dict.get("mla_weights", {}),  # Empty dict if cache exists
            mesh_device,
            layer_idx=layer_idx,
            seq_len=max_seq_len if max_seq_len is not None else seq_len,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            # Pass the full per-axis topology: MLA's q/kv/wo CCLs use the TP element (cluster_axis=
            # tp_axis), but its ring-attention SDPA runs on the SP axis and needs the SP element.
            topology=topology,
            is_balanced=is_balanced,
            weight_cache_path=weight_cache_path,
            is_chunked=is_chunked,
            active_seq_len=seq_len,
            slot_num=slot_num,
            layer_num=layer_num,
            kv_only=kv_only,
            next_kv_only=next_kv_only,
            indexer_key_only=indexer_key_only,
            sparse_kv_cache_format=sparse_kv_cache_format,
            first_layer_idx=first_layer_idx,
            llama4_scale_cache=llama4_scale_cache,
            tp_shard_kv=tp_shard_kv,
            use_fused_rmsnorm=use_fused_rmsnorm,
        )

        if kv_only:
            # Last layer: no FFN norm, no FFN/MoE. Forward returns after MLA.
            return

        # --- FFN norm ---
        self.ffn_norm = TtDistributedRmsNorm(
            mesh_device=mesh_device,
            emb_dim=emb_dim,
            torch_weight=state_dict.get("ffn_norm_weight"),  # None if cache exists
            epsilon=config.rms_norm_eps,
            cluster_axis=tp_axis,
            num_links=num_links,
            topology=tp_topology,
            weight_cache_path=weight_cache_path,
            cache_name_prefix=f"layer_{layer_idx}.ffn_norm",
            use_fused=use_fused_rmsnorm,
            # The 2D split is tuned for 640 rows per device; a packed forward's FFN half has more.
            post_use_2d_core_grid=use_mistral4_2d_post_norm and forward_chunks == 1,
        )

        # --- FFN (MoE or dense) ---
        # (the MoE block's C++ ops - router, shared expert and routed experts in one call,
        # tt/moe_block/moe_block_ffn.py; the gate / shared expert from the checkpoint, the routed experts from this
        # cache's TtMoe tensorbins): the model's default MoE, tt/moe_impl.py)
        self.moe_block = self.is_moe and moe_block_enabled(model_cfg, moe_impl)
        if self.moe_block:
            from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn

            self.ffn = TtMoEBlockFfn(
                mesh_device,
                model_cfg,
                layer_idx,
                hf_config=config,
                cache_path=weight_cache_path,
                state_dict=state_dict,  # (host MoE weights, when the caller gives them: the synthetic-weight tests)
                options=MoEBlockFfnOptions(sp_axis=sp_axis),
            )
        elif self.is_moe:
            self.ffn = self._build_moe(
                mesh_device=mesh_device,
                model_cfg=model_cfg,
                config=config,
                state_dict=state_dict,
                seq_len=seq_len * forward_chunks,
                sp_axis=sp_axis,
                emb_dim=emb_dim,
                num_links=num_links,
                topology=topology,
                gate_fallback_mode=gate_fallback_mode,
                routed_expert_activations_dtype=routed_expert_activations_dtype,
                routed_expert_weights_dtype=routed_expert_weights_dtype,
                shared_expert_activations_dtype=shared_expert_activations_dtype,
                shared_expert_weights_dtype=shared_expert_weights_dtype,
                weight_cache_path=weight_cache_path,
                layer_idx=layer_idx,
                dispatch_buffer_capacity_factor=dispatch_buffer_capacity_factor,
                routing_use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
                is_balanced=is_balanced,
                overlap_shared_expert_with_dispatch=self.overlap_shared_expert_with_dispatch,
            )
        else:
            # emb_dim/hidden_dim default to DSv3/Kimi's 7168/18432 in TtFfn; pass the variant's real dims
            # so GLM-5.3 (hidden 6144, dense intermediate 12288) doesn't inherit the 7168 default. emb_dim
            # is always safe (== default for 7168-dim models); hidden_dim only overrides when the config
            # exposes intermediate_size (GLM does; DSv3/Kimi fall back to the TtFfn default).
            _dense_ffn_kwargs = {}
            if getattr(config, "intermediate_size", None):
                _dense_ffn_kwargs["hidden_dim"] = config.intermediate_size
            self.ffn = TtFfn(
                mesh_device=mesh_device,
                torch_weights=state_dict.get("ffn_weights"),  # None if cache exists
                emb_dim=emb_dim,
                num_links=num_links,
                topology=tp_topology,  # dense FFN all-gather/reduce-scatter run on the TP axis
                tp_axis=tp_axis,
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"layer_{layer_idx}.ffn",
                # Same rule as the MoE shared expert in _build_moe: only Kimi-K3 names a
                # non-SiLU activation here (#53625).
                activation=getattr(model_cfg, "DENSE_FFN_ACTIVATION", ACTIVATION_SILU),
                situ_beta=getattr(model_cfg, "ACTIVATION_SITU_BETA", None),
                situ_linear_beta=getattr(model_cfg, "ACTIVATION_SITU_LINEAR_BETA", None),
                clamped_silu_glu_limit=getattr(model_cfg, "SWIGLU_LIMIT", None),
                fuse_tp_collectives=getattr(model_cfg, "FUSE_DENSE_FFN_TP_COLLECTIVES", False),
                **_dense_ffn_kwargs,
            )
            if self.ffn.fuses_tp_collectives:
                # Over all forward_chunks chunks' rows at once.
                self.ffn.prepare_fused(seq_len * forward_chunks // mesh_device.shape[sp_axis])

    @staticmethod
    def _build_moe(
        mesh_device,
        model_cfg,
        config,
        state_dict,
        seq_len,
        sp_axis,
        emb_dim,
        num_links,
        topology: TopologyArg,
        gate_fallback_mode,
        routed_expert_activations_dtype,
        routed_expert_weights_dtype,
        shared_expert_activations_dtype,
        shared_expert_weights_dtype,
        dispatch_buffer_capacity_factor,
        weight_cache_path=None,
        layer_idx=0,
        routing_use_l1_small_for_semaphores=False,
        is_balanced=False,
        overlap_shared_expert_with_dispatch=True,
    ):
        mesh_config = extract_mesh_config(mesh_device, sp_axis)
        sp_factor = mesh_device.shape[sp_axis]
        seq_len_per_chip = seq_len // sp_factor

        (
            experts_per_chip,
            metadata_len,
            max_dispatch_buffer_token_size,
            max_dispatched_tokens_per_expert,
        ) = compute_constants(
            seq_len_per_chip,
            model_cfg.NUM_ROUTED_EXPERTS,
            model_cfg.NUM_EXPERTS_PER_TOKEN,
            mesh_device.get_num_devices(),
            mesh_config.dispatch_group_size,
            dispatch_buffer_capacity_factor,
        )

        return TtMoe(
            mesh_device=mesh_device,
            dispatch_group_size=mesh_config.dispatch_group_size,
            num_dispatch_groups=mesh_config.num_dispatch_groups,
            experts_per_chip=experts_per_chip,
            num_routed_experts=model_cfg.NUM_ROUTED_EXPERTS,
            num_experts_per_tok=model_cfg.NUM_EXPERTS_PER_TOKEN,
            metadata_len=metadata_len,
            max_dispatched_tokens_per_expert=max_dispatched_tokens_per_expert,
            max_dispatch_buffer_token_size=max_dispatch_buffer_token_size,
            seq_len_per_chip=seq_len_per_chip,
            emb_dim=emb_dim,
            hidden_dim=model_cfg.MOE_INTERMEDIATE_SIZE,
            # getattr because every other model config lacks these; None makes TtMoe fall back.
            routed_emb_dim=getattr(model_cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None),
            # Absent on the models whose routed-expert shape never favours the composite, so
            # they keep the single-op path rather than paying a second dispatch for nothing.
            routed_expert_hybrid_token_threshold=getattr(model_cfg, "ROUTED_EXPERT_HYBRID_TOKEN_THRESHOLD", None),
            shared_hidden_dim=getattr(model_cfg, "SHARED_EXPERT_INTERMEDIATE_SIZE", None),
            latent_weights=state_dict.get("latent_weights"),  # None if cache exists
            latent_use_norm=getattr(model_cfg, "LATENT_MOE_USE_NORM", True),
            # Same source as the block's attn_norm and ffn_norm, so the three cannot disagree.
            rms_norm_eps=config.rms_norm_eps,
            max_gate_seq_len_per_chip=getattr(model_cfg, "MAX_GATE_SEQ_LEN_PER_CHIP", None),
            # Only configs that opt in (Kimi K2.7, GLM 5.3, Mistral Small 4) overlap the routed expert with
            # combine_fabric2d.
            overlap_routed_expert_with_combine=routed_expert_combine_overlap_arg(model_cfg),
            # Likewise only configs that opt in (Kimi K2.7, GLM 5.3) run dispatch_fabric2d / combine_fabric2d.
            moe_transport=moe_transport_arg(model_cfg),
            dispatch_fwd_vc_pages=model_cfg.MOE_FWD_VC_PAGES,
            combine_fwd_vc_pages=model_cfg.MOE_FWD_VC_PAGES,
            num_links=num_links,
            topology=topology,
            routed_expert_weights=state_dict.get("routed_expert_weights"),  # None if cache exists
            shared_expert_weights=state_dict.get("shared_expert_weights"),  # None if cache exists
            routed_expert_activations_dtype=routed_expert_activations_dtype,
            routed_expert_weights_dtype=routed_expert_weights_dtype,
            # Kimi-K3 is the only config that names one; everything else defaults to SiLU.
            routed_expert_activation=ROUTED_EXPERT_ACTIVATION_BY_NAME[
                getattr(model_cfg, "ROUTED_EXPERT_ACTIVATION", "silu")
            ],
            shared_expert_activations_dtype=shared_expert_activations_dtype,
            shared_expert_weights_dtype=shared_expert_weights_dtype,
            # Kimi-K3 names "situ" here too (#53625); every other config defaults to SiLU. The
            # betas are only read on the SiTU path, so getattr(None) is fine for everyone else.
            shared_expert_activation=getattr(model_cfg, "SHARED_EXPERT_ACTIVATION", ACTIVATION_SILU),
            shared_expert_situ_beta=getattr(model_cfg, "ACTIVATION_SITU_BETA", None),
            shared_expert_situ_linear_beta=getattr(model_cfg, "ACTIVATION_SITU_LINEAR_BETA", None),
            shared_expert_clamped_silu_glu_limit=getattr(model_cfg, "SWIGLU_LIMIT", None),
            # Only DeepSeek-V4 names one; None keeps the gate config's sigmoid default.
            gate_score_func=getattr(model_cfg, "SCORE_FUNC", None),
            gate_weights=state_dict.get("gate_weights"),  # None if cache exists
            gate_bias_centered=gate_bias_centered(model_cfg),
            # DeepSeek-V4 hash layers route via a frozen tid2eid[input_ids] table; None elsewhere.
            gate_hash_table=state_dict.get("hash_table"),
            gate_fallback_mode=gate_fallback_mode,
            n_expert_groups=model_cfg.NUM_EXPERT_GROUPS,
            n_limited_groups=model_cfg.NUM_LIMITED_GROUPS,
            route_scale=model_cfg.ROUTE_SCALE,
            weight_cache_path=weight_cache_path,
            layer_idx=layer_idx,
            overlap_shared_expert_with_dispatch=overlap_shared_expert_with_dispatch,
            routing_use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
            is_balanced=is_balanced,
            sp_axis=sp_axis,
        )

    def set_trace_controller(self, controller):
        """Forward a SubDeviceTraceController to this block's MoE (sub-device-swap segmentation) and to
        its MLA (per-layer migration-ack segmentation; only acts when the controller carries an ack
        callback). No-op for dense / kv-only FFNs, whose FFN has no sub-device overlap to trace around.

        Both dense-MLA and sparse/DSA (indexer) blocks are traceable — see
        TtPrefillTransformer.set_trace_controller."""
        # Stored so the block's migration-ack site (below, in forward) can route through the controller
        # (trace path) instead of calling on_layer_complete directly — see the ack comment in forward.
        self._trace_controller = controller
        ffn = getattr(self, "ffn", None)
        if ffn is not None and hasattr(ffn, "set_trace_controller"):
            ffn.set_trace_controller(controller)
        mla = getattr(self, "mla", None)
        if mla is not None and hasattr(mla, "set_trace_controller"):
            mla.set_trace_controller(controller)

    def release_sub_device_managers(self):
        """Remove this block's registered overlap managers before mesh close (no-op otherwise)."""
        ffn = getattr(self, "ffn", None)
        if ffn is not None and hasattr(ffn, "release_sub_device_manager"):
            ffn.release_sub_device_manager()
        mla = getattr(self, "mla", None)
        if mla is not None and hasattr(mla, "release_sparse_mla_overlap_manager"):
            mla.release_sparse_mla_overlap_manager()

    def forward(
        self,
        x: ttnn.Tensor,
        rope_tensors: dict,
        kvpe_cache: MlaKvCache,
        cache_layer_idx: int = 0,
        return_kv_cache: bool = False,
        return_intermediates: bool = False,
        d2h_service=None,
        metadata_msg: Optional[ttnn.Tensor] = None,
        on_layer_complete: Optional[Callable[[int], None]] = None,
        on_layer_hidden: Optional[Callable[[int, ttnn.Tensor], None]] = None,
        actual_start: Optional[int] = None,
        actual_end: Optional[int] = None,
        cache_user_id: int = 0,
        return_kv_intermediates: bool = False,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        indexer_indices: Optional[ttnn.Tensor] = None,
        return_indexer_indices: bool = False,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        metadata: Optional[ttnn.Tensor] = None,
        ack_layer_idx: Optional[int] = None,
        ack_alias_layer_ids: tuple = (),
        force_kv_only: bool = False,
        next_step=SAME_CHUNK_NEXT_LAYER,
        attention: Optional[Callable] = None,
        kv_record: Optional[ttnn.Tensor] = None,
    ):
        """
        Args:
            x: [1, 1, seq_len_local, emb_dim_per_tp] TILE_LAYOUT, TP-sharded
            rope_tensors: dict with keys "cos_matrix", "sin_matrix", "trans_matrix"
            return_kv_cache: if True, also return KVPE cache from MLA
            return_intermediates: if True, forward to TtMoe so it runs its
                intermediates-gated checks (per-chip dispatch buffer overflow,
                region-offset bounds). Has no effect on dense layers.
            d2h_service: optional service used to send a layer-ack completion signal back to host once
                this layer's KV cache has been populated on device. In chunked prefill, after MLA writes
                the chunk this block zeros the pad window past actual_end, then enqueues the ack via the
                outbound_socket_service_sync device op on the same CQ — no host sync. This is the
                single-host (LayerAckService) ack path; mutually exclusive with on_layer_complete.
            metadata_msg: the chunk's PrefillMetadata device tensor sent as the ack record; required when
                d2h_service is set. Distinct from `metadata`: metadata_msg is the socket record handed to
                the host, `metadata` is the per-element scalar triple read by the on-device ops.
            on_layer_complete: optional per-layer migration ack fired on the HOST. In chunked prefill,
                after MLA writes the chunk this block zeros the pad window past actual_end, flushes, then
                fires this. Used by pipelined prefill (the layer-completion router), which the device-side
                d2h_service path does not cover.
            ack_layer_idx: global layer id this block acks under, overriding its own. MTP replays one
                block per level, so each level needs a distinct id on the host-callback path.
            ack_alias_layer_ids: global layer ids acked right after this block's own, for table rows
                that alias its KV (decode MTP levels past the ones prefill computes).
            on_layer_hidden: optional tap fired at the END of the block with (GLOBAL layer index, output
                residual x) — for consumers that need the post-FFN hidden (e.g. the DFlash drafter
                matching target_layer_ids). NOT fired for kv_only blocks (no output). The callback must
                not free/mutate x — it flows on to the next layer.
            actual_start: chunked-prefill absolute KV pos of this chunk's first real token (the cache
                write offset = cumulative valid-KV count before it; None for single-shot). Selects
                MLA's chunked path; requires the block to have been built with is_chunked=True.
            actual_end: absolute KV pos past this chunk's last real token (the migration pad-zero boundary).
            cache_user_id: chunked-prefill cache slot index (user-major batch).
            return_kv_intermediates: if True, MLA surfaces its 4 KV stages (tt_kv, tt_kv_nope,
                tt_kv_rope, tt_kvpe) and this returns (output_tensor, kv_intermediates_dict) — also
                carrying post_mla_residual + post_attn_norm — instead of (output_tensor, kv_cache).
            actual_isl: actual (unpadded) count of real tokens; threaded to the MoE FFN for
                padding-aware routing. Paired with actual_start there: under chunked prefill the MoE
                sees the ROTATED block-cyclic layout, so the per-chip real-token split depends on
                BOTH values (see MoeGate.build_padding_config).
            padding_side: "right" or "left"; threaded to the MoE FFN for padding-aware routing.
            next_step: the sparse-KV dispatch's pre-send target (ttMLA.forward).
            attention: an attention core run instead of MLA's own (ttMLA.forward), for a model variant's mode of
                this layer (GLM-5.4's loop pass 2).
            force_kv_only: run this one call KV-only on top of the construction-time flag -- MLA
                fills the cache and returns, no FFN/MoE, no block output. For MTP's last level.
            kv_record: the chunk's KV record of the layer this one attends to (ttMLA.forward), exactly when
                this layer owns no KV. A KV source leaves its own in self.mla (ttMLA.take_kv_record).

        Returns:
            (output_tensor, kv_cache) where kv_cache is a host tensor or None, or
            (output_tensor, kv_intermediates_dict) when return_kv_intermediates=True.
        """
        kv_only = self.kv_only or force_kv_only
        # Optional MLA-vs-FFN host timing (TT_PREFILL_BLOCK_TIMING=1). Bracket each region with a device
        # sync so the wall-clock reflects device work; disabled by default (no sync, no perturbation).
        # Skip kv_only layers (they run no FFN and return early below).
        _timing = _BLOCK_TIMING_ENABLED and not kv_only
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_start = time.perf_counter()

        x, mla_indices, kv_intermediates = self._attention_half(
            x,
            rope_tensors,
            kvpe_cache,
            cache_layer_idx=cache_layer_idx,
            d2h_service=d2h_service,
            metadata_msg=metadata_msg,
            on_layer_complete=on_layer_complete,
            actual_start=actual_start,
            actual_end=actual_end,
            cache_user_id=cache_user_id,
            return_kv_intermediates=return_kv_intermediates,
            indexer_indices=indexer_indices,
            return_indexer_indices=return_indexer_indices,
            index_kv_cache=index_kv_cache,
            metadata=metadata,
            ack_layer_idx=ack_layer_idx,
            ack_alias_layer_ids=ack_alias_layer_ids,
            kv_only=kv_only,
            next_step=next_step,
            attention=attention,
            kv_record=kv_record,
        )

        if kv_only:
            kv_cache = (
                ttMLA.kv_cache_to_host(kvpe_cache, self.mesh_device, sp_axis=self.mla.sp_axis)
                if return_kv_cache
                else None
            )
            if return_indexer_indices:
                return None, kv_cache, None
            return None, kv_cache

        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_mla = time.perf_counter()
        if return_kv_intermediates:
            # post-MLA residual (x + mla_out), TP-sharded on hidden.
            kv_intermediates["post_mla_residual"] = ttnn.clone(x)

        x = self._ffn_half(
            x,
            kv_intermediates=kv_intermediates,
            return_intermediates=return_intermediates,
            actual_isl=actual_isl,
            padding_side=padding_side,
            actual_start=actual_start,
            metadata=metadata,
            cache_user_id=cache_user_id,
        )
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_ffn = time.perf_counter()
            rec = _BLOCK_TIMINGS.setdefault(self.mla.layer_idx, {"mla": [], "ffn": []})
            rec["mla"].append(_t_mla - _t_start)  # attn_norm + MLA + residual
            rec["ffn"].append(_t_ffn - _t_mla)  # ffn_norm + (MoE|dense FFN) + residual

        # Post-FFN output-residual tap (e.g. the DFlash drafter): fire with this block's GLOBAL layer
        # index (self.mla.layer_idx) and its final output residual. Not reached for kv_only blocks (they
        # returned above with no output). The callback must NOT free/mutate x — it flows to the next layer.
        if on_layer_hidden is not None:
            on_layer_hidden(self.mla.layer_idx, x)

        if return_kv_intermediates:
            if return_indexer_indices:
                return x, kv_intermediates, mla_indices
            return x, kv_intermediates

        kv_cache = (
            ttMLA.kv_cache_to_host(kvpe_cache, self.mesh_device, sp_axis=self.mla.sp_axis) if return_kv_cache else None
        )
        if return_indexer_indices:
            return x, kv_cache, mla_indices
        return x, kv_cache

    def forward_packed(
        self,
        x: ttnn.Tensor,
        rope_tensors: dict,
        kvpe_cache: MlaKvCache,
        chunks: list,
        cache_layer_idx: int = 0,
        return_intermediates: bool = False,
        on_layer_complete: Optional[Callable[[int, object], None]] = None,
        on_layer_hidden: Optional[Callable[[int, ttnn.Tensor], None]] = None,
        indexer_indices: Optional[list] = None,
        return_indexer_indices: bool = False,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        metadata: Optional[list] = None,
        padding_config: Optional[PackedPadding] = None,
        zero_pad: bool = False,
        ack_layer_idx: Optional[int] = None,
        ack_alias_layer_ids: tuple = (),
        force_kv_only: bool = False,
        active_chunks: Optional[int] = None,
        d2h_service=None,
        ack_records: Optional[list] = None,
    ):
        """One packed forward: ``chunks`` (PrefillChunk) back to back, ``x.shape[2] // len(chunks)`` rows each.

        The attention half (attn_norm, MLA, KV write, residual) runs once per non-empty chunk on that chunk's
        rows, against its slot_id and actual_start; an empty chunk's rows pass through untouched. The FFN half
        (ffn_norm, MoE or dense FFN, residual) then runs ONCE over all rows, with the MoE skipping each chunk's
        pad rows. Eager by default; ``metadata`` selects the traced form.

        on_layer_complete: host completion callback, fired as (global layer index, chunk) once per non-empty
            chunk after that chunk's KV is written, so a consumer can retire each chunk separately.
        indexer_indices: GLM-5.3 reuse, one entry per chunk (None for an empty chunk) from the last "full"
            layer; None when this layer computes its own.
        metadata: the traced form. One ChunkMetadata per chunk position, read on device; ``chunks`` is then
            unused (None). Positions below ``active_chunks`` run their attention half; the caller points any
            empty one among them at a scratch slot. Requires ``padding_config``, the persistent MoE padding
            config, and no host ack.
        padding_config: the MoE padding (PackedPadding) for the whole forward, built once by the caller for every
            layer (TtPrefillTransformer.forward_packed, packed_padding); None when every row is real.
        zero_pad: zero each chunk's KV pad window, acking only through d2h_service.
        d2h_service / ack_records: chunk position k, if it runs its attention half, sends its persistent 12 B
            record ``ack_records[k]`` after its KV write and pad-zero.
        ack_layer_idx / ack_alias_layer_ids / force_kv_only: as in forward(), for the MTP block TtMTPPredictor
            replays once per level.
        active_chunks: traced form only. The forward's first ``active_chunks`` positions hold its real chunks and
            the rest are empty (validate_chunks puts empties at the tail): the empty positions' rows pass through
            without the attention half, as in the eager form. None: every position runs its attention half.

        Returns:
            (x, kv_cache=None) or, with return_indexer_indices, (x, None, per-chunk indices list). x is None
            for a kv_only block.
        """
        traced = metadata is not None
        n = len(metadata) if traced else len(chunks)
        assert n == self.forward_chunks, f"{n} chunks for a block built for {self.forward_chunks}"
        assert active_chunks is None or (traced and 1 <= active_chunks <= n), f"active_chunks={active_chunks}"
        active = n if active_chunks is None else active_chunks
        assert not traced or (padding_config is not None and on_layer_complete is None)
        assert d2h_service is None or (ack_records is not None and len(ack_records) == n)
        assert d2h_service is None or on_layer_complete is None, "d2h_service and on_layer_complete are exclusive"
        assert indexer_indices is None or len(indexer_indices) == n
        rows = x.shape[2] // n
        assert rows * n == x.shape[2], f"{x.shape[2]} rows do not split into {n} chunks"
        kv_only = self.kv_only or force_kv_only
        # Same TT_PREFILL_BLOCK_TIMING split as forward(): "mla" covers every chunk's attention half, "ffn"
        # the one FFN half over all rows.
        _timing = _BLOCK_TIMING_ENABLED and not kv_only
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_start = time.perf_counter()

        # The sparse KV dispatch (shared layers) fills each attention step's buffer beside the step before it.
        runs = [k < active for k in range(n)] if traced else [not c.is_empty for c in chunks]
        presend_targets = packed_presend_targets(runs)
        first_step = min(presend_targets, default=None)
        outs, chunk_indices = [], []
        for k in range(n):
            chunk = None if traced else chunks[k]
            if traced and k >= active:
                # The empty tail passes through as one slice: no attention, no KV write.
                if k == active and not kv_only:
                    outs.append(ttnn.slice(x, (0, 0, k * rows, 0), (1, 1, n * rows, x.shape[-1])))
                chunk_indices.append(None)
                continue
            x_k = ttnn.slice(x, (0, 0, k * rows, 0), (1, 1, (k + 1) * rows, x.shape[-1]))
            if not traced and chunk.is_empty:
                outs.append(x_k)
                chunk_indices.append(None)
                continue
            next_step = self._packed_next_step(
                presend_targets[k],
                chunks=chunks,
                metadata=metadata,
                indexer_indices=indexer_indices,
                own=k,
                chunk_indices=chunk_indices,
            )
            out_k, idx_k, _ = self._attention_half(
                x_k,
                rope_tensors,
                kvpe_cache,
                cache_layer_idx=cache_layer_idx,
                on_layer_complete=(
                    None if on_layer_complete is None else (lambda layer, c=chunk: on_layer_complete(layer, c))
                ),
                actual_start=None if traced else chunk.actual_start,
                actual_end=None if traced else chunk.actual_end,
                cache_user_id=0 if traced else chunk.slot_id,
                indexer_indices=None if indexer_indices is None else indexer_indices[k],
                return_indexer_indices=return_indexer_indices,
                index_kv_cache=index_kv_cache,
                metadata=metadata[k] if traced else None,
                kv_only=kv_only,
                d2h_service=d2h_service,
                metadata_msg=None if d2h_service is None else ack_records[k],
                zero_pad_only=zero_pad and d2h_service is None,
                next_step=next_step,
                # Injected indices are new to the dispatch planner once per forward, at its first step.
                new_indices=k == first_step,
                ack_layer_idx=ack_layer_idx,
                ack_alias_layer_ids=ack_alias_layer_ids,
            )
            ttnn.deallocate(x_k)
            outs.append(out_k)
            if (
                idx_k is not None
                and indexer_indices is None
                and self.mla.tp_factor > 1
                and not self.mla._needs_head_to_seq_reshard
            ):
                # A head-sharded TP>1 indexer (e.g. 64 heads at TP=2) returns its gathered top-k in a shared
                # all-gather buffer that the next chunk's gather overwrites; keep this chunk's copy.
                idx_k = ttnn.clone(idx_k)
            chunk_indices.append(idx_k)

        if kv_only:
            return (None, None, chunk_indices) if return_indexer_indices else (None, None)

        x = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        if len(outs) > 1:
            for out in outs:
                ttnn.deallocate(out)
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_mla = time.perf_counter()
        x = self._ffn_half(
            x,
            return_intermediates=return_intermediates,
            packed=True,
            packed_padding_config=padding_config,
        )
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            rec = _BLOCK_TIMINGS.setdefault(self.mla.layer_idx, {"mla": [], "ffn": []})
            rec["mla"].append(_t_mla - _t_start)
            rec["ffn"].append(time.perf_counter() - _t_mla)
        if on_layer_hidden is not None:
            on_layer_hidden(self.mla.layer_idx, x)
        return (x, None, chunk_indices) if return_indexer_indices else (x, None)

    @staticmethod
    def _packed_next_step(target, *, chunks, metadata, indexer_indices, own, chunk_indices):
        """The PresendStep for packed_presend_targets' `target` (layer offset, chunk position) of the step at position
        `own`, or None when that step computes its own top-k (the next chunk of a full layer), so has nothing to
        pre-send. The next layer's first step reuses this layer's indices for its chunk: injected ones in a shared
        layer, else this full layer's, which chunk_indices holds for every earlier position (`own`: not yet)."""
        offset, j = target
        if indexer_indices is not None:
            indices = indexer_indices[j]
        elif offset == 0:
            return None
        else:
            indices = None if j == own else chunk_indices[j]
        if metadata is not None:
            return PresendStep(layer_offset=offset, indices=indices, metadata=metadata[j])
        return PresendStep(
            layer_offset=offset,
            indices=indices,
            cache_user_id=chunks[j].slot_id,
            kv_actual_isl=chunks[j].actual_start,
        )

    def _attention_half(
        self,
        x: ttnn.Tensor,
        rope_tensors: dict,
        kvpe_cache: MlaKvCache,
        *,
        cache_layer_idx: int,
        kv_only: bool,
        d2h_service=None,
        metadata_msg: Optional[ttnn.Tensor] = None,
        on_layer_complete: Optional[Callable[[int], None]] = None,
        actual_start: Optional[int] = None,
        actual_end: Optional[int] = None,
        cache_user_id: int = 0,
        return_kv_intermediates: bool = False,
        indexer_indices: Optional[ttnn.Tensor] = None,
        return_indexer_indices: bool = False,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        metadata: Optional[ttnn.Tensor] = None,
        ack_layer_idx: Optional[int] = None,
        ack_alias_layer_ids: tuple = (),
        zero_pad_only: bool = False,
        next_step=SAME_CHUNK_NEXT_LAYER,
        new_indices: Optional[bool] = None,
        attention: Optional[Callable] = None,
        kv_record: Optional[ttnn.Tensor] = None,
    ):
        """attn_norm -> MLA (KV write) -> pad-zero / ack -> residual. next_step / new_indices / attention: the
        sparse-KV dispatch's pre-send target and plan freshness, and the attention core override (ttMLA.forward).
        Returns (x + mla_out, this layer's top-k indices or None, kv_intermediates or None); x is None for a kv_only
        block."""
        attn_norm_out = self.attn_norm(x)
        seq_len_local = attn_norm_out.shape[2]
        mla_out = self.mla.forward(
            attn_norm_out,
            rope_tensors,
            kvpe_cache,
            cache_layer_idx=cache_layer_idx,
            actual_start=actual_start,
            actual_end=actual_end,
            cache_user_id=cache_user_id,
            return_kv_intermediates=return_kv_intermediates,
            indexer_indices=indexer_indices,
            return_indexer_indices=return_indexer_indices,
            index_kv_cache=index_kv_cache,
            metadata=metadata,
            force_kv_only=kv_only,
            next_step=next_step,
            new_indices=new_indices,
            attention=attention,
            kv_record=kv_record,
        )
        kv_intermediates = None
        mla_indices = None  # GLM-5.3 reuse: this layer's top-k indices (full layer) for downstream shared layers
        # A kv_only layer's MLA returns None (it fills the cache and stops before attention/output), so it
        # has nothing to unpack; the kv_only short-circuit below returns the matching (None, ...) arity.
        if not kv_only:
            if return_kv_intermediates and return_indexer_indices:
                mla_out, kv_intermediates, mla_indices = mla_out
            elif return_kv_intermediates:
                mla_out, kv_intermediates = mla_out
            elif return_indexer_indices:
                mla_out, mla_indices = mla_out
        ttnn.deallocate(attn_norm_out)

        # The pad-zero and the migration ack now live in `kv_ack.zero_pad_and_ack`, so a model whose
        # blocks are not `TtPrefillBlock` can hand off to migration without duplicating them. Kimi-K3 is
        # that model: only 24 of its 93 layers write a KV slab, so its block is its own class. Behaviour
        # here is unchanged; every argument is what this function used to read inline.
        zero_pad_and_ack(
            kvpe_cache=kvpe_cache,
            mesh_device=self.mesh_device,
            cache_layer_idx=cache_layer_idx,
            cache_user_id=cache_user_id,
            layer_num=self.mla.layer_num,
            sp_factor=self.mla.sp_factor,
            sp_axis=self.mla.sp_axis,
            global_layer_idx=self.mla.layer_idx if ack_layer_idx is None else ack_layer_idx,
            seq_len_local=seq_len_local,
            actual_end=actual_end,
            metadata=metadata,
            d2h_service=d2h_service,
            metadata_msg=metadata_msg,
            on_layer_complete=on_layer_complete,
            trace_controller=getattr(self, "_trace_controller", None),
            tp_axis=self.mla.tp_shard_kv_axis,
            alias_layer_ids=ack_alias_layer_ids,
            zero_only=zero_pad_only,
        )

        if kv_only:
            return None, None, None

        x = ttnn.add(x, mla_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(mla_out)
        return x, mla_indices, kv_intermediates

    def _ffn_half(
        self,
        x: ttnn.Tensor,
        *,
        kv_intermediates: Optional[dict] = None,
        return_intermediates: bool = False,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        actual_start: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        cache_user_id: int = 0,
        packed: bool = False,
        packed_padding_config: Optional[PackedPadding] = None,
    ) -> ttnn.Tensor:
        """ffn_norm -> MoE | dense FFN -> residual."""
        ffn_norm_out = self.ffn_norm(x)
        if kv_intermediates is not None:
            # post_attention_layernorm output (the FFN norm), TP-sharded on hidden.
            kv_intermediates["post_attn_norm"] = ttnn.clone(ffn_norm_out)

        # (TtMoe adds the residual itself; the MoE block returns the MoE alone, so its residual is added here)
        fold_residual = self.is_moe and not self.moe_block and not return_intermediates
        if self.is_moe:
            ffn_out = self._moe_path(
                ffn_norm_out,
                return_intermediates=return_intermediates,
                actual_isl=actual_isl,
                padding_side=padding_side,
                actual_start=actual_start,
                metadata=metadata,
                cache_user_id=cache_user_id,
                packed=packed,
                packed_padding_config=packed_padding_config,
                residual=x if fold_residual else None,
            )
        else:
            ffn_out = self._dense_ffn_path(ffn_norm_out)

        ttnn.deallocate(ffn_norm_out)
        if fold_residual:
            ttnn.deallocate(x)
            x = ffn_out
        else:
            x = ttnn.add(x, ffn_out)
            ttnn.deallocate(ffn_out)
        return x

    def _moe_path(
        self,
        ffn_norm_out: ttnn.Tensor,
        return_intermediates: bool = False,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        actual_start: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        cache_user_id: int = 0,
        packed: bool = False,
        packed_padding_config: Optional[PackedPadding] = None,
        residual: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        """MoE FFN path: 4D TILE → 3D TILE → MoE → 3D TILE → 4D TILE.

        `metadata` is forwarded so the traced path can build the padding config on-device (see
        TtMoe.forward); it is unused on the eager/scalar path."""
        if self.moe_block and packed:  # (a packed forward: the forward's chunks or metadata words, MoEBlockPacking)
            assert packed_padding_config is not None and hasattr(
                packed_padding_config, "ffn_kwargs"
            ), f"MoE block: a packed forward takes its MoEBlockPacking, got {type(packed_padding_config).__name__}"
            return self.ffn(ffn_norm_out, forward_chunks=self.forward_chunks, **packed_padding_config.ffn_kwargs())
        if self.moe_block:  # ([1, 1, S/SP, H/TP] in and out; padding tokens skipped as TtMoe's)
            return self.ffn(
                ffn_norm_out,
                actual_isl=actual_isl,
                padding_side=padding_side,
                actual_start=actual_start,
                metadata=metadata,
            )
        moe_input = ttnn.squeeze(ffn_norm_out, dim=0)

        moe_out, _ = self.ffn(
            moe_input,
            return_intermediates=return_intermediates,
            actual_isl=actual_isl,
            padding_side=padding_side,
            actual_start=actual_start,
            metadata=metadata,
            # Only consumed by the env-gated routing dump, which names its files by KV slot.
            cache_user_id=cache_user_id,
            packed=packed,
            packed_padding_config=packed_padding_config,
            residual=None if residual is None else ttnn.squeeze(residual, dim=0),
        )

        moe_out = ttnn.unsqueeze(moe_out, dim=0)
        return moe_out

    def _dense_ffn_path(self, ffn_norm_out: ttnn.Tensor) -> ttnn.Tensor:
        """Dense FFN path: all_gather to get full emb_dim → TtFfn (does reduce_scatter internally). With
        fuse_tp_collectives TtFfn takes the TP-sharded input and runs both collectives inside its matmuls."""
        if self.mesh_device.shape[self.tp_axis] > 1 and not self.ffn.fuses_tp_collectives:
            gathered = ttnn.all_gather(
                ffn_norm_out,
                dim=-1,
                cluster_axis=self.tp_axis,
                num_links=self.num_links,
                topology=self.topology,
            )
            ffn_out = self.ffn(gathered)
            ttnn.deallocate(gathered)
        else:
            ffn_out = self.ffn(ffn_norm_out)
        return ffn_out
