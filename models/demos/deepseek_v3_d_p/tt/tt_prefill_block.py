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
from models.demos.deepseek_v3_d_p.tt.hy4 import ihc as hy4_ihc
from models.demos.deepseek_v3_d_p.tt.hy4 import ihc_fused as hy4_ihc_fused
from models.demos.deepseek_v3_d_p.tt.kv_ack import zero_pad_and_ack
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.mla_2d import mla_2d_cache_layout, mla_class, uses_2d_tp
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    compute_constants,
    extract_mesh_config,
    moe_transport_arg,
    routed_expert_combine_overlap_arg,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_mlp_2d import Mlp2DLayout, TtMlp2D, ffn_2d_layout, ffn_2d_tp
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe import TtMoe
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, gate_bias_centered, gate_bias_fp32
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import (
    DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
    ROUTED_EXPERT_ACTIVATION_BY_NAME,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import ACTIVATION_SILU
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_ffn import TtFfn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, MlaKvCacheFormat
from models.experimental.hy4_preview.tt import ihc as hy4_ihc_chain
from models.experimental.hy4_preview.tt.ihc import TtIHCWrap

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


def _check_ffn_2d_axis(model_cfg, mesh_device, tp_axis: int) -> None:
    """A FFN_2D_TP model's 2D caches are named for its FFN_2D_MESH / FFN_2D_HIDDEN_AXIS; the block puts H on its TP
    axis of this mesh."""
    if not ffn_2d_tp(model_cfg):
        return
    want, have = ffn_2d_layout(model_cfg), Mlp2DLayout.of(mesh_device, tp_axis)
    if want != have:
        raise ValueError(
            f"{model_cfg.__name__} runs its 2D FFN as {want.tag} (FFN_2D_MESH / FFN_2D_HIDDEN_AXIS), but this block "
            f"is {have.tag} (TP axis {tp_axis})"
        )


def _hy4_shared_experts(layer_idx):
    from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts

    return shared_experts.registered(layer_idx)


def _hy4_shared_capacity_factor(num_experts_per_tok, dispatch_buffer_capacity_factor):
    """The dispatch-buffer capacity factor a sliced layer is built with: the picks a token (no pass can overflow),
    or what HY4_SHARED_CAPACITY says: a number, or "stack" for this stack's own factor."""
    from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts

    return shared_experts.capacity_factor(num_experts_per_tok, dispatch_buffer_capacity_factor)


class TtPrefillBlock(LightweightModule):
    """
    Single transformer block for DeepSeek V3 prefill.

    Constructs and composes: attn_norm → MLA → residual → ffn_norm → FFN/MoE → residual

    With iHC (``model_cfg.ENABLE_IHC``, Hy4-preview, #65891) the residual is n packed fp32 streams
    ``[1, 1, seq_len_local, n * emb_dim_per_tp]`` and each "→ residual" is an iHC site (tt/hy4/ihc.py):
    hc_pre collapses the streams to the sublayer's BF16 input, hc_post writes post_j * F(y) back into stream j.
    The attention site and the FFN site each have their own fn / base / scale (state dict ``ihc_weights``
    ``{"attn": {...}, "ffn": {...}}``, cached as ``layer_{i}.ihc.pt``).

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
        """Check if block cache is complete (norms + MLA + FFN/MoE).

        ``kv_only``: the block is built kv-only (a ``kv_only_last_layer`` transformer's last layer). It reads
        attn_norm and the KV projections and nothing else (no Q / output projections, FFN or MoE), plus its
        indexer when it is a ``full`` indexer layer (it still writes the index keys decode reads). The indexer
        files are only required when ``hf_config`` says so (``indexer_types``): GLM-5.3's last layer is
        ``shared``, Hy4-preview's (77) is ``full``. Matches ``weight_categories.missing_trunk_categories``.

        ``model_cfg`` is optional but MUST be passed for a LatentMoE model (Kimi-K3): without it this
        cannot know to look for the latent-projection cache files, and would report a cache that is
        missing them as complete. Left optional so existing callers are unaffected.

        routed_expert_weights_dtype: dtype the routed experts were/will be BUILT at.
        as_tensor stamps it into the tensorbin filename, so the completeness check must pin the
        same value it will later request -- otherwise a stale cache at another dtype reports
        complete and the empty placeholder is loaded as the weights.
        """
        prefix = f"layer_{layer_idx}"

        if not TtDistributedRmsNorm.check_cache_complete(cache_path, f"{prefix}.attn_norm"):
            return False
        if hy4_ihc.ihc_enabled(model_cfg) and not hy4_ihc.layer_cache_complete(cache_path, layer_idx):
            return False
        if kv_only:
            return TtPrefillBlock._kv_only_mla_cache_complete(cache_path, prefix, layer_idx, hf_config)
        mla_2d = hf_config is not None and uses_2d_tp(hf_config)
        if not mla_class(hf_config if mla_2d else None).check_cache_complete(
            cache_path,
            f"{prefix}.mla",
            # 2D TP shards are named by the mesh layout (ttMLA2DTP.cache_name); the model config names it.
            **(mla_2d_cache_layout(model_cfg) if mla_2d else {}),
            # #54836: a cache missing the MLA output gate reported complete, and `ttnn.as_tensor` then
            # loaded a `torch.empty` placeholder as the weights. Reading the flag off `model_cfg` keeps
            # every non-gated model's existing cache valid, since only Kimi-K3 sets USE_OUTPUT_GATE.
            has_output_gate=bool(getattr(model_cfg, "USE_OUTPUT_GATE", False)),
            # Same reasoning for Hy4-preview's learnable sink: only a model_cfg with USE_LEARNABLE_SINK asks for it.
            has_sink=bool(getattr(model_cfg, "USE_LEARNABLE_SINK", False)),
        ):
            return False
        if not TtDistributedRmsNorm.check_cache_complete(cache_path, f"{prefix}.ffn_norm"):
            return False

        if is_dense:
            # FFN_2D_TP (Hy4 SC1, #65890): the dense FFN caches as TtMlp2D, under its own file names.
            if ffn_2d_tp(model_cfg):
                ffn_ok = TtMlp2D.check_cache_complete(cache_path, f"{prefix}.ffn", ffn_2d_layout(model_cfg))
            else:
                ffn_ok = TtFfn.check_cache_complete(cache_path, f"{prefix}.ffn")
            if not ffn_ok:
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
                gate_bias_fp32=gate_bias_fp32(model_cfg),
                shared_expert_2d_tp=ffn_2d_tp(model_cfg),
                shared_expert_2d_layout=ffn_2d_layout(model_cfg) if ffn_2d_tp(model_cfg) else None,
            ):
                return False

        return True

    @staticmethod
    def _kv_only_mla_cache_complete(cache_path: Path, prefix: str, layer_idx: int, hf_config) -> bool:
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer, indexer_layer_is_reused, resolve_has_indexer
        from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import pattern_exists

        for name in ("kv_a_layernorm", "kv_a_proj_with_mqa"):
            if not pattern_exists(f"{prefix}.mla.{name}*.tensorbin", "MLA"):
                logger.debug(f"TTNN cache missing: {prefix}.mla.{name}")
                return False
        owns_indexer = (
            hf_config is not None
            and resolve_has_indexer(hf_config)
            and not indexer_layer_is_reused(hf_config, layer_idx)
        )
        return not owns_indexer or TtIndexer.check_cache_complete(cache_path, f"{prefix}.mla")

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
            use_fused_rmsnorm = getattr(model_cfg, "USE_FUSED_PREFILL_RMSNORM", False) and is_blackhole()
        if hy4_ihc.ihc_enabled(model_cfg):
            hy4_ihc.resolve_weights(
                state_dict.get("ihc_weights"), hy4_ihc.layer_cache_file(cache_path, layer_idx), f"layer {layer_idx} iHC"
            )
        mla_class(config).build_ttnn_cache(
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
        _check_ffn_2d_axis(model_cfg, mesh_device, tp_axis)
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

            TtMoe.build_ttnn_cache(
                gate_weights=state_dict.get("gate_weights"),
                routed_expert_weights=state_dict.get("routed_expert_weights"),
                shared_expert_weights=state_dict.get("shared_expert_weights"),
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
                latent_weights=state_dict.get("latent_weights"),
                latent_use_norm=getattr(model_cfg, "LATENT_MOE_USE_NORM", True),
                gate_bias_centered=gate_bias_centered(model_cfg),
                gate_bias_fp32=gate_bias_fp32(model_cfg),
                sp_axis=sp_axis,
                shared_expert_2d_tp=ffn_2d_tp(model_cfg),
            )
        elif ffn_2d_tp(model_cfg):
            # 2D TP: hidden over the TP axis (where the residual keeps it), intermediate over the SP axis.
            TtMlp2D.build_ttnn_cache(
                state_dict.get("ffn_weights"),
                emb_dim=emb_dim,
                hidden_dim=config.intermediate_size,
                mesh_device=mesh_device,
                hidden_axis=tp_axis,
                weights_dtype=ttnn.bfloat8_b,
                cache_path=cache_path,
                cache_name_prefix=f"layer_{layer_idx}.ffn",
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
        routing_use_l1_small_for_semaphores: bool = False,
        tp_shard_kv: Optional[bool] = None,
        sparse_kv_cache_format: MlaKvCacheFormat = MlaKvCacheFormat.BF16_RM,
        overlap_shared_expert_with_dispatch: bool = True,
        first_layer_idx: Optional[int] = None,
        llama4_scale_cache: Optional[dict] = None,
        use_fused_rmsnorm: Optional[bool] = None,
    ):
        super().__init__()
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
        _check_ffn_2d_axis(model_cfg, mesh_device, tp_axis)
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
            use_fused_rmsnorm = getattr(model_cfg, "USE_FUSED_PREFILL_RMSNORM", False) and is_blackhole() and is_chunked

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

        # --- iHC (Hy4-preview, #65891) ---
        # One TtIHCWrap per sublayer site, hidden split over the TP axis (where the residual keeps it). A kv-only
        # layer still needs the attention site's hc_pre: its KV is computed from the collapsed streams.
        self.ihc = hy4_ihc.ihc_enabled(model_cfg)
        if self.ihc:
            ihc_cfg = hy4_ihc.ihc_config(config, model_cfg)
            self.ihc_n = ihc_cfg.n
            ihc_weights = hy4_ihc.resolve_weights(
                state_dict.get("ihc_weights"),
                hy4_ihc.layer_cache_file(weight_cache_path, layer_idx) if weight_cache_path else None,
                f"layer {layer_idx} iHC",
            )
            plan = hy4_ihc.ihc_plan(mesh_device, tp_axis, num_links=num_links, topology=tp_topology)
            self.ihc_attn = TtIHCWrap(plan, ihc_cfg, **ihc_weights["attn"], dtype=hy4_ihc.STREAM_DTYPE)
            self.ihc_ffn = (
                None if kv_only else TtIHCWrap(plan, ihc_cfg, **ihc_weights["ffn"], dtype=hy4_ihc.STREAM_DTYPE)
            )

        # --- MLA ---
        # In chunked prefill the MLA's seq_len sizes the gathered-KV ring buffer (= full per-user
        # cache length), while the block's seq_len is the per-chunk size used by the MoE/FFN dispatch
        # buffers. They are equal in the single-shot path (max_seq_len is None).
        # mla_class: ttMLA2DTP when the config opts in to 2D TP attention (Hy4 tp32, #65885), else ttMLA.
        self.mla = mla_class(config)(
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
            post_use_2d_core_grid=use_mistral4_2d_post_norm,
        )

        # --- FFN (MoE or dense) ---
        if self.is_moe:
            self.ffn = self._build_moe(
                mesh_device=mesh_device,
                model_cfg=model_cfg,
                config=config,
                state_dict=state_dict,
                seq_len=seq_len,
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
            self.ffn_2d_tp = ffn_2d_tp(model_cfg)
            if self.ffn_2d_tp:
                # FFN_2D_TP (Hy4 SC1, #65890): every weight sharded once; takes the block's [S/sp, H/tp] layout
                # as is (no TP all-gather in _dense_ffn_path) and returns it.
                self.ffn = TtMlp2D(
                    mesh_device,
                    emb_dim=emb_dim,
                    hidden_dim=config.intermediate_size,
                    hidden_axis=tp_axis,
                    torch_weights=state_dict.get("ffn_weights"),
                    activation=getattr(model_cfg, "DENSE_FFN_ACTIVATION", ACTIVATION_SILU),
                    clamped_silu_glu_limit=getattr(model_cfg, "SWIGLU_LIMIT", None),
                    num_links=num_links,
                    topology=topology,
                    weight_cache_path=weight_cache_path,
                    cache_name_prefix=f"layer_{layer_idx}.ffn",
                )
            else:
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
                    **_dense_ffn_kwargs,
                )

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
            gate_bias_fp32=gate_bias_fp32(model_cfg),
            # DeepSeek-V4 hash layers route via a frozen tid2eid[input_ids] table; None elsewhere.
            gate_hash_table=state_dict.get("hash_table"),
            gate_fallback_mode=gate_fallback_mode,
            n_expert_groups=model_cfg.NUM_EXPERT_GROUPS,
            n_limited_groups=model_cfg.NUM_LIMITED_GROUPS,
            route_scale=model_cfg.ROUTE_SCALE,
            weight_cache_path=weight_cache_path,
            layer_idx=layer_idx,
            overlap_shared_expert_with_dispatch=overlap_shared_expert_with_dispatch,
            # Hy4 switch, off unless a layer's tensors were registered before the stack was built
            # (tt/hy4/shared_experts.py register): that layer's routed experts run sliced on them.
            hy4_shared_experts=_hy4_shared_experts(layer_idx),
            hy4_shared_capacity_factor=_hy4_shared_capacity_factor(
                model_cfg.NUM_EXPERTS_PER_TOKEN, dispatch_buffer_capacity_factor
            ),
            routing_use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
            is_balanced=is_balanced,
            sp_axis=sp_axis,
            shared_expert_2d_tp=ffn_2d_tp(model_cfg),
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
            force_kv_only: run this one call KV-only on top of the construction-time flag -- MLA
                fills the cache and returns, no FFN/MoE, no block output. For MTP's last level.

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

        # --- Attention ---
        # iHC: x is the packed fp32 streams; the attention sublayer sees their pre-weighted sum, in BF16.
        _marks = getattr(self, "_trace_controller", None)
        if self.ihc:
            attn_in, ihc_post = self._ihc_pre(self.ihc_attn, x)
            if _marks is not None:
                _marks.mark(("ihc_pre_a", self.mla.layer_idx), fine=True)  # (the attention site's projection and mix)
        else:
            attn_in = x
        attn_norm_out = self.attn_norm(attn_in)
        if attn_in is not x:
            ttnn.deallocate(attn_in)
        if _marks is not None:
            _marks.mark(("norm_a", self.mla.layer_idx), fine=True)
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
        )

        if kv_only:
            if self.ihc:
                ttnn.deallocate(ihc_post)  # no hc_post: a kv-only layer writes no streams
            kv_cache = (
                ttMLA.kv_cache_to_host(kvpe_cache, self.mesh_device, sp_axis=self.mla.sp_axis)
                if return_kv_cache
                else None
            )
            if return_indexer_indices:
                return None, kv_cache, None
            return None, kv_cache

        if _marks is not None:
            _marks.mark(("o_proj", self.mla.layer_idx), fine=True)  # (the attention's epilogue; the pad zero)
        if self.ihc:
            x = self._ihc_post(self.ihc_attn, mla_out, x, ihc_post, free_streams=False)  # the caller owns x
        else:
            x = ttnn.add(x, mla_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(mla_out)
        if _marks is not None:
            _marks.mark(("attn_out", self.mla.layer_idx))  # (o_proj and the residual / iHC write behind the attention)
        if _timing:
            ttnn.synchronize_device(self.mesh_device)
            _t_mla = time.perf_counter()
        if return_kv_intermediates:
            # post-MLA residual (x + mla_out), TP-sharded on hidden.
            kv_intermediates["post_mla_residual"] = ttnn.clone(x)

        # --- FFN ---
        if self.ihc:
            ffn_in, ihc_post = self._ihc_pre(self.ihc_ffn, x)
            if _marks is not None:
                _marks.mark(("ihc_pre_f", self.mla.layer_idx), fine=True)  # (the FFN site's projection and mix)
        else:
            ffn_in = x
        ffn_norm_out = self.ffn_norm(ffn_in)
        if ffn_in is not x:
            ttnn.deallocate(ffn_in)
        if _marks is not None:
            _marks.mark(("norm_f", self.mla.layer_idx), fine=True)
        if return_kv_intermediates:
            # post_attention_layernorm output (the FFN norm), TP-sharded on hidden.
            kv_intermediates["post_attn_norm"] = ttnn.clone(ffn_norm_out)

        # The MoE folds a plain residual add into its combine; an iHC site writes post_j * F(y) per stream instead.
        fold_residual = self.is_moe and not return_intermediates and not self.ihc
        if self.is_moe:
            ffn_out = self._moe_path(
                ffn_norm_out,
                return_intermediates=return_intermediates,
                actual_isl=actual_isl,
                padding_side=padding_side,
                actual_start=actual_start,
                metadata=metadata,
                cache_user_id=cache_user_id,
                residual=x if fold_residual else None,
            )
        else:
            ffn_out = self._dense_ffn_path(ffn_norm_out)

        ttnn.deallocate(ffn_norm_out)
        if _marks is not None:
            _marks.mark(("ffn", self.mla.layer_idx), fine=True)  # (the MoE / dense FFN behind its gate)
        if fold_residual:
            ttnn.deallocate(x)
            x = ffn_out
        elif self.ihc:
            x = self._ihc_post(self.ihc_ffn, ffn_out, x, ihc_post, free_streams=True)
            ttnn.deallocate(ffn_out)
        else:
            x = ttnn.add(x, ffn_out)
            ttnn.deallocate(ffn_out)
        if _marks is not None:
            _marks.mark(("ffn_out", self.mla.layer_idx))  # (the MoE's tail and the residual / iHC write)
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

    @staticmethod
    def _ihc_pre(wrap: TtIHCWrap, streams: ttnn.Tensor):
        """iHC hc_pre: packed fp32 streams -> (the sublayer's BF16 input [1, 1, S/sp, H/tp], post [1, 1, S/sp, n]).
        HY4_PF_FUSE (tt/hy4/ihc_fused.py; off by default): with ``coef`` the site's coefficients behind the
        hidden-axis all-gather are one program; with ``ihc`` the coefficients are spread over the columns once, the
        mix and its cast are one program, and "post" is that spread tensor [1, 1, S/sp, 2n * 32] (pre | post), which
        ``_ihc_post`` then takes as it is."""
        fuse = hy4_ihc_fused.fuse()
        if fuse:
            n = wrap.n
            g = hy4_ihc_fused.coefficients(wrap, streams) if "coef" in fuse else wrap.parametrize(wrap.project(streams))
            if "ihc" in fuse:
                spread = hy4_ihc_fused.broadcast(g)
                ttnn.deallocate(g)
                return hy4_ihc_fused.mix(streams, spread, n), spread
            # coef alone: hc_pre's own mix on those coefficients
            post = ttnn.slice(g, [0, 0, 0, n], [1, 1, streams.shape[-2], 2 * n])
            y = hy4_ihc_chain._mix(hy4_ihc_chain._streams(streams, n), hy4_ihc_chain._cols(g, n))
            y_bf = ttnn.typecast(y, hy4_ihc.SUBLAYER_DTYPE)
            ttnn.deallocate(y)
            return y_bf, post
        y, post = wrap.hc_pre(streams)
        y_bf = ttnn.typecast(y, hy4_ihc.SUBLAYER_DTYPE)
        ttnn.deallocate(y)
        return y_bf, post

    @staticmethod
    def _ihc_post(
        wrap: TtIHCWrap, sublayer_out: ttnn.Tensor, streams: ttnn.Tensor, post: ttnn.Tensor, free_streams: bool
    ) -> ttnn.Tensor:
        """iHC hc_post: stream j += post_j * F(y), in fp32. Frees post (and the input streams when free_streams);
        not sublayer_out."""
        if "ihc" in hy4_ihc_fused.fuse():  # (post is then _ihc_pre's spread coefficient tensor)
            new = hy4_ihc_fused.post(streams, sublayer_out, post, wrap.n)
            ttnn.deallocate(post)
            if free_streams:
                ttnn.deallocate(streams)
            return new
        out_f = ttnn.typecast(sublayer_out, streams.dtype)
        new = wrap.hc_post(out_f, streams, post)
        ttnn.deallocate(out_f)
        ttnn.deallocate(post)
        if free_streams:
            ttnn.deallocate(streams)
        return new

    def _moe_path(
        self,
        ffn_norm_out: ttnn.Tensor,
        return_intermediates: bool = False,
        actual_isl: Optional[int] = None,
        padding_side: str = "right",
        actual_start: Optional[int] = None,
        metadata: Optional[ttnn.Tensor] = None,
        cache_user_id: int = 0,
        residual: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        """MoE FFN path: 4D TILE → 3D TILE → MoE → 3D TILE → 4D TILE.

        `metadata` is forwarded so the traced path can build the padding config on-device (see
        TtMoe.forward); it is unused on the eager/scalar path."""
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
            residual=None if residual is None else ttnn.squeeze(residual, dim=0),
        )

        moe_out = ttnn.unsqueeze(moe_out, dim=0)
        return moe_out

    def _dense_ffn_path(self, ffn_norm_out: ttnn.Tensor) -> ttnn.Tensor:
        """Dense FFN path: all_gather to get full emb_dim → TtFfn (does reduce_scatter internally). The 2D-TP FFN
        (TtMlp2D) takes the block's [S/sp, H/tp] layout as is and returns it."""
        if getattr(self, "ffn_2d_tp", False):
            return self.ffn(ffn_norm_out)
        if self.mesh_device.shape[self.tp_axis] > 1:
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
