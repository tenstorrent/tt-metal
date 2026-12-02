# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
TTNN implementation of MoE module connecting all MoE components.

This module assembles the full MoE pipeline:
1. Dispatch: Route tokens to expert buffers
2. Routed Experts: Process tokens in expert-specific buffers
3. Shared Expert: Process original input (in parallel with routed path)
4. Combine: Reconstruct outputs to original token positions
5. Split Connection: Apply gate weights and sum expert contributions
6. Final: Add routed output + shared output
"""

import os
from pathlib import Path
from typing import Optional, Union

import torch
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.moe.debug_logging import DEBUG_LOGGING_ENABLED
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    MOE_TRANSPORTS,
    ExpertMapping,
    axis_wired_into_ring,
    combine_overlap_payload_size,
    fabric2d_setup_error,
    get_ep_mesh_composer,
    get_ep_mesh_mapper,
    get_sp_mesh_composer,
    mesh_shard_dims,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_combine import TtCombine2dModule, TtCombineModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_dispatch import TtDispatch2dModule, TtDispatchModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_latent_proj import TtLatentMoeProjections
from models.demos.deepseek_v3_d_p.tt.moe.tt_mlp_2d import TtMlp2D
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, TtMoEGateConfig, TtMoEGatePrefill
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_intermediates import TtMoEIntermediates
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_routing_setup import TtMoERoutingSetup
from models.demos.deepseek_v3_d_p.tt.moe.tt_reduce import TtReduceModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE, TtRoutedExpert
from models.demos.deepseek_v3_d_p.tt.moe.tt_shared_expert import ACTIVATION_SILU, TtSharedExpert
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

# Four similarly-named dimensions, shown for Kimi-K3, the only variant where all four differ:
#
#   emb_dim            7168  model hidden. Gate input, shared-expert input, block in/out.
#   routed_emb_dim     3584  width the routed experts run at (K3's latent space); defaults to emb_dim.
#   hidden_dim         3072  per-routed-expert FFN intermediate.
#   shared_hidden_dim  6144  shared-expert FFN intermediate; defaults to hidden_dim.


class TtMoe(LightweightModule):
    """
    TTNN implementation of complete MoE pipeline.

    Architecture:
        x → [Dispatch] → dispatched_buffer → [Routed Experts] → expert_outputs
                                                                      ↓
                                                               [Combine] → combined_output
                                                                      ↓
        x → [Shared Expert] → shared_output           [Split Connection] → routed_output
                                      ↓                        ↓
                                final = routed_output + shared_output

    Layout Flow (x arrives in TILE_LAYOUT):
        - Dispatch: TILE_LAYOUT → ROW_MAJOR (bf16 dispatch buffer)
        - Routed Expert: ROW_MAJOR → TILE_LAYOUT (the op tilizes internally)
        - Combine: TILE_LAYOUT → ROW_MAJOR
        - Shared Expert: TILE_LAYOUT → TILE_LAYOUT
        - Split Connection (reduce): ROW_MAJOR → TILE_LAYOUT
        - Final Add: TILE_LAYOUT
    """

    @staticmethod
    def check_cache_complete(
        cache_path: Path,
        layer_idx: int,
        experts_per_chip: int,
        use_latent_moe: bool = False,
        latent_use_norm: bool = True,
        routed_expert_weights_dtype: ttnn.DataType = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        gate_bias_centered: bool = False,
        gate_bias_fp32: bool = False,
        shared_expert_2d_tp: bool = False,
        shared_expert_2d_layout=None,
    ) -> bool:
        """Check if MoE cache is complete (gate + routed experts + shared expert [+ latent proj]).

        ``shared_expert_2d_tp`` must match the model's (``tt_mlp_2d.ffn_2d_tp``): the 2D-TP shared expert caches
        under other file names (``TtMlp2D``), which name the mesh layout (``shared_expert_2d_layout``, the model's
        ``tt_mlp_2d.ffn_2d_layout``; required with ``shared_expert_2d_tp``).

        ``gate_bias_centered`` (MOE_GATE_BIAS_CENTERED) must match the model's, or a cache missing the
        centred gate bias reports complete.

        ``use_latent_moe`` must be passed for Kimi-K3, otherwise a cache missing the latent
        projections would be reported complete and __init__ would then fail loading them.

        routed_expert_weights_dtype: dtype the routed experts were/will be BUILT at.
        as_tensor stamps it into the tensorbin filename, so the completeness check must pin the
        same value it will later request -- otherwise a stale cache at another dtype reports
        complete and the empty placeholder is loaded as the weights.
        """
        prefix = f"layer_{layer_idx}"
        if not TtMoEGatePrefill.check_cache_complete(
            cache_path, f"{prefix}.gate", bias_centered=gate_bias_centered, bias_fp32=gate_bias_fp32
        ):
            return False
        if not TtRoutedExpert.check_cache_complete(
            cache_path, f"{prefix}.routed_expert", experts_per_chip, routed_expert_weights_dtype
        ):
            return False
        if shared_expert_2d_tp:
            if shared_expert_2d_layout is None:
                raise ValueError("shared_expert_2d_tp needs shared_expert_2d_layout: it names the cache files")
            shared_ok = TtMlp2D.check_cache_complete(cache_path, f"{prefix}.shared_expert", shared_expert_2d_layout)
        else:
            shared_ok = TtSharedExpert.check_cache_complete(cache_path, f"{prefix}.shared_expert")
        if not shared_ok:
            return False
        if use_latent_moe and not TtLatentMoeProjections.check_cache_complete(
            cache_path, f"{prefix}.latent_proj", use_norm=latent_use_norm
        ):
            return False
        return True

    @staticmethod
    def build_ttnn_cache(
        gate_weights: dict | None,
        routed_expert_weights: list[dict] | None,
        shared_expert_weights: dict | None,
        experts_per_chip: int,
        emb_dim: int,
        hidden_dim: int,
        mesh_device: ttnn.MeshDevice,
        routed_expert_weights_dtype: ttnn.DataType,
        shared_expert_weights_dtype: ttnn.DataType,
        cache_path: Path,
        layer_idx: int,
        shared_hidden_dim: int | None = None,
        routed_emb_dim: int | None = None,
        latent_weights: dict | None = None,
        latent_use_norm: bool = True,
        gate_bias_centered: bool = False,
        gate_bias_fp32: bool = False,
        sp_axis: int = 0,
        shared_expert_2d_tp: bool = False,
    ):
        """Build TTNN cache for MoE (gate + routed experts + shared expert) without device copy.

        ``shared_expert_2d_tp``: cache the shared expert as ``TtMlp2D`` (hidden over the TP axis, intermediate over
        the SP axis, no replication) instead of ``TtSharedExpert``.

        ``shared_hidden_dim`` defaults to ``hidden_dim``; pass it separately when the shared expert's
        intermediate differs from the routed experts' (Kimi-K3: 6144 vs 3072). Note the routed-expert
        cache needs no dim arguments -- it derives shapes from the weight tensors themselves -- so
        ``routed_emb_dim`` does not appear here.

        ``sp_axis`` is the mesh axis the dispatch groups run along (TP is the other one); it decides
        the per-device placement baked into every cached tensor, so it must match the TtMoe that
        loads the cache (see mesh_cache_key for keeping the two layouts' caches apart).
        """
        tp_axis = 1 - sp_axis
        if shared_hidden_dim is None:
            shared_hidden_dim = hidden_dim
        # Build gate cache (delegate to TtMoEGatePrefill)
        if gate_weights:
            from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import TtMoEGateConfig, TtMoEGatePrefill

            # Minimal config for caching
            gate_config = TtMoEGateConfig(
                dim=emb_dim,
                n_routed_experts=gate_weights["weight"].shape[0],
                bias_centered=gate_bias_centered,
                bias_fp32=gate_bias_fp32,
            )
            gate_config.ccl_config["DISPATCH_AXIS"] = sp_axis
            gate_config.ccl_config["TP_AXIS"] = tp_axis

            TtMoEGatePrefill.build_ttnn_cache(
                torch_weight=gate_weights["weight"],
                torch_bias=gate_weights["e_score_correction_bias"],
                config=gate_config,
                mesh_device=mesh_device,
                cache_path=cache_path,
                cache_name_prefix=f"layer_{layer_idx}.gate",
            )

        # Build routed expert cache
        if routed_expert_weights:
            TtRoutedExpert.build_ttnn_cache(
                routed_expert_weights,
                experts_per_chip,
                mesh_device,
                routed_expert_weights_dtype,
                cache_path,
                f"layer_{layer_idx}.routed_expert",
                sp_axis=sp_axis,
            )

        # Build shared expert cache
        if shared_expert_weights and shared_expert_2d_tp:
            TtMlp2D.build_ttnn_cache(
                shared_expert_weights,
                emb_dim=emb_dim,
                hidden_dim=shared_hidden_dim,
                mesh_device=mesh_device,
                hidden_axis=tp_axis,
                weights_dtype=shared_expert_weights_dtype,
                cache_path=cache_path,
                cache_name_prefix=f"layer_{layer_idx}.shared_expert",
            )
        elif shared_expert_weights:
            TtSharedExpert.build_ttnn_cache(
                shared_expert_weights,
                emb_dim,
                shared_hidden_dim,
                mesh_device,
                shared_expert_weights_dtype,
                cache_path,
                f"layer_{layer_idx}.shared_expert",
                tp_axis=tp_axis,
            )

        # Gated on the weights, not the dims alone: without weights the placeholder branch would write
        # uninitialised tensorbins that check_cache_complete then reports as a complete cache.
        if latent_weights and routed_emb_dim is not None and routed_emb_dim != emb_dim:
            TtLatentMoeProjections.build_ttnn_cache(
                torch_weights=latent_weights,
                emb_dim=emb_dim,
                routed_emb_dim=routed_emb_dim,
                mesh_device=mesh_device,
                weights_dtype=shared_expert_weights_dtype,
                cache_path=cache_path,
                cache_name_prefix=f"layer_{layer_idx}.latent_proj",
                use_norm=latent_use_norm,
                tp_axis=tp_axis,
            )

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        dispatch_group_size: int,
        num_dispatch_groups: int,
        experts_per_chip: int,
        num_routed_experts: int,
        num_experts_per_tok: int,
        metadata_len: int,
        max_dispatched_tokens_per_expert: int,
        max_dispatch_buffer_token_size: int,
        seq_len_per_chip: int,
        gate_weights: dict,
        emb_dim: int,
        hidden_dim: int,
        n_expert_groups: int,
        n_limited_groups: int,
        route_scale: float,
        dispatch_fwd_vc_pages: int,
        combine_fwd_vc_pages: int,
        num_links: Union[int, tuple[int, int]] = 1,
        topology: Union[ttnn.Topology, tuple[ttnn.Topology, ttnn.Topology]] = ttnn.Topology.Linear,
        routed_expert_weights: list[dict] = None,
        shared_expert_weights: dict = None,
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        routed_expert_activation=ttnn.RoutedExpertActivation.Silu,
        routed_expert_hybrid_token_threshold=None,
        routed_expert_weights_dram_nd_sharded: Optional[bool] = None,
        shared_expert_activations_dtype=ttnn.bfloat16,
        shared_expert_weights_dtype=ttnn.bfloat8_b,
        shared_expert_activation: str = ACTIVATION_SILU,
        shared_expert_situ_beta: float | None = None,
        shared_expert_situ_linear_beta: float | None = None,
        shared_expert_clamped_silu_glu_limit: float | None = None,
        gate_score_func: str | None = None,
        gate_hash_table: torch.Tensor | None = None,
        gate_fallback_mode: GateComputeMode = GateComputeMode.HOST_ALL,
        weight_cache_path: Optional[Path] = None,
        layer_idx: int = 0,
        overlap_shared_expert_with_dispatch: bool = True,
        routing_use_l1_small_for_semaphores: bool = False,
        is_balanced: bool = False,
        routed_emb_dim: Optional[int] = None,
        shared_hidden_dim: Optional[int] = None,
        latent_weights: dict = None,
        latent_use_norm: bool = True,
        rms_norm_eps: float = 1e-5,
        max_gate_seq_len_per_chip: Optional[int] = None,
        overlap_routed_expert_with_combine: Optional[bool] = False,
        moe_transport: Optional[str] = "direct",
        gate_bias_centered: bool = False,
        gate_bias_fp32: bool = False,
        sp_axis: int = 0,
        shared_expert_2d_tp: bool = False,
        hy4_shared_experts=None,
        hy4_shared_capacity_factor: Optional[int] = None,
    ):
        """
        Initialize TtMoe module.

        Args:
            mesh_device: TTNN mesh device
            dispatch_group_size: Number of chips in each dispatch group
            num_dispatch_groups: Number of parallel dispatch groups
            experts_per_chip: Number of experts per chip
            num_routed_experts: Total number of routed experts
            num_experts_per_tok: Number of experts each token routes to
            metadata_len: Length of metadata per token
            max_dispatched_tokens_per_expert: Per-expert theoretical upper bound on the
                number of tokens any single expert may receive (full sequence length).
            max_dispatch_buffer_token_size: Total token capacity of the flat dispatch
                buffer per chip (shared across all local experts).
            seq_len_per_chip: Sequence length per chip
            emb_dim: Embedding dimension (default: 7168)
            hidden_dim: Hidden/intermediate dimension (default: 2048)
            num_links: Number of ethernet links for CCL. Int applies to both axes;
                       tuple (axis 0, axis 1) allows separate config per mesh axis.
            topology: CCL topology. Scalar applies to both axes;
                      tuple (axis 0, axis 1) allows separate config per mesh axis.
            routed_expert_weights: Optional list of dicts with gate_proj, up_proj, down_proj
                                   per expert. Length must be experts_per_chip.
            shared_expert_weights: Optional dict with gate_proj, up_proj, down_proj
                                   for shared expert.
            routed_expert_activations_dtype: Data type for routed expert activations
            routed_expert_weights_dtype: Data type for routed expert weights
            shared_expert_activations_dtype: Data type for shared expert activations
            shared_expert_weights_dtype: Data type for shared expert weights
            shared_expert_activation: GLU activation the shared expert runs -- "silu" (default) or
                "situ" for Kimi-K3's SiTU-GLU. Independent of routed_expert_activation: the two
                sites run different ops (Python-composed vs fused kernel) at different widths.
            shared_expert_situ_beta / shared_expert_situ_linear_beta: SiTU softcap betas, required
                when shared_expert_activation == "situ".
            shared_expert_clamped_silu_glu_limit: clamp limit, required when
                shared_expert_activation == "clamped_silu_glu".
            gate_weights: Dict with "weight" and "e_score_correction_bias" keys for gate
            gate_score_func: Router affinity applied to the raw logits. None keeps
                TtMoEGateConfig's default. Read by the grouped-topk gate and by both hash gates.
            gate_hash_table: tid2eid table, (vocab_size, num_experts_per_tok). Required by the
                HASH_HOST / HASH_DEVICE gate modes. Not cached -- the gate replicates it. TtMoe is
                the lowest layer that takes it: no caller above supplies it yet, so those modes are
                reachable only by constructing TtMoe directly.
            gate_fallback_mode: Fallback mode for gate (default: HOST_ALL)
            overlap_shared_expert_with_dispatch: If True, run the shared expert and dispatch
                on disjoint sub-devices so they overlap on-chip. If False, skip sub-device
                setup and run them sequentially on the full Tensix grid.
            is_balanced: If True, uses zigzag sequence placement for padding awareness.
                Should match the is_balanced flag used in MLA/transformer.
            routed_emb_dim: Width the ROUTED side runs at -- dispatch, routed experts, combine and
                reduce. Defaults to emb_dim, which is every model except Kimi-K3. K3 sets it to 3584
                against an emb_dim of 7168 ("LatentMoE"), halving the bytes each dispatched token
                moves over fabric. The gate is unaffected and still reads the full emb_dim, as does
                the shared expert.
            shared_hidden_dim: The SHARED expert's FFN intermediate. Defaults to hidden_dim. K3 needs
                it separate because its shared expert is a single MLP at moe_intermediate_size *
                num_shared_experts (6144), while hidden_dim is the per-routed-expert intermediate
                (3072). Every prior model has num_shared_experts == 1, so the two coincided and one
                parameter sufficed.
            latent_weights: Dict with down_proj / up_proj / norm for the LatentMoE projections.
                Only read when routed_emb_dim implies a latent space; None when the TTNN cache exists.
            latent_use_norm: Whether a latent RMSNorm sits between the reduce and the up-projection
                (K3: latent_moe_use_norm=True).
            rms_norm_eps: eps for that latent norm. Passed explicitly because
                TtDistributedRmsNorm defaults to 1e-6 while K3's config says 1e-5.
            routed_expert_activation: GLU activation the fused routed-expert kernel runs.
                Defaults to SiLU (DeepSeek / K2.7 / GLM). Kimi-K3 passes SituGlu. Routed only --
                the shared expert takes shared_expert_activation, which is a separate knob.
            routed_expert_hybrid_token_threshold: split the routed experts across BOTH
                routed-expert ops by load. None (default) keeps the single-op path. An int T
                sends experts with <= T active tokens to moe_fused_swiglu and the rest to
                unified_routed_expert_moe; each op reads the same device-resident counts and
                drops the experts outside its band, so the split needs no extra tensor and no
                host sync. The crossover is per model and per shape, not a constant -- measure
                before choosing T: the two ops' per-shape device times are gated by
                test_moe_fused_swiglu_perf.py and test_single_routed_expert_perf.py.
            routed_expert_weights_dram_nd_sharded: DRAM placement of the routed-expert weights.
                None (default) takes TtRoutedExpert's arch default -- ND-sharded on Blackhole, where
                both routed-expert ops read a per-core weight slice as one NoC transaction per
                K-row; interleaved elsewhere. Passed straight through; the cache is placement-
                agnostic, so this never invalidates one.
            overlap_routed_expert_with_combine: run the routed expert and combine_fabric2d as ONE program
                (hybrid_routed_expert_moe in overlap mode), combine taking each expert as soon as it is
                written. Blackhole only. Off by default (False): only models that opt in with
                ROUTED_EXPERT_COMBINE_OVERLAP (Kimi K2.7, GLM 5.3, Mistral Small 4) pass
                init_helpers.routed_expert_combine_overlap_arg's None, which means on wherever it is
                supported AND the mesh's fabric payload fits half a bf16 token plus combine_fabric2d's
                routing tail -- open the mesh with init_helpers.moe_fabric_payload_size for that; with the
                model's own EMB_SIZE payload MoE runs the routed expert then combine. True demands it.
                Also needs a threshold that leaves the unified half some experts. Traced and eager forwards alike
                overlap. Its three global semaphores and its DRAM forwarding buffer live in the mesh's TT_CCL;
                everything else it places in L1 is freed when the op returns.
            moe_transport: Which ops move tokens between chips, one of MOE_TRANSPORTS or None.
                  "direct" (default): dispatch and combine (TtDispatchModule, TtCombineModule); the
                    fabric carries each token straight to its destination chip.
                  "fabric2d": dispatch_fabric2d and combine_fabric2d (TtDispatch2dModule,
                    TtCombine2dModule); each chip on the way stores the token in DRAM and passes it on.
                    Raises if the mesh cannot run it.
                  None: "fabric2d" wherever the mesh can run it, "direct" elsewhere. Only models that opt
                    in with MOE_FABRIC2D_TRANSPORT (Kimi K2.7, GLM 5.3) pass it, through
                    init_helpers.moe_transport_arg.
                The transport selects dispatch, and combine while overlap_routed_expert_with_combine is
                off; with it on, combine_fabric2d runs inside the overlapped program under either
                transport. With overlap_shared_expert_with_dispatch on,
                "fabric2d" gives dispatch two core rows instead of one, which leaves the shared expert
                one row fewer. "fabric2d" needs a Ring topology on sp_axis, on a 2D fabric that wires
                sp_axis into a ring, an even SP size of at least 4, metadata_len == 3,
                num_experts_per_tok <= DISPATCH_FABRIC2D_MAX_TOPK, and a fabric max payload that fits
                a whole routed_emb_dim bf16 token padded to 64 B plus a 64 B routing tail: open the
                mesh with init_helpers.moe_fabric_payload_size for a model that opts in.
            dispatch_fwd_vc_pages: Pages one of dispatch_fabric2d's forwarding channels holds.
            combine_fwd_vc_pages: Pages one of combine's forwarding channels holds, for combine_fabric2d and
                for the routed expert overlapped with combine.
            gate_bias_centered: cache and use the gate's correction bias mean-centred (the model config's
                MOE_GATE_BIAS_CENTERED, see tt_moe_gate_prefill.centre_gate_bias).
            gate_bias_fp32: keep the gate's correction bias fp32 on device (the model config's
                MOE_GATE_BIAS_FP32, see tt_moe_gate_prefill.gate_bias_fp32).
            hy4_shared_experts: None (default): the layer as it is. A tt.hy4.shared_experts.SharedExpertTensors
                (Hy4-preview): the routed experts run SLICED over the SP axis on those tensors, which another
                model shares (tt/hy4/shared_experts.py); this layer's whole-expert weights are not loaded, and
                dispatch / combine are not used. Needs the 2D-TP shared expert and no latent space.
            hy4_shared_capacity_factor: rows of a chip's dispatch buffer of a sliced layer, in chunks of the pass's
                tokens (None: tt/hy4/shared_experts.py capacity_factor: num_experts_per_tok, where no pass can
                overflow the buffer, unless HY4_SHARED_CAPACITY names a smaller one). Below num_experts_per_tok a
                pass can overflow and overflow is not handled: see TtSlicedRoutedExperts.
            sp_axis: Mesh axis the dispatch groups (SP) run along; TP is the other axis. 0 (default)
                is the 8x4 Galaxy layout; 1 puts SP on the 4-wide ring axis for the 4x4 prefill
                stages. Dispatch / combine run on sp_axis; the gate all-reduce, shared expert, latent
                projections, x all-gather and post-combine reduce run on the TP axis.
        """
        super().__init__()
        self.mesh_device = mesh_device
        # Shared per-mesh CCL singleton: persistent global semaphores for the TP all-gather of x,
        # so all_gather_async reuses them instead of leaking fresh L1 semaphores every layer.
        self.tt_ccl = get_tt_ccl(mesh_device)
        self.dispatch_group_size = dispatch_group_size
        self.num_dispatch_groups = num_dispatch_groups
        self.experts_per_chip = experts_per_chip
        self.num_routed_experts = num_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.seq_len_per_chip = seq_len_per_chip
        self.dispatch_fwd_vc_pages = dispatch_fwd_vc_pages
        self.combine_fwd_vc_pages = combine_fwd_vc_pages
        self.layer_idx = layer_idx  # GLOBAL index; only consumed by the env-gated routing dump
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.routed_emb_dim = emb_dim if routed_emb_dim is None else routed_emb_dim
        self.shared_hidden_dim = hidden_dim if shared_hidden_dim is None else shared_hidden_dim
        self.use_latent_moe = self.routed_emb_dim != emb_dim
        assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
        self.sp_axis = sp_axis
        self.tp_axis = 1 - sp_axis

        # Per-axis CCL config: tuples are indexed by mesh axis (axis 0, axis 1), so pick the SP and TP
        # entries by axis.
        if isinstance(num_links, tuple):
            self.sp_num_links, self.tp_num_links = num_links[self.sp_axis], num_links[self.tp_axis]
        else:
            self.sp_num_links = self.tp_num_links = num_links

        if isinstance(topology, tuple):
            self.sp_topology, self.tp_topology = topology[self.sp_axis], topology[self.tp_axis]
        else:
            self.sp_topology = self.tp_topology = topology

        if moe_transport is not None and moe_transport not in MOE_TRANSPORTS:
            raise ValueError(f"TtMoe: moe_transport must be one of {MOE_TRANSPORTS} or None, got {moe_transport!r}")
        # Settled before the sub-device manager, which a failure in the wrappers' own checks would leave registered.
        fabric2d_error = None
        if moe_transport != "direct":
            if self.sp_topology != ttnn.Topology.Ring:
                fabric2d_error = (
                    f"fabric2d runs a ring on the SP axis {self.sp_axis}, but its topology is {self.sp_topology}"
                )
            elif metadata_len != 3:
                fabric2d_error = f"the fabric2d ops write 3 metadata fields per token, got {metadata_len=}"
            else:
                fabric2d_error = fabric2d_setup_error(
                    mesh_device,
                    cluster_axis=self.sp_axis,
                    emb_dim=self.routed_emb_dim,
                    op="dispatch",
                    num_experts_per_tok=num_experts_per_tok,
                )

        # 2D-TP shared expert (TtMlp2D): its collectives run on both mesh axes, including the SP axis dispatch
        # uses, so it runs on the full grid before dispatch instead of overlapped with it on a sub-device.
        self.shared_expert_2d_tp = shared_expert_2d_tp
        if shared_expert_2d_tp and overlap_shared_expert_with_dispatch:
            logger.info("TtMoe: 2D-TP shared expert runs before dispatch, not overlapped with it")
        self.overlap_shared_expert_with_dispatch = overlap_shared_expert_with_dispatch and not shared_expert_2d_tp
        # Optional SubDeviceTraceController (capture phase): the shared-expert/dispatch overlap's
        # sub-device load/clear go through it so the trace can be split at those boundaries instead of
        # resetting worker state mid-capture. None => load/clear the mesh device directly.
        self._trace_controller = None

        # Always create dispatch table at init (static tensor) - needed by gate and dispatch module
        expert_dispatch_table = ExpertMapping.create_dispatch_table(
            num_routed_experts, dispatch_group_size, num_dispatch_groups
        )

        # Build gate internally
        gate_config = TtMoEGateConfig(
            dim=emb_dim,
            sp_dim=seq_len_per_chip,
            n_routed_experts=num_routed_experts,
            n_activated_experts=num_experts_per_tok,
            n_expert_groups=n_expert_groups,
            n_limited_groups=n_limited_groups,
            route_scale=route_scale,
            max_sp_dim=max_gate_seq_len_per_chip,
            bias_centered=gate_bias_centered,
            bias_fp32=gate_bias_fp32,
        )
        gate_config.ccl_config["DISPATCH_AXIS"] = self.sp_axis
        gate_config.ccl_config["TP_AXIS"] = self.tp_axis
        # The gate's only collective is its all-reduce on the TP axis (cluster_axis=TP_AXIS), so its one
        # NUM_LINKS and TOPOLOGY are the TP axis's.
        gate_config.ccl_config["NUM_LINKS"] = self.tp_num_links
        gate_config.ccl_config["TOPOLOGY"] = self.tp_topology
        if gate_score_func is not None:
            gate_config.score_func = gate_score_func

        # Cache-only case (gate_weights=None): no tensors, so the gate loads from weight_cache_path and refuses
        # a missing centred bias instead of caching a placeholder under its name.
        if gate_weights is not None:
            gate_weight = gate_weights["weight"]
            gate_bias = gate_weights["e_score_correction_bias"]
        else:
            gate_weight = None
            gate_bias = None

        self.gate = TtMoEGatePrefill(
            gate_config,
            mesh_device,
            weight=gate_weight,
            bias=gate_bias,
            fallback_mode=gate_fallback_mode,
            weight_cache_path=weight_cache_path,
            cache_name_prefix=f"layer_{layer_idx}.gate",
            is_balanced=is_balanced,
            hash_table=gate_hash_table,
        )

        self.routing_setup = TtMoERoutingSetup(
            mesh_device,
            expert_dispatch_table,
            num_links=self.sp_num_links,  # offset_cumsum gathers along the SP axis
            experts_per_chip=experts_per_chip,
            use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
            sp_axis=self.sp_axis,
        )
        logger.debug(f"Initializing TtMoe")
        logger.debug(f"  mesh_device.shape={mesh_device.shape}")
        logger.debug(f"  dispatch_group_size={dispatch_group_size}, num_dispatch_groups={num_dispatch_groups}")
        logger.debug(f"  experts_per_chip={experts_per_chip}, num_routed_experts={num_routed_experts}")
        logger.debug(f"  num_experts_per_tok={num_experts_per_tok}")
        logger.debug(f"  seq_len_per_chip={seq_len_per_chip}, emb_dim={emb_dim}, hidden_dim={hidden_dim}")

        self.tt_expert_dispatch_table = TtDispatchModule.shard_expert_dispatch_table(
            mesh_device, expert_dispatch_table, dispatch_axis=self.sp_axis
        )
        # The ring wiring needs a device tensor, and this is the first.
        if (
            moe_transport != "direct"
            and fabric2d_error is None
            and not axis_wired_into_ring(self.tt_expert_dispatch_table, cluster_axis=self.sp_axis)
        ):
            fabric2d_error = f"the fabric {ttnn.get_fabric_config()} came up without a wrap link on axis {self.sp_axis}; check the wrap cabling"
        if fabric2d_error is not None and moe_transport == "fabric2d":
            raise ValueError(f"TtMoe: moe_transport 'fabric2d': {fabric2d_error}")
        if moe_transport is None:
            moe_transport = "direct" if fabric2d_error is not None else "fabric2d"
            if fabric2d_error is not None:
                logger.info(f"TtMoe: running dispatch and combine, not the fabric2d ops: {fabric2d_error}")
        self.moe_transport = moe_transport

        force_shared_expert_linear = (
            self.overlap_shared_expert_with_dispatch
            and self.tp_topology == ttnn.Topology.Ring
            and moe_transport != "fabric2d"
        )
        self.shared_expert_topology = ttnn.Topology.Linear if force_shared_expert_linear else self.tp_topology
        if force_shared_expert_linear:
            logger.info(
                "TtMoe: shared-expert reduce-scatter forced to Linear (overlapped with the direct dispatch on a "
                "TP-ring fabric) to avoid an EDM deadlock; other TP collectives keep Ring"
            )

        # ========================================
        # Sub-devices: when overlap is enabled, split the Tensix grid into a "dispatch"
        # strip and a "shared expert" strip so the two ops run on disjoint cores and the
        # Fast-Dispatch per-sub-device counters let them overlap on-chip.
        #   sub-device 0 (dispatch_sd):     rows [0, dispatch_sd_rows)
        #   sub-device 1 (shared_sd):       rows [dispatch_sd_rows, grid_y)
        # When overlap is disabled, both ops run sequentially on the full grid and no
        # sub-device manager is created.
        # ========================================
        if self.overlap_shared_expert_with_dispatch:
            # routed_x is TILE, so dispatch_fabric2d untilizes it on row 1, under its senders on row 0
            # next to the ethernet cores.
            dispatch_sd_rows = 2 if moe_transport == "fabric2d" else 1
            grid = mesh_device.compute_with_storage_grid_size()
            grid_x, grid_y = grid.x, grid.y
            assert 0 < dispatch_sd_rows < grid_y, f"dispatch_sd_rows={dispatch_sd_rows} must be in (0, grid_y={grid_y})"
            dispatch_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, dispatch_sd_rows - 1))}
            )
            shared_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, dispatch_sd_rows), ttnn.CoreCoord(grid_x - 1, grid_y - 1))}
            )
            dispatch_sd = ttnn.SubDevice([dispatch_cores])
            shared_sd = ttnn.SubDevice([shared_cores])
            self.sd_manager_id = mesh_device.create_sub_device_manager([dispatch_sd, shared_sd], 0)
            self.dispatch_sd_id = ttnn.SubDeviceId(0)
            self.shared_sd_id = ttnn.SubDeviceId(1)
            # Stash the CoreRangeSet of the shared sub-device so TtSharedExpert can build
            # sub-device-confined shard_specs in Python without a C++ worker_cores binding.
            self.shared_sd_cores = shared_cores
            logger.debug(
                f"Sub-devices: grid={grid_x}x{grid_y}, dispatch=rows[0,{dispatch_sd_rows}), "
                f"shared=rows[{dispatch_sd_rows},{grid_y})"
            )
        else:
            self.sd_manager_id = None
            self.dispatch_sd_id = None
            self.shared_sd_id = None
            self.shared_sd_cores = None
            logger.debug("Sub-devices disabled: shared expert and dispatch will run sequentially")

        # Initialize dispatch module (SP axis)
        if moe_transport == "fabric2d":
            self.dispatch_module = TtDispatch2dModule(
                mesh_device=mesh_device,
                experts_per_chip=experts_per_chip,
                num_routed_experts=num_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
                max_dispatch_buffer_token_size=max_dispatch_buffer_token_size,
                seq_len_per_chip=seq_len_per_chip,
                emb_dim=self.routed_emb_dim,
                cluster_axis=self.sp_axis,
                num_links=self.sp_num_links,
                subdevice_id=self.dispatch_sd_id,
                # Fetched here, at init, so the buffers are placed before any forward's tensors, and every layer
                # shares one pair.
                buffers=self.tt_ccl.get_dispatch_fabric2d_buffers(
                    self.routed_emb_dim,
                    seq_len_per_chip,
                    self.sp_num_links,
                    self.dispatch_fwd_vc_pages,
                    cluster_axis=self.sp_axis,
                ),
                fwd_vc_pages=self.dispatch_fwd_vc_pages,
            )
        else:
            self.dispatch_module = TtDispatchModule(
                mesh_device=mesh_device,
                dispatch_group_size=dispatch_group_size,
                experts_per_chip=experts_per_chip,
                num_routed_experts=num_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
                metadata_len=metadata_len,
                max_dispatch_buffer_token_size=max_dispatch_buffer_token_size,
                seq_len_per_chip=seq_len_per_chip,
                emb_dim=self.routed_emb_dim,
                cluster_axis=self.sp_axis,
                num_links=self.sp_num_links,
                topology=self.sp_topology,
                subdevice_id=self.dispatch_sd_id,
            )

        # Initialize combine module (SP axis)
        if moe_transport == "fabric2d":
            self.combine_module = TtCombine2dModule(
                mesh_device=mesh_device,
                experts_per_chip=experts_per_chip,
                num_experts_per_tok=num_experts_per_tok,
                seq_len_per_chip=seq_len_per_chip,
                emb_dim=self.routed_emb_dim,
                cluster_axis=self.sp_axis,
                num_links=self.sp_num_links,
                fwd_vc_pages=self.combine_fwd_vc_pages,
            )
        else:
            self.combine_module = TtCombineModule(
                mesh_device=mesh_device,
                dispatch_group_size=dispatch_group_size,
                num_dispatch_groups=num_dispatch_groups,
                experts_per_chip=experts_per_chip,
                num_experts_per_tok=num_experts_per_tok,
                seq_len_per_chip=seq_len_per_chip,
                cluster_axis=self.sp_axis,
                num_links=self.sp_num_links,
                topology=self.sp_topology,
                init_zeros=False,
            )

        # Build (group, chip, local_expert) -> global expert id table, sharded
        # across the EP mesh so each device holds (1, 1, experts_per_chip).
        # Then squeeze the two leading singleton dims so each device has a 1D
        # (experts_per_chip,) lookup vector (required by extract/insert validators).
        global_expert_idx_tt = ttnn.from_torch(
            ExpertMapping.create_global_expert_idx_table(
                experts_per_chip=experts_per_chip,
                dispatch_group_size=dispatch_group_size,
                num_dispatch_groups=num_dispatch_groups,
            ),
            mesh_mapper=get_ep_mesh_mapper(mesh_device, self.sp_axis),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            dtype=ttnn.uint32,
        )
        global_expert_idx_tt = ttnn.squeeze(global_expert_idx_tt, 0)
        global_expert_idx_tt = ttnn.squeeze(global_expert_idx_tt, 0)

        # An opted-in model (None) overlaps wherever the op can run: only Blackhole has it, combine_fabric2d relays tokens
        # around a ring so the 2D fabric must wrap along the SP mesh axis, and each token is at most two fabric packets so
        # the payload must fit half of one. A mesh opened with the model's own payload (EMB_SIZE), or on a fabric that
        # does not wrap, runs the routed expert then combine instead; moe_fabric_payload_size opens one with room for
        # the overlap.
        overlap_payload = combine_overlap_payload_size(self.routed_emb_dim)
        fabric_payload = ttnn.get_tt_fabric_max_payload_size_bytes() if is_blackhole() else 0
        # TORUS_Y wraps mesh axis 0, TORUS_X wraps axis 1, TORUS_XY both.
        ring_axis_wraps = ttnn.get_fabric_config() in (
            ttnn.FabricConfig.FABRIC_2D_TORUS_Y if self.sp_axis == 0 else ttnn.FabricConfig.FABRIC_2D_TORUS_X,
            ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        )
        overlap_fits = is_blackhole() and ring_axis_wraps and fabric_payload >= overlap_payload
        if overlap_routed_expert_with_combine is None:
            overlap_routed_expert_with_combine = overlap_fits
        elif overlap_routed_expert_with_combine and not overlap_fits:
            raise ValueError(
                f"overlap_routed_expert_with_combine needs Blackhole, a 2D fabric that wraps along mesh axis {self.sp_axis} (got "
                f"{'a ring' if ring_axis_wraps else 'no ring'}), and a fabric payload of at least {overlap_payload} B "
                f"for half a bf16 token plus combine_fabric2d's routing tail (got {fabric_payload} B); open the mesh "
                f"with moe_fabric_payload_size on a torus"
            )
        logger.info(
            f"TtMoe: moe_transport {moe_transport!r}, routed expert overlapped with combine_fabric2d: "
            f"{overlap_routed_expert_with_combine} (axis {self.sp_axis} {'ring' if ring_axis_wraps else 'linear'}, "
            f"fabric payload {fabric_payload} B, overlap needs {overlap_payload} B)"
        )
        # combine_fabric2d relays tokens between the chips of one ring, so each chip needs its own dispatch
        # group's rows of the table -- one row per ring chip -- and no other group's. Combine runs on the SP mesh
        # axis, so a group is a line along it: shard the groups across the TP axis and replicate along SP.
        self.overlap_routed_expert_with_combine = overlap_routed_expert_with_combine
        # Fetched here, not in forward: the first call creates them and synchronizes, which a trace cannot capture.
        self.combine_overlap_semaphores = (
            self.tt_ccl.get_combine_overlap_semaphores() if overlap_routed_expert_with_combine else None
        )
        # Fetched at init, before the first forward, so it is not allocated amid one forward's buffers; see
        # TT_CCL.get_combine_forwarding_buffer.
        self.combine_forwarding_buffer = (
            self.tt_ccl.get_combine_forwarding_buffer(
                self.routed_emb_dim,
                experts_per_chip,
                num_experts_per_tok,
                self.seq_len_per_chip,
                self.sp_num_links,
                fwd_vc_pages=self.combine_fwd_vc_pages,
                combine_axis=self.sp_axis,
            )
            if overlap_routed_expert_with_combine
            else None
        )
        self.replicated_global_expert_idx_tt = None
        if overlap_routed_expert_with_combine:
            assert (
                tuple(mesh_device.shape)[self.tp_axis] == num_dispatch_groups
            ), f"{num_dispatch_groups} dispatch groups on a {tuple(mesh_device.shape)} mesh: expected one per TP index"
            self.replicated_global_expert_idx_tt = ttnn.from_torch(
                ExpertMapping.create_global_expert_idx_table(
                    experts_per_chip=experts_per_chip,
                    dispatch_group_size=dispatch_group_size,
                    num_dispatch_groups=num_dispatch_groups,
                ),
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, self.tp_axis)
                ),
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                dtype=ttnn.uint32,
            )

        # Hy4 switch: the routed experts sliced over the SP axis on shared tensors (tt/hy4/shared_experts.py)
        self.hy4_sliced = None
        if hy4_shared_experts is not None:
            from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import TtSlicedRoutedExperts
            from models.demos.deepseek_v3_d_p.tt.hy4.shared_experts import capacity_factor as hy4_capacity_factor

            if hy4_shared_capacity_factor is None:
                hy4_shared_capacity_factor = hy4_capacity_factor(num_experts_per_tok)
            assert shared_expert_2d_tp and not self.use_latent_moe, "sliced routed experts: 2D-TP shared expert only"
            self.hy4_sliced = TtSlicedRoutedExperts(
                mesh_device,
                hy4_shared_experts,
                tt_ccl=self.tt_ccl,
                expert_dispatch_table=expert_dispatch_table,
                num_routed_experts=num_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
                seq_len_per_chip=seq_len_per_chip,
                emb_dim=emb_dim,
                sp_axis=self.sp_axis,
                sp_num_links=self.sp_num_links,
                tp_num_links=self.tp_num_links,
                sp_topology=self.sp_topology,
                tp_topology=self.tp_topology,
                activation=routed_expert_activation,
                capacity_factor=hy4_shared_capacity_factor,
                routing_use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
            )

        # Initialize routed expert (a sliced layer has none: its weights are the shared tensors)
        self.routed_expert = (
            None
            if self.hy4_sliced is not None
            else TtRoutedExpert(
                mesh_device=mesh_device,
                experts_per_chip=experts_per_chip,
                global_expert_idx_table=global_expert_idx_tt,
                emb_dim=self.routed_emb_dim,
                hidden_dim=hidden_dim,
                max_tokens=max_dispatched_tokens_per_expert,
                torch_weights=routed_expert_weights,
                activations_dtype=routed_expert_activations_dtype,
                weights_dtype=routed_expert_weights_dtype,
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"layer_{layer_idx}.routed_expert",
                activation=routed_expert_activation,
                hybrid_token_threshold=routed_expert_hybrid_token_threshold,
                weights_dram_nd_sharded=routed_expert_weights_dram_nd_sharded,
                sp_axis=self.sp_axis,
            )
        )

        # Initialize shared expert: 2D TP (TtMlp2D, every weight sharded once; hidden over the TP axis, the
        # intermediate over the SP axis) or 1D TP (TtSharedExpert, replicated over the SP axis).
        if shared_expert_2d_tp:
            self.shared_expert = TtMlp2D(
                mesh_device,
                emb_dim=emb_dim,
                hidden_dim=self.shared_hidden_dim,
                hidden_axis=self.tp_axis,
                torch_weights=shared_expert_weights,
                weights_dtype=shared_expert_weights_dtype,
                activations_dtype=shared_expert_activations_dtype,
                activation=shared_expert_activation,
                clamped_silu_glu_limit=shared_expert_clamped_silu_glu_limit,
                # Indexed by mesh axis: the gather / reduce-scatter run on the SP axis, the all-reduce on TP.
                num_links=tuple(self.sp_num_links if a == self.sp_axis else self.tp_num_links for a in (0, 1)),
                topology=tuple(self.sp_topology if a == self.sp_axis else self.tp_topology for a in (0, 1)),
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"layer_{layer_idx}.shared_expert",
            )
        else:
            self.shared_expert = TtSharedExpert(
                mesh_device=mesh_device,
                # The shared expert reads the pre-projection hidden, so it stays at the full emb_dim.
                emb_dim=emb_dim,
                hidden_dim=self.shared_hidden_dim,
                torch_weights=shared_expert_weights,
                num_links=self.tp_num_links,
                topology=self.shared_expert_topology,
                activations_dtype=shared_expert_activations_dtype,
                weights_dtype=shared_expert_weights_dtype,
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"layer_{layer_idx}.shared_expert",
                subdevice_id=self.shared_sd_id,
                subdevice_cores=self.shared_sd_cores,
                activation=shared_expert_activation,
                situ_beta=shared_expert_situ_beta,
                situ_linear_beta=shared_expert_situ_linear_beta,
                clamped_silu_glu_limit=shared_expert_clamped_silu_glu_limit,
                tp_axis=self.tp_axis,
            )

        self.latent_projections = (
            TtLatentMoeProjections(
                mesh_device=mesh_device,
                emb_dim=emb_dim,
                routed_emb_dim=self.routed_emb_dim,
                torch_weights=latent_weights,
                use_norm=latent_use_norm,
                rms_norm_eps=rms_norm_eps,
                # ~10% of routed-expert FLOPs, so they take the shared expert's precision.
                weights_dtype=shared_expert_weights_dtype,
                num_links=self.tp_num_links,
                topology=self.tp_topology,
                weight_cache_path=weight_cache_path,
                cache_name_prefix=f"layer_{layer_idx}.latent_proj",
                tp_axis=self.tp_axis,
            )
            if self.use_latent_moe
            else None
        )

        # Initialize reduce module for post-combine reduction (TP axis)
        # topk_dim=3 because combine output is (1, dispatch_group_size, seq_len, topk, emb_dim)
        # cluster_axis=tp_axis to reduce-scatter across the TP axis (same as shared expert)
        self.reduce_module = TtReduceModule(
            mesh_device=mesh_device,
            topk_dim=3,  # topk is at dim 3 in 5D tensor from combine
            cluster_axis=self.tp_axis,  # TP axis for reduce-scatter
            num_links=self.tp_num_links,
            topology=self.tp_topology,
        )

        # Load debug flags from environment
        self.debug_token_count = os.getenv("TT_DS_PREFILL_DEBUG_TOKEN_COUNT", "0").lower() in ("1", "true", "yes")

        logger.debug("TtMoe initialization complete")

    def set_trace_controller(self, controller):
        """Attach (or clear with None) a SubDeviceTraceController. While set, the shared-expert/
        dispatch overlap routes its sub-device load/clear through the controller so a ttnn trace can
        be split at those boundaries (see utils/sub_device_trace.py)."""
        self._trace_controller = controller

    def release_sub_device_manager(self):
        """Remove the overlap sub-device manager this MoE created (no-op if overlap is off). Call
        before closing the mesh device — leaving managers registered at close has been observed to
        segfault the teardown. Idempotent."""
        if getattr(self, "sd_manager_id", None) is not None:
            self.mesh_device.remove_sub_device_manager(self.sd_manager_id)
            self.sd_manager_id = None

    _dump_traced_warned = False  # see the traced-path branch below; warn once per process
    _overlap_forward_logged = False  # the first overlapped forward logs once per process

    def _dump_routing(
        self,
        indices: ttnn.Tensor,
        scores: ttnn.Tensor,
        actual_start: int,
        cache_user_id: int,
        traced: bool,
    ) -> None:
        """Env-gated (PREFILL_DUMP_ROUTING_DIR) host dump of the gate's per-token top-k selection.

        A no-op unless the var is set. The routing tensors never otherwise leave the device, so this
        costs a full device sync plus a [tokens, topk] readback per layer per chunk: a debug tool, not
        a production path. The file name carries the GLOBAL layer index, the KV slot and the chunk's
        absolute KV start, because start is what lets the analysis script invert the rotated
        block-cyclic chip->token mapping back to global token order (see rotated_chip_positions).

        The ids written are GLOBAL expert ids (0..num_routed_experts-1), plus the pad sentinel
        num_routed_experts: the gate matmul is TP-sharded on K and all-reduced, so every chip runs the
        top-k over the FULL expert axis. Expert parallelism only enters later, in dispatch.
        """
        dump_dir = os.environ.get("PREFILL_DUMP_ROUTING_DIR")
        if not dump_dir:
            return
        # Every dumped layer costs a device sync, so a 93-layer x 11-chunk run pays ~1000 of them and
        # writes ~700 MB. PREFILL_DUMP_ROUTING_LAYERS narrows it to the layers actually being chased
        # (e.g. the ones that already have a KV dump). Unset = every MoE layer.
        wanted = os.environ.get("PREFILL_DUMP_ROUTING_LAYERS")
        if wanted and str(self.layer_idx) not in {s.strip() for s in wanted.split(",") if s.strip()}:
            return
        if traced:
            # A device->host readback is illegal inside a trace capture, and a capture recorded with
            # one would be wrong for every replay. Stay off and say so rather than corrupt the run.
            # Once per process, not once per MoE layer per chunk -- that would be ~69 x N identical
            # lines on Kimi-K3 and would bury everything else in the log.
            if not TtMoe._dump_traced_warned:
                TtMoe._dump_traced_warned = True
                logger.warning(
                    "[TtMoe] PREFILL_DUMP_ROUTING_DIR is set but this is the traced path; "
                    "routing dump skipped for all layers (run with use_trace=False to collect it)"
                )
            return
        try:
            # The gate output is TP-replicated (the logits all-reduce), so concat on tensor dim 0 over the
            # SP axis and collapse the TP replicas.
            composer = get_sp_mesh_composer(self.mesh_device, self.sp_axis)
            host_indices = ttnn.to_torch(indices, mesh_composer=composer).reshape(-1, self.num_experts_per_tok)
            host_scores = ttnn.to_torch(scores, mesh_composer=composer).reshape(-1, self.num_experts_per_tok)
            sp_factor = int(self.mesh_device.shape[self.sp_axis])
            os.makedirs(dump_dir, exist_ok=True)
            torch.save(
                {
                    # int32, not int16: the sentinel is num_routed_experts and a wider expert space
                    # would not fit int16. The file is written once and read offline; size is not the
                    # constraint here.
                    "expert_ids": host_indices.to(torch.int32),
                    "expert_weights": host_scores.to(torch.float32),
                    "layer_idx": self.layer_idx,
                    "slot_id": int(cache_user_id),
                    "actual_start": int(actual_start),
                    "sp_factor": sp_factor,
                    "tokens_per_chip": int(host_indices.shape[0]) // sp_factor,
                    "num_routed_experts": int(self.num_routed_experts),
                },
                os.path.join(
                    dump_dir,
                    f"routing_layer{self.layer_idx}_slot{int(cache_user_id)}_start{int(actual_start)}.pt",
                ),
            )
        except Exception as exc:  # diagnostics must never fail a run
            logger.warning(f"[TtMoe] routing dump for layer {self.layer_idx} failed: {exc}")

    def _routed_expert_and_combine(
        self, dispatched_buffer, metadata, all_expert_offsets, expert_token_counts, expert_region_offsets
    ):
        """Steps 3 and 4 as one program: the routed expert, and combine_fabric2d taking each expert as soon
        as it is written. Returns combine's output, the same (1, 1, seq_len_per_chip, topk, emb) the separate
        combine produces.

        `all_expert_offsets` is every origin chip's row of the dispatch offsets, (dispatch_group_size,
        num_routed_experts) replicated along the dispatch axis: combine walks every origin chip's runs, not
        just its own. offset_cumsum already builds it from the histograms it gathers, so no all-gather here."""
        return self.routed_expert.forward_with_combine(
            dispatched_buffer,
            expert_token_counts,
            expert_region_offsets,
            metadata,
            all_expert_offsets,
            self.replicated_global_expert_idx_tt,
            combine_axis=self.sp_axis,
            combine_num_links=self.sp_num_links,
            num_experts_per_tok=self.num_experts_per_tok,
            seq_len_per_chip=self.seq_len_per_chip,
            combine_semaphores=self.combine_overlap_semaphores,
            forwarding_buffer=self.combine_forwarding_buffer,
            combine_fwd_vc_pages=self.combine_fwd_vc_pages,
        )

    def _forward_sliced(self, x, scores, indices, gate_logits, residual, return_intermediates):
        """The layer with the routed experts sliced over the SP axis (hy4_shared_experts): the gate's picks, the
        2D-TP shared expert on x as it arrives, the TP all-gather of x, then tt/hy4/shared_experts.py in place of
        routing setup, dispatch, routed experts, combine and reduce."""
        gate_logits = (
            ttnn.to_memory_config(gate_logits, ttnn.DRAM_MEMORY_CONFIG)
            if return_intermediates
            else ttnn.deallocate(gate_logits)
        )
        shared_output = self.shared_expert(x)
        if self.mesh_device.shape[self.tp_axis] > 1:
            x = ttnn.experimental.all_gather_async(
                x,
                dim=-1,
                cluster_axis=self.tp_axis,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.tp_num_links,
                topology=self.tp_topology,
                num_workers_per_link=8,
            )
        # (measurement: with the stage marks the sliced path marks its own stages too, "sl <stage>")
        self.hy4_sliced.trace_marks = (self._trace_controller, getattr(self, "layer_idx", -1))
        routed_output = self.hy4_sliced(x, scores, indices)
        if self._trace_controller is not None:  # (the shared expert, the TP gather of x, the sliced routed experts)
            self._trace_controller.mark(("sliced", getattr(self, "layer_idx", -1)))
        x = ttnn.deallocate(x, force=True)
        routed_output = ttnn.squeeze(routed_output, dim=0)
        if residual is not None:
            with_residual = ttnn.add(shared_output, residual)
            ttnn.deallocate(shared_output)
            shared_output = with_residual
        final_output = ttnn.add(routed_output, shared_output, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        intermediates = None
        if return_intermediates:
            intermediates = TtMoEIntermediates(
                gate_scores=scores,
                gate_indices=indices,
                gate_logits=gate_logits,
                dispatched_buffer=None,
                metadata=None,
                expert_outputs=None,
                shared_output=shared_output,
                combined_output=None,
                routed_output=routed_output,
                latent_routed_output=None,
                latent_input=None,
                expert_token_counts=None,
            )
        else:
            for t in (scores, indices, routed_output, shared_output):
                ttnn.deallocate(t)
        ttnn.tracy_message("`TT_SIGNPOST: MoE_END`")
        return final_output, intermediates

    def forward(
        self,
        x: ttnn.Tensor,
        return_intermediates: bool = False,
        actual_isl: int = None,
        padding_side: str = "right",
        actual_start: Optional[int] = None,
        metadata: Optional[tuple] = None,
        input_ids: Optional[torch.Tensor] = None,
        cache_user_id: int = 0,
        residual: Optional[ttnn.Tensor] = None,
    ) -> tuple[ttnn.Tensor, Optional[TtMoEIntermediates]]:
        """
        Forward pass through the full MoE pipeline.

        Args:
            x: Input tensor - TILE_LAYOUT, sharded:
               - For 2D mesh: dim 0 sharded across the SP axis, dim -1 across the TP axis
                 (dims=(0, -1) at sp_axis=0, (-1, 0) at sp_axis=1)
               - Shape per device: (dispatch_group_size/SP, seq_len_per_chip, emb_dim/TP)
            return_intermediates: If True, return intermediate tensors for debugging
            actual_isl: Actual ISL of the sequence (None = no padding). Doubles as the padding-config
                GUARD: not-None enables padding awareness. On the traced path (`metadata` set) that is
                its ONLY role — pass the full chunk, since the real per-chunk bound is read on-device
                from the metadata tensors and this value is unused.
            padding_side: Padding side of the sequence
            actual_start: chunked-prefill absolute KV position of this chunk's first real token
                (None/0 = single-shot, sequential SP layout). Required for correct per-chip real-token
                counts: chunked prefill feeds the KV-pad-aware ROTATED block-cyclic layout, where a
                chip's real rows are NOT its slice of the natural sequence. See build_padding_config.
            metadata: the traced path's (slot_id, actual_start, actual_end) tuple of 1-element uint32
                device tensors. When given, the padding config is built ON DEVICE from them
                (build_padding_config_device) instead of on host — the host builder's from_torch is
                illegal inside a trace capture, and a config baked in at capture time would be wrong
                for every later chunk. Ignored unless padding awareness is active (actual_isl set and
                a DEVICE_FP32 or GPT_DEVICE gate).
            input_ids: host token ids for the whole sequence, flat, one per row of x. Required by
                the HASH_HOST / HASH_DEVICE gate modes, which select experts by tid2eid[input_ids].
                HASH_DEVICE ships them per forward, so it is illegal inside a trace capture and
                assumes sequential SP placement (not is_balanced).
            residual: optional block residual, added to the output inside the MoE. Not allowed with
                return_intermediates.

        Returns:
            Tuple of (final_output, intermediates):
            - final_output: MoE output with same sharding as input
            - intermediates: TtMoEIntermediates if return_intermediates=True, else None
        """
        assert residual is None or not return_intermediates, "residual is not supported with return_intermediates"
        # Preserve profiler region labels without duplicating them through Python logging.
        ttnn.tracy_message("`TT_SIGNPOST: MoE_START`")
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] INPUT SHAPES:")
            logger.debug(f"  x.shape={x.shape}")

        # ========================================
        # Gate: compute weights/indices/offsets/counts from x
        # ========================================
        # Padding awareness is only validated/safe for RIGHT padding. With right padding,
        # real tokens have the lowest indices, so they are packed first in every expert
        # region and stay within the shortened FFN/dispatch bound. For left padding the
        # real tokens land at the tail of each region while padded tokens (in non-sentinel
        # gate modes) are dispatched first, so a shortened bound could drop real tokens.
        # Disable padding awareness for left padding and process the full (always-correct)
        # token range by clearing actual_isl for the rest of this forward.
        #
        # Under trace this stays ON: the captured (metadata) forward always passes the FULL chunk as
        # actual_isl, so build_padding_config yields a single full-range config that the memoization
        # below builds once during warm-up — the replayed command stream contains no host transfer.
        # Only the eager/scalar paths pass a partial actual_isl, and that is the rotated-padded path
        # #51440 fixed.
        if actual_isl is not None and padding_side != "right":
            logger.warning(
                "[TtMoe.forward] padding-aware MoE is only supported for right padding; "
                f"got padding_side={padding_side!r}. Falling back to the full token range."
            )
            actual_isl = None

        # Build the per-device [local_real_tokens, pad_side] config once and share the
        # SAME tensor between the gate topk (sentinel-marks padded rows) and the dispatch
        # op (bounds its token loop). This is only valid in DEVICE_FP32 and GPT_DEVICE, where
        # the gate sentinel-marks padded tokens so routing_setup/combine stay consistent
        # with a shortened dispatch loop. In other gate modes padded tokens keep real
        # expert indices, so dispatch must process the full range -> padding_config=None.
        #
        # NOTE on `actual_isl` in this guard: it plays two DIFFERENT roles depending on the path.
        #   * eager/scalar: it is BOTH the guard (not-None => padding awareness on) AND the actual
        #     bound handed to the host builder below.
        #   * traced (metadata set): it is ONLY the guard. The real per-chunk bound is read on-device
        #     from the metadata tensors, so the caller passes the FULL chunk here (see
        #     TtPrefillRuntime._forward_traced, actual_isl=chunk_size) purely to say "padding
        #     awareness is ON" — its VALUE is deliberately unused. That is what keeps the guard
        #     itself trace-safe: it is a static, capture-time decision (one captured program either
        #     has the padding-aware ops or it does not), while the values that change per chunk stay
        #     on-device. A caller that wanted padding awareness OFF under trace would pass
        #     actual_isl=None and get a capture with no padding-aware path at all.
        padding_config = None
        gate_marks_padding = self.gate.fallback_mode in (GateComputeMode.DEVICE_FP32, GateComputeMode.GPT_DEVICE)
        if actual_isl is not None and gate_marks_padding:
            if metadata is not None:
                # Traced path: the per-chunk scalars live on-device in the metadata tensors, so build
                # the config with the device op. The host builder's from_torch cannot run inside a
                # capture, and a config baked in at capture time would be wrong for every later chunk.
                # `actual_isl` is NOT forwarded here — only the guard above consumed it; the op derives
                # the real bound from actual_start/actual_end itself.
                # Raises for is_balanced=True (not expressible in the op's closed form).
                padding_config = self.gate.build_padding_config_device(metadata, padding_side)
            else:
                padding_config = self.gate.build_padding_config(actual_isl, padding_side, actual_start or 0)

        scores, indices, gate_logits = self.gate(
            ttnn.view(x, (x.shape[0] * x.shape[1], x.shape[2])),
            actual_isl=actual_isl,
            padding_side=padding_side,
            padding_config=padding_config,
            actual_start=actual_start or 0,
            input_ids=input_ids,
        )

        self._dump_routing(indices, scores, actual_start or 0, cache_user_id, metadata is not None)
        if self._trace_controller is not None:  # (the FFN's norm / iHC read and the gate)
            self._trace_controller.mark(("gate", getattr(self, "layer_idx", -1)))

        if self.hy4_sliced is not None:
            return self._forward_sliced(x, scores, indices, gate_logits, residual, return_intermediates)

        (
            tt_expert_offsets,
            tt_expert_token_counts,
            tt_expert_region_offsets,
            _,
            tt_all_expert_offsets,
        ) = self.routing_setup(
            ttnn_top_k_experts_indices=indices,
            num_routed_experts=self.num_routed_experts,
            num_experts_per_tok=self.num_experts_per_tok,
        )

        gate_logits = (
            ttnn.to_memory_config(gate_logits, ttnn.DRAM_MEMORY_CONFIG)
            if return_intermediates
            else ttnn.deallocate(gate_logits)
        )  # gate_logits is only used for debugging/intermediates, move to DRAM or deallocate immediately

        if self.debug_token_count:
            # DEBUG: Print full token counts per expert for monitoring (controlled by env var)
            _counts_4d = ttnn.unsqueeze_to_4D(tt_expert_token_counts)
            _ep_composer = get_ep_mesh_composer(self.mesh_device, self.sp_axis)
            _counts_host = ttnn.to_torch(_counts_4d, mesh_composer=_ep_composer).squeeze(2)
            logger.info(f"[TtMoe.forward] expert_token_counts: {_counts_host.flatten().tolist()}")

            # DEBUG: Print full region offsets per expert for monitoring
            _offsets_4d = ttnn.unsqueeze_to_4D(tt_expert_region_offsets)
            _offsets_host = ttnn.to_torch(_offsets_4d, mesh_composer=_ep_composer).squeeze(2)
            logger.info(f"[TtMoe.forward] expert_region_offsets: {_offsets_host.flatten().tolist()}")

        # Ensure ROW_MAJOR layout for dispatch compatibility
        indices = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT)
        scores = ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT)

        # Reshape back to 3D: (batch*seq, topk) -> (batch, seq, topk)
        seq_dim = x.shape[1]
        batch_dim = x.shape[0]
        scores = ttnn.reshape(scores, (batch_dim, seq_dim, scores.shape[-1]))
        indices = ttnn.reshape(indices, (batch_dim, seq_dim, indices.shape[-1]))

        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"  {scores.shape=} {scores.memory_config()=}")
            logger.debug(f"  {indices.shape=} {indices.memory_config()=}")

        # ========================================
        # Step 0: All-gather x to get full emb_dim (replicated across TP axis)
        # ========================================
        # Input x is sharded: (dispatch_group_size over the SP axis, seq_len_per_chip, emb_dim over the TP axis)
        # Both shared_expert and dispatch need full emb_dim, so all-gather first
        # Only needed if there are multiple devices in the TP axis
        #
        # The 2D-TP shared expert (TtMlp2D) instead takes x as it arrives -- hidden over TP, tokens over SP -- and
        # returns that layout, so it runs here, on the un-gathered x, before dispatch (not overlapped with it).
        shared_output_2d = self.shared_expert(x) if self.shared_expert_2d_tp else None
        if self.mesh_device.shape[self.tp_axis] > 1:
            x = ttnn.experimental.all_gather_async(
                x,
                dim=-1,  # Gather along emb_dim
                cluster_axis=self.tp_axis,  # Gather across the TP axis
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.tp_num_links,
                topology=self.tp_topology,
                num_workers_per_link=8,
            )
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] x (after all_gather) shape: {x.shape}")

        # ========================================
        # Step 0b: LatentMoE -- project into the latent space (Kimi-K3 only)
        # ========================================
        # Outside the sub-device window below: the down-projection feeds dispatch, so it cannot
        # overlap it. x stays full-width for the shared expert, which reads the pre-projection hidden.
        routed_x = self.latent_projections.to_latent(x) if self.use_latent_moe else x
        if self.use_latent_moe and DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] routed_x (latent) shape: {routed_x.shape}")

        if self.moe_transport == "fabric2d":
            # dispatch_fabric2d reads indices from DRAM. Copy them here, outside the sub-device window,
            # so the copy uses the whole grid; the later to_memory_config(indices, DRAM) then returns
            # the same tensor.
            indices = ttnn.to_memory_config(indices, ttnn.DRAM_MEMORY_CONFIG)

        ttnn.tracy_message("`TT_SIGNPOST: dispatch_and_shared_expert_start`")
        if self.overlap_shared_expert_with_dispatch:
            if self._trace_controller is not None:
                self._trace_controller.sub_device_load(self.sd_manager_id)
            else:
                self.mesh_device.load_sub_device_manager(self.sd_manager_id)

        # ========================================
        # Step 1: Dispatch (enabled)
        # ========================================
        # Dispatch expects complete routed-side rows on each device: full emb_dim normally, or the
        # all-gathered latent under LatentMoE (routed_x is x itself when there is no latent space).
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] {routed_x.shape=} {routed_x.memory_config()=}")
        if self.moe_transport == "fabric2d":
            dispatched_buffer, metadata = self.dispatch_module(
                routed_x,
                indices,
                expert_dispatch_table=self.tt_expert_dispatch_table,
                expert_token_counts=tt_expert_token_counts,
                expert_region_offsets=tt_expert_region_offsets,
                all_expert_offsets=tt_all_expert_offsets,
                padding_config=padding_config,
            )
        else:
            dispatched_buffer, metadata = self.dispatch_module(
                routed_x,
                scores,
                indices,
                tt_expert_offsets,
                self.tt_expert_dispatch_table,
                padding_config=padding_config,
            )
        if DEBUG_LOGGING_ENABLED:
            logger.debug(
                f"[TtMoe.forward] Dispatch output: buffer={dispatched_buffer.shape}, metadata={metadata.shape}"
            )

            logger.debug(f"[TtMoe.forward] {x.shape=} {x.memory_config()=}")

        # ========================================
        # Step 2: Shared expert (enabled)
        # ========================================
        # Shared expert expects replicated input (full emb_dim)
        # Convert x to TILE_LAYOUT for shared expert
        shared_output = shared_output_2d if self.shared_expert_2d_tp else self.shared_expert(x)
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] Shared expert output shape: {shared_output.shape}")
        fold_residual = residual is not None
        if fold_residual:
            shared_rs_output = shared_output
            shared_output = ttnn.add(
                shared_rs_output,
                residual,
                sub_core_grids=self.shared_expert.subdevice_cores if self.overlap_shared_expert_with_dispatch else None,
            )
        pcr_weights = None
        if self.overlap_shared_expert_with_dispatch and not return_intermediates:
            pcr_weights = ttnn.reshape(
                scores,
                (1, scores.shape[0], scores.shape[-2], scores.shape[-1], 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                sub_core_grids=self.shared_expert.subdevice_cores,
            )

        if self.overlap_shared_expert_with_dispatch:
            if self._trace_controller is not None:
                self._trace_controller.sub_device_clear()
            else:
                self.mesh_device.clear_loaded_sub_device_manager()
        # NOTE: padding_config is memoized + owned by the gate (build_padding_config caches it per
        # actual_isl so a captured trace's replay reuses the same device tensor instead of re-issuing a
        # host from_torch). Do NOT deallocate it here — it is reused across forwards/replays; freeing it
        # would leave the cache holding a deallocated tensor (next forward's cache hit fails is_allocated()).
        # Dispatch has consumed routed_x by here. Under LatentMoE it is the latent buffer, a distinct
        # allocation needing its own free; without a latent space it IS x, so it is only an alias to
        # drop so that the deallocate below sees a single reference to the buffer.
        latent_input = None
        if not self.use_latent_moe:
            routed_x = None
        elif return_intermediates:
            # to_memory_config short-circuits when the config already matches, handing back a tensor
            # that SHARES routed_x's buffer instead of copying it -- and routed_x is interleaved-DRAM
            # on every path run today. Freeing it then would leave the PCC path reading freed memory,
            # so release routed_x only when a real copy was made.
            latent_input = ttnn.to_memory_config(routed_x, ttnn.DRAM_MEMORY_CONFIG)
            if routed_x.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                routed_x = ttnn.deallocate(routed_x, force=True)
        else:
            routed_x = ttnn.deallocate(routed_x, force=True)
        x = ttnn.deallocate(x, force=True)
        if fold_residual:
            ttnn.deallocate(shared_rs_output)
        if pcr_weights is not None:
            ttnn.deallocate(scores)
            scores = pcr_weights
        else:
            scores = ttnn.to_memory_config(scores, ttnn.DRAM_MEMORY_CONFIG)
        indices = ttnn.to_memory_config(indices, ttnn.DRAM_MEMORY_CONFIG)

        ttnn.tracy_message("`TT_SIGNPOST: dispatch_and_shared_expert_end`")

        # ========================================
        # Step 3: Routed experts (enabled)
        # ========================================
        # Dispatch output is (1, dispatch_group_size_per_device, experts_per_chip, max_tokens, emb_dim)
        # Routed expert expects (experts_per_chip, max_tokens, emb_dim)
        # Squeeze the first two dimensions

        # TtRoutedExpert.forward owns the per-arch layout/dtype prep: Blackhole
        # consumes the ROW_MAJOR bf16 buffer and returns a fresh output; Wormhole
        # tiles it internally for the extract loop. Either way the ROW_MAJOR input
        # is independent of the result and can be freed here, unless the PCC check
        # needs it to compare against the bfloat16 torch reference.
        squeezed_dispatch = ttnn.squeeze(ttnn.squeeze(dispatched_buffer, dim=0), dim=0)
        # Overlapped traced and eager alike: eager, the overlapped program now costs less host time than the routed
        # expert then combine, so the device time it saves is not spent again on the host.
        overlap_combine = self.overlap_routed_expert_with_combine
        if overlap_combine and not TtMoe._overlap_forward_logged:
            TtMoe._overlap_forward_logged = True
            logger.info("TtMoe: forward runs the routed expert overlapped with combine_fabric2d")
        if overlap_combine:
            combined_output = self._routed_expert_and_combine(
                squeezed_dispatch, metadata, tt_all_expert_offsets, tt_expert_token_counts, tt_expert_region_offsets
            )
            # The routed expert's output is internal to the overlapped program.
            expert_outputs = None
        else:
            expert_outputs = self.routed_expert(squeezed_dispatch, tt_expert_token_counts, tt_expert_region_offsets)
        if not return_intermediates:
            dispatched_buffer = ttnn.deallocate(dispatched_buffer)
        if DEBUG_LOGGING_ENABLED and expert_outputs is not None:
            logger.debug(f"[TtMoe.forward] expert_outputs shape: {expert_outputs.shape}")

        if not overlap_combine:
            # Add back the batch dimensions for combine
            # (experts_per_chip, max_tokens, emb_dim) -> (1, 1, experts_per_chip, max_tokens, emb_dim)
            expert_outputs = ttnn.unsqueeze(expert_outputs, dim=0)
            expert_outputs = ttnn.unsqueeze(expert_outputs, dim=0)
            if DEBUG_LOGGING_ENABLED:
                logger.debug(f"[TtMoe.forward] expert_outputs (unsqueezed) shape: {expert_outputs.shape}")

                logger.debug(f"[TtMoe.forward] expert_outputs shape: {expert_outputs.shape} {expert_outputs.dtype=}")

            # ========================================
            # Step 4: Combine (enabled)
            # ========================================
            # Combine expects TILE_LAYOUT input
            if self.moe_transport == "fabric2d":
                combined_output = self.combine_module(
                    expert_outputs,
                    metadata,
                    expert_token_counts=tt_expert_token_counts,
                    expert_region_offsets=tt_expert_region_offsets,
                    all_expert_offsets=tt_all_expert_offsets,
                )
            else:
                combined_output = self.combine_module(
                    expert_outputs,
                    metadata,
                    tt_expert_token_counts,
                    tt_expert_region_offsets,
                )
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] combined_output shape: {combined_output.shape} {combined_output.dtype=}")

        # ========================================
        # Step 5: Reduce (fused weighted sum over topk + reduce-scatter for TP sharding)
        # ========================================
        # combined_output: (1, dispatch_group_size, seq_len_per_chip, num_experts_per_tok, emb_dim)
        #                  (1, 1, 256, 4, 2048) per device - 5D tensor, ROW_MAJOR
        #
        # TtReduceModule uses fused post_combine_reduce kernel:
        # 1. Fused weighted sum over topk (dim=3): reads ROW_MAJOR, outputs TILE_LAYOUT
        # 2. Reduce-scatter across TP axis: (1, 1, 256, 2048) -> (1, 1, 256, 512) per device
        routed_output = self.reduce_module(
            combined_output,
            weights=scores,
            indices=indices,
            expert_dispatch_table=self.tt_expert_dispatch_table,
        )
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] routed_output (after reduce) shape: {routed_output.shape}")

        # ========================================
        # Step 5b: LatentMoE -- project back out of the latent space (Kimi-K3 only)
        # ========================================
        # Must stay above the squeeze: the distributed norm inside from_latent() is rank-4 only.
        latent_routed_output = None
        if self.use_latent_moe:
            if return_intermediates:
                # Reshape only; from_latent() reads routed_output without mutating it.
                latent_routed_output = ttnn.squeeze(routed_output, dim=0)
            routed_output = self.latent_projections.from_latent(routed_output)
            if DEBUG_LOGGING_ENABLED:
                logger.debug(f"[TtMoe.forward] routed_output (after latent up_proj) shape: {routed_output.shape}")

        # Remove extra batch dimensions to match shared_output shape
        # (1, 1, 256, 512) -> (1, 256, 512)
        routed_output = ttnn.squeeze(routed_output, dim=0)
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] routed_output (squeezed) shape: {routed_output.shape}")

        # ========================================
        # Step 6: Final output
        # ========================================
        # final_output = routed_output + shared_output
        # Both should be in TILE_LAYOUT with shape (dispatch_group_size, seq_len_per_chip, emb_dim)
        final_output = ttnn.add(routed_output, shared_output, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if DEBUG_LOGGING_ENABLED:
            logger.debug(f"[TtMoe.forward] final_output (tiled) shape: {final_output.shape}")

        # Build intermediates if requested
        intermediates = None
        if return_intermediates:
            # Check for buffer overflow (dispatch kernel silently drops overflow tokens).
            # The kernel bounds-check is against max_dispatch_buffer_token_size (total per-chip
            # buffer capacity). Group-sparse counts mean each chip's experts_per_chip-sized
            # chunk of _counts_host holds that chip's nonzero counts; the sum of each chunk is
            # the chip's total dispatched tokens and must fit in the dispatch buffer.
            _counts_4d = ttnn.unsqueeze_to_4D(tt_expert_token_counts)
            _ep_composer = get_ep_mesh_composer(self.mesh_device, self.sp_axis)
            _counts_host = ttnn.to_torch(_counts_4d, mesh_composer=_ep_composer).squeeze(2)
            _per_chip_sums = _counts_host.to(torch.int64).flatten().view(-1, self.experts_per_chip).sum(dim=1)
            max_per_chip_sum = int(_per_chip_sums.max().item())
            max_capacity = self.dispatch_module.max_dispatch_buffer_token_size
            logger.info(
                f"[TtMoe.forward] max per-chip dispatched token sum: {max_per_chip_sum} "
                f"(max_dispatch_buffer_token_size={max_capacity})"
            )
            if max_per_chip_sum > max_capacity:
                logger.error(
                    f"[TtMoe.forward] per-chip dispatched token sum ({max_per_chip_sum}) exceeds "
                    f"max_dispatch_buffer_token_size ({max_capacity}). "
                    f"Overflow tokens were dropped - output data is corrupted. "
                    f"Reduce sequence length."
                )
                if DEBUG_LOGGING_ENABLED:
                    logger.debug(f"[TtMoe.forward] expert_token_counts: {_counts_host.flatten().tolist()}")
                    logger.debug(f"[TtMoe.forward] per_chip_sums: {_per_chip_sums.tolist()}")

            # Every per-expert region offset must address a row inside the dispatch buffer
            # (i.e. < max_dispatch_buffer_token_size). An offset >= capacity means the
            # expert's region starts past the end of the buffer and its tokens are dropped.
            _offsets_4d = ttnn.unsqueeze_to_4D(tt_expert_region_offsets)
            _offsets_host = ttnn.to_torch(_offsets_4d, mesh_composer=_ep_composer).squeeze(2)
            _offsets_flat = _offsets_host.to(torch.int64).flatten()
            _argmax_offset = int(_offsets_flat.argmax().item())
            max_region_offset = int(_offsets_flat[_argmax_offset].item())
            max_offset_token_count = int(_counts_host.to(torch.int64).flatten()[_argmax_offset].item())
            logger.info(
                f"[TtMoe.forward] max expert region offset: {max_region_offset} "
                f"(token_count for that expert: {max_offset_token_count}, "
                f"max_dispatch_buffer_token_size={max_capacity})"
            )
            if max_region_offset >= max_capacity:
                logger.error(
                    f"[TtMoe.forward] expert region offset ({max_region_offset}) is not below "
                    f"max_dispatch_buffer_token_size ({max_capacity}). "
                    f"Overflow tokens were dropped - output data is corrupted. "
                    f"Reduce sequence length."
                )
                if DEBUG_LOGGING_ENABLED:
                    logger.debug(f"[TtMoe.forward] expert_region_offsets: {_offsets_host.flatten().tolist()}")

            intermediates = TtMoEIntermediates(
                gate_scores=scores,
                gate_indices=indices,
                gate_logits=gate_logits,
                dispatched_buffer=dispatched_buffer,
                metadata=metadata,
                expert_outputs=expert_outputs,
                shared_output=shared_output,
                combined_output=combined_output,
                routed_output=routed_output,
                latent_routed_output=latent_routed_output,
                latent_input=latent_input,
                expert_token_counts=tt_expert_token_counts,
            )

        ttnn.tracy_message("`TT_SIGNPOST: MoE_END`")
        return final_output, intermediates
