# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import hashlib
import os
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from loguru import logger
from transformers.configuration_utils import PretrainedConfig

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import (
    INVALID_SLOT,
    PrefillChunk,
    forward_metadata_words,
    metadata_size_bytes,
    validate_chunks,
)
from models.demos.common.prefill.runners.layer_completion_ring_writer import NullLayerCompletionSink
from models.demos.common.prefill.runners.runner_utils import d2d_activation_width, num_mtp_tokens
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import DFlashDrafterConfig
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter import TtDFlashDrafter
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import TtDFlashMlaDrafter
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.utils import load_drafter_state_dict
from models.demos.deepseek_v3_d_p.tt.mla.rope import (
    ChunkMetadata,
    SSMaxPositionTable,
    _llama4_scale_geometry,
    has_ssmax,
    write_chunk_metadata,
)
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, PackedPadding, real_row_mask_host
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.device_windows import MTPUnionEmbedding
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.mtp_config import MTPConfig
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.trace_geometry import MTPTraceGeometry
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.tt_mtp import TtMTPPredictor
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import MTP_CACHE_ENV, MTP_CACHE_PREFIX, enable_mtp_indexer_slot
from models.demos.deepseek_v3_d_p.tt.runners import weight_categories
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import (
    _upload_ids,
    prepare_prefill_input_tensor,
    prepare_prefill_mtp_tokens,
)
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches, kv_cache_slots
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCacheFormat,
    allocate_dflash_kv_cache,
    allocate_dflash_mla_kv_cache,
    allocate_dflash_mla_sliding_window_kv_cache,
)
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import per_rank_cache_dumps
from models.demos.minimax_m3.tt.packed_rows import packed_real_row_mask, packed_real_rows


def _same_buffer(a: Optional[ttnn.Tensor], b: Optional[ttnn.Tensor]) -> bool:
    """Whether two handles name one device buffer. A socket drain run eagerly returns a new handle to the persistent
    buffer it wrote (tokens_out / overhang_out), so object identity alone would copy that buffer onto itself and then
    free it."""
    if a is b:
        return True
    if a is None or b is None or not (a.is_allocated() and b.is_allocated()):
        return False
    return a.buffer_address() == b.buffer_address()


@dataclass
class TtPrefillRuntimeConfig:
    num_layers: int  # layers built by THIS runtime (the rank's slice; == model total for single-rank)
    max_seq_len: int  # per-user KV-cache length (tokens), e.g. 60 * 1024
    mesh_shape: tuple = (32, 4)
    # Chunked prefill streams tokens in chunks of `chunk_size`, with `num_users` independent cache
    # slots (user-major batch). The full cache holds num_users * num_layers slots of max_seq_len each.
    chunk_size: int = PREFILL_CHUNK_TOKENS  # PREFILL_CHUNK_SIZE, see utils/chunk_config.py
    # Tokens per packed forward (prefill_forward): forward_tokens_budget // chunk_size chunks, possibly from
    # different users. Attention runs per chunk; the FFN half / MoE runs once over every chunk's rows.
    # None = chunk_size, one chunk per forward (prefill_chunk).
    forward_tokens_budget: Optional[int] = None
    num_users: int = 2
    sp_axis: int = 0
    tp_axis: int = 1
    num_links: int = 1
    # Scalar applies to both mesh axes; a (sp_axis_0, tp_axis_1) tuple configures each independently.
    # Derived from the opened fabric via tt_ccl.per_axis_topology() in the runner.
    topology: Union[ttnn.Topology, Tuple[ttnn.Topology, ttnn.Topology]] = ttnn.Topology.Linear
    capacity_factor: int = 2
    gate_fallback_mode: GateComputeMode = GateComputeMode.HOST_ALL
    routed_expert_activations_dtype: ttnn.DataType = ttnn.bfloat8_b
    routed_expert_weights_dtype: ttnn.DataType = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE
    shared_expert_activations_dtype: ttnn.DataType = ttnn.bfloat16
    shared_expert_weights_dtype: ttnn.DataType = ttnn.bfloat8_b
    weight_cache_path: Optional[Path] = None
    # Convert whatever TTNN cache pieces are missing from the HF checkpoint at `hf_model_path` (see
    # tt/runners/weight_categories.py). False = cache-only: an incomplete cache is an error.
    build_missing_cache: bool = False
    hf_model_path: str = ""
    # Route the MoE routing all-gather's global semaphores to L1_SMALL (instead of pinning the main-L1
    # floor and clashing with the next layer's MLA static CBs). Requires the mesh opened with
    # l1_small_size > 0. Enable for Kimi (single expert group, device gate). See TtMoERoutingSetup.
    routing_use_l1_small_for_semaphores: bool = False
    # Static model-dimension constants for the model being built
    # (GLM53Config | MistralSmall4Config). Drives expert counts, dense-layer
    # count, route groups, etc. in the TT layer code. Supplied by the model
    # adapter — no default, so the runtime never bakes in a specific model.
    model_cfg: Optional[type] = None
    # When True, the last transformer layer runs kv-only: it fills the KV cache
    # (which migration needs) and skips its Q/SDPA/output projection and FFN/MoE.
    # The KV cache is the prefill output either way; this only trims the last layer.
    # The pipeline sets it on the last rank.
    kv_only_last_layer: bool = False
    # The same trim for the last MTP level: it only has to fill its KV slot.
    kv_only_last_mtp_level: bool = True
    # Build the DFlash drafter context-KV cache during this prefill (opt-in). Every rank builds its owned fc
    # slices from the drafter checkpoint; only the last rank builds the KV tail + cache.
    dflash_enabled: bool = False
    # Drafter checkpoint dir. Empty falls back to $DFLASH_HF_MODEL, which is how the standalone tests that
    # build a runtime directly still reach one.
    dflash_checkpoint_path: str = ""
    # Number of MTP prediction levels K to run after the trunk, 0 = off.
    mtp_levels: int = 0
    # Decode's MTP level count D, 0 = K. Decode keeps one KV cache for all D levels, so with K = 1 the KV
    # table publishes levels 2..D as aliases of level 1's rows and each chunk acks them with it.
    mtp_decode_levels: int = 0
    # Pipeline-parallel rank slicing. first_layer_idx is the global index of this
    # rank's first layer; is_first_rank gates the embedding, is_last_rank marks the
    # final stage (non-last ranks forward the hidden state instead of running a tail).
    # Defaults make a single-rank runtime own the whole model.
    first_layer_idx: int = 0
    is_first_rank: bool = True
    is_last_rank: bool = True
    sparse_kv_cache_format: MlaKvCacheFormat = MlaKvCacheFormat.BF16_RM
    # Trace-safe metadata prefill: capture the per-chunk forward ONCE as a (segmented) ttnn trace during
    # compile(), then replay it every chunk — advancing the per-chunk scalars (slot_id, actual_start,
    # actual_end) on-device via an in-place host update of a persistent per-element metadata tensor, so the
    # captured command stream carries no host transfers. Collapses the per-op host-dispatch (op2op) gaps.
    # Requires the mesh opened with trace_region_size > 0. Off by default (eager per-op dispatch).
    use_trace: bool = False
    # MoE shared-expert ∥ dispatch overlap. Keeps the optimization ON by default, but it loads/clears a
    # 2-sub-device manager around each MoE layer — which forces the segmented trace to split there, adding
    # ~2*(MoE layers) host load/clear round-trips per replay. Set False (PREFILL_OVERLAP_SHARED_EXPERT=0) to
    # capture the forward as ONE trace segment (no per-chunk swaps -> faster replay); costs the overlap.
    overlap_shared_expert_with_dispatch: bool = True
    # KV dedup, must match the cache allocation. None: sparse dedups, dense does not.
    tp_shard_kv: Optional[bool] = None
    # The MoE (tt/moe_impl.py): None = the model's default ($MOE_IMPL first); "block" / "ttmoe" force one. The runner
    # opens its mesh with the block's fabric payload (moe_impl.moe_block_fabric_payload_size).
    moe_impl: Optional[str] = None
    media_max_refs: int = 0

    @property
    def sp_factor(self) -> int:
        return self.mesh_shape[self.sp_axis]

    @property
    def tp_factor(self) -> int:
        return self.mesh_shape[self.tp_axis]

    @property
    def forward_chunks(self) -> int:
        """Chunks per forward: forward_tokens_budget // chunk_size (1 when no budget is set)."""
        return (self.forward_tokens_budget or self.chunk_size) // self.chunk_size

    @property
    def cache_num_users(self) -> int:
        """KV-cache slots the model addresses: num_users, plus one scratch slot for a traced packed forward.
        Its warm passes and captures run chunk positions whose metadata is empty, as does the MTP layer in every
        replay, so an empty position can still run attention, into slot num_users. The KV caches must be allocated
        with this many users."""
        return kv_cache_slots(self.num_users, forward_chunks=self.forward_chunks, use_trace=self.use_trace)

    @property
    def mtp_ack_levels(self) -> int:
        """MTP levels the KV table publishes and each chunk acks: decode's D, or K when unset."""
        levels = self.mtp_decode_levels or self.mtp_levels
        assert levels == self.mtp_levels or (self.mtp_levels == 1 and levels > 1), (
            f"mtp_decode_levels={self.mtp_decode_levels} needs mtp_levels=1 (got {self.mtp_levels}): only "
            "level 1's rows can stand in for the levels decode runs on its one shared cache"
        )
        return levels


class TtPrefillRuntime:
    """Single-rank prefill execution lifecycle: build model -> allocate KV cache ->
    compile -> prefill(chunk). Owns the KVPE cache and the per-layer LayerAck wiring.

    A runtime owns one rank's layer slice. For single-rank prefill the slice is the
    whole model (the config defaults). For pipeline-parallel prefill, a driver builds
    one runtime per rank with first_layer_idx / is_first_rank / is_last_rank set, and
    the non-boundary ranks consume/produce hidden-state activations instead of token
    IDs.
    """

    # The transformer this runtime drives. Overridden by a model whose stack is not
    # `TtPrefillTransformer`: Kimi-K3's blocks are their own class because only 24 of its 93 layers
    # write a KV slab and its residual is block-structured, so it cannot reuse the shared block. A
    # class attribute rather than a constructor argument, so every existing caller is unaffected.
    MODEL_CLS = TtPrefillTransformer

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        hf_config: PretrainedConfig,
        state_dict: dict,
        config: TtPrefillRuntimeConfig,
    ):
        self.mesh_device = mesh_device
        self.hf_config = hf_config
        self.config = config
        assert config.model_cfg is not None, "TtPrefillRuntimeConfig.model_cfg must be set by the model adapter"
        self._on_layer_complete = None
        # Completion sink for pipelined mode (set_layer_completion_sink), fired from prefill_chunk's per-call closure.
        self._layer_completion_sink = None
        # DFlash drafter, built in _build_model when config.dflash_enabled (else all None and prefill_chunk's
        # dflash branches are inert). Its tap closure + last-rank K/V caches are set there.
        self._on_layer_hidden = None
        self.drafter = None
        self._dflash_k_cache = None
        self._dflash_v_cache = None
        # MLA (DFlash2) drafter: ONE latent cache instead of K and V (last rank only).
        self._dflash_latent_cache = None
        self.mtp_predictor = None

        budget = config.forward_tokens_budget
        assert budget is None or (
            budget > 0 and budget % config.chunk_size == 0
        ), f"forward_tokens_budget ({budget}) must be a positive multiple of chunk_size ({config.chunk_size})"
        if config.forward_chunks > 1 and config.dflash_enabled:
            if not (config.use_trace and self.dflash_partial_separate_segment and not config.mtp_levels):
                raise ValueError("Packed DFlash requires a traced forward with a separate FC partial and no MTP")
        assert (
            config.max_seq_len % config.chunk_size == 0
        ), f"max_seq_len ({config.max_seq_len}) must be a multiple of chunk_size ({config.chunk_size})"

        self.model_built = False
        self.compiled = False

        # Trace-safe metadata prefill state (config.use_trace). compile() allocates the buffers and
        # warm-compiles the metadata programs; the capture itself is recorded later by capture_trace(),
        # after the driver has built any D2D endpoints and registered the per-layer ack/completion
        # callback. Everything happens before the first request; there is no lazy or repeat capture.
        #   _controller       — SubDeviceTraceController driving the segmented capture/replay
        #   _trace_input      — persistent per-chunk input buffer (captured address; updated in place)
        #   _input_is_caller_filled — set by claim_persistent_input(); the caller fills _trace_input itself
        #   _mtp_is_caller_filled — the same for _trace_mtp_tokens and claim_persistent_overhang()
        #   _trace_metadata   — 3 persistent 1-element uint32 tensors (slot_id, actual_start, actual_end)
        #   _trace_metadata_msg — persistent packed uint32 tensor holding the same three words (plus
        #                       provided_levels on a downstream MTP rank);
        #                       the D2H layer-ack ships it as the record, so it needs an address the
        #                       capture can bake in (the per-chunk socket tensor moves every chunk)
        #   _trace_d2h_service — the D2H ack service baked into the capture by set_d2h_ack_service()
        #   _trace_output     — persistent output activation (non-last rank only; read by the D2D send)
        #   _trace_captured   — flips True once capture_trace() records the segmented capture (single-shot)
        #   _kv_cache         — the engine cache handle from compile(), used by capture_trace()
        #   _trace_slot_id / _trace_pos_* — the chunk of the replay in flight. The controller's callback is
        #                       fixed at capture time, so prefill_chunk() publishes the fields here and the
        #                       captured callback reads them.
        self._controller = None
        self._trace_input = None
        self._trace_packed_input = None
        self._input_is_caller_filled = False
        self._packed_input_is_caller_filled = False
        self._mtp_is_caller_filled = False
        self._extras_are_caller_filled = False
        self._trace_metadata = None
        self._trace_metadata_msg = None
        self._metadata_staged = False
        self._trace_d2h_service = None
        self._trace_output = None
        self._trace_partial_in = None  # Persistent upstream partial, or zero on a tap-free first stage
        self._trace_partial_out = None  # DFlash separate-segment: persistent partial forwarded downstream
        self._trace_mtp_tokens = None  # MTP: persistent home of the lookahead ids
        self._trace_mtp_chunk_ids = None  # MTP, non-first rank: persistent home of the chunk ids
        self._trace_mtp_geometry = None  # MTP, last rank: per-chunk level geometry the replay reads
        self._packed_mtp_geometries = None  # the same for a traced packed forward, one per chunk position
        self._send_warmup_activation = None
        self._trace_indices_in = None
        self._trace_indices_out = None
        self._trace_captured = False
        self._kv_cache = None
        self._ssmax_table: Optional[SSMaxPositionTable] = None
        #   _llama4_scale_by_offset — Mistral Small 4 only: one pre-built query-scale buffer per chunk offset,
        #                       device-to-device copied into _trace_metadata's buffer each chunk
        self._llama4_scale_by_offset: dict[int, ttnn.Tensor] = {}
        self._trace_slot_id = 0
        self._trace_pos_start = 0
        self._trace_pos_end = 0
        # Traced packed forward (forward_chunks > 1): one ChunkMetadata per chunk position, and the MoE
        # padding (PackedPadding: padding config and per-row real mask), all persistent and refreshed before every
        # replay (_stage_packed).
        self._packed_metadata = None
        self._packed_padding = None
        # A packed forward's D2H layer acks: one persistent 12 B (slot, start, end) record per chunk position,
        # refreshed from host before every forward and sent by each layer for every running position.
        self._packed_ack_records = None
        # Traced packed forward: {n: controller of the capture for n real chunks} for n < forward_chunks (the capture
        # for a full forward stays in _controller). Every capture writes the same _trace_output / _trace_indices_out.
        self._controllers_by_real_count = {}
        # The captures replayed for forwards with a chunk at or past this runtime's full-layer cutoff (their full
        # layers dispatch every chunk): (controller, packed captures by real-chunk count); None when there are none.
        self._dispatch_captures = None
        # Whether the captured full layers gather into a buffer with fewer rows than their cache (capture_trace).
        self._full_layer_gathers_bounded = False
        # Programs each packed capture added to the program cache, by real-chunk count; every entry should be 0.
        self.capture_new_programs = {}
        # The same for the captures with full layers dispatching (_dispatch_captures), the full forward's under
        # forward_chunks.
        self.dispatch_capture_new_programs = {}

        self._build_model(state_dict)

    def _build_model(self, state_dict: dict) -> None:
        logger.info(
            f"Building TtPrefillRuntime model: "
            f"num_layers={self.config.num_layers}, first_layer_idx={self.config.first_layer_idx}, "
            f"is_first_rank={self.config.is_first_rank}, is_last_rank={self.config.is_last_rank}, "
            f"max_seq_len={self.config.max_seq_len}, mesh_shape={self.config.mesh_shape}, "
            f"chunk_size={self.config.chunk_size}, num_users={self.config.num_users}"
        )
        model_cfg = self.config.model_cfg
        rebuilding_cache = False
        if self.config.weight_cache_path:
            num_devices = self.config.mesh_shape[0] * self.config.mesh_shape[1]
            experts_per_chip = model_cfg.NUM_ROUTED_EXPERTS // num_devices
            if self._can_build_missing_cache() and not state_dict:
                state_dict = self._partial_state_dict_for_missing_cache(experts_per_chip)
                rebuilding_cache = bool(state_dict)
            elif self.MODEL_CLS.check_cache_complete(
                self.config.weight_cache_path,
                self.config.num_layers,
                experts_per_chip,
                first_k_dense=model_cfg.NUM_DENSE_LAYERS,
                first_layer_idx=self.config.first_layer_idx,
                is_first_rank=self.config.is_first_rank,
                is_last_rank=self.config.is_last_rank,
                kv_only_last_layer=self.config.kv_only_last_layer,
                # Required for a LatentMoE model (Kimi-K3): without it the per-block check cannot know
                # to look for the latent-projection cache files and would call an incomplete cache
                # complete. model_cfg is already in hand two lines up.
                model_cfg=model_cfg,
                # Must be the dtype the experts will be BUILT at, or a cache at another dtype
                # reports complete and the placeholder is loaded as the weights.
                routed_expert_weights_dtype=self.config.routed_expert_weights_dtype,
                mtp_levels=self.config.mtp_levels,
                # What follows from the config's per-layer schedules (KV and indexer ownership).
                hf_config=self.hf_config,
            ):
                logger.info(f"TTNN weight cache complete at {self.config.weight_cache_path}; loading from disk")
            elif not state_dict:
                # Incomplete cache AND no source weights is the silent-corruption case this change
                # exists to close: TtRoutedExpert falls back to torch.empty placeholders, as_tensor
                # converts that uninitialized memory at the requested dtype, and the run produces
                # fluent output with a meaningless PCC. Detecting the mismatch is not enough -- the
                # production adapter passes state_dict={}, so there is nothing to rebuild from.
                raise RuntimeError(
                    f"TTNN weight cache at {self.config.weight_cache_path} is not complete for "
                    f"routed_expert_weights_dtype={self.config.routed_expert_weights_dtype}, and no "
                    f"source weights were supplied to rebuild it. Continuing would load uninitialized "
                    f"placeholders as the expert weights. Populate the cache at this dtype first "
                    f"(run the pretrained smoke test once)"
                    + (
                        "."
                        if not self.config.build_missing_cache
                        else f", or point PREFILL_HF_MODEL at a checkpoint to build it from (got {self.config.hf_model_path!r})."
                    )
                )
            else:
                logger.warning(
                    f"TTNN weight cache not complete at {self.config.weight_cache_path}; "
                    f"it will be rebuilt from the supplied weights."
                )
        # A multi-stage pipeline builds different layers on every rank, so a cache miss must be written by the rank
        # that builds it rather than through ttnn's default all-rank gather, which deadlocks when ranks miss different
        # tensors (see utils/weight_cache_dump.py). Every rank owns a whole host-local mesh here.
        multi_rank = not (self.config.is_first_rank and self.config.is_last_rank)
        with per_rank_cache_dumps(enabled=multi_rank):
            self._build_model_layers(model_cfg, state_dict)
        self.model_built = True
        if rebuilding_cache:
            logger.warning(
                f"Weight-cache rebuild complete at {self.config.weight_cache_path} "
                f"({time.perf_counter() - self._build_start:.0f}s to convert and build this rank's layers)"
            )

        if self.config.dflash_enabled:
            with per_rank_cache_dumps(enabled=multi_rank):
                self._build_dflash_drafter()

    def _build_model_layers(self, model_cfg, state_dict) -> None:
        """Build the MTP predictor (last rank) and this rank's trunk, writing any missing cache files."""
        if self.config.mtp_levels:
            enable_mtp_indexer_slot(self.hf_config)
            if self.config.is_last_rank:
                self._build_mtp_predictor()

        self._build_start = time.perf_counter()
        self.model = self._new_model(
            mesh_device=self.mesh_device,
            config=self.hf_config,
            model_cfg=model_cfg,
            state_dict=state_dict,
            num_layers=self.config.num_layers,
            seq_len=self.config.chunk_size,  # per-chunk size -> MoE/FFN dispatch buffers
            max_seq_len=self.config.max_seq_len,  # KV ring buffer = full per-user cache
            num_links=self.config.num_links,
            topology=self.config.topology,
            sp_axis=self.config.sp_axis,
            tp_axis=self.config.tp_axis,
            is_balanced=False,  # chunked prefill is block-cyclic (non-balanced)
            dispatch_buffer_capacity_factor=self.config.capacity_factor,
            gate_fallback_mode=self.config.gate_fallback_mode,
            routed_expert_activations_dtype=self.config.routed_expert_activations_dtype,
            routed_expert_weights_dtype=self.config.routed_expert_weights_dtype,
            shared_expert_activations_dtype=self.config.shared_expert_activations_dtype,
            shared_expert_weights_dtype=self.config.shared_expert_weights_dtype,
            weight_cache_path=self.config.weight_cache_path,
            is_chunked=True,
            slot_num=self.config.cache_num_users,
            kv_only_last_layer=self.config.kv_only_last_layer,
            routing_use_l1_small_for_semaphores=self.config.routing_use_l1_small_for_semaphores,
            first_layer_idx=self.config.first_layer_idx,
            is_first_rank=self.config.is_first_rank,
            is_last_rank=self.config.is_last_rank,
            sparse_kv_cache_format=self.config.sparse_kv_cache_format,
            overlap_shared_expert_with_dispatch=self.config.overlap_shared_expert_with_dispatch,
            mtp_predictor=self.mtp_predictor,
            tp_shard_kv=self.config.tp_shard_kv,
            forward_chunks=self.config.forward_chunks,
            moe_impl=self.config.moe_impl,
        )

    def _can_build_missing_cache(self) -> bool:
        """The adapter allows building and ``hf_model_path`` holds a checkpoint to build from. Without a checkpoint
        (e.g. a config-only directory) an incomplete cache stays the plain "cache incomplete" error."""
        return self.config.build_missing_cache and weight_categories.checkpoint_available(self.config.hf_model_path)

    def _partial_state_dict_for_missing_cache(self, experts_per_chip: int) -> dict:
        """Check this rank's trunk cache category by category and read the missing, selected ones from the
        checkpoint. Returns ``{}``
        (cache-only) when nothing is missing."""
        cfg = self.config
        missing = weight_categories.missing_trunk_categories(
            Path(cfg.weight_cache_path),
            num_layers=cfg.num_layers,
            first_layer_idx=cfg.first_layer_idx,
            experts_per_chip=experts_per_chip,
            model_cfg=cfg.model_cfg,
            routed_expert_weights_dtype=cfg.routed_expert_weights_dtype,
            is_first_rank=cfg.is_first_rank,
            is_last_rank=cfg.is_last_rank,
            mtp_levels=cfg.mtp_levels,
            kv_only_last_layer=cfg.kv_only_last_layer,
            hf_config=self.hf_config,
            tp_factor=cfg.mesh_shape[cfg.tp_axis],
        )
        if not missing:
            logger.info(f"TTNN weight cache complete at {cfg.weight_cache_path}; loading from disk")
            return {}
        logger.warning(
            f"TTNN weight cache at {cfg.weight_cache_path} is missing {weight_categories.format_missing(missing)}; "
            f"building it from the checkpoint at {cfg.hf_model_path}"
        )
        return weight_categories.load_trunk_state_dict(
            cfg.hf_model_path,
            self.hf_config,
            cfg.model_cfg,
            missing=missing,
            first_layer_idx=cfg.first_layer_idx,
            num_layers=cfg.num_layers,
        )

    def _new_model(self, **kwargs):
        """Construct ``MODEL_CLS`` from the shared build's arguments; a model variant adds its own."""
        return self.MODEL_CLS(**kwargs)

    def _kv_cache_seq_len(self) -> int:
        """KVPE positions per cache slot as this rank's blocks address them (the model's ``kv_cache_seq_len``)."""
        return self.config.max_seq_len

    def _build_mtp_predictor(self) -> None:
        """Build this rank's ``TtMTPPredictor``. Last rank only.

        Cache-only, with an empty state_dict; the weights have their own tree,
        ``$TT_GLM53_MTP_TTNN_CACHE``.
        """
        k = self.config.mtp_levels
        path = os.environ.get("GLM53_HF_MODEL") or os.environ.get("PREFILL_HF_MODEL")
        mtp_cfg = (
            MTPConfig.from_pretrained(path, num_levels=k)
            if path
            else MTPConfig.from_hf_config(self.hf_config, num_levels=k)
        )

        eff = Path(self.config.weight_cache_path)
        assert eff.name and eff.parent.name, (
            f"weight_cache_path {eff} is not the expected <root>/<variant>_<arch>_<N>dev/<sp>x<tp> "
            "layout, so the sibling MTP cache path cannot be derived; set TT_GLM53_MTP_TTNN_CACHE"
        )
        mtp_root = Path(os.environ.get(MTP_CACHE_ENV) or eff.parent.parent.parent / "glm53_mtp_ttnn_cache")
        mtp_cache_path = mtp_root / eff.parent.name / eff.name

        num_devices = self.config.mesh_shape[0] * self.config.mesh_shape[1]
        experts_per_chip = self.config.model_cfg.NUM_ROUTED_EXPERTS // num_devices
        mtp_cached = mtp_cache_path.is_dir()
        if mtp_cached:
            from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused, resolve_has_indexer

            init_checker(mtp_cache_path)
            mtp_cached = TtMTPPredictor.check_cache_complete(
                mtp_cache_path,
                mtp_cfg.mtp_layer_idx,
                cache_name_prefix=MTP_CACHE_PREFIX,
                experts_per_chip=experts_per_chip,
                model_cfg=self.config.model_cfg,
                # Same rule as TtMTPPredictor.kv_only_module: one KV-only level loads only its cache-filling weights.
                kv_only=k == 1 and self.config.kv_only_last_mtp_level,
                owns_indexer=resolve_has_indexer(self.hf_config)
                and not indexer_layer_is_reused(self.hf_config, mtp_cfg.mtp_layer_idx),
            )
            init_checker(eff)
        mtp_state_dict = {"mtp": {}, "layer": {}}
        if not mtp_cached:
            if not self._can_build_missing_cache():
                raise RuntimeError(
                    f"MTP weight cache incomplete at {mtp_cache_path}. Building it here would dequantise "
                    f"layer {mtp_cfg.mtp_layer_idx}'s 256 fp8 experts inside the serving process; populate it "
                    "once with tests/mtp_prefill/test_mtp_transformer_chunks.py, point "
                    f"{MTP_CACHE_ENV} at a populated tree."
                )
            logger.warning(
                f"MTP weight cache incomplete at {mtp_cache_path}; building it from {self.config.hf_model_path}"
            )
            mtp_cache_path.mkdir(parents=True, exist_ok=True)
            mtp_state_dict = weight_categories.load_mtp_state_dict(
                self.config.hf_model_path, self.hf_config, self.config.model_cfg, mtp_cfg.mtp_layer_idx
            )

        logger.info(
            f"Building MTP predictor: num_levels={k}, decode_levels={self.config.mtp_ack_levels}, "
            f"layer_idx={mtp_cfg.mtp_layer_idx}, "
            f"first_cache_slot={self.config.num_layers}, layer_num={self.config.num_layers + k}, "
            f"index_share={mtp_cfg.index_share_for_mtp_iteration}, cache={mtp_cache_path}"
        )
        self.mtp_predictor = TtMTPPredictor(
            self.mesh_device,
            self.hf_config,
            self.config.model_cfg,
            mtp_state_dict,
            mtp_cfg,
            seq_len=self.config.chunk_size,
            num_levels=k,
            decode_levels=self.config.mtp_ack_levels,
            layer_idx=mtp_cfg.mtp_layer_idx,
            first_cache_slot=self.config.num_layers,
            kv_only_last_level=self.config.kv_only_last_mtp_level,
            tp_axis=self.config.tp_axis,
            sp_axis=self.config.sp_axis,
            num_links=self.config.num_links,
            topology=self.config.topology,
            gate_fallback_mode=self.config.gate_fallback_mode,
            dispatch_buffer_capacity_factor=self.config.capacity_factor,
            routed_expert_activations_dtype=self.config.routed_expert_activations_dtype,
            routed_expert_weights_dtype=self.config.routed_expert_weights_dtype,
            shared_expert_activations_dtype=self.config.shared_expert_activations_dtype,
            shared_expert_weights_dtype=self.config.shared_expert_weights_dtype,
            routing_use_l1_small_for_semaphores=self.config.routing_use_l1_small_for_semaphores,
            sparse_kv_cache_format=self.config.sparse_kv_cache_format,
            overlap_shared_expert_with_dispatch=self.config.overlap_shared_expert_with_dispatch,
            weight_cache_path=mtp_cache_path,
            cache_name_prefix=MTP_CACHE_PREFIX,
            first_layer_idx=self.config.first_layer_idx,
            is_chunked=True,
            # The stage's KVPE slot length, as the trunk blocks address it.
            max_seq_len=self._kv_cache_seq_len(),
            # The trunk's slots: a traced packed forward also runs the MTP layer of an empty chunk position, in the
            # scratch slot.
            slot_num=self.config.cache_num_users,
            is_balanced=False,
            layer_num=self.config.num_layers + k,
            # A packed forward runs the MTP block packed too: attention per chunk, one MoE over every chunk's rows.
            forward_chunks=self.config.forward_chunks,
            moe_impl=self.config.moe_impl,  # (the trunk's MoE: a packed forward's padding is one kind for both)
        )

    def _build_dflash_drafter(self) -> None:
        """Build this rank's DFlash speculative-drafter when ``config.dflash_enabled``.

        Each rank taps only the target layers it owns; the last rank also builds the KV tail and allocates
        the caller-owned context K/V caches. Checkpoint (config + weights) comes from
        ``config.dflash_checkpoint_path``, else ``$DFLASH_HF_MODEL``."""
        path = self.config.dflash_checkpoint_path or os.environ.get("DFLASH_HF_MODEL")
        assert path, (
            "DFlash drafter build needs a checkpoint dir (config.json + model.safetensors): set "
            "dflash_checkpoint_path, give the model adapter a dflash_model_default, or export "
            "DFLASH_HF_MODEL=/path/to/Kimi-K2.x-DFlash"
        )
        dcfg = DFlashDrafterConfig.from_pretrained(path)
        # The adapter gates which MODEL may run DFlash (ADAPTER.supports_dflash, checked in the runner); this
        # gates which DRAFTER checkpoint may attach to it. Sibling drafters exist for other parents, and a
        # mismatched one is dimensionally plausible enough to build and produce meaningless KV, so check the
        # drafter's own declaration of its target against the verifier actually loaded here.
        assert dcfg.num_target_layers, (
            f"drafter checkpoint at {path} declares no `num_target_layers` in its config.json, so which "
            "verifier it was trained against cannot be verified (the Kimi and DeepSeek-V3 families are "
            "dimensionally identical, 61 x 7168, so hidden_size alone proves nothing). Add the key, or "
            "point DFLASH_HF_MODEL at a checkpoint that declares it."
        )
        assert (dcfg.num_target_layers, dcfg.hidden_size) == (
            self.hf_config.num_hidden_layers,
            self.hf_config.hidden_size,
        ), (
            f"drafter checkpoint at {path} targets {dcfg.num_target_layers} layers x hidden "
            f"{dcfg.hidden_size}, but this verifier is {self.hf_config.num_hidden_layers} x "
            f"{self.hf_config.hidden_size}. Wrong DFLASH_HF_MODEL for this model."
        )

        if self.config.forward_chunks > 1 and not dcfg.is_mla:
            raise ValueError("Packed DFlash requires an MLA drafter")
        owned = self._dflash_owned_targets(dcfg)
        logger.info(
            f"Building DFlash drafter: owned_target_layers={owned} of {tuple(dcfg.target_layer_ids)}, "
            f"build_kv_tail={self.config.is_last_rank}, "
            f"checkpoint={path}"
        )
        drafter_cls = TtDFlashMlaDrafter if dcfg.is_mla else TtDFlashDrafter
        dflash_cache_path, cache_complete = self._resolve_dflash_weight_cache(
            path, dcfg, drafter_cls, owned_target_layer_ids=owned
        )
        state_dict = (
            None
            if cache_complete
            else load_drafter_state_dict(
                path, build_kv_tail=self.config.is_last_rank, attention_mode=dcfg.attention_mode
            )
        )
        # RoPE uses global positions even when the context cache is a fixed-size ring.
        dflash_seq = self.config.max_seq_len
        drafter_kwargs = dict(
            sp_axis=self.config.sp_axis,
            tp_axis=self.config.tp_axis,
            max_seq_len=dflash_seq,
            chunk_size=self.config.chunk_size,
            num_links=self.config.num_links,
            topology=self.config.topology,
            owned_target_layer_ids=owned,
            build_kv_tail=self.config.is_last_rank,
            weight_cache_path=dflash_cache_path,
        )
        if dcfg.is_mla:
            # The latent cache follows the verifier KVPE's dedup so both block-cyclic configs of the merged
            # migration table share one device-group layout (asserted when the table is built).
            self.drafter = TtDFlashMlaDrafter(
                self.mesh_device,
                dcfg,
                state_dict=state_dict,
                tp_shard_kv=self._dflash_tp_shard_kv(),
                sliding_window=self._dflash_sliding_window(dcfg),
                **drafter_kwargs,
            )
        else:
            self.drafter = TtDFlashDrafter(self.mesh_device, dcfg, state_dict=state_dict, **drafter_kwargs)

        owned_set = set(owned)

        def on_layer_hidden(global_idx: int, h: ttnn.Tensor) -> None:
            if global_idx not in owned_set:
                return
            self.drafter.tap(h, global_idx)

        self._on_layer_hidden = on_layer_hidden

        # Only the last rank finalizes the drafter KV → allocate the caller-owned context caches it fills.
        if self.config.is_last_rank and dcfg.is_mla:
            ring_window = self.drafter.sliding_window
            if ring_window is not None:
                self._dflash_latent_cache = allocate_dflash_mla_sliding_window_kv_cache(
                    self.mesh_device,
                    dcfg,
                    ring_window,
                    num_users=self.config.cache_num_users,
                )
            else:
                self._dflash_latent_cache = allocate_dflash_mla_kv_cache(
                    self.mesh_device,
                    dcfg,
                    dflash_seq,  # max_seq_len — MUST match the drafter's cache_seq/rope (see note above)
                    sp_axis=self.config.sp_axis,
                    tp_axis=self.config.tp_axis,
                    num_users=self.config.cache_num_users,
                    tp_shard_kv=self._dflash_tp_shard_kv(),
                )
        elif self.config.is_last_rank:
            self._dflash_k_cache, self._dflash_v_cache = allocate_dflash_kv_cache(
                self.mesh_device,
                dcfg,
                dflash_seq,  # max_seq_len — MUST match the drafter's cache_seq/rope (see note above)
                sp_axis=self.config.sp_axis,
                tp_axis=self.config.tp_axis,
                num_users=self.config.num_users,  # user-major slots, like the verifier's kvpe cache
            )

    @staticmethod
    def _dflash_checkpoint_key(ckpt_path: str) -> str:
        """Hash the config and weights. Two training revisions can have identical file sizes."""
        root = Path(ckpt_path)
        h = hashlib.sha256()
        cfg_file = root / "config.json"
        if cfg_file.is_file():
            h.update(cfg_file.read_bytes())
        # Weka staging verifies the checkpoint and publishes SHA256SUMS last. Read that digest
        # instead of streaming the same multi-GB file on every rank. A newer weights file invalidates it.
        weights_path = root / "model.safetensors"
        sums = root / "SHA256SUMS"
        digest = None
        if sums.is_file() and sums.stat().st_mtime_ns >= weights_path.stat().st_mtime_ns:
            for line in sums.read_text().splitlines():
                fields = line.split(maxsplit=1)
                if len(fields) == 2 and Path(fields[1].lstrip("*")) in (Path(weights_path.name), weights_path):
                    digest = bytes.fromhex(fields[0])
                    if len(digest) != hashlib.sha256().digest_size:
                        raise ValueError(f"Invalid model.safetensors SHA256 in {sums}")
                    break
        if digest is None:
            weights_hash = hashlib.sha256()
            with weights_path.open("rb") as weights:
                for block in iter(lambda: weights.read(4 * 1024 * 1024), b""):
                    weights_hash.update(block)
            digest = weights_hash.digest()
        h.update(digest)
        return h.hexdigest()[:16]

    def _resolve_dflash_weight_cache(
        self,
        ckpt_path: str,
        dcfg: DFlashDrafterConfig,
        drafter_cls,
        *,
        owned_target_layer_ids: tuple,
    ) -> Tuple[Optional[Path], bool]:
        """Resolve the drafter TTNN weight cache directory and whether all weights for this rank are cached.

        Uses ``$PREFILL_DFLASH_TTNN_CACHE`` when set, else derives a sibling directory beside the verifier's
        ``weight_cache_path`` keyed by checkpoint hash, attention mode, and mesh/TP layout. When the cache is
        incomplete on a read-only mount, logs a warning and falls back to uncached host loading."""
        override = os.environ.get("PREFILL_DFLASH_TTNN_CACHE", "").strip()
        if not override and self.config.weight_cache_path is None:
            return None, False
        ckpt_key = self._dflash_checkpoint_key(ckpt_path)
        r, c = self.config.mesh_shape
        mesh_tag = f"mesh{r}x{c}.tpaxis{self.config.tp_axis}"
        if override:
            cache_dir = Path(override) / f"{ckpt_key}_{dcfg.attention_mode}" / mesh_tag
        else:
            eff = Path(self.config.weight_cache_path)
            cache_dir = eff.parent.parent / f"dflash_cache_{ckpt_key}_{dcfg.attention_mode}" / mesh_tag
        complete = drafter_cls.check_cache_complete(
            cache_dir,
            dcfg,
            owned_target_layer_ids=owned_target_layer_ids,
            build_kv_tail=self.config.is_last_rank,
            tp_factor=self.config.tp_factor,
            tp_axis=self.config.tp_axis,
        )
        if complete:
            # Caches populated before FC validation may have silently discarded extra columns.
            from safetensors import safe_open

            with safe_open(Path(ckpt_path) / "model.safetensors", framework="pt") as weights:
                dcfg.validate_fc_shape(weights.get_slice("fc.weight").get_shape())
            logger.info(f"DFlash TTNN weight cache complete at {cache_dir}; loading from disk")
            return cache_dir, True
        if len(self.mesh_device.get_device_ids()) < r * c:
            # A multi-host seam stage (e.g. sc4_rr) only holds half the mesh's chips locally, so
            # DumpTensorMode.LOCAL would write an incomplete shard set into the shared mesh cache.
            logger.info(
                f"DFlash TTNN weight cache miss at {cache_dir} on multi-host seam stage "
                f"({len(self.mesh_device.get_device_ids())}/{r * c} local devices); loading from checkpoint without writing cache"
            )
            return None, False
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            if not os.access(cache_dir, os.W_OK):
                raise PermissionError(f"{cache_dir} is not writable")
        except OSError as exc:
            logger.warning(f"DFlash TTNN weight cache at {cache_dir} is not writable ({exc}); loading without cache")
            return None, False
        logger.info(f"DFlash TTNN weight cache miss at {cache_dir}; populating from {ckpt_path}")
        return cache_dir, False

    @property
    def dflash_partial_separate_segment(self) -> bool:
        """Whether the drafter partial travels as its own D2D segment (zero-copy; no hidden concat/slice).
        Overridden by multi-plane models (Kimi-K3 / K3.1) whose hidden already spans multiple AttnRes planes."""
        return False

    def _dflash_tp_shard_kv(self) -> bool:
        """Whether the MLA drafter's latent cache is TP-deduped: follows the verifier MLA's resolved setting.

        On a DSA model (K3.1), ``MLA.set_tp_shard_kv(None)`` dedups whenever ``tp_factor > 1`` even if
        ``config.tp_shard_kv`` is left ``None``. Read the resolved flag off the built verifier MLA when present
        (so a model built with ``None`` agrees with the drafter), falling back to ``resolve_has_indexer`` on
        ranks without MLA layers."""
        for layer in getattr(self.model, "layers", ()) or ():
            attn = getattr(layer, "attention", None)
            mla = getattr(attn, "mla", attn)
            if mla is not None and hasattr(mla, "tp_shard_kv"):
                return bool(mla.tp_shard_kv)
        tp_multi = self.config.mesh_shape[self.config.tp_axis] > 1
        if self.config.tp_shard_kv is None:
            from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer

            return bool(self.hf_config is not None and resolve_has_indexer(self.hf_config)) and tp_multi
        return bool(self.config.tp_shard_kv) and tp_multi

    def _dflash_caches(self) -> tuple:
        """The drafter's caller-owned caches, positionally, as its ``forward`` takes them: ``(latent,)`` for an
        MLA drafter, ``(k, v)`` for GQA."""
        if self._dflash_latent_cache is not None:
            return (self._dflash_latent_cache,)
        return (self._dflash_k_cache, self._dflash_v_cache)

    def _dflash_owns_caches(self) -> bool:
        return self._dflash_latent_cache is not None or self._dflash_k_cache is not None

    def _dflash_owned_targets(self, dcfg: DFlashDrafterConfig) -> tuple[int, ...]:
        first = self.config.first_layer_idx
        last_excl = first + self.config.num_layers
        # K3 reads target t at the input of layer t+1. Validate against the entire verifier
        # before selecting this stage's taps, so a missing read site cannot silently drop an FC block.
        owned = []
        for target in dcfg.target_layer_ids:
            tap_layer = self._dflash_tap_layer(target)
            if not 0 <= tap_layer < self.hf_config.num_hidden_layers:
                raise ValueError(f"DFlash target {target} maps to unavailable verifier layer {tap_layer}")
            if first <= tap_layer < last_excl:
                owned.append(target)
        # A KV-only final layer still exposes its attention input, but never produces a post-FFN output.
        if self.config.kv_only_last_layer and self.config.is_last_rank and last_excl - 1 in owned:
            raise ValueError(f"DFlash target {last_excl - 1} requires the missing output of the KV-only last layer")
        return tuple(owned)

    def _dflash_tap_layer(self, target_layer_idx: int) -> int:
        """The layer whose forward fires the drafter tap for ``target_layer_idx``; the rank holding it owns
        that target's fc slice. The target's own output by default."""
        return target_layer_idx

    def _pack_activation(self, hidden: ttnn.Tensor, partial: ttnn.Tensor) -> ttnn.Tensor:
        """Fuse this rank's output hidden and finalized drafter FC partial into ONE activation for the D2D
        handoff — per-chip ``[1,1,chunk/sp,H/tp]`` → ``[1,1,chunk/sp,2H/tp]`` (the runner widens the D2D
        activation spec to 2H when dflash is on). Consumes both inputs; only a non-last rank packs."""
        packed = ttnn.concat([hidden, partial], dim=3)
        ttnn.deallocate(hidden)
        ttnn.deallocate(partial)
        return packed

    def _unpack_activation(self, packed: ttnn.Tensor) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        """Inverse of :meth:`_pack_activation`: split the received per-chip ``[1,1,chunk/sp,2H/tp]`` into the
        hidden fed to the verifier and the drafter partial imported into the drafter (each
        ``[1,1,chunk/sp,H/tp]``). Only a non-first rank unpacks."""
        half = packed.shape[-1] // 2
        s0, s1, s2, s3 = packed.shape
        hidden = ttnn.slice(packed, [0, 0, 0, 0], [s0, s1, s2, half])
        partial = ttnn.slice(packed, [0, 0, 0, half], [s0, s1, s2, s3])
        return hidden, partial

    def _mtp_zero_ids(self) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        """Zero ``(chunk ids, lookahead ids)`` with the specs of the H2D split and the D2D id segments."""
        chunk = self.config.chunk_size
        stream = [0] * (chunk + self._num_mtp_tokens())
        chunk_ids = prepare_prefill_input_tensor(
            stream[:chunk],
            self.mesh_device,
            self.config.sp_factor,
            False,
            self.config.mesh_shape,
            self.config.sp_axis,
        )
        return chunk_ids, self._make_mtp_tokens(stream)

    def _mtp_id_buffers(self) -> list:
        """The persistent ``[chunk ids, lookahead ids]`` the traced path forwards as D2D id segments."""
        if self.config.is_first_rank:
            return [self._trace_input, self._trace_mtp_tokens]
        return [self._trace_mtp_chunk_ids, self._trace_mtp_tokens]

    def _mtp_prepare_input(
        self, input_tensor: ttnn.Tensor, mtp_tokens: Optional[ttnn.Tensor], mtp_id_segments: tuple
    ) -> tuple:
        """Return ``(union or None, model input, id segments to forward or None)``.

        First rank: gather the union from the H2D ids and use its trunk as the model input; the ids go
        downstream unchanged. Downstream: the ids arrive as their own D2D segments; only the last rank
        gathers the union from them. Whatever is not forwarded is freed here.
        """
        k = self.config.mtp_levels
        if self.config.is_first_rank:
            assert mtp_tokens is not None, (
                "the device MTP path needs the MTP ids alongside the chunk; the first rank cuts "
                "both out of one H2D row (see runner_utils.make_h2d_spec)"
            )
            union = MTPUnionEmbedding.from_ids(input_tensor, mtp_tokens, self.model.mtp_embed_ids, num_levels=k)
            if not self.config.is_last_rank:
                return union, union.trunk, [input_tensor, mtp_tokens]
            ttnn.deallocate(input_tensor)
            ttnn.deallocate(mtp_tokens)
            return union, union.trunk, None
        assert mtp_tokens is None, "only the first rank receives H2D MTP ids"
        assert len(mtp_id_segments) == 2, (
            f"expected the (chunk ids, lookahead ids) D2D segments with the activation, got "
            f"{len(mtp_id_segments)}; the sending rank and this one disagree on PREFILL_MTP_LEVELS"
        )
        if not self.config.is_last_rank:
            return None, input_tensor, list(mtp_id_segments)
        chunk_ids, mtp_ids = mtp_id_segments
        union = MTPUnionEmbedding.from_ids(chunk_ids, mtp_ids, self.model.mtp_embed_ids, num_levels=k)
        ttnn.deallocate(chunk_ids)
        ttnn.deallocate(mtp_ids)
        return union, input_tensor, None

    def _mtp_packed_unions(self, chunk_ids: ttnn.Tensor, mtp_ids: ttnn.Tensor) -> list:
        """One union per chunk position of a packed forward. ``chunk_ids`` holds every chunk's ids back to back per
        chip and ``mtp_ids`` every chunk's num_mtp_tokens lookahead block, in chunk order (the H2D row's split, and
        the D2D id segments). Chunk k's union comes from its own ids and lookahead block alone, so no window reaches
        into another user's chunk."""
        cfg = self.config
        n, rows, n_mtp = cfg.forward_chunks, cfg.chunk_size // cfg.sp_factor, self._num_mtp_tokens()
        ids_shape, mtp_shape = list(chunk_ids.shape), list(mtp_ids.shape)
        assert ids_shape[-1] == n * rows and mtp_shape[-1] == n * n_mtp, (
            f"packed MTP ids are {ids_shape[-1]} ids + {mtp_shape[-1]} lookahead ids per chip, expected "
            f"{n} x ({rows} + {n_mtp}); the sending rank and this one disagree on PREFILL_MTP_LEVELS or the "
            "forward's chunk count"
        )
        unions = []
        for k in range(n):
            ids_k = ttnn.slice(chunk_ids, [0] * (len(ids_shape) - 1) + [k * rows], ids_shape[:-1] + [(k + 1) * rows])
            mtp_k = ttnn.slice(mtp_ids, [0] * (len(mtp_shape) - 1) + [k * n_mtp], mtp_shape[:-1] + [(k + 1) * n_mtp])
            unions.append(MTPUnionEmbedding.from_ids(ids_k, mtp_k, self.model.mtp_embed_ids, num_levels=cfg.mtp_levels))
            ttnn.deallocate(ids_k)
            ttnn.deallocate(mtp_k)
        return unions

    def _mtp_prepare_packed_input(
        self,
        input_tensor: ttnn.Tensor,
        mtp_tokens: Optional[ttnn.Tensor],
        mtp_id_segments: tuple = (),
        owned: bool = True,
    ) -> tuple:
        """:meth:`_mtp_prepare_input` for a packed forward: ``(unions or None, model input, id segments to forward or
        None)``, one union per chunk position (:meth:`_mtp_packed_unions`). The first rank's model input is the
        unions' trunks back to back; the ids go downstream unchanged. Whatever is not forwarded is freed here unless
        ``owned`` is False."""
        cfg = self.config
        if cfg.is_first_rank:
            assert mtp_tokens is not None, "the device MTP path needs every chunk's lookahead block with the forward"
            unions = self._mtp_packed_unions(input_tensor, mtp_tokens)
            model_input = ttnn.concat([u.trunk for u in unions], dim=2)
            if not cfg.is_last_rank:
                for u in unions:
                    u.deallocate()
                return None, model_input, [input_tensor, mtp_tokens]
            if owned:
                ttnn.deallocate(input_tensor)
                ttnn.deallocate(mtp_tokens)
            return unions, model_input, None
        assert mtp_tokens is None, "only the first rank receives H2D MTP ids"
        assert len(mtp_id_segments) == 2, (
            f"expected the (chunk ids, lookahead ids) D2D segments with the activation, got "
            f"{len(mtp_id_segments)}; the sending rank and this one disagree on PREFILL_MTP_LEVELS"
        )
        if not cfg.is_last_rank:
            return None, input_tensor, list(mtp_id_segments)
        chunk_ids, mtp_ids = mtp_id_segments
        unions = self._mtp_packed_unions(chunk_ids, mtp_ids)
        if owned:
            ttnn.deallocate(chunk_ids)
            ttnn.deallocate(mtp_ids)
        return unions, input_tensor, None

    def _mtp_zero_packed_ids(self) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        """Zero ``(chunk ids, lookahead ids)`` for a packed forward, with the D2D id segments' specs."""
        cfg = self.config

        def zeros(row_len: int) -> ttnn.Tensor:
            return _upload_ids(
                torch.zeros(cfg.sp_factor, 1, row_len, dtype=torch.int32), self.mesh_device, cfg.mesh_shape, cfg.sp_axis
            )

        n = cfg.forward_chunks
        return zeros(n * cfg.chunk_size // cfg.sp_factor), zeros(n * self._num_mtp_tokens())

    def make_placeholder_activation(self, dflash_packed: bool = True) -> ttnn.Tensor:
        """Allocate a zero activation matching what the D2D socket delivers, per chip.

        Stand-in input for a non-first rank until the upstream sync op overwrites it in place. DFlash's
        widened form is sized here, and `_prepare_trace` captures it.

        ``dflash_packed=False`` asks for the hidden-only width under DFlash, which the traced path needs.
        """
        # A packed forward hands over every chunk's rows back to back, forward_chunks * chunk_size in all.
        rows = self.config.forward_chunks * self.config.chunk_size // self.config.sp_factor
        emb_per_tp = d2d_activation_width(
            self.hf_config.hidden_size, dflash=(self.config.dflash_enabled and dflash_packed)
        ) // (self.config.tp_factor)
        zeros = torch.zeros(1, self.activation_planes, rows, emb_per_tp, dtype=torch.bfloat16)
        return ttnn.from_torch(
            zeros,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            # Replicated on each mesh axis, not ReplicateTensorToMesh: that one records a one-axis distribution over
            # all chips, which cannot represent a gather on mesh axis 1 (TP). The first layer's unfused norm would
            # then gather through ttnn.all_gather instead of high_bw_all_gather, one more program with its own
            # L1_SMALL semaphore pair, which the model's L1_SMALL size does not hold.
            mesh_mapper=ttnn.create_mesh_mapper(
                self.mesh_device,
                ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()]),
            ),
        )

    def _needs_zero_dflash_partial(self) -> bool:
        # K3 PP8 starts with layers 0..11, before the first tap at layer 20. A capacity
        # probe starting mid-model also lacks an upstream sender.
        return self.config.is_first_rank and (
            self.config.first_layer_idx > 0 or not self.drafter.owned_target_layer_ids
        )

    def _make_partial_placeholder(self) -> ttnn.Tensor:
        """Trace buffer for the upstream drafter partial: the hidden-only placeholder, which is the partial's
        shape whenever the hidden is a single plane. A model sending more planes overrides this."""
        return self.make_placeholder_activation(dflash_packed=False)

    def _num_mtp_tokens(self) -> int:
        """MTP lookahead ids the H2D row carries past this chip's trunk shard. Same function the runner
        cuts that row with and the producer builds its rows with. 0 when MTP is off.
        """
        return num_mtp_tokens(self.config.mtp_levels)

    @property
    def receives_indexer_indices(self) -> bool:
        return getattr(self.model, "receives_indexer_indices", False)

    @property
    def forwards_indexer_indices(self) -> bool:
        return getattr(self.model, "forwards_indexer_indices", False)

    def indexer_indices_shape(self) -> tuple:
        return self.model.indexer_indices_shape()

    def make_placeholder_indices(self) -> ttnn.Tensor:
        return ttnn.from_torch(
            torch.zeros(self.indexer_indices_shape(), dtype=torch.int64),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    @staticmethod
    def _seed_kwargs(indices: Optional[ttnn.Tensor]) -> dict:
        return {} if indices is None else {"seed_indexer_indices": indices}

    @property
    def outbound_indexer_indices(self) -> Optional[ttnn.Tensor]:
        if not self.forwards_indexer_indices:
            return None
        return self._trace_indices_out if self._trace_captured else self.model.last_indexer_indices

    def claim_persistent_input(self) -> ttnn.Tensor | None:
        """Hand the traced forward's input buffer to the caller, which then fills it directly.
        None when this runtime is not tracing, or keeps no single buffer for the whole input."""
        if self.config.dflash_enabled and not self.config.is_first_rank and not self.dflash_partial_separate_segment:
            self._packed_input_is_caller_filled = self._trace_packed_input is not None
            return self._trace_packed_input
        self._input_is_caller_filled = self._trace_input is not None
        return self._trace_input

    def claim_persistent_overhang(self) -> ttnn.Tensor | None:
        """The MTP counterpart of :meth:`claim_persistent_input`, for the first rank's lookahead token
        buffer. None elsewhere: a downstream rank's lookahead ids arrive as a D2D segment, not an H2D
        overhang."""
        self._mtp_is_caller_filled = self.config.is_first_rank and self._trace_mtp_tokens is not None
        return self._trace_mtp_tokens if self._mtp_is_caller_filled else None

    def claim_persistent_extras(self, backings: list) -> list | None:
        """The :meth:`claim_persistent_input` counterpart for a non-first rank's inbound D2D extra
        segments: the persistent MTP ids, separate-segment DFlash partial, then the indexer top-k, in
        segment order. None when they do not match ``backings`` one for one, since the drain writes them
        page for page."""
        buffers = self._persistent_extras()
        if (
            self.config.is_first_rank
            or len(buffers) != len(backings)
            or any(b is None or b.spec != k.spec for b, k in zip(buffers, backings))
        ):
            return None
        self._extras_are_caller_filled = True
        return buffers

    def _persistent_extras(self) -> list:
        """The traced forward's persistent inbound D2D extras, in segment order (claim_persistent_extras)."""
        buffers = []
        if self.config.mtp_levels:
            buffers += [self._trace_mtp_chunk_ids, self._trace_mtp_tokens]
        if self.dflash_partial_separate_segment and not self.config.is_first_rank:
            buffers.append(self._trace_partial_in)
        if self.receives_indexer_indices:
            buffers.append(self._trace_indices_in)
        return buffers

    def make_chunk_input(self, token_ids: list[int]) -> ttnn.Tensor:
        """Build one chunk's device input for `prefill_chunk`: `chunk_size` SP-sharded token ids on the
        first rank, or a placeholder hidden-state activation on a non-first rank, which receives the
        real one over the D2D socket. MTP's lookahead ids come from :meth:`make_mtp_tokens_input`."""
        if self.config.is_first_rank:
            return prepare_prefill_input_tensor(
                token_ids,
                self.mesh_device,
                self.config.sp_factor,
                False,  # chunked prefill is block-cyclic (non-balanced)
                self.config.mesh_shape,
                self.config.sp_axis,
            )
        return self.make_placeholder_activation()

    def make_forward_input(self, chunk_tokens: list, starts: list) -> ttnn.Tensor:
        """Build one packed forward's device input for `prefill_forward`: per SP chip, every chunk's rotated
        tokens back to back in chunk order (pack_forward_tokens, the layout the H2D producer emits), as an
        SP-sharded uint32 ROW_MAJOR DRAM tensor. ``chunk_tokens`` holds one natural-order chunk_size list per
        chunk (pad partial and empty chunks), ``starts`` each chunk's actual_start. First rank only."""
        cfg = self.config
        assert cfg.is_first_rank, "only the first rank builds a token input"
        assert (
            len(chunk_tokens) == cfg.forward_chunks
        ), f"{len(chunk_tokens)} chunks for a forward of {cfg.forward_chunks}"
        for token_ids in chunk_tokens:
            assert len(token_ids) == cfg.chunk_size, f"a chunk is exactly {cfg.chunk_size} tokens, got {len(token_ids)}"
        sp = cfg.sp_factor
        tok = torch.tensor(pack_forward_tokens(chunk_tokens, starts, sp), dtype=torch.int32)
        # Same upload layout as a one-chunk input (input_prep), F chunks per SP row.
        return _upload_ids(
            tok.reshape(sp, 1, cfg.forward_chunks * cfg.chunk_size // sp), self.mesh_device, cfg.mesh_shape, cfg.sp_axis
        )

    def _packed_warm_input(self, chunks: list) -> ttnn.Tensor:
        """A packed warm-up forward's input: zero tokens on the first rank, a zero activation elsewhere."""
        if self.config.is_first_rank:
            n, chunk = self.config.forward_chunks, self.config.chunk_size
            return self.make_forward_input([[0] * chunk] * n, [c.actual_start for c in chunks])
        return self.make_placeholder_activation()

    def make_forward_mtp_tokens(self, blocks: list) -> ttnn.Tensor:
        """Build one packed forward's MTP lookahead input for `prefill_forward`: per SP chip, every chunk's
        num_mtp_tokens block in chunk order (the layout the H2D producer emits after the chunks' ids). ``blocks``
        holds one ``[sp, num_mtp_tokens]`` id block per chunk (MTP_PAD_TOKEN_ID past the prompt). First rank only."""
        cfg = self.config
        assert cfg.is_first_rank, "only the first rank builds an MTP token input"
        assert len(blocks) == cfg.forward_chunks, f"{len(blocks)} MTP blocks for a forward of {cfg.forward_chunks}"
        n = self._num_mtp_tokens()
        rows = torch.cat([torch.as_tensor(b, dtype=torch.int64).reshape(cfg.sp_factor, 1, n) for b in blocks], dim=-1)
        return _upload_ids(rows.to(torch.int32), self.mesh_device, cfg.mesh_shape, cfg.sp_axis)

    def make_mtp_tokens_input(self, token_ids: list[int]) -> ttnn.Tensor:
        """Build the MTP lookahead companion to :meth:`make_chunk_input`, out of the SAME
        `chunk_size + num_mtp_tokens` list. First rank only.
        """
        assert self.config.is_first_rank, "only the first rank builds an MTP token input"
        return self._make_mtp_tokens(token_ids)

    def _make_mtp_tokens(self, token_ids: list[int]) -> ttnn.Tensor:
        return prepare_prefill_mtp_tokens(
            token_ids,
            self.mesh_device,
            self.config.sp_factor,
            self.config.mesh_shape,
            self.config.sp_axis,
            num_mtp_tokens=self._num_mtp_tokens(),
            num_levels=self.config.mtp_levels,
        )

    def compile(self, kv_caches: MlaKvCaches) -> None:
        """Warm up one chunk so the per-chunk loop hits no first-run cost. The engine passes the
        `MlaKvCaches` it owns; the warm-up writes into it (slot 0) and is harmless. The runtime holds NO
        cache state — the same `kv_caches` is passed back into every prefill_chunk.

        use_trace: set up the persistent buffers + controller and warm-compile the metadata programs here,
        but do NOT record the capture yet — the driver calls capture_trace() AFTER any pipeline D2D
        endpoints are built and after set_layer_completion_sink(); prefill_chunk() then only replays."""
        assert self.model_built
        chunk = self.config.chunk_size
        t0 = time.perf_counter()
        if self.config.forward_chunks > 1 and self.config.use_trace:
            logger.info("TtPrefillRuntime.compile() — warming the traced packed forward; capture deferred")
            self._kv_cache = kv_caches
            self._prepare_trace_packed(kv_caches)
        elif self.config.forward_chunks > 1:
            self._compile_packed(kv_caches)
        elif self.config.use_trace:
            logger.info(
                f"TtPrefillRuntime.compile() — warming traced {chunk}-token chunk (metadata path); capture deferred to capture_trace()"
            )
            self._kv_cache = kv_caches  # kept so capture_trace() can record after the ack is registered
            self._prepare_trace(kv_caches)
        else:
            n_mtp = self._num_mtp_tokens()
            logger.info(f"TtPrefillRuntime.compile() — warming up one {chunk}-token chunk")
            stream = [0] * (chunk + n_mtp)
            # Warm with a NO-OP completion sink rather than none at all. `zero_pad_and_ack`'s whole
            # body is gated on an ack transport being wired (tt/kv_ack.py), and the real sink is only
            # registered after compile(), so a warm pass with no sink silently skips it and leaves
            # `zero_padded_kv_cache` to compile on the first REAL chunk -- measured at 5863 ms of an
            # 8.1 s chunk 0, against 0.3 ms once built. The traced path already warms these programs
            # for the same reason (see capture_trace). A no-op sink emits no records and needs no
            # draining, and d2h_service stays None so the device-op ack is not fired here.
            # It is not free: with a sink wired, `zero_pad_and_ack`'s host-callback branch also
            # runs its `ttnn.synchronize_device`, so this warm pass now costs one host sync per
            # KV-writing layer on every model. That is bounded, once per process, and buys back
            # the 5.8 s above.
            prev_sink = self._layer_completion_sink
            self._layer_completion_sink = NullLayerCompletionSink()
            # A chunk at the full-layer dispatch cutoff compiles the dispatching forward too.
            starts = [0] if self._full_layers_from is None else [0, self._full_layers_from]
            try:
                for start in starts:
                    self.prefill_chunk(
                        self.make_chunk_input(stream[:chunk]),
                        kv_caches,
                        slot_id=0,
                        actual_start=start,
                        actual_end=start + chunk,
                        mtp_tokens=self.make_mtp_tokens_input(stream) if n_mtp and self.config.is_first_rank else None,
                        indexer_indices=self.make_placeholder_indices() if self.receives_indexer_indices else None,
                        mtp_id_segments=self._mtp_zero_ids() if n_mtp and not self.config.is_first_rank else (),
                        **self._warm_chunk_kwargs(),
                    )
                ttnn.synchronize_device(self.mesh_device)
            finally:
                self._layer_completion_sink = prev_sink
        warmup_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            f"[prefill timing] task_id={'PREPARE' if self.config.use_trace else 'WARMUP'} num_tokens={chunk} "
            f"runtime.compile() = {warmup_ms:.2f} ms"
        )
        self.compiled = True

    def _warm_chunk_kwargs(self) -> dict:
        """Extra prefill_chunk arguments of the eager warm-up chunk (a model variant's inbound handoff)."""
        if self.dflash_partial_separate_segment and not self.config.is_first_rank:
            return {"dflash_partial": self._make_partial_placeholder()}
        return {}

    def _compile_packed(self, kv_caches: MlaKvCaches) -> None:
        """Warm the programs a packed forward can run, as MiniMax-M3 does: (i) chunks filling slots 0, 1, ...
        from position 0 (first-chunk and cache-read attention), (ii) one cache-read chunk then empties,
        (iii) one ragged chunk then empties (the MoE padding-config variant). Writes slots the real run
        overwrites. Completions go to a no-op sink so zero_pad_and_ack's programs compile here too (see
        compile())."""
        cfg = self.config
        chunk, n = cfg.chunk_size, cfg.forward_chunks
        per_slot = cfg.max_seq_len // chunk
        cache_read_start = chunk if per_slot >= 2 else 0
        empty = PrefillChunk(slot_id=0, actual_start=0, actual_end=0)

        def fill(k):  # k-th chunk of filling slots 0, 1, ... in order; empty once every slot is full
            slot_id, i = divmod(k, per_slot)
            return PrefillChunk(slot_id, i * chunk, (i + 1) * chunk) if slot_id < cfg.num_users else empty

        plan = [
            [fill(k) for k in range(n)],
            [PrefillChunk(0, cache_read_start, cache_read_start + chunk)] + [empty] * (n - 1),
            [PrefillChunk(0, cache_read_start, cache_read_start + chunk // 2)] + [empty] * (n - 1),
        ]
        start = self._full_layers_from
        if start is not None:
            # A forward at the full-layer dispatch cutoff: the dispatching programs.
            plan.append([PrefillChunk(0, start, start + chunk)] + [empty] * (n - 1))
        logger.info(f"TtPrefillRuntime.compile() — warming first / cache-read / ragged packed forwards ({n} x {chunk})")
        prev_sink = self._layer_completion_sink
        self._layer_completion_sink = NullLayerCompletionSink()
        try:
            for chunks in plan:
                mtp = {}
                if cfg.mtp_levels:
                    # Zero lookahead ids, and every level generating: the generation programs compile too.
                    blocks = [torch.zeros(cfg.sp_factor, self._num_mtp_tokens(), dtype=torch.int64)] * n
                    mtp = dict(
                        mtp_tokens=self.make_forward_mtp_tokens(blocks) if cfg.is_first_rank else None,
                        mtp_id_segments=() if cfg.is_first_rank else self._mtp_zero_packed_ids(),
                        provided_levels=[0] * n,
                    )
                out = self.prefill_forward(
                    self._packed_warm_input(chunks),
                    kv_caches,
                    chunks,
                    indexer_indices=self.make_placeholder_indices() if self.receives_indexer_indices else None,
                    **mtp,
                )
                # (an MTP forward returns a list: the activation and its chunk / lookahead ids)
                for t in out if isinstance(out, (list, tuple)) else [out]:
                    if t is not None:
                        ttnn.deallocate(t)
            ttnn.synchronize_device(self.mesh_device)
        finally:
            self._layer_completion_sink = prev_sink

    def capture_trace(self, kv_caches: MlaKvCaches) -> None:
        """Record the segmented trace, ONCE, after the driver receives the first chunk and before it runs.

        The driver must call this AFTER building any D2D pipeline endpoints (their receiver-socket L1 must
        be allocated first, or it lands on the captured trace buffers on the last rank and corrupts replay)
        and AFTER set_layer_completion_sink() (the ack callback has to be known here so the capture splits
        at each ack point — a host shm bump cannot live inside a trace).
        No-op if not use_trace or already captured. See compile().

        The SubDeviceTraceController chops the capture at the MoE sub-device swaps (and, with an ack
        callback registered, at each migration ack). On a non-last rank the captured forward's output
        activation stays at its captured address in _trace_output so the driver can read it (and forward it
        over D2D) after every replay."""
        if not self.config.use_trace or self._trace_captured:
            return
        # The full layers' gather buffer these captures record.
        self._full_layer_gathers_bounded = self._full_layer_gather_buffer_bounded()
        try:
            if self.config.forward_chunks > 1:
                self._capture_trace_packed(kv_caches)
            else:
                self._capture_trace_chunk(kv_caches)
        except BaseException:
            try:
                self.release_captures()  # a capture that failed leaves none behind
            except Exception:
                logger.exception("[trace] releasing the captures after a failed capture")  # (re-raises the failure)
            raise

    def _capture_trace_chunk(self, kv_caches: MlaKvCaches) -> None:
        """capture_trace() for a forward of one chunk."""
        controller = self._controller
        assert controller is not None, "capture_trace(): compile() must run first (prepares the trace)"

        # Ack registered after compile: the block runs the metadata zero_padded_kv_cache + ack routing
        # ONLY when on_layer_complete is set (tt_prefill_block.forward), so those programs were NOT
        # compiled by _prepare_trace's warm pass (which ran with on_layer_complete=None). Warm them now —
        # with a NO-OP ack so this warm pass fires no real migration acks — then register the real ack so
        # the capture splits at each ack point. No ack (standalone) => nothing extra to warm.
        if self._on_layer_complete is not None:
            controller.set_layer_ack_callback(lambda _layer_idx: None)
            self._forward_traced(kv_caches)  # compile zero_padded_kv_cache + ack path (no real ack fires)
            ttnn.synchronize_device(self.mesh_device)
            controller.set_layer_ack_callback(self._on_layer_complete)
        elif self._trace_d2h_service is not None:
            # Same reason as above — the ack programs were not compiled by _prepare_trace's warm pass, and
            # a capture cannot absorb a program-cache miss. The D2H ack has no no-op stand-in (it is a
            # device op, not a callback), so this warm pass emits num_layers REAL records. The caller is
            # required to drain them; see set_d2h_ack_service().
            self._forward_traced(kv_caches)
            ttnn.synchronize_device(self.mesh_device)

        region_before = controller.trace_bytes()  # (the whole trace region in use, not one controller's captures)
        out = self._capture_into(controller, lambda: self._forward_traced(kv_caches))
        full_bytes = controller.trace_bytes() - region_before
        # Non-last rank: the persistent output activation the replay refreshes each chunk.
        self._trace_output = out if not self.config.is_last_rank else None
        self._trace_indices_out = getattr(self.model, "last_indexer_indices", None)
        logger.info(
            f"[trace] captured {self.config.num_layers}-layer chunk forward = {controller.num_segments} segments, "
            f"{controller.trace_bytes() / (1024 * 1024):.2f} MB"
        )
        if self._dispatch_capture_possible(full_bytes):
            self._capture_dispatching(kv_caches)
        self._trace_captured = True

    def _capture_trace_packed(self, kv_caches: MlaKvCaches) -> None:
        """capture_trace() for a packed forward, its D2H acks included (they read _packed_ack_records). A host
        completion sink is refused (set_layer_completion_sink), so the capture is one forward with no ack split.
        With a D2H service a warm forward first compiles the ack op: warmup_ack_count() records, all
        (INVALID_SLOT, 0, 0)."""
        controller = self._controller
        assert controller is not None, "capture_trace(): compile() must run first (prepares the trace)"
        n = self.config.forward_chunks
        self._warm_in_capture_l1(kv_caches)
        if self._trace_d2h_service is not None:
            warm = self._forward_traced(kv_caches)
            if warm is not None and warm is not self._send_warmup_activation:
                ttnn.deallocate(warm)
            ttnn.synchronize_device(self.mesh_device)
        t0 = time.perf_counter()
        programs_before = self.mesh_device.num_program_cache_entries()
        region_before = controller.trace_bytes()  # (the whole trace region in use, not one controller's captures)
        out = self._capture_into(controller, lambda: self._forward_traced(kv_caches))
        full_bytes = controller.trace_bytes() - region_before
        self.capture_new_programs = {n: self.mesh_device.num_program_cache_entries() - programs_before}
        self._trace_output = out if not self.config.is_last_rank else None
        self._trace_indices_out = getattr(self.model, "last_indexer_indices", None)
        logger.info(
            f"[trace] captured {self.config.num_layers}-layer packed forward ({n} chunks) = "
            f"{controller.num_segments} segments, {full_bytes / 2**20:.2f} MB, "
            f"{self.capture_new_programs[n]} new programs, {time.perf_counter() - t0:.1f} s"
        )
        # The full dispatching capture first: past the cutoff it is required, the partial ones below are optional.
        dispatching_bytes = (
            self._capture_dispatching(kv_caches) if self._dispatch_capture_possible(full_bytes) else None
        )
        # One more capture per real-chunk count below F, in which the empty tail skips its attention half. Each was
        # warmed in compile() (_prepare_trace_packed) and its acks by the warm forward above, so no program compiles
        # here; prefill_forward replays the one that matches the forward, or the full capture for a count that has none.
        counts = self._real_counts_with_empty_tail()
        for real in counts:
            free = self._trace_room()
            if free < full_bytes:  # each of these captures is smaller than the full one
                logger.warning(
                    f"[trace] {free / 2**20:.1f} MB of the trace region left, less than the full capture's "
                    f"{full_bytes / 2**20:.1f} MB: forwards with {real} to {n - 1} real chunks replay the full "
                    "capture (raise PREFILL_TRACE_REGION_SIZE)"
                )
                break
            t0 = time.perf_counter()
            programs_before = self.mesh_device.num_program_cache_entries()
            partial = SubDeviceTraceController(self.mesh_device)
            self._capture_into(partial, lambda: self._forward_traced_with_empty_tail(kv_caches, real, capture=True))
            self.capture_new_programs[real] = self.mesh_device.num_program_cache_entries() - programs_before
            self._controllers_by_real_count[real] = partial
            logger.info(
                f"[trace] captured packed forward with {real} of {n} chunks real = {partial.num_segments} segments, "
                f"trace region now {partial.trace_bytes() / 2**20:.2f} MB, "
                f"{self.capture_new_programs[real]} new programs, {time.perf_counter() - t0:.1f} s"
            )
        if counts:
            self.model.set_trace_controller(controller)
        if self._controllers_by_real_count:
            logger.info(
                f"[trace] {len(self._controllers_by_real_count) + 1} packed captures; trace region in use "
                f"{controller.trace_bytes() / 2**20:.2f} MB"
            )
        if dispatching_bytes is not None:
            self._capture_dispatching_partials(kv_caches, dispatching_bytes)
        self._trace_captured = True

    def _meta1_dev(self, val: int) -> ttnn.Tensor:
        """One persistent 1-element uint32 replicated-DRAM metadata scalar (captured address)."""
        return ttnn.from_torch(
            torch.tensor([val], dtype=torch.int64).reshape(1, 1, 1, 1),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def _meta_words_dev(self, vals: tuple) -> ttnn.Tensor:
        """One persistent packed [1,1,1,len(vals)] uint32 replicated-DRAM metadata record (captured address)."""
        return ttnn.from_torch(
            torch.tensor(list(vals), dtype=torch.int64).reshape(1, 1, 1, len(vals)),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def _warm_metadata_msg(self, words: tuple) -> ttnn.Tensor:
        """A received metadata message for the single-chunk warm pass: ``words``, padded on a first rank to the
        width its H2D metadata has with ``media_max_refs`` ref slots after the chunk record."""
        width = len(words)
        if self.config.is_first_rank and self.config.media_max_refs:
            width = max(width, metadata_size_bytes(1, self.config.media_max_refs) // 4)
        return self._meta_words_dev(words + (0,) * (width - len(words)))

    def _leading_record(self, metadata_msg: ttnn.Tensor) -> ttnn.Tensor:
        """metadata_msg's leading words, as many as the persistent record holds: a first rank with media refs
        receives its chunk record followed by the refs. metadata_msg itself when it is already that wide. Any other
        width raises: only that first rank's message, of ``media_max_refs`` ref slots, is wider than the record."""
        width = self._trace_metadata_msg.shape[-1]
        got = metadata_msg.shape[-1]
        if got == width:
            return metadata_msg
        cfg = self.config
        want = metadata_size_bytes(1, cfg.media_max_refs) // 4 if cfg.is_first_rank and cfg.media_max_refs else width
        if got != want:
            raise ValueError(
                f"metadata message of {got} words: the traced record holds {width}, this rank sends {want}"
            )
        return ttnn.slice(metadata_msg, [0, 0, 0, 0], [1, 1, 1, width])

    def _metadata_from_msg(self, metadata_msg: ttnn.Tensor) -> None:
        """Populate the persistent metadata — packed record and per-element scalars — IN PLACE from the
        packed socket message ON DEVICE, with no device->host->device round trip.

        Everything the capture reads has to sit at a fixed address, and metadata_msg does not: the socket
        hands back a fresh tensor per chunk. So the words land in two persistent forms. _trace_metadata_msg
        keeps them packed for the D2H layer-ack, which ships the record verbatim; _trace_metadata splits
        them into 1-element buffers because the traced ops read each field on-device from its own tensor.
        ttnn.copy writes into the pre-allocated dst in place, preserving the captured address.

        The per-element slices read from the persistent copy rather than metadata_msg so both forms are
        guaranteed to carry the same chunk's words. A message wider than the record (a first rank's H2D metadata
        with media refs) gives its leading words."""
        record = self._leading_record(metadata_msg)
        ttnn.copy(record, self._trace_metadata_msg)
        if record is not metadata_msg:
            ttnn.deallocate(record)
        # .scalars, not the whole tuple: ChunkMetadata's 4th field (Mistral's llama4_scale) is
        # persistent rather than per-chunk and has no word in the packed message.
        for i, dst in enumerate(self._trace_metadata.scalars):
            word = ttnn.slice(self._trace_metadata_msg, [0, 0, 0, i], [1, 1, 1, i + 1])
            ttnn.copy(word, dst)
            ttnn.deallocate(word)

    def stage_metadata(self, metadata_msg: ttnn.Tensor) -> None:
        """Populate the persistent metadata from metadata_msg ahead of prefill_chunk, so its eager ops are
        dispatched while the caller still waits on the chunk's host-side metadata read. Safe as soon as
        the previous chunk's replay and send are enqueued: both are ahead of it on cq 0 and the send
        copies the record into the socket within its own op."""
        assert self._trace_captured, "stage_metadata() writes the persistent metadata a capture reads"
        self._metadata_from_msg(metadata_msg)
        self._metadata_staged = True

    def discard_staged_metadata(self) -> None:
        """Drop a staged record that no prefill_chunk will consume (a sentinel), so the next chunk restages."""
        self._metadata_staged = False

    def _stage_chunk(
        self,
        input_tensor: ttnn.Tensor,
        metadata_msg: ttnn.Tensor,
        mtp_tokens: Optional[ttnn.Tensor],
        mtp_id_segments: tuple,
        indexer_indices: Optional[ttnn.Tensor],
        actual_start: Optional[int],
        dflash_partial: Optional[ttnn.Tensor] = None,
    ) -> None:
        """Every copy a traced one-chunk prefill_chunk runs before its replay: the chunk offset's pre-built query-scale
        buffer, the inputs (_stage_trace_inputs) and the received top-k. _prepare_trace runs the same with chunk 0's
        placeholders, so a staging op added here is warmed before the capture (a program compiled after the capture
        can land on trace memory)."""
        if self._trace_metadata.llama4_scale is not None:
            # actual_start selects a pre-built buffer, since a capture cannot build one. Copy and
            # replay are both on cq 0, so it is ordered ahead of every layer's read.
            #
            # Raises rather than asserts: `python -O` strips asserts, and stripping this one
            # silently re-enables the wrong-temperature path the PCC gate cannot see.
            if actual_start is None:
                raise RuntimeError(
                    "use_trace: the llama4 query scale needs this chunk's actual_start on host to "
                    "pick its pre-built buffer. The traced path reads the SCALARS on-device, but "
                    "the caller still passes the offset (prefill_runner does); a None here means a "
                    "caller that does not, and replaying with a stale buffer would silently apply "
                    "the previous chunk's temperature"
                )
            src = self._llama4_scale_by_offset.get(actual_start)
            if src is None:
                raise RuntimeError(
                    f"no pre-built llama4 query-scale buffer for actual_start={actual_start}. "
                    f"Offsets are pre-built at compile() for k * {self.config.chunk_size} up to "
                    f"max_seq_len={self.config.max_seq_len}; this offset is off that grid or past "
                    f"the end. Raising rather than falling back to a host refresh on purpose: the "
                    f"fallback is what regresses long context 3x (see "
                    f"_prepare_llama4_scale_offsets)."
                )
            ttnn.copy(src, self._trace_metadata.llama4_scale)
        self._stage_trace_inputs(input_tensor, metadata_msg, mtp_tokens, mtp_id_segments, dflash_partial=dflash_partial)
        if indexer_indices is not None:
            if self._extras_are_caller_filled:
                assert (
                    indexer_indices is self._trace_indices_in
                ), "claimed indexer top-k must be the persistent buffer the drain writes"
            else:
                ttnn.copy(indexer_indices, self._trace_indices_in)
                ttnn.deallocate(indexer_indices)

    def _stage_trace_inputs(
        self,
        input_tensor: ttnn.Tensor,
        metadata_msg: ttnn.Tensor,
        mtp_tokens: Optional[ttnn.Tensor] = None,
        mtp_id_segments: tuple = (),
        dflash_partial: Optional[ttnn.Tensor] = None,
    ) -> None:
        """Copy one chunk's inputs into the captured persistent buffers before the replay, freeing only
        the operands this runtime owns."""
        if self.config.mtp_levels:
            staged = []
            if not self.config.is_first_rank:
                id_buffers = (self._trace_mtp_chunk_ids, self._trace_mtp_tokens)
                assert len(mtp_id_segments) == 2, "MTP is on but the id segments did not arrive with this chunk"
                if self._extras_are_caller_filled:
                    assert all(
                        s is b for s, b in zip(mtp_id_segments, id_buffers)
                    ), "claimed MTP id segments must be the persistent buffers the drain writes"
                else:
                    staged = list(zip(mtp_id_segments, id_buffers))
            elif not self._mtp_is_caller_filled:
                assert mtp_tokens is not None, "MTP is on but no lookahead tensor arrived with this chunk"
                staged = [(mtp_tokens, self._trace_mtp_tokens)]
            for src, dst in staged:
                ttnn.copy(src, dst)
                ttnn.deallocate(src)
        model_input = input_tensor
        if self.config.dflash_enabled and not self.config.is_first_rank:
            if self.dflash_partial_separate_segment:
                self._stage_dflash_partial(dflash_partial)
            else:
                model_input, partial = self._unpack_activation(input_tensor)
                if not (self._packed_input_is_caller_filled and _same_buffer(input_tensor, self._trace_packed_input)):
                    ttnn.deallocate(input_tensor)
                ttnn.copy(partial, self._trace_partial_in)
                ttnn.deallocate(partial)
        if not self._input_is_caller_filled:
            ttnn.copy(model_input, self._trace_input)
            ttnn.deallocate(model_input)
        if self._metadata_staged:
            self._metadata_staged = False
        else:
            self._metadata_from_msg(metadata_msg)

    @property
    def trace_output(self) -> Optional[ttnn.Tensor]:
        """The activation buffer this rank's traced forward writes, for the driver to send downstream.
        None before the trace is captured, and on the last rank."""
        return self._trace_output

    @property
    def trace_send_segments(self) -> Optional[list]:
        """Every D2D segment the traced send forwards, in the order the next rank receives them: the
        activation, then under MTP the persistent id buffers, then any separate-segment DFlash partial.
        None where :attr:`trace_output` is None."""
        if self._trace_output is None:
            return None
        segments = [self._trace_output]
        if self.config.mtp_levels:
            segments.extend(self._mtp_id_buffers())
        if self.dflash_partial_separate_segment and self._trace_partial_out is not None:
            segments.append(self._trace_partial_out)
        return segments

    @property
    def trace_metadata_msg(self) -> Optional[ttnn.Tensor]:
        """The persistent packed metadata the D2D pipeline must forward downstream on the traced path.

        The raw per-chunk metadata_msg is a fresh socket-output tensor at an allocator-chosen address
        the replay's writes can land on; this buffer sits at the capture-safe fixed address the recorded
        ops read, so it holds the current chunk's words intact after replay. None off the traced path."""
        return self._trace_metadata_msg

    def send_warmup_inputs(self, words: tuple) -> Optional[tuple]:
        """Pre-capture operands with the traced send's specs, to compile the send once: ``(segments,
        metadata)``, where segments is the activation, or under MTP / separate-segment DFlash the list of
        segments. Caller frees them all; None on the last rank or once taken."""
        activation, self._send_warmup_activation = self._send_warmup_activation, None
        if activation is None:
            return None
        md = self._meta_words_dev(tuple(w & 0xFFFFFFFF for w in words))
        extras = []
        if self.config.mtp_levels:
            extras.extend(ttnn.zeros_like(b) for b in self._mtp_id_buffers())
        if self.dflash_partial_separate_segment and self._trace_partial_out is not None:
            extras.append(ttnn.zeros_like(self._trace_partial_out))
        if not extras:
            return activation, md
        return [activation, *extras], md

    def _real_counts_with_empty_tail(self) -> list:
        """Real-chunk counts 1..F-1 that get a capture of their own besides the full one, for a traced packed forward
        of a model whose packed forward can skip empty positions (packed_trace_skips_empty_positions). Any other
        model has one capture, in which empty positions run in the scratch slot."""
        cfg = self.config
        if not (cfg.use_trace and cfg.forward_chunks > 1):
            return []
        if not getattr(self.model, "packed_trace_skips_empty_positions", False):
            return []
        return list(range(1, cfg.forward_chunks))

    def _forward_traced_with_empty_tail(self, kv_caches: MlaKvCaches, real: int, capture: bool) -> None:
        """The traced packed forward for ``real`` real chunks (the empty tail skips its attention half), with its
        outputs copied into the full capture's persistent buffers (see _outputs_into_persistent)."""
        self._outputs_into_persistent(self._forward_traced_packed(kv_caches, active_chunks=real), capture)

    def _outputs_into_persistent(self, out, capture: bool) -> None:
        """Copies a traced forward's output `out` and top-k into the first capture's persistent buffers, so the
        traced D2D send (captured once on those buffers) serves every capture. ``capture`` False is a warm pass: the
        copies then go to throwaway clones, which compiles the same copy programs."""
        idx = getattr(self.model, "last_indexer_indices", None)
        for src, dst in ((out, self._trace_output), (idx, self._trace_indices_out)):
            if src is None or (capture and dst is None):
                continue
            if src is dst:
                continue
            target = dst if capture else ttnn.clone(src)
            ttnn.copy(src, target)
            ttnn.deallocate(src)
            if not capture:
                ttnn.deallocate(target)
        if idx is not None:
            self.model.last_indexer_indices = self._trace_indices_out if capture else None

    def _dispatching_full_layers(self):
        """Full MLAs on this rank whose dispatch cutoff a whole chunk can reach."""
        # The MTP predictor can be the only full indexer on the last rank.
        trace_blocks = getattr(self.model, "_trace_blocks", None)
        blocks = trace_blocks() if trace_blocks is not None else getattr(self.model, "layers", ())
        for block in blocks:
            mla = getattr(block, "mla", None) or getattr(block, "attention", None)
            mla = getattr(mla, "mla", mla)  # Kimi K3's TtK3MlaAttention wraps the ttMLA.
            cutoff = getattr(mla, "_full_layers_from", None)
            if cutoff is not None and cutoff + self.config.chunk_size <= self.config.max_seq_len:
                yield mla

    @cached_property
    def _full_layers_from(self) -> Optional[int]:
        """The first start requiring dispatch here. Other runtimes on the mesh share the planner but may have
        different cutoffs. A dispatching trace serves every full layer once any of them needs it."""
        return min((mla._full_layers_from for mla in self._dispatching_full_layers()), default=None)

    def _full_layer_gather_buffer_bounded(self) -> bool:
        """Check the actual buffer at capture time, after all layers have reserved their rows."""
        return any(
            mla._sparse_kv_gather_buffer.shape[2] < mla._sparse_kv_gather_spec["seq_len"]
            for mla in self._dispatching_full_layers()
        )

    def _replays_dispatching(self, start: Optional[int]) -> bool:
        """Use the deepest chunk's start. If only device metadata has it, dispatch whenever a prefix might be clipped."""
        if self._dispatch_captures is None or self._full_layers_from is None:
            return False
        if start is None:
            return self._full_layer_gathers_bounded
        return start >= self._full_layers_from

    def _set_full_layers_dispatch(self, on: bool) -> None:
        """Makes the traced forwards that follow dispatch every chunk in their full layers (on) or gather (off); eager
        forwards decide from the chunk start on the host."""
        get_tt_ccl(self.mesh_device).sparse_kv_dispatch_planner.full_layers_dispatch = on

    def _trace_room(self) -> int:
        """The largest contiguous free run of the trace region (bytes per device): what one more capture can take."""
        region = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.TRACE)
        return region.largest_contiguous_bytes_free_per_bank * region.num_banks

    def _dispatch_capture_possible(self, full_bytes: int) -> bool:
        """Whether a second capture, with full layers dispatching, fits beside the first (`full_bytes`: the gathering
        full forward's capture). The dispatching capture also records each full layer's plan and dispatch (measured
        about 5% more on GLM-5.3's 39-layer stages, not bounded), and a capture that does not fit is fatal, so it
        needs a quarter more than the gathering one."""
        if self._full_layers_from is None:
            return False
        # Its copies into the first capture's outputs must not follow the MTP predictor's variant region, which ends a
        # capture: the predictor runs on the last rank, which has no outputs.
        assert self.mtp_predictor is None or (
            self._trace_output is None and self._trace_indices_out is None
        ), "an MTP predictor rank with outputs cannot take the dispatching capture"
        free = self._trace_room()
        need = 1.25 * full_bytes
        if free < need and self._full_layer_gathers_bounded:
            raise RuntimeError(
                f"{free / 2**20:.1f} MB of the trace region left for the full-layer dispatch capture, less than the "
                f"{need / 2**20:.1f} MB it may take, and the sparse KV gather buffer holds no prefix past the cutoff: "
                "raise PREFILL_TRACE_REGION_SIZE"
            )
        if free < need:
            logger.warning(
                f"[trace] {free / 2**20:.1f} MB of the trace region left for the full-layer dispatch capture, less "
                f"than the {need / 2**20:.1f} MB it may take: full layers gather at every length (raise "
                "PREFILL_TRACE_REGION_SIZE)"
            )
            return False
        return True

    def _warm_dispatching(self, kv_caches: MlaKvCaches) -> None:
        """Warms the traced forwards with full layers dispatching (each real-chunk count's too, packed), before the
        gathering warm pass, whose outputs compile() ends with."""
        if self._full_layers_from is None:
            return
        self._set_full_layers_dispatch(True)
        try:
            for real in self._real_counts_with_empty_tail():
                self._forward_traced_with_empty_tail(kv_caches, real, capture=False)
            self._outputs_into_persistent(self._forward_traced(kv_caches), capture=False)
            ttnn.synchronize_device(self.mesh_device)
        finally:
            self._set_full_layers_dispatch(False)

    def _warm_in_capture_l1(self, kv_caches: MlaKvCaches) -> None:
        """Repeats compile()'s packed warm passes in the L1 the captures run in. The sockets the driver builds after
        compile() hold worker-core L1 (a first rank's H2D metadata grows with ``media_max_refs``), and sparse_sdpa's
        program depends on the free L1, so a forward warmed only in compile() can miss the program cache in its
        capture. Without the D2H service, as in compile(): these passes send no ack record."""
        d2h_service, self._trace_d2h_service = self._trace_d2h_service, None
        try:
            self._warm_dispatching(kv_caches)
            for real in self._real_counts_with_empty_tail():
                self._forward_traced_with_empty_tail(kv_caches, real, capture=False)
            warm = self._forward_traced(kv_caches)
            if warm is not None and warm is not self._send_warmup_activation:
                ttnn.deallocate(warm)
            ttnn.synchronize_device(self.mesh_device)
        finally:
            self._trace_d2h_service = d2h_service

    def _capture_into(self, controller: SubDeviceTraceController, forward):
        """Captures `forward()` into `controller`, made the model's; returns what it returns."""
        self.model.set_trace_controller(controller)
        try:
            controller.begin_capture()
            out = forward()
            controller.end_capture()
            ttnn.synchronize_device(self.mesh_device)
        except BaseException:
            # Its segments, also for a controller not yet registered where release_captures() finds it.
            for cleanup in (controller.abort_capture, controller.release):
                try:
                    cleanup()
                except BaseException:
                    logger.exception("[trace] cleaning up a failed capture")  # (re-raises the failure)
            raise
        # Allocated inside the capture: the trace owns that address.
        get_tt_ccl(self.mesh_device).set_shared_rs_input_keepalive(None)
        return out

    def _capture_dispatching(self, kv_caches: MlaKvCaches) -> int:
        """Captures the full forward with full layers dispatching into _dispatch_captures; returns its bytes. Restores
        the first capture's controller and gathering full layers after."""
        dispatching = SubDeviceTraceController(self.mesh_device)
        if self._on_layer_complete is not None:
            dispatching.set_layer_ack_callback(self._on_layer_complete)
        with self._full_layers_dispatching(dispatching):
            region_before = dispatching.trace_bytes()  # (the whole trace region in use)
            programs_before = self.mesh_device.num_program_cache_entries()
            self._capture_into(
                dispatching,
                lambda: self._outputs_into_persistent(self._forward_traced(kv_caches), capture=True),
            )
            self.dispatch_capture_new_programs = {
                self.config.forward_chunks: self.mesh_device.num_program_cache_entries() - programs_before
            }
            dispatching_bytes = dispatching.trace_bytes() - region_before
        self._dispatch_captures = (dispatching, {})
        logger.info(
            f"[trace] captured the forward with full layers dispatching (forwards from "
            f"{self._full_layers_from}); trace region in use "
            f"{self._controller.trace_bytes() / 2**20:.2f} MB"
        )
        return dispatching_bytes

    def _capture_dispatching_partials(self, kv_caches: MlaKvCaches, dispatching_bytes: int) -> None:
        """Captures, with full layers dispatching, each real-chunk count with a gathering capture while the trace region
        has room for one more (the dispatching full capture, `dispatching_bytes`, bounds each); a count without its
        capture replays the dispatching full one."""
        dispatching, partials = self._dispatch_captures
        with self._full_layers_dispatching(dispatching):
            for real in self._controllers_by_real_count:
                if self._trace_room() < dispatching_bytes:
                    break
                partials[real] = SubDeviceTraceController(self.mesh_device)
                programs_before = self.mesh_device.num_program_cache_entries()
                self._capture_into(
                    partials[real], lambda: self._forward_traced_with_empty_tail(kv_caches, real, capture=True)
                )
                self.dispatch_capture_new_programs[real] = (
                    self.mesh_device.num_program_cache_entries() - programs_before
                )
        logger.info(
            f"[trace] {len(partials) + 1} captures with full layers dispatching; trace region in use "
            f"{self._controller.trace_bytes() / 2**20:.2f} MB"
        )

    @contextlib.contextmanager
    def _full_layers_dispatching(self, controller: SubDeviceTraceController):
        """Makes `controller` the runtime's and its full layers dispatch, then restores the first capture's controller
        and gathering full layers."""
        first = self._controller
        self._controller = controller
        try:
            self._set_full_layers_dispatch(True)
            yield
        finally:
            self._set_full_layers_dispatch(False)
            self._controller = first
            self.model.set_trace_controller(first)

    def _forward_traced_packed(self, kv_caches: MlaKvCaches, active_chunks: Optional[int] = None):
        """The captured/warmed packed forward: every chunk position reads its (slot, start, end) from its own
        persistent ChunkMetadata, and the MoE its padding config from a persistent tensor. On a pipeline rank
        the input is the persistent activation (the D2D drain fills it) and a rank starting on a GLM-5.3
        "shared" layer seeds from the persistent packed indices; a non-last rank returns its output
        activation. Every running chunk position's KV pad window is zeroed in place, and with a D2H ack service
        each layer acks it from its persistent record. With ``active_chunks`` the empty tail does neither.

        MTP: each chunk's union is rebuilt from the persistent ids per replay; the ids themselves travel as separate
        D2D segments (see :meth:`_mtp_id_buffers`)."""
        cfg = self.config
        model_input, unions = self._trace_input, None
        if cfg.mtp_levels:
            first = cfg.is_first_rank
            unions, model_input, _ = self._mtp_prepare_packed_input(
                self._trace_input,
                self._trace_mtp_tokens if first else None,
                () if first else (self._trace_mtp_chunk_ids, self._trace_mtp_tokens),
                owned=False,
            )
        if cfg.dflash_enabled:
            self.drafter.reset()
            if self._trace_partial_in is not None:
                self.drafter.import_partial(self._trace_partial_in, owned=False)
        out = self.model.forward_packed(
            model_input,
            kv_caches.kvpe,
            None,
            index_kv_cache=kv_caches.index,
            metadata=self._packed_metadata,
            padding_config=self._packed_padding,
            seed_indexer_indices=self._trace_indices_in,
            zero_pad=True,
            d2h_service=self._trace_d2h_service,
            ack_records=self._packed_ack_records if self._trace_d2h_service is not None else None,
            **(dict(on_layer_hidden=self._on_layer_hidden) if cfg.dflash_enabled else {}),
            **({} if active_chunks is None else dict(active_chunks=active_chunks)),
            # Only MTP models' forward_packed takes the MTP kwargs (Kimi-K3's doesn't).
            **(
                dict(
                    mtp_unions=unions if self.mtp_predictor is not None else None,
                    mtp_geometries=self._packed_mtp_geometries if self.mtp_predictor is not None else None,
                    input_is_embedded=cfg.is_first_rank,
                )
                if cfg.mtp_levels
                else {}
            ),
        )
        if cfg.dflash_enabled:
            if cfg.is_last_rank:
                self.drafter.forward_packed(
                    self._dflash_latent_cache,
                    self._packed_metadata,
                    active_chunks=active_chunks,
                    d2h_service=self._trace_d2h_service,
                    ack_records=self._packed_ack_records,
                )
                return None
            self._trace_partial_out = self.drafter.export_partial(in_place=True)
        if not cfg.mtp_levels:
            return out
        if model_input is not self._trace_input:
            ttnn.deallocate(model_input)
        for union in unions or ():
            union.deallocate()
        return None if cfg.is_last_rank else out

    def _ack_record_words(self, chunk) -> torch.Tensor:
        """A chunk position's ack record; an empty position names no chunk: (INVALID_SLOT, 0, 0)."""
        words = (INVALID_SLOT, 0, 0) if chunk.is_empty else (chunk.slot_id, chunk.actual_start, chunk.actual_end)
        return torch.tensor(words, dtype=torch.int64).reshape(1, 1, 1, 3)

    def _ensure_packed_ack_records(self) -> None:
        """Allocate the per-position D2H ack records once. Before any capture: a buffer allocated after one can
        land on the trace's freed intermediates."""
        if self._packed_ack_records is None:
            self._packed_ack_records = [
                self._meta_words_dev((INVALID_SLOT, 0, 0)) for _ in range(self.config.forward_chunks)
            ]

    def _write_packed_ack_records(self, chunks: list) -> None:
        """Refresh each position's 12 B ack record from host, in CQ order ahead of the acks that read it. An empty
        position's record names no chunk (slot INVALID_SLOT), for a traced capture that still runs and acks it (MTP
        levels, the full-capture fallback); the LayerAckService skips those records."""
        for record, chunk in zip(self._packed_ack_records, chunks):
            host = ttnn.from_torch(
                self._ack_record_words(chunk),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            ttnn.copy_host_to_device_tensor(host, record)

    def _packed_ack_count(self) -> int:
        """D2H ack records a packed forward sends per non-empty chunk on this rank (layer_ack_layers)."""
        return self.layer_ack_layers(0, self.config.num_layers)[1]

    def _packed_padding_rows(self, rows: tuple) -> torch.Tensor:
        return torch.tensor([[r, 0] for r in rows], dtype=torch.int32)

    def _write_sp_sharded(self, host: torch.Tensor, dtype, layout, dst: ttnn.Tensor) -> None:
        """Copy ``host`` (SP chips stacked on dim 0) into the persistent ``dst`` in place, sharded over the SP axis."""
        src = ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, dims=mesh_shard_dims(0, self.config.sp_axis), mesh_shape=self.mesh_device.shape
            ),
        )
        # copy_host_to_device_tensor replaces the destination's declared topology; keep the original.
        topology = dst.tensor_topology()
        ttnn.copy_host_to_device_tensor(src, dst)
        dst.update_tensor_topology(topology)

    def _write_packed_padding(self, chunks: list) -> None:
        """Refresh the persistent PackedPadding in place for ``chunks``: the padding config (one leading real-row count
        per SP chip, right padding) and the per-row real mask, which the traced forward always applies so it also
        masks a partial chunk's pad rows ahead of a non-empty chunk."""
        cfg = self.config
        chunk_local = cfg.chunk_size // cfg.sp_factor
        padding = self._packed_padding
        if not isinstance(padding, PackedPadding):  # (the MoE block's: the forward's metadata words, MoEBlockPacking)
            # (the warm pass stages only empty chunks, which have no words: every row real, as PackedPadding starts)
            real = chunks if any(not c.is_empty for c in chunks) else [PrefillChunk(0, 0, cfg.chunk_size)] * len(chunks)
            words = forward_metadata_words(real, cfg.forward_chunks)
            host = ttnn.from_torch(
                torch.tensor([w & 0xFFFFFFFF for w in words], dtype=torch.int64).reshape(1, 1, 1, -1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            ttnn.copy_host_to_device_tensor(host, padding.forward_metadata)
            return
        self._write_sp_sharded(
            self._packed_padding_rows(packed_real_rows(chunks, cfg.sp_factor, chunk_local)),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            padding.config,
        )
        padding.row_mask = packed_real_row_mask(chunks, cfg.sp_factor, chunk_local)
        if padding.real_rows is not None:  # built by the warm pass's first MoE layer; None on a model without MoE
            k = padding.real_rows.shape[-1]
            host = real_row_mask_host(padding.row_mask, k)
            self._write_sp_sharded(host, ttnn.uint16, ttnn.TILE_LAYOUT, padding.real_rows)

    def _stage_dflash_partial(self, dflash_partial):
        assert (
            dflash_partial is not None
        ), "DFlash separate-segment handoff is on but dflash_partial did not arrive with this chunk"
        if self._extras_are_caller_filled:
            assert _same_buffer(
                dflash_partial, self._trace_partial_in
            ), "claimed DFlash partial must be the persistent buffer the drain writes"
        else:
            ttnn.copy(dflash_partial, self._trace_partial_in)
            ttnn.deallocate(dflash_partial)

    def _stage_packed(
        self,
        input_tensor: ttnn.Tensor,
        chunks: list,
        metadata_msg: Optional[ttnn.Tensor] = None,
        indexer_indices: Optional[ttnn.Tensor] = None,
        mtp_tokens: Optional[ttnn.Tensor] = None,
        provided_levels=None,
        mtp_id_segments: tuple = (),
        dflash_partial: Optional[ttnn.Tensor] = None,
    ) -> Optional[str]:
        """Copy one packed forward's input, per-chunk metadata and MoE padding config into the captured
        buffers. An empty position's metadata names a full chunk in the scratch slot, which only a pass running
        that position uses (the warm passes and captures, the MTP layer); the padding config masks its rows.

        The input is skipped when the caller fills the persistent buffer itself (claim_persistent_input), and
        likewise the first rank's MTP lookahead blocks (claim_persistent_overhang) and a downstream rank's MTP id
        segments (claim_persistent_extras). ``metadata_msg`` (the forward's
        socket record) is kept at a fixed address for the D2D send that forwards it (trace_metadata_msg), and
        ``indexer_indices`` (packed) land in the persistent seed.

        MTP, last rank: writes each position's level geometry and returns the replay variant ("generate" if any
        chunk generates a level, else "provided"; None without MTP)."""
        cfg = self.config
        if not (self._input_is_caller_filled and _same_buffer(input_tensor, self._trace_input)):
            ttnn.copy(input_tensor, self._trace_input)
            ttnn.deallocate(input_tensor)
        if cfg.dflash_enabled and not cfg.is_first_rank:
            self._stage_dflash_partial(dflash_partial)
        if cfg.mtp_levels and cfg.is_first_rank:
            if not (self._mtp_is_caller_filled and _same_buffer(mtp_tokens, self._trace_mtp_tokens)):
                assert mtp_tokens is not None, "MTP is on but no lookahead blocks arrived with this forward"
                ttnn.copy(mtp_tokens, self._trace_mtp_tokens)
                ttnn.deallocate(mtp_tokens)
        elif cfg.mtp_levels:
            assert len(mtp_id_segments) == 2, "MTP is on but the id segments did not arrive with this forward"
            # The drain fills claimed segments (claim_persistent_extras) in place: the persistent buffers themselves.
            for src, dst in zip(mtp_id_segments, (self._trace_mtp_chunk_ids, self._trace_mtp_tokens)):
                if not (self._extras_are_caller_filled and _same_buffer(src, dst)):
                    ttnn.copy(src, dst)
                    ttnn.deallocate(src)
        if metadata_msg is not None and metadata_msg is not self._trace_metadata_msg:
            ttnn.copy(metadata_msg, self._trace_metadata_msg)
        # A claimed top-k (claim_persistent_extras) is the persistent seed itself, which the drain filled.
        if indexer_indices is not None and not (
            self._extras_are_caller_filled and _same_buffer(indexer_indices, self._trace_indices_in)
        ):
            ttnn.copy(indexer_indices, self._trace_indices_in)
            ttnn.deallocate(indexer_indices)
        scratch = (cfg.num_users, 0, cfg.chunk_size)
        for meta, c in zip(self._packed_metadata, chunks):
            write_chunk_metadata(
                meta,
                scratch if c.is_empty else (c.slot_id, c.actual_start, c.actual_end),
                hf_config=self.hf_config,
                mesh_device=self.mesh_device,
                chunk_size_global=cfg.chunk_size,
                sp_axis=cfg.sp_axis,
            )
        self._write_packed_padding(chunks)
        if self._packed_mtp_geometries is None:
            return None
        k = cfg.mtp_levels
        levels = [0] * len(chunks) if provided_levels is None else [int(p) for p in provided_levels]
        assert len(levels) == len(chunks), f"{len(levels)} provided-levels counts for {len(chunks)} chunks"
        levels = [k if c.is_empty else p for c, p in zip(chunks, levels)]
        generate = any(p < k for p in levels)
        for geometry, c, p in zip(self._packed_mtp_geometries, chunks, levels):
            start, end = (0, cfg.chunk_size) if c.is_empty else (c.actual_start, c.actual_end)
            geometry.write(start, end, p, full=generate)
        return "generate" if generate else "provided"

    def _packed_padding_tensors(self, rows_per_chip: int) -> PackedPadding:
        """TtMoe's persistent PackedPadding. Every row real until the first _stage_packed; the first MoE layer of the
        warm pass builds the mask's device tensor (real_rows) from row_mask; _write_packed_padding refreshes both in
        place from then on."""
        cfg = self.config
        return PackedPadding(
            config=ttnn.from_torch(
                self._packed_padding_rows((rows_per_chip,) * cfg.sp_factor),
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh_device, dims=mesh_shard_dims(0, self.config.sp_axis), mesh_shape=self.mesh_device.shape
                ),
            ),
            row_mask=((1,) * rows_per_chip,) * cfg.sp_factor,
        )

    def _prepare_trace_packed(self, kv_caches: MlaKvCaches) -> None:
        """Packed counterpart of _prepare_trace: persistent token input, one ChunkMetadata per chunk position,
        the persistent MoE padding config and the controller; then a warm pass with every position in the
        scratch slot, and one per real-chunk count with its own capture. capture_trace() records the captures later.

        MTP: the first rank's persistent lookahead blocks, a downstream rank's persistent id segments, and on the
        last rank one MTPTraceGeometry per chunk position."""
        cfg = self.config
        chunk, n = cfg.chunk_size, cfg.forward_chunks
        rope_setup = getattr(self.model, "rope_setup", None)
        assert (
            rope_setup is None or rope_setup.make_llama4_scale_buffer(chunk) is None
        ), "a traced packed forward has no per-chunk llama4 query scale yet"
        empty = PrefillChunk(slot_id=0, actual_start=0, actual_end=0)
        self._trace_input = self._packed_warm_input([empty] * n)
        if cfg.dflash_enabled and (not cfg.is_first_rank or self._needs_zero_dflash_partial()):
            self._trace_partial_in = self._make_partial_placeholder()
        self._trace_indices_in = self.make_placeholder_indices() if self.receives_indexer_indices else None
        self._input_is_caller_filled = False
        self._packed_input_is_caller_filled = False
        self._mtp_is_caller_filled = False
        warm_blocks = [torch.zeros(cfg.sp_factor, self._num_mtp_tokens(), dtype=torch.int64)] * n
        mtp_first = bool(cfg.mtp_levels) and cfg.is_first_rank
        if mtp_first:
            self._trace_mtp_tokens = self.make_forward_mtp_tokens(warm_blocks)
        elif cfg.mtp_levels:
            self._trace_mtp_chunk_ids, self._trace_mtp_tokens = self._mtp_zero_packed_ids()
        if self.mtp_predictor is not None:
            self._packed_mtp_geometries = [
                MTPTraceGeometry(
                    self.mesh_device,
                    sp_factor=cfg.sp_factor,
                    chunk_size=chunk,
                    mesh_shape=cfg.mesh_shape,
                    sp_axis=cfg.sp_axis,
                    num_mtp_tokens=self._num_mtp_tokens(),
                    num_levels=cfg.mtp_levels,
                )
                for _ in range(n)
            ]
        # The forward's socket record (PrefillBatchMetadata), kept for the traced D2D send to forward. A downstream
        # MTP rank's record also carries one provided-levels word per chunk, which it forwards.
        level_words = n if cfg.mtp_levels and not cfg.is_first_rank else 0
        words = (0,) * (metadata_size_bytes(n) // 4 + level_words)
        self._trace_metadata_msg = self._meta_words_dev(words)
        self._ensure_packed_ack_records()
        self._packed_metadata = [
            ChunkMetadata(self._meta1_dev(cfg.num_users), self._meta1_dev(0), self._meta1_dev(chunk)) for _ in range(n)
        ]
        rows_per_chip = n * chunk // cfg.sp_factor
        if getattr(self.model, "moe_is_block", False):
            # The MoE block reads the forward's metadata words itself (MoEBlockPacking): a persistent record of its own
            # (not the socket record a pipeline rank forwards), which _write_packed_padding fills for every replay.
            from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockPacking

            moe_words = self._meta_words_dev((0,) * (metadata_size_bytes(n) // 4))
            self._packed_padding = MoEBlockPacking(forward_metadata=moe_words)
        else:
            self._packed_padding = self._packed_padding_tensors(rows_per_chip)
        controller = SubDeviceTraceController(self.mesh_device)
        self.model.set_trace_controller(controller)
        self._controller = controller
        # Warm the staging copies too: a program compiled after the capture can land on trace memory.
        warm_md = self._meta_words_dev(words)
        self._stage_packed(
            self._packed_warm_input([empty] * n),
            [empty] * n,
            metadata_msg=warm_md,
            dflash_partial=self._make_partial_placeholder() if cfg.dflash_enabled and not cfg.is_first_rank else None,
            indexer_indices=self.make_placeholder_indices() if self.receives_indexer_indices else None,
            mtp_tokens=self.make_forward_mtp_tokens(warm_blocks) if mtp_first else None,
            mtp_id_segments=self._mtp_zero_packed_ids() if cfg.mtp_levels and not mtp_first else (),
        )
        ttnn.deallocate(warm_md)
        self._write_packed_ack_records([empty] * n)
        # Warm the forward of every real-chunk count with its own capture too (a capture cannot absorb a program-cache
        # miss, and a program compiled after a capture can land on trace memory). Before the full warm pass, so
        # compile() ends with that pass's output and packed top-k, which the runner's send warm-up reads.
        self._warm_dispatching(kv_caches)
        for real in self._real_counts_with_empty_tail():
            self._forward_traced_with_empty_tail(kv_caches, real, capture=False)
        # Keep a non-last rank's output: send_warmup_inputs needs its spec.
        self._send_warmup_activation = self._forward_traced(kv_caches)
        ttnn.synchronize_device(self.mesh_device)

    def _forward_traced(self, kv_caches: MlaKvCaches):
        """The captured/warmed metadata forward: per-chunk scalars come from the persistent metadata
        tensor on-device (actual_start/actual_end = None host-side). Writes user slot metadata[0].
        Returns the forward output — a hidden-state activation on a non-last rank (forwarded downstream
        over D2D), or None on the last/single rank (the KV cache is the output).

        index_kv_cache is threaded for the sparse/DSA path exactly as the eager prefill_chunk does;
        omitting it would replay the indexer against no cache. This warm pass is also what memoizes
        tt_ccl.get_indexer_ring_k_buffer, whose first call does a host ttnn.from_torch — a hard TT_FATAL
        if it were to land inside begin_capture().

        MTP: the first and last ranks rebuild the union from the persistent ids on every replay; the ids
        themselves travel as separate D2D segments (see :meth:`_mtp_id_buffers`). DFlash: the drafter
        runs in the same capture; a non-last rank returns the packed [hidden | partial]."""
        if self.config.forward_chunks > 1:
            return self._forward_traced_packed(kv_caches)
        dflash = self.config.dflash_enabled
        if dflash:
            self.drafter.reset()
            if self._trace_partial_in is not None:
                self.drafter.import_partial(self._trace_partial_in, owned=False)
        model_input = self._trace_input
        union = None
        mtp = bool(self.config.mtp_levels)
        if mtp and (self.config.is_first_rank or self.config.is_last_rank):
            chunk_ids, mtp_ids = self._mtp_id_buffers()
            union = MTPUnionEmbedding.from_ids(
                chunk_ids, mtp_ids, self.model.mtp_embed_ids, num_levels=self.config.mtp_levels
            )
            if self.config.is_first_rank:
                model_input = union.trunk
        metadata = self._trace_metadata
        if self._ssmax_table is not None:
            # Gather once inside the capture, using the same start as RoPE and the KV writer.
            metadata = metadata._replace(llama4_scale=self._ssmax_table.for_chunk(metadata.actual_start))
        out = self.model.forward(
            model_input,
            kv_caches.kvpe,  # unwrap the engine-owned container to the primary MLA cache (mirrors prefill_chunk)
            index_kv_cache=kv_caches.index,
            # FULL chunk on purpose: downstream (TtMoe.forward) uses actual_isl only as the
            # padding-config GUARD on this path — a static capture-time "padding awareness is ON" —
            # while the real per-chunk bound is read on-device from `metadata` (actual_start/
            # actual_end). Passing the true partial ISL here would bake one chunk's value into the
            # capture; passing None would capture a program with no padding-aware path at all.
            actual_isl=self.config.chunk_size,
            on_layer_complete=self._on_layer_complete,
            d2h_service=self._trace_d2h_service,
            metadata_msg=self._trace_metadata_msg,
            actual_start=None,
            actual_end=None,
            cache_user_id=0,
            metadata=metadata,
            **self._seed_kwargs(self._trace_indices_in),
            on_layer_hidden=self._on_layer_hidden,
            mtp_union=union if self.mtp_predictor is not None else None,
            mtp_geometry=self._trace_mtp_geometry,
            input_is_embedded=union is not None and self.config.is_first_rank,
        )
        if mtp:
            if union is not None:
                union.deallocate()
            return None if self.config.is_last_rank else out
        if not dflash:
            return out
        if self.config.is_last_rank:
            self.drafter.forward(
                *self._dflash_caches(),
                d2h_service=self._trace_d2h_service,
                metadata_msg=self._trace_metadata_msg,
                on_layer_complete=self._on_layer_complete,
                layer_ack_base=self.config.first_layer_idx + self.config.num_layers,
                metadata=self._trace_metadata,
                trace_controller=self._controller,
            )
            return None
        if self.dflash_partial_separate_segment:
            self._trace_partial_out = self.drafter.export_partial(in_place=True)
            return out
        return self._pack_activation(out, self.drafter.export_partial())

    def _prepare_llama4_scale_offsets(self, chunk: int) -> None:
        """Pre-build one query-scale device buffer per chunk offset (#55126). Mistral Small 4 only.

        A capture cannot build the scale per chunk: refresh_llama4_scale makes a ~50 MB host tensor
        and the offset advances every chunk, so the memo never hits. Offsets are deterministic
        (k * chunk_size), so build them all here and device-to-device copy the right one in per chunk.

        One shared set for all layers, but linear in max_seq_len. Each offset is [1, 1, chunk_local,
        q_lora_rank] bf16 (the scale is applied to the TP-replicated q_a latent), so the cost is the same
        at any TP: 1.31 MB/device/offset at the production chunk over 8 SP, 25 MiB/device at 102,400.
        """
        self._llama4_scale_by_offset = {}
        if self._trace_metadata.llama4_scale is None:
            return
        # Fail here rather than mid-run on prefill_chunk's off-grid raise.
        assert self.config.max_seq_len % chunk == 0, (
            f"max_seq_len ({self.config.max_seq_len}) must be a multiple of chunk_size ({chunk}): the "
            f"traced llama4 query scale is pre-built per k * chunk_size offset, so a partial trailing "
            f"chunk has no buffer"
        )
        n_offsets = self.config.max_seq_len // chunk
        t0 = time.perf_counter()
        for k in range(n_offsets):
            offset = k * chunk
            self._llama4_scale_by_offset[offset] = self.model.rope_setup.make_llama4_scale_buffer(chunk, offset)
        ttnn.synchronize_device(self.mesh_device)
        # From the allocator's geometry helper: a sharded mesh tensor's shape may be global or
        # per-device.
        heads_local, width, _ = _llama4_scale_geometry(self.hf_config, self.mesh_device, self.config.sp_axis)
        chunk_local = chunk // self.config.mesh_shape[self.config.sp_axis]
        per_dev_bytes = heads_local * chunk_local * width * 2
        logger.info(
            f"[trace] pre-built {n_offsets} llama4 query-scale buffers "
            f"(offsets 0..{(n_offsets - 1) * chunk} step {chunk}, "
            f"{n_offsets * per_dev_bytes / 1e6:.1f} MB/device) in "
            f"{(time.perf_counter() - t0) * 1000.0:.0f} ms"
        )

    def _prepare_trace_inputs(self) -> None:
        """Allocate persistent token or activation buffers and any incoming DFlash partial."""
        receives_partial = self.config.dflash_enabled and not self.config.is_first_rank
        if receives_partial:
            self._trace_packed_input = (
                None if self.dflash_partial_separate_segment else self.make_placeholder_activation(dflash_packed=True)
            )
            self._trace_input = self.make_placeholder_activation(dflash_packed=False)
        else:
            self._trace_packed_input = None
            self._trace_input = self.make_chunk_input([0] * self.config.chunk_size)
        if receives_partial or (self.config.dflash_enabled and self._needs_zero_dflash_partial()):
            # On the first stage no D2D receive overwrites this zero between replays.
            self._trace_partial_in = self._make_partial_placeholder()

    def _prepare_trace(self, kv_caches: MlaKvCaches) -> None:
        """Set up the persistent input + per-element metadata buffers and the controller, then warm-compile
        the metadata-variant programs (a full forward). Does NOT begin/end the capture — the driver calls
        capture_trace() later, once any ack/completion callback is registered. Called once from compile()."""
        chunk = self.config.chunk_size
        self._prepare_trace_inputs()
        if self.config.mtp_levels:
            if self.config.is_first_rank:
                self._trace_mtp_tokens = self.make_mtp_tokens_input([0] * (chunk + self._num_mtp_tokens()))
            else:
                self._trace_mtp_chunk_ids, self._trace_mtp_tokens = self._mtp_zero_ids()
        if self.mtp_predictor is not None:
            self._trace_mtp_geometry = MTPTraceGeometry(
                self.mesh_device,
                sp_factor=self.config.sp_factor,
                chunk_size=chunk,
                mesh_shape=self.config.mesh_shape,
                sp_axis=self.config.sp_axis,
                num_mtp_tokens=self._num_mtp_tokens(),
                num_levels=self.config.mtp_levels,
            )
        self._trace_indices_in = self.make_placeholder_indices() if self.receives_indexer_indices else None
        self._input_is_caller_filled = False
        self._packed_input_is_caller_filled = False
        self._mtp_is_caller_filled = False
        self._extras_are_caller_filled = False
        # Per-element metadata: (slot_id, actual_start, actual_end), seeded for chunk 0.
        # Small 4 stages a precomputed query-scale buffer before each replay. Large 4 reads its
        # position table inside the capture, so the persistent inputs are just the three scalars.
        rope_setup = getattr(self.model, "rope_setup", None)
        scale = None
        if has_ssmax(self.hf_config):
            self._ssmax_table = SSMaxPositionTable(
                self.mesh_device, self.config.sp_axis, chunk, self.config.max_seq_len
            )
        elif rope_setup is not None:
            scale = rope_setup.make_llama4_scale_buffer(chunk)
        self._trace_metadata = ChunkMetadata(self._meta1_dev(0), self._meta1_dev(0), self._meta1_dev(chunk), scale)
        self._prepare_llama4_scale_offsets(chunk)
        # Same three words packed, for the D2H ack record. Allocated whether or not the ack is wired:
        # set_d2h_ack_service() runs after compile(), and the capture needs an address that predates it.
        # A downstream MTP rank receives a fourth word (provided_levels) and forwards it, so its
        # record is as wide as the D2D message it is copied from.
        words = (0, 0, chunk, 0) if self.config.mtp_levels and not self.config.is_first_rank else (0, 0, chunk)
        self._trace_metadata_msg = self._meta_words_dev(words)

        controller = SubDeviceTraceController(self.mesh_device)
        self.model.set_trace_controller(controller)
        self._controller = controller

        # Warm the staging ops too: a program compiled after the capture can land on trace memory.
        warm_mtp_tokens = None
        warm_mtp_id_segments = ()
        if self.config.mtp_levels:
            if self.config.is_first_rank:
                warm_mtp_tokens = self.make_mtp_tokens_input([0] * (chunk + self._num_mtp_tokens()))
            else:
                warm_mtp_id_segments = self._mtp_zero_ids()
        warm_metadata_msg = self._warm_metadata_msg(words)
        warm_dflash_partial = (
            self._make_partial_placeholder()
            if self.dflash_partial_separate_segment and not self.config.is_first_rank
            else None
        )
        # Chunk 0's: the warm forward then reads offset 0's real query-scale terms.
        self._stage_chunk(
            self.make_chunk_input([0] * chunk),
            warm_metadata_msg,
            warm_mtp_tokens,
            warm_mtp_id_segments,
            self.make_placeholder_indices() if self.receives_indexer_indices else None,
            actual_start=0,
            dflash_partial=warm_dflash_partial,
        )
        ttnn.deallocate(warm_metadata_msg)
        self._warm_dispatching(kv_caches)
        # Keep the output: send_warmup_inputs needs its spec.
        self._send_warmup_activation = self._forward_traced(kv_caches)
        ttnn.synchronize_device(self.mesh_device)

    def _layer_complete_cb(self, slot_id, actual_start, actual_end):
        """Fresh per-call closure so the synchronously fired sink reads no shared state; this model fires per layer."""
        if self._layer_completion_sink is None:
            return self._on_layer_complete
        sink = self._layer_completion_sink

        def on_layer_complete(layer_idx: int) -> None:
            sink.layers_completed(layer_idx, layer_idx + 1, slot_id, actual_start, actual_end)

        return on_layer_complete

    def prefill_forward(
        self,
        input_tensor: ttnn.Tensor,
        kv_caches: MlaKvCaches,
        chunks: list,
        request_id: int = 0,
        d2h_service=None,
        *,
        metadata_msg: Optional[ttnn.Tensor] = None,
        indexer_indices: Optional[ttnn.Tensor] = None,
        mtp_tokens: Optional[ttnn.Tensor] = None,
        provided_levels=None,
        mtp_id_segments: tuple = (),
        dflash_partial: Optional[ttnn.Tensor] = None,
    ) -> Optional[ttnn.Tensor]:
        """Prefill ONE packed forward of ``forward_chunks`` ``chunks`` (PrefillChunk) into the engine-owned
        ``kv_caches``. Each layer runs attention once per non-empty chunk against its slot_id at its
        actual_start, then ffn_norm + MoE once over every chunk's rows (TtPrefillTransformer.forward_packed).

        Chunk rules are MiniMax-M3's (validate_chunks): a slot's chunks are one run of consecutive chunks,
        only the run's last may be partial, empties only at the tail.

        Pipeline ranks: the first rank takes the forward's tokens, every other rank the upstream rank's packed
        activation (every chunk's rows back to back per SP chip, make_placeholder_activation's shape). A
        non-last rank returns its own packed activation for the runner to send on; the last rank returns None.
        GLM-5.3's indexer indices cross a boundary packed (indexer_indices_shape(), chunk-major): a rank that
        starts on a "shared" layer takes ``indexer_indices``, a rank whose successor does leaves them in
        outbound_indexer_indices.

        Layer completions, one per non-empty chunk per KV-writing layer of this rank, each naming its chunk's
        (slot, start, end):
          * D2H (``d2h_service``, eager; or set_d2h_ack_service() when traced): layer by layer, each chunk's
            record in pack order after its KV write and pad-zero, on the same CQ (the LayerAckService takes
            open_chunks = forward_chunks). An empty position a traced capture still runs sends
            (INVALID_SLOT, 0, 0), which it skips.
          * Host sink (set_layer_completion_sink): per (layer, chunk) as each chunk's KV lands; eager only
            (a traced packed forward refuses it).

        Args:
            input_tensor: the forward's tokens (first rank: make_forward_input or the H2D socket) or the
                upstream activation (other ranks). Deallocated here unless it is the claimed persistent input.
            kv_caches: the engine-owned MlaKvCaches.
            chunks: the forward's PrefillChunk list, in pack order.
            request_id: the runner's forward index, part of the call contract; unused here.
            d2h_service: the eager D2H layer-ack service, or (traced) the one registered by
                set_d2h_ack_service(). Acks are built from ``chunks``, so metadata_msg is not needed for them.
            metadata_msg: the forward's raw socket metadata (PrefillBatchMetadata). Traced: copied to the
                persistent trace_metadata_msg the D2D send forwards. Eager: unused.
            indexer_indices: the upstream rank's packed GLM-5.3 indices, exactly when receives_indexer_indices.
                Deallocated here.
            mtp_tokens: with MTP, the first rank's lookahead ids, one num_mtp_tokens block per chunk
                (make_forward_mtp_tokens or the H2D row's tail). Deallocated here.
            provided_levels: with MTP, per chunk, how many leading levels have their lookahead token
                (chunk_provided_levels). None means 0 for every chunk.
            dflash_partial: the upstream packed FC projection on a non-first DFlash rank. A non-final rank
                returns the accumulated partial as a separate segment after the activation.
            mtp_id_segments: with MTP, a non-first rank's ``(chunk ids, lookahead ids)`` for every chunk, received as
                D2D segments with the activation. A non-last rank returns ``[activation, *id segments]``.

        MTP runs on the last rank, packed like a trunk layer; each chunk's D2H acks cover its MTP layers too.
        """
        cfg = self.config
        assert self.model_built, "build the model before prefill_forward()"
        assert (indexer_indices is not None) == self.receives_indexer_indices, (
            f"indexer_indices must be passed exactly when this rank starts on a shared indexer layer "
            f"(receives_indexer_indices={self.receives_indexer_indices})"
        )
        validate_chunks(
            chunks,
            chunk_size=cfg.chunk_size,
            forward_chunks=cfg.forward_chunks,
            num_users=cfg.num_users,
            max_seq_len=cfg.max_seq_len,
        )
        if cfg.use_trace:
            assert self._trace_captured, "use_trace: capture_trace() must run before the first prefill_forward()"
            assert (
                d2h_service is None or d2h_service is self._trace_d2h_service
            ), "use_trace: pass the D2H layer-ack service to set_d2h_ack_service() before capture_trace()"
            if self._trace_d2h_service is not None:
                # Refresh the records ahead of the replay so the copies are not queued behind it.
                self._write_packed_ack_records(chunks)
            if not cfg.mtp_levels:
                assert mtp_tokens is None, "mtp_tokens passed but this runtime runs no MTP"
            mtp_variant = self._stage_packed(
                input_tensor,
                chunks,
                metadata_msg=metadata_msg,
                indexer_indices=indexer_indices,
                mtp_tokens=mtp_tokens if cfg.is_first_rank else None,
                provided_levels=provided_levels,
                mtp_id_segments=mtp_id_segments,
                dflash_partial=dflash_partial,
            )
            # The capture for this forward's real-chunk count (validate_chunks: empties only at the tail).
            n_real = sum(not c.is_empty for c in chunks)
            start = max(c.actual_start for c in chunks if not c.is_empty)
            controller, by_real_count = (
                self._dispatch_captures
                if self._replays_dispatching(start)
                else (self._controller, self._controllers_by_real_count)
            )
            by_real_count.get(n_real, controller).replay(variant=mtp_variant)
            if cfg.is_last_rank:
                return None
            return self.trace_send_segments if cfg.mtp_levels or cfg.dflash_enabled else self._trace_output
        sink = self._layer_completion_sink
        assert (
            d2h_service is None or sink is None
        ), "d2h_service and the host completion sink are mutually exclusive ack transports"
        on_layer_complete = (
            None
            if sink is None
            else (
                lambda layer_idx, c: sink.layers_completed(
                    layer_idx, layer_idx + 1, c.slot_id, c.actual_start, c.actual_end
                )
            )
        )
        model_input, mtp_unions, mtp_ids_fwd, levels = input_tensor, None, None, 0
        if cfg.mtp_levels:
            mtp_unions, model_input, mtp_ids_fwd = self._mtp_prepare_packed_input(
                input_tensor, mtp_tokens, mtp_id_segments
            )
            levels = [0] * cfg.forward_chunks if provided_levels is None else [int(p) for p in provided_levels]
            assert (
                len(levels) == cfg.forward_chunks
            ), f"{len(levels)} provided-levels counts for {cfg.forward_chunks} chunks"
        else:
            assert mtp_tokens is None, "mtp_tokens passed but this runtime runs no MTP"
        if d2h_service is not None:
            self._ensure_packed_ack_records()
            self._write_packed_ack_records(chunks)
        out = self.model.forward(
            model_input,
            kv_caches.kvpe,
            actual_isl=cfg.chunk_size,
            chunks=chunks,
            index_kv_cache=kv_caches.index,
            on_layer_complete=on_layer_complete,
            d2h_service=d2h_service,
            ack_records=self._packed_ack_records if d2h_service is not None else None,
            **self._seed_kwargs(indexer_indices),
            mtp_unions=mtp_unions if self.mtp_predictor is not None else None,
            provided_levels=levels,
            # With MTP the first rank's input is the unions' trunks, already embedded.
            input_is_embedded=bool(cfg.mtp_levels) and cfg.is_first_rank,
        )
        ttnn.deallocate(model_input)
        if mtp_unions is not None:
            for union in mtp_unions:
                union.deallocate()
        if indexer_indices is not None and indexer_indices is not getattr(self.model, "last_indexer_indices", None):
            ttnn.deallocate(indexer_indices)
        if cfg.is_last_rank:
            return None
        return [out, *mtp_ids_fwd] if mtp_ids_fwd is not None else out

    def prefill_chunk(
        self,
        input_tensor: ttnn.Tensor,
        kv_caches: MlaKvCaches,
        slot_id: Optional[int],
        actual_start: Optional[int],
        actual_end: Optional[int],
        request_id: int = 0,
        d2h_service=None,
        metadata_msg: Optional[ttnn.Tensor] = None,
        mtp_tokens: Optional[ttnn.Tensor] = None,
        on_mtp_complete=None,
        provided_levels: int = 0,
        indexer_indices: Optional[ttnn.Tensor] = None,
        mtp_id_segments: tuple = (),
        dflash_partial: Optional[ttnn.Tensor] = None,
    ) -> Union[None, ttnn.Tensor, list]:
        """Prefill ONE chunk into user `slot_id`'s slice of the engine-owned `kv_caches`.

        On the last rank (and single-rank) this returns None — the populated cache is
        the output (read by the decode stage / migration consumer). On a non-last
        pipeline rank it returns this rank's output hidden-state activation, which the
        driver hands to the next rank (today via a placeholder; via a D2D-socket
        publish op once that lands).

        [actual_start, actual_end) is the absolute KV-position range of this chunk's real (non-pad)
        tokens: actual_start is the cache write offset (cumulative valid KV before this chunk) and
        actual_end - actual_start is the real-token count in the chunk (the tail of the last chunk
        may be pad, so actual_end < actual_start + chunk_size). actual_end is the migration pad-zero
        boundary, passed straight through to MLA. The caller drives chunked prefill by
        calling this once per chunk, in order; a chunk's KV must be populated before the next reads
        it. If d2h_service + metadata_msg are passed, the model sends one per-layer ack completion signal back
        to host (via the outbound_socket_service_sync device op) once each layer's KV cache is populated.
        Alternatively, if a host-side per-layer callback is registered (via set_layer_completion_sink),
        the model fires that once per layer instead.

        Always returns None on the last rank: the populated KV cache is the output (decode owns the
        token sampling). When `kv_only_last_layer` is set on the config the last layer's compute is stripped
        down to the KV cache fill, which migration consumes.

        Args:
            input_tensor: on the first rank, one chunk's tokens as an SP-sharded uint32 ROW_MAJOR DRAM
                tensor (prepare_prefill_input_tensor, block-cyclic, chip-major); on a non-first rank,
                the upstream hidden-state activation. Deallocated here.
            kv_caches: the engine-owned KV cache (from the adapter's allocate_kv_cache): ``.kvpe`` is the
                primary cache this chunk's KV is written into; ``.index`` is the sparse/DSA indexer cache
                (None for dense). The same object is passed on every call; the runtime holds none of it.
            slot_id: cache user slot to fill, in [0, num_users). None on the traced path (read on-device
                from metadata_msg instead — see below).
            actual_start: absolute KV pos of the chunk's first real token (the cache write offset). None
                on the traced path.
            actual_end: absolute KV pos past the chunk's last real token. None on the traced path.
            request_id: the engine's chunk counter, part of the runner's call contract; unused here.
            d2h_service: optional service used to send a layer-ack completion signal back to host once
                each layer's KV cache has been populated on device. When set, each block zeros the cache
                pad window and enqueues the ack via the outbound_socket_service_sync device op on the same
                CQ (no host sync). When None, no ack or zeroing. Eager path only — a traced run registers
                the service once via set_d2h_ack_service() because the ack op lives inside the capture.
            metadata_msg: the chunk's packed PrefillMetadata device tensor. On the traced path it is
                REQUIRED and carries (slot_id, actual_start, actual_end): its words are copied
                on-device into the persistent buffers the capture reads, replacing the host round trip. On
                the eager path it is the ack record sent per layer, required only when d2h_service is set.
            mtp_tokens: the first rank's `[sp, 1, num_mtp_tokens]` uint32 companion to `input_tensor`,
                holding the ids just past each chip's trunk shard. First rank only, when MTP is on.
            on_mtp_complete: tap fired once with (MTPPredictorOutput, generated_tokens).
            provided_levels: how many of the K levels already have their lookahead token in the ids
                that arrived; the levels above that generate one on device. Ignored with MTP off.
            indexer_indices: the upstream rank's last ``full`` layer top-k indices, required exactly when
                receives_indexer_indices (this rank starts on a GLM-5.3 ``shared`` layer). Deallocated here.
                When forwards_indexer_indices, read outbound_indexer_indices after this call.
            mtp_id_segments: a non-first rank's ``(chunk ids, lookahead ids)``, received as D2D segments
                with the activation. Deallocated here. Non-first ranks only, when MTP is on.

        Returns:
            None on the last rank. Otherwise the activation to send downstream, or with MTP on the list
            ``[activation, chunk ids, lookahead ids]`` matching the D2D segments. Eager: the caller owns
            them. Traced: persistent buffers the next replay overwrites.
        """
        # Not gated on self.compiled: compile() warms up by calling prefill_chunk() once before
        # marking the runtime compiled. The model must exist, though.
        assert self.model_built, "build the model before prefill_chunk()"
        assert (
            self.config.forward_chunks == 1
        ), "a packed runtime (forward_tokens_budget > chunk_size) takes prefill_forward"
        # Host-side scalars are validated only when supplied. On the traced serving path they arrive
        # None: the per-chunk (slot_id, actual_start, actual_end) live on-device in metadata_msg and are
        # copied into the persistent buffers below, so there are no host ints to range-check.
        if slot_id is not None:
            assert 0 <= slot_id < self.config.num_users, f"slot_id {slot_id} out of range [0, {self.config.num_users})"
        if actual_start is not None:
            assert (
                actual_start <= actual_end <= actual_start + self.config.chunk_size
            ), f"[actual_start={actual_start}, actual_end={actual_end}) not within one chunk of {self.config.chunk_size}"
            # The cache holds the chunk's real tokens on the 32-row write grid; the padded tail is skipped.
            write_end = -(-actual_end // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
            assert write_end <= self.config.max_seq_len, (
                f"chunk [{actual_start}, {actual_end}) writes up to {write_end} (32-row grid), past the "
                f"per-user cache {self.config.max_seq_len}"
            )
            # Sparse/DSA has the SAME bound as dense: indexer_score now allows a causal window ending past the
            # valid prefix, and the indexer bounds kv_len / top-k by the populated prefix instead. That uniformity
            # matters — the inference server sizes the cache without knowing which model it is talking to.

        assert (indexer_indices is not None) == self.receives_indexer_indices, (
            f"indexer_indices must be passed exactly when this rank starts on a shared indexer layer "
            f"(receives_indexer_indices={self.receives_indexer_indices})"
        )
        if self.config.use_trace:
            # Traced path: update the persistent input + per-element metadata IN PLACE, then replay the
            # captured segmented forward. The metadata (slot_id, actual_start, actual_end) drives every
            # per-chunk scalar on-device, so the single capture fills the correct KV for this chunk.
            assert self._controller is not None, "use_trace: compile() must prepare the trace before prefill_chunk"
            # Capture must ALREADY have happened (capture_trace(), before the loop opens). This used to
            # fall back to capturing here, which silently moved a full warm pass + capture into the FIRST
            # request — a ~20s stall that is near-impossible to attribute from a latency graph. Everything
            # trace-related is required to be done before request #1, so make that a precondition.
            assert self._trace_captured, (
                "use_trace: capture_trace() must run before the first prefill_chunk(); capturing here "
                "would stall the first request by a warm pass + capture"
            )
            # The D2H ack is recorded INSIDE the capture, so the service is bound once by
            # set_d2h_ack_service() rather than per call. A service arriving here instead means the caller
            # wired the eager path on a traced run: the replay would emit acks from whatever was registered
            # (or none at all) while the caller believes it passed one.
            assert d2h_service is None or d2h_service is self._trace_d2h_service, (
                "use_trace: pass the D2H layer-ack service to set_d2h_ack_service() before capture_trace(); "
                "the per-call argument cannot reach a recorded device op"
            )
            # Under trace the completion callback is registered on the controller at capture time, so the
            # per-chunk fields are published for it here instead of bound per call as the eager path does.
            assert on_mtp_complete is None, (
                "use_trace: on_mtp_complete is a host callback and cannot fire from a replay; the MTP "
                "outputs stay on device"
            )
            assert metadata_msg is not None, (
                "use_trace: prefill_chunk needs the packed metadata_msg to populate the per-chunk metadata "
                "on-device (the traced serving loop always carries it; the eager warm-up passes host ints)"
            )
            self._trace_slot_id = slot_id
            self._trace_pos_start = actual_start
            self._trace_pos_end = actual_end

            if self._trace_mtp_geometry is not None:
                # The geometry is still built on host, so the last rank needs the chunk's host scalars.
                assert None not in (
                    actual_start,
                    actual_end,
                ), "traced MTP needs actual_start/actual_end on host to build the level geometry"
                self._trace_mtp_geometry.write(actual_start, actual_end, provided_levels)
                if provided_levels < self.config.mtp_levels:
                    mtp_variant = "generate"
                elif self._trace_mtp_geometry.has_split_chip and self._trace_mtp_geometry.split is None:
                    mtp_variant = "provided_aligned"
                else:
                    mtp_variant = "provided"
            else:
                mtp_variant = None
            # The scalars are consumed on-device from metadata_msg; the host ints are not read for
            # the softmax bound.
            self._stage_chunk(
                input_tensor,
                metadata_msg,
                mtp_tokens,
                mtp_id_segments,
                indexer_indices,
                actual_start,
                dflash_partial=dflash_partial,
            )
            controller = self._dispatch_captures[0] if self._replays_dispatching(actual_start) else self._controller
            controller.replay(variant=mtp_variant)

            # Non-last rank: return the persistent output activation (replay just refreshed it) for the
            # driver to forward downstream over D2D. Last/single rank: the populated KV cache is the output.
            if self.config.is_last_rank:
                return None
            if self.config.mtp_levels or self.dflash_partial_separate_segment:
                return self.trace_send_segments
            return self._trace_output

        on_layer_complete = self._layer_complete_cb(slot_id, actual_start, actual_end)

        model_input = input_tensor
        mtp_union = mtp_ids_fwd = None
        mtp_owns_input = False
        if self.config.dflash_enabled:
            self.drafter.reset()
            if not self.config.is_first_rank:
                if self.dflash_partial_separate_segment:
                    assert (
                        dflash_partial is not None
                    ), "DFlash separate-segment handoff is on but dflash_partial did not arrive with this chunk"
                    self.drafter.import_partial(dflash_partial)
                else:
                    model_input, partial = self._unpack_activation(input_tensor)
                    ttnn.deallocate(input_tensor)
                    self.drafter.import_partial(partial)
            elif self._needs_zero_dflash_partial():
                self.drafter.import_partial(self._make_partial_placeholder())
        elif self.config.mtp_levels:
            mtp_union, model_input, mtp_ids_fwd = self._mtp_prepare_input(input_tensor, mtp_tokens, mtp_id_segments)
            mtp_owns_input = self.config.is_first_rank

        out = self.model.forward(
            model_input,
            kv_caches.kvpe,
            actual_isl=actual_end - actual_start,
            d2h_service=d2h_service,
            metadata_msg=metadata_msg,
            on_layer_complete=on_layer_complete,
            on_layer_hidden=self._on_layer_hidden,
            actual_start=actual_start,
            actual_end=actual_end,
            cache_user_id=slot_id,
            index_kv_cache=kv_caches.index,
            **self._seed_kwargs(indexer_indices),
            mtp_union=mtp_union if self.mtp_predictor is not None else None,
            provided_levels=provided_levels,
            on_mtp_complete=on_mtp_complete,
            input_is_embedded=mtp_owns_input,
        )
        if not mtp_owns_input:
            ttnn.deallocate(model_input)
        if indexer_indices is not None and indexer_indices is not getattr(self.model, "last_indexer_indices", None):
            ttnn.deallocate(indexer_indices)

        if self.config.dflash_enabled:
            if self.config.is_last_rank:
                # Finalize the drafter context-KV into the runtime-owned caches (read back for PCC /
                # migration). Same (offset, slot) the verifier's kvpe write uses, so the drafter cache stays
                # positionally aligned with it across chunks and users.
                self.drafter.forward(
                    *self._dflash_caches(),
                    actual_start,
                    slot_idx=slot_id,
                    actual_end=actual_end,
                    d2h_service=d2h_service,
                    metadata_msg=metadata_msg,
                    on_layer_complete=on_layer_complete,
                    # This rank is the KV tail, so its slice ends at the model's global layer count: the
                    # draft layers ack as the layers just past it (see layer_ack_layers).
                    layer_ack_base=self.config.first_layer_idx + self.config.num_layers,
                )
                return None
            # Non-last rank: forward this rank's finalized FC partial alongside the hidden for the next rank.
            if self.dflash_partial_separate_segment:
                return [out, self.drafter.export_partial()]
            return self._pack_activation(out, self.drafter.export_partial())

        if self.config.mtp_levels:
            if mtp_union is not None:
                mtp_union.deallocate()
            if self.config.is_last_rank:
                return None
            return [out, *mtp_ids_fwd]

        # Non-last rank: forward returns the hidden-state activation to forward downstream.
        # Last/single rank: forward returns None (no intermediates requested); the KV cache is the output.
        return out if not self.config.is_last_rank else None

    @property
    def activation_planes(self) -> int:
        """Planes on dim 1 of the D2D payload this rank RECEIVES.

        1 for every model whose cross-rank state is just the activation. Overridden by a model that
        also carries per-token state produced upstream; it must agree with the adapter's
        `pipeline_activation_planes` at this rank's first layer, since that is what sized the socket.
        """
        return 1

    def release_captures(self) -> None:
        """Release every trace capture this runtime holds: a packed runtime's captures for forwards with an empty
        tail (one per real-chunk count), the captures with full layers dispatching, then the full capture.
        Idempotent; safe to call when use_trace is off.

        The first step of release_trace(), which also drops the model's sub-device managers. Public for a harness
        that holds several runtimes on ONE mesh: a capture is released under the sub-device managers it was captured
        with, and the first release_trace() removes managers the models share, so such a harness calls this on every
        runtime first and release_trace() on each after (in the runner each rank is its own process).
        """
        for partial in self._controllers_by_real_count.values():
            partial.release()
        self._controllers_by_real_count = {}
        if self._dispatch_captures is not None:
            dispatching, partials = self._dispatch_captures
            for partial in partials.values():
                partial.release()
            dispatching.release()
            self._dispatch_captures = None
        if self._controller is not None:
            self._controller.release()
            self._trace_captured = False

    def release_trace(self) -> None:
        """Free the captured trace segments and the sub-device managers that own them, BEFORE the
        driver closes the mesh device. Idempotent; safe to call when use_trace is off.

        Required, not hygiene: the captured MeshTraceBuffers live inside the MoE-overlap
        SubDeviceManagers, so closing the mesh with both still registered tears them down in the wrong
        order and segfaults —

            MeshDevice::close -> SubDeviceManagerTracker::~SubDeviceManagerTracker
              -> SubDeviceManager::~SubDeviceManager
                -> hashtable<MeshTraceId, MeshTraceBuffer>::~_Hashtable
                  -> MeshTraceBuffer::~MeshTraceBuffer -> MeshBuffer::deallocate
                    -> BankManager::deallocate_buffer   [SIGSEGV]

        The model tests never hit this because their harness calls
        TtPrefillTransformer.release_sub_device_managers() itself; the runner had no equivalent, so a
        traced runner run always segfaulted at shutdown (after a fully successful chunk loop).
        """
        self.release_captures()
        if self._trace_mtp_geometry is not None:
            self._trace_mtp_geometry.deallocate()
            self._trace_mtp_geometry = None
        for geometry in self._packed_mtp_geometries or ():
            geometry.deallocate()
        self._packed_mtp_geometries = None
        # Drop the overlap sub-device managers too: they are what the trace buffers hang off, and
        # leaving them registered at close has been observed to segfault teardown on its own.
        release = getattr(self.model, "release_sub_device_managers", None)
        if release is not None:
            release()
        # The D2H ack service is baked into the capture, so this holds the last reference to it once
        # the caller has dropped its own. Its device-side teardown -- barrier, termination signal,
        # service-core L1 release -- only works while the mesh is open, so it has to run from here
        # rather than from wherever the last reference happens to drop.
        self._trace_d2h_service = None
        self._send_warmup_activation = None
        self._ssmax_table = None
        self._llama4_scale_by_offset.clear()

    def warmup_ack_count(self) -> int:
        """How many D2H ack records capture_trace()'s warm pass will emit: one per layer of this rank's slice,
        widened like :meth:`layer_ack_layers`, for each of the forward_chunks positions. Zero unless a traced run has
        a D2H ack service registered."""
        if not self.config.use_trace or self._trace_d2h_service is None:
            return 0
        # A packed capture acks a warm forward's every chunk position (_capture_trace_packed).
        return self.config.forward_chunks * self.layer_ack_layers(0, self.config.num_layers)[1]

    def set_d2h_ack_service(self, d2h_service) -> None:
        """Register the D2H layer-ack service for a TRACED run, baking it into the capture.

        The eager path takes the service per prefill_chunk() call; a traced one cannot, because the ack is
        a device op recorded inside the capture. Both the service's core/counter addresses and the record
        tensor therefore have to be known here, before capture_trace(): the recorded op reads
        _trace_metadata_msg at F = 1 (see _metadata_from_msg) and _packed_ack_records when packed.

        Warm-pass records: capture_trace() runs one warm forward to compile the ack programs, and it fires
        warmup_ack_count() records into the FIFO. Drain exactly that many (read_metadata()) before starting the
        LayerAckService reader. At F = 1 they name a real range, so the scheduler would count a phantom chunk's
        worth of acks; packed, they are (INVALID_SLOT, 0, 0), which the service skips."""
        assert self.config.use_trace, "set_d2h_ack_service() is the traced path; eager passes d2h_service per call"
        assert self._on_layer_complete is None, (
            "d2h_service and the host ack callback are mutually exclusive transports; the block takes "
            "d2h_service and would silently drop set_layer_completion_sink()'s callback"
        )
        assert not self._trace_captured, (
            "use_trace: set_d2h_ack_service() must run BEFORE capture_trace() — the ack is a device op "
            "recorded into the capture, so the service must be known at capture time"
        )
        # compile() warms a packed forward per real-chunk count; with the service set they would ack too, past
        # warmup_ack_count().
        assert (
            self.config.forward_chunks == 1 or self._controller is not None
        ), "use_trace: a packed runtime's set_d2h_ack_service() must run AFTER compile()"
        self._trace_d2h_service = d2h_service

    def _kvpe_base_address(self, kv_caches: MlaKvCaches) -> int:
        """This stage's primary KV base DRAM address, the anchor of the KVPE stage. `.kvpe` is an
        MlaKvCache wrapper rather than a bare tensor, hence `.storage`."""
        return int(kv_caches.kvpe.storage.buffer_address())

    def layer_ack_layers(self, global_ack_layers: int, local_ack_layers: int) -> tuple[int, int]:
        """``(global, local)`` layer-ack row counts for this rank, widening the counts the model's own
        layers emit.

        Under DFlash the drafter's context K/V are further caches the migration consumer must see filled, so
        they ack as layers past the verifier's last one. Every rank must agree on the GLOBAL count — it is the
        per-chunk record count the router publishes in the ring header and the consumer retires a chunk on — but
        only the KV-tail rank writes those layers, so only its LOCAL count grows.

        MTP widens it the same way: ``kv_migration_stages`` puts its K slots in the last rank's stage, so
        the consumer needs an ack for each of them too. A decode running D > K levels on one shared cache
        widens it to D: the table publishes the extra levels as aliases of level 1, and each is acked.
        """
        extra = self.config.mtp_ack_levels
        if self.config.dflash_enabled:
            extra += self.drafter.config.num_hidden_layers
        return global_ack_layers + extra, local_ack_layers + (extra if self.config.is_last_rank else 0)

    def kv_migration_stages(self, kv_caches: MlaKvCaches, first_layer_idx=None, num_my_layers=None):
        """One `KvCacheStage` per merged-table config: KVPE first, then the sparse/DSA index-key cache
        when present. The engine all-gathers one layout per entry (on ALL ranks) and hands them to
        `build_kv_chunk_table`.

        The two caches do NOT share a layer-index space, which is why a stage is per-cache: KVPE holds
        this stage's layers under the model's global numbering, while the index cache is numbered in
        COMPACTED full-indexer space (`full_indexer_rank`) because only `full` layers own an indexer and
        write a slot. Both hold THIS stage only, so each stage's layers sit at its own slot 0.

        MTP extends the LAST rank's stage by K layers, matching how the adapter sizes the two caches.
        A stage short by K would give every user but 0 the wrong base for every layer.
        """
        from models.demos.common.prefill.runners.migration import KvCacheStage
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank

        first_layer_idx = self.config.first_layer_idx if first_layer_idx is None else int(first_layer_idx)
        num_my_layers = self.config.num_layers if num_my_layers is None else int(num_my_layers)
        mtp_tail = self.config.mtp_levels if self.config.is_last_rank else 0
        stages = [KvCacheStage(self._kvpe_base_address(kv_caches), first_layer_idx, num_my_layers + mtp_tail)]

        index_cache = kv_caches.index
        if index_cache is not None:
            first_full = full_indexer_rank(self.hf_config, first_layer_idx)
            count_full = full_indexer_rank(self.hf_config, first_layer_idx + num_my_layers + mtp_tail) - first_full
            # Divided by the slots allocated (a traced packed runtime's scratch slot included), not num_users.
            slots_per_user = index_cache.shape[0] // self.config.cache_num_users
            if slots_per_user != count_full:
                raise RuntimeError(
                    f"index cache holds {slots_per_user} layers per slot but this stage owns "
                    f"{count_full} full-indexer layers; the table cannot place its layers unless the "
                    "cache is sized to the stage (see the GLM-5.3 adapter's allocate_kv_cache)."
                )
            stages.append(KvCacheStage(int(index_cache.buffer_address()), first_full, count_full))

        if self.config.dflash_enabled:
            stages.extend(self._dflash_migration_stages(first_layer_idx + num_my_layers))
        return stages

    def _dflash_migration_stages(self, draft_first: int):
        """The drafter's stages, appended LAST to a runtime's stages: K then V (GQA), or the single latent
        cache (MLA). Every rank knows the mode (all load the drafter config), so all emit the same count.

        They are distinct allocations, so each needs its own gathered base address. The drafter is built on
        the KV-tail rank alone, so every other rank contributes a null stage — the all-gather is collective
        and must be entered by all ranks, and merged_num_layers/the populate walk both ignore count == 0.
        Last, so the block-cyclic configs stay at layout indices [0, n_block_cyclic).

        ``draft_first``: where the draft layers start on the table's layer axis, the end of this rank's
        slice. On the KV tail of a dense stack that is the model's global layer count, so the draft layers
        continue the verifier's axis -- the axis the layer acks are numbered on.
        """
        from models.demos.common.prefill.runners.migration import KvCacheStage

        draft_layers = self.drafter.config.num_hidden_layers
        if self.drafter.config.is_mla:
            if self._dflash_latent_cache is None:
                return [KvCacheStage(0, 0, 0)]
            return [KvCacheStage(int(self._dflash_latent_cache.buffer_address()), draft_first, draft_layers)]
        if self._dflash_k_cache is None:
            return [KvCacheStage(0, 0, 0), KvCacheStage(0, 0, 0)]
        return [
            KvCacheStage(int(self._dflash_k_cache.buffer_address()), draft_first, draft_layers),
            KvCacheStage(int(self._dflash_v_cache.buffer_address()), draft_first, draft_layers),
        ]

    def kv_table_layer_rows(self, stage_layouts):
        """Model layer to publish each dense KV slab at, or None when every layer owns one.

        Only a HYBRID attention stack needs this. `kv_migration_stages` numbers such a model's KVPE
        stage in compacted slab space (as it already does for the DSA index cache), so the gathered
        stages count slabs rather than layers; this maps slab -> model layer so the published table
        keeps the model's layer axis and a consumer indexing by layer is unaffected.
        """
        return None

    def build_kv_chunk_table(
        self,
        kv_caches: MlaKvCaches,
        path: str,
        *,
        first_layer_idx: int = 0,
        num_my_layers: Optional[int] = None,
        stage_layouts=None,
    ) -> str:
        """Build + serialize the KV-chunk address table for the engine-owned `MlaKvCaches` to
        `path` and return it.

        The table maps each natural KV position to its true block-cyclic storage chip + offset
        (the MLA chunked-prefill cache layout), so the migration worker copies the right chunks.
        The runner publishes the serialized table to the worker — this method only describes the
        cache layout; it issues no migration comms.

        Multi-rank (pipeline-parallel): this rank owns layers [first_layer_idx, first_layer_idx +
        num_my_layers). The runner runs the all-ranks all-gathers and passes `stage_layouts` — one
        layout per cache, in config order, from `kv_migration_stages` — so ONLY rank 0 builds
        the table spanning every stage. The single-rank default (None) gathers inline.

        For a sparse/DSA model (``.index`` present) the result is a single MERGED table describing BOTH
        caches — config 0 = the KVPE cache, config 1 = the index-key cache. A dense model (``.index`` None)
        → the usual single-config table over the KVPE cache alone.

        Under DFlash, this rank's drafter context caches join the same merged table as
        ``2 * num_kv_heads`` further named configs (see the gate below)."""
        from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import build_and_serialize_kv_chunk_table

        # The gathered stage is authoritative for this rank's KVPE range, not the caller's arguments.
        # They can legitimately disagree: `kv_migration_stages` may number the stage in a COMPACTED
        # space (the DSA index cache does, and a hybrid stack must for KVPE too, since only some
        # layers own a slab) while the runner passes the rank's MODEL-layer span. Taking the layout
        # keeps the cache-depth check and the address walk in the space everyone already agreed on.
        _primary_layout = stage_layouts[0] if stage_layouts else None
        if _primary_layout:
            _my_rank = int(ttnn.distributed_context_get_rank())
            _mine = [st for st in _primary_layout if st["rank"] == _my_rank]
            if _mine:
                first_layer_idx = int(_mine[0]["first_layer"])
                num_my_layers = int(_mine[0]["count"])

        # DFlash: register the drafter's context K/V as further configs of the same merged table, so a
        # device-less consumer (prefill_producer) can read them back per (layer, head) and PCC them
        # against the golden trace exactly like the verifier's caches. Only when this rank actually owns
        # them (allocated under dflash_enabled AND is_last_rank), and only on the single-stage path:
        #
        #   * the cross-stage (pipeline-parallel) merge does not cover the drafter, and
        #   * real migration must not COPY drafter KV yet. All num_layers layer-acks fire inside
        #     model.forward, while the drafter write happens after forward returns (see prefill_chunk
        #     above), so a worker acting on the last ack would migrate drafter chunks the current chunk
        #     has not written yet. Registering it for a reader that never copies is safe; wiring it into
        #     live migration needs that ordering fixed first.
        stage_layouts, dflash_caches, dflash_spec, dflash_first_layer = self._dflash_table_args(
            stage_layouts, 1 + (1 if kv_caches.index is not None else 0)
        )

        # Dense row -> global layer map, so config 1 is published on the layer axis (see the builder).
        index_layer_ids = None
        if kv_caches.index is not None and getattr(self.hf_config, "indexer_types", None):
            from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused
            from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import merged_num_layers

            # The merged table spans EVERY stage, so the map covers the model's layers, not this rank's slice.
            mtp_tail = self.config.mtp_levels if self.config.is_last_rank else 0
            total_layers = merged_num_layers(stage_layouts[0]) if stage_layouts else self.config.num_layers + mtp_tail
            total_layers = min(total_layers, len(self.hf_config.indexer_types))
            index_layer_ids = [
                layer for layer in range(total_layers) if not indexer_layer_is_reused(self.hf_config, layer)
            ]

        # Decode's MTP levels past level 1 read level 1's cache rows, so the table publishes them there too.
        kvpe_alias_rows = None
        computed_levels, decode_levels = self.config.mtp_levels, self.config.mtp_ack_levels
        if decode_levels > computed_levels:
            from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import merged_num_layers

            # From the gathered stages, not this rank's config: rank 0 builds the table and holds no MTP row.
            physical_rows = (
                merged_num_layers(stage_layouts[0]) if stage_layouts else self.config.num_layers + computed_levels
            )
            level1_row = physical_rows - computed_levels
            kvpe_alias_rows = {level1_row + level: level1_row for level in range(computed_levels, decode_levels)}

        # The table must describe the SAME layout the caches were allocated with and the write op produced.
        return build_and_serialize_kv_chunk_table(
            mesh_device=self.mesh_device,
            kvpe_cache=kv_caches.kvpe,
            seq_len=self.config.max_seq_len,
            num_layers=self.config.num_layers,
            mesh_shape=self.config.mesh_shape,
            sp_axis=self.config.sp_axis,
            tp_axis=self.config.tp_axis,
            num_users=self.config.num_users,
            # The caches also hold a traced packed forward's scratch slot, which the table does not publish.
            cache_num_users=self.config.cache_num_users,
            chunk_size_global=self.config.chunk_size,  # block-cyclic period (prefill chunk size)
            path=path,
            index_kv_cache=kv_caches.index,
            dflash_caches=dflash_caches,
            dflash_spec=dflash_spec,
            dflash_first_layer=dflash_first_layer,
            first_layer_idx=first_layer_idx,
            num_my_layers=num_my_layers,
            stage_layouts=stage_layouts,
            layer_rows=self.kv_table_layer_rows(stage_layouts),
            index_layer_ids=index_layer_ids,
            kvpe_alias_rows=kvpe_alias_rows,
        )

    def _dflash_table_args(self, stage_layouts, n_block_cyclic: int):
        """Split the drafter off the gathered layouts for ``build_and_serialize_kv_chunk_table``.

        Returns ``(stage_layouts, dflash_caches, dflash_spec, dflash_first_layer)``: the layouts left once the
        drafter's K and V are peeled off, and the builder's three drafter arguments (both caches/spec None
        when DFlash is off). ``n_block_cyclic`` counts the layouts this runtime declares before the drafter's.
        """
        # Where the draft layers sit on the merged table's layer axis. The drafter runs after the last
        # verifier layer and lives on the KV tail, so on the owning rank this is exactly the model's
        # global layer count -- the same number the drafter acks under (see layer_ack_layers).
        dflash_first_layer = self.config.first_layer_idx + self.config.num_layers
        if not self.config.dflash_enabled:
            return stage_layouts, None, None, dflash_first_layer
        if self.drafter.config.is_mla:
            return self._dflash_mla_table_args(stage_layouts, n_block_cyclic, dflash_first_layer)
        if stage_layouts is None:
            # Inline-gather path (single-rank / tests): this rank owns the drafter, so describe it
            # straight from the tensors.
            dflash_caches = None
            if self._dflash_k_cache is not None:
                dflash_caches = (self._dflash_k_cache, self._dflash_v_cache)
            return stage_layouts, dflash_caches, None, dflash_first_layer
        # kv_migration_stages appends the drafter's K and V stages last, so peel them off here. Works for
        # any rank count: the drafter is not layer-partitioned, so exactly one gathered stage carries it
        # (the KV tail) and the rest are count==0 nulls. Under pipeline parallelism THIS rank generally
        # owns no drafter tensor, which is precisely why the spec is metadata-only.
        if len(stage_layouts) != n_block_cyclic + 2:
            raise RuntimeError(
                f"dflash is on, so kv_migration_stages emits {n_block_cyclic} stage(s) plus the drafter's "
                f"K and V, but {len(stage_layouts)} layouts were gathered. The caller must gather one "
                "layout per stage this runtime declares."
            )
        *stage_layouts, k_layout, v_layout = stage_layouts
        # Read it off the gather: THIS rank is generally not the one that owns the drafter, so its own
        # layer slice says nothing about where the tail's draft layers begin.
        dflash_first_layer = next(s["first_layer"] for s in k_layout if s["count"] > 0)
        dcfg = self.drafter.config
        dflash_spec = {
            "num_kv_heads": dcfg.num_key_value_heads,
            "head_dim": dcfg.head_dim,
            "num_layers": dcfg.num_hidden_layers,
            "k_stage_layout": k_layout,
            "v_stage_layout": v_layout,
        }
        return stage_layouts, None, dflash_spec, dflash_first_layer

    @staticmethod
    def _dflash_sliding_window(dcfg: DFlashDrafterConfig) -> Optional[int]:
        """Return the uniform sliding-window ring size (e.g. 1024) unless forced back to linear full-history."""
        if os.environ.get("PREFILL_DFLASH_LINEAR_CACHE", "0") == "1":
            return None
        return dcfg.uniform_sliding_window

    def _dflash_mla_table_args(self, stage_layouts, n_block_cyclic: int, dflash_first_layer: int):
        """MLA drafter half of ``_dflash_table_args``: one latent stage (not K and V), always passed to the builder
        as a metadata spec (``dflash_mla_spec``) so single- and multi-rank runs take the same populate path."""
        from models.demos.common.prefill.runners.migration import allgather_kv_stage_layout
        from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import dflash_mla_spec

        dcfg = self.drafter.config
        if stage_layouts is None:
            # Inline-gather path (single-rank / tests): describe the latent cache with its own gathered layout.
            (stage,) = self._dflash_migration_stages(dflash_first_layer)
            latent_layout = allgather_kv_stage_layout(
                self.mesh_device, stage.base_addr, self.config.mesh_shape, stage.first_layer, stage.count
            )
        else:
            if len(stage_layouts) != n_block_cyclic + 1:
                raise RuntimeError(
                    f"MLA dflash is on, so kv_migration_stages emits {n_block_cyclic} stage(s) plus the drafter's "
                    f"latent cache, but {len(stage_layouts)} layouts were gathered. The caller must gather one "
                    "layout per stage this runtime declares."
                )
            *stage_layouts, latent_layout = stage_layouts
        owning = [s for s in latent_layout if s["count"] > 0]
        if owning:
            dflash_first_layer = owning[0]["first_layer"]
        spec = dflash_mla_spec(
            num_layers=dcfg.num_hidden_layers,
            latent_dim=dcfg.latent_dim,
            stage_layout=latent_layout,
            tp_deduped=self._dflash_tp_shard_kv(),
            sliding_window=self.drafter.sliding_window,
        )
        return stage_layouts, None, spec, dflash_first_layer

    def read_slot_kv(self, kv_caches: MlaKvCaches, slot: int):
        """Read one slot's KV cache from device to host: the `.kvpe` block as a single host tensor
        ``[num_layers, 1, seq_cache, kvpe]`` (one TP replica), in the raw on-device (block-cyclic) layout —
        not un-rotated to natural token order. DRAM_MEMORY_CONFIG on the slice is REQUIRED — the cache is
        ND-sharded ROUND_ROBIN_1D, and slicing into another ND-shard miscomputes the DRAM core on host
        read-back."""
        # The `[:, :1]` below keeps ONE TP column, which is a full replica only when TP-replicated. The
        # sparse (DSA) path always TP-dedups, so each column holds a distinct 1/tp of its row and this
        # would drop (tp-1)/tp of the tokens. Keyed on the index cache because that is what makes a model
        # sparse here (dense models pass kv_caches.index=None and keep TP-replicated KVPE).
        assert kv_caches.index is None, (
            "read_slot_kv (and the pairwise dst==src migration validation built on it) has no TP-sharded "
            "host reconstruction, and every sparse/DSA model TP-dedups its caches. Use the producer's "
            "device-less read-back to validate a sparse model's cache."
        )
        # A dense model TP-dedups too under PREFILL_TP_SHARD_KV=1; the index-cache check above cannot see it.
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import is_tp_deduped_kv_cache

        assert not is_tp_deduped_kv_cache(kv_caches.kvpe.storage, self.config.mesh_shape), (
            "read_slot_kv keeps one TP column, and this KVPE cache is TP-deduped (PREFILL_TP_SHARD_KV=1): it "
            "would drop (tp-1)/tp of the tokens. Use the producer's device-less read-back instead."
        )
        mesh_device = self.mesh_device
        num_layers = getattr(self.model, "num_kvpe_cache_layers", self.config.num_layers)
        # `.kvpe` is an MlaKvCache wrapper, NOT a bare tensor: physical ops use `.storage`, and physical
        # rows may be packed (SCALED_FP8), so decode them with `unpack_host` to logical [latent || RoPE] —
        # the same path kv_cache_pcc_check takes. (Using `kvpe` directly here raised
        # 'MlaKvCache' object has no attribute 'shape'.)
        kvpe = kv_caches.kvpe
        # Sequence (dim 2) concatenates over the SP axis and the TP replicas stack on dim 1, so the
        # `[:, :1]` below keeps one replica whichever mesh axis SP is on.
        composer_dims = (2, 1) if self.config.sp_axis == 0 else (1, 2)
        composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=composer_dims, mesh_shape=mesh_device.shape)

        def _slot_block(tensor, rows_per_slot: int):
            """This slot's rows of a user-major cache, gathered to host as one TP replica:
            [rows_per_slot, 1, seq_cache, row]. `rows_per_slot` differs per cache — see below."""
            s = list(tensor.shape)
            sl = ttnn.slice(
                tensor,
                [slot * rows_per_slot, 0, 0, 0],
                [(slot + 1) * rows_per_slot, s[1], s[2], s[3]],
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            host = ttnn.to_torch(sl, mesh_composer=composer)[:, :1]
            ttnn.deallocate(sl)
            return host

        physical = _slot_block(kvpe.storage, num_layers)
        blocks = [kvpe.unpack_host(physical).to(torch.float32)]  # [num_layers, 1, seq_cache, kvpe_logical]
        if kv_caches.index is not None:
            # Sparse/DSA second cache (the lightning-indexer keys). Returned so a slot-vs-slot
            # comparison (validate_migrations_pairwise, which is length-agnostic over the returned
            # list) covers BOTH caches — without this a migrated sparse model reports "PASSED"
            # having checked only the KVPE half.
            #
            # Two ways it differs from `.kvpe`: its per-slot stride is its OWN layer count, NOT
            # config.num_layers (GLM-5.3 sizes it to this stage's `full` indexer layers only);
            # and it is a plain ttnn.Tensor, so there is no `.storage` / `unpack_host` (bfp8_b TILE
            # dequantizes on to_torch).
            index = kv_caches.index
            rows_per_slot = index.shape[0] // self.config.cache_num_users
            blocks.append(_slot_block(index, rows_per_slot).to(torch.float32))
        return blocks

    def kv_cache_pcc_check(
        self,
        kv_caches: MlaKvCaches,
        *,
        slot_id: int,
        n_chunks: int,
        trace_dir=None,
        first_layer_idx: int = 0,
        real_len=None,
        pt_path_override=None,
    ) -> float:
        """Optional bring-up hook (not part of the core runtime contract; never called in production
        serving). PCC the populated engine-owned primary KV cache (`.kvpe`) for `slot_id` against the
        golden trace; returns the min per-layer PCC and asserts on failure (unless
        PREFILL_STANDALONE_CHUNKED_RECORD_ONLY=1). Thin forwarder into the model's validation module.
        `real_len` caps the compared extent to the real (non-pad) tokens — a partial last chunk makes
        n_chunks * chunk_size overshoot the prompt; `pt_path_override` selects a per-slot .pt golden
        (both are for out-of-tree callers; nothing in-tree passes either)."""
        from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import kv_cache_pcc_check

        return kv_cache_pcc_check(
            self,
            kv_caches.kvpe,
            slot_id=slot_id,
            n_chunks=n_chunks,
            trace_dir=trace_dir,
            first_layer_idx=first_layer_idx,
            real_len=real_len,
            pt_path_override=pt_path_override,
        )

    def dflash_kv_cache_pcc_check(self, kv_caches: MlaKvCaches, *, slot_id: int, out_len: int, golden_dir=None):
        """Optional bring-up hook (never called in production serving): PCC the DFlash drafter's context
        K/V for `slot_id` against the golden trace over the first `out_len` positions. Separate from
        `kv_cache_pcc_check`, which covers only the verifier's `kvpe` — with DFlash on, the drafter cache
        is a second populated cache and the only one whose contents depend on the D2D-transported FC
        partial. Thin forwarder into the drafter's validation module.

        Only the last rank builds the drafter KV tail and owns the caches, so every other rank has
        nothing to check and returns 1.0 unmeasured."""
        if not self._dflash_owns_caches():
            logger.info(
                f"[dflash-pcc] rank owns no drafter KV cache (is_last_rank={self.config.is_last_rank}); "
                "nothing to check"
            )
            return 1.0
        from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import (
            dflash_kv_cache_pcc_check,
            dflash_latent_cache_pcc_check,
        )

        dcfg = self.drafter.config
        if dcfg.is_mla:
            return dflash_latent_cache_pcc_check(
                self.mesh_device,
                self._dflash_latent_cache,
                chunk_size_global=self.config.chunk_size,
                num_layers=dcfg.num_hidden_layers,
                kv_lora_rank=dcfg.kv_lora_rank,
                sliding_window=self.drafter.sliding_window,
                slot_id=slot_id,
                out_len=out_len,
                golden_dir=golden_dir,
                record_only=os.environ.get("PREFILL_STANDALONE_CHUNKED_RECORD_ONLY", "0") == "1",
            )
        return dflash_kv_cache_pcc_check(
            self.mesh_device,
            self._dflash_k_cache,
            self._dflash_v_cache,
            sp=self.config.sp_factor,
            chunk_size_global=self.config.chunk_size,
            num_layers=dcfg.num_hidden_layers,
            num_kv_heads=dcfg.num_key_value_heads,
            head_dim=dcfg.head_dim,
            slot_id=slot_id,
            out_len=out_len,
            golden_dir=golden_dir,
            record_only=os.environ.get("PREFILL_STANDALONE_CHUNKED_RECORD_ONLY", "0") == "1",
            rope_convention=dcfg.rope_convention,
        )

    def set_layer_completion_sink(self, sink) -> None:
        """Register the completion sink for pipelined prefill. Once per completion event the runtime fires
        `sink.layers_completed(layer_start, layer_end, slot_id, actual_start, actual_end)`, one
        layer at a time here, with the chunk's fields bound per prefill_chunk() call. Under trace the captured
        callback reads the published `_trace_*` fields instead."""
        assert self.compiled or self.config.use_trace, "Call compile() before set_layer_completion_sink()"
        if (
            self.config.use_trace
            and self.config.forward_chunks > 1
            # A non-leader host of a multi-host stage reports nothing (its leader's D2H acks cover the stage).
            and not isinstance(sink, NullLayerCompletionSink)
        ):
            # A replay of a packed forward could only report after it finished, all layers at once, behind a
            # device sync per forward. Traced packed forwards report through D2H layer acks instead.
            raise NotImplementedError(
                "a traced packed forward (forward_chunks > 1) reports KV completion through D2H layer acks "
                "(set_d2h_ack_service), not a host completion sink"
            )
        self._layer_completion_sink = sink
        if not self.config.use_trace:
            return

        def on_layer_complete(layer_idx: int) -> None:
            sink.layers_completed(
                layer_idx, layer_idx + 1, self._trace_slot_id, self._trace_pos_start, self._trace_pos_end
            )

        # Route the traced path through the same controller hook the LayerAck channel uses, so the
        # capture is segmented at every completion point.
        self._on_layer_complete = on_layer_complete
        # No silent no-op here: use_trace means compile() ran _prepare_trace and built the controller.
        # Returning quietly if it is missing would register the sink and then never fire it, so a
        # pipelined traced run would emit ZERO completions and the scheduler would simply hang.
        assert self._controller is not None, (
            "use_trace: compile() must run (building the trace controller) before "
            "set_layer_completion_sink(); without it the sink would never fire under trace replay."
        )
        assert not self._trace_captured, (
            "use_trace: set_layer_completion_sink() must run BEFORE capture_trace() — the completion "
            "callback has to be known at capture time so the segments split at each completion point"
        )
        self._controller.set_layer_ack_callback(on_layer_complete)
