# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
TtPrefillTransformer — multi-layer prefill model for DeepSeek V3.

Composes: embed -> [block x N]. The populated KV cache is the output: production prefill hands the
KV cache to decode, which owns the LM head, so there is no norm / LM-head / sampling tail here.

Equivalent to the reference Transformer class (models/demos/deepseek_v3/reference/deepseek/model.py:419)
but targeting the TT prefill path with SP+TP parallelism.
"""

from pathlib import Path
from typing import Callable, Optional

import torch
from loguru import logger
from tracy import signpost
from transformers.configuration_utils import PretrainedConfig

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.runners.pass_schedule import loop_ack_id
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import (
    LoopStep,
    loop_count,
    loop_schedule,
    runs_later_loop_pass,
    runs_only_later_loop_passes,
    stage_config,
)
from models.demos.deepseek_v3_d_p.tt.glm54.damp_gate import TtDampGate
from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import PushStep
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import loop_pass2_layers, pass1_index_set, pass2_kv_cache_seq_len
from models.demos.deepseek_v3_d_p.tt.mla.utils import (
    create_balanced_chunk_order,
    global_to_local_token_id,
    reverse_reorder_tensor_chunks,
    rotated_row_of_position,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, PackedPadding, packed_padding
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.device_windows import (
    MTPDeviceEmbedSource,
    MTPDeviceGeneration,
    MTPSplitChipLookahead,
)
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.trace_geometry import MTPTraceEmbedSource, select_rows
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import (
    build_mtp_generation_keep_mask,
    build_mtp_generation_select,
    build_sp_rank_tensor,
)
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_lm_head import TtLMHead
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TopologyArg, TtPrefillBlock
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, MlaKvCacheFormat


def _row_fold_width(n: int, max_cols: int = 2048) -> int:
    """Widest 16-aligned divisor of ``n`` up to ``max_cols``: the row length to fold a 1 x ``n`` vector into."""
    for cols in range(min(n, max_cols) // 16 * 16, 0, -16):
        if n % cols == 0:
            return cols
    raise ValueError(f"no 16-aligned divisor of {n} up to {max_cols} to fold a row-major gather into")


def rank_loads_embedding(is_first_rank: bool, is_last_rank: bool, mtp_levels: int) -> bool:
    """Does this rank load the token-embedding table?

    The first rank embeds the prompt; a last rank running MTP needs the same table for the final
    chunk's generated tokens.
    """
    return bool(is_first_rank or (mtp_levels and is_last_rank))


def stage_pass2_layers(config, first_layer_idx: int, num_layers: int, loop_passes: Optional[tuple]) -> list:
    """The GLM-5.4 loop layers this stage (layers [first_layer_idx, first_layer_idx + num_layers), ``loop_passes``)
    runs in loop pass 2 (two-bank attention, A2-A6): all of its loop layers when it runs pass 2 (every pass, or G2),
    else none."""
    if not runs_later_loop_pass(loop_passes):
        return []
    return [i for i in loop_pass2_layers(config) if first_layer_idx <= i < first_layer_idx + num_layers]


def stage_kv_cache_seq_len(
    config, first_layer_idx: int, num_layers: int, loop_passes: Optional[tuple], max_seq_len, chunk_size: int
):
    """KVPE positions per cache slot of a stage: ``max_seq_len``, plus pass 2's window ring past every slot's pass-1
    positions when the stage runs a loop layer in pass 2 (``pass2_kv_cache_seq_len``). The cache allocator sizes the
    slots with it (``GLM54Adapter.kv_cache_slot_rows``), and every block that addresses the stage's KVPE cache is built
    with it, the MTP block included: its slot past the trunk's has the same length."""
    if stage_pass2_layers(config, first_layer_idx, num_layers, loop_passes):
        assert max_seq_len is not None, "loop pass 2 runs chunked over a max_seq_len cache"
        return pass2_kv_cache_seq_len(max_seq_len, chunk_size)
    return max_seq_len


class TtPrefillTransformer(LightweightModule):
    """
    Multi-layer prefill transformer for DeepSeek V3.

    Architecture: embed -> [TtPrefillBlock x num_layers]. No norm / LM-head / sampling tail: the
    populated KV cache is the output (decode owns that processing).

    State dict keys:
        embed_weight:   torch.Tensor [vocab_size, emb_dim]
        layers:         list[dict] — per-layer state dicts for TtPrefillBlock
    """

    # forward_packed's traced form takes active_chunks (the empty tail skips its attention half), so a traced packed
    # runtime captures one forward per real-chunk count (TtPrefillRuntime._capture_trace_packed).
    packed_trace_skips_empty_positions = True

    @staticmethod
    def check_cache_complete(
        cache_path: Path | None,
        num_layers: int,
        experts_per_chip: int = 8,
        first_k_dense: int = 3,
        first_layer_idx: int = 0,
        is_first_rank: bool = True,
        is_last_rank: bool = True,
        kv_only_last_layer: bool = False,
        model_cfg: type | None = None,
        routed_expert_weights_dtype: ttnn.DataType = DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        mtp_levels: int = 0,
    ) -> bool:
        """
        Top-level cache completeness check for the full transformer.

        Checks the embedding and all blocks (norms + MLA + FFN/MoE). There is no final norm / LM head
        to check: the transformer has no tail.
        Replaces the monolithic check_ttnn_cache_complete from cache_utils.py.

        Args:
            cache_path: Path to TTNN weight cache directory
            num_layers: Number of transformer layers built by this instance
            experts_per_chip: Number of routed experts per chip (default: 8)
            first_k_dense: Number of initial dense (non-MoE) layers (default: 3)
            first_layer_idx: Global index of this instance's first layer. Non-zero
                for a pipeline-parallel rank owning a layer slice; block cache keys
                are global, so dense/MoE selection must use the global index.
            routed_expert_weights_dtype: dtype the routed experts were/will be BUILT at.
                as_tensor stamps it into the tensorbin filename, so the completeness check must
                pin the same value it will later request -- otherwise a stale cache at another
                dtype reports complete and the empty placeholder is loaded as the weights.
            is_first_rank: a pipeline-parallel rank builds the embedding only on the
                first rank, so check it only there. True for single-rank.
            is_last_rank / kv_only_last_layer: the rank's position and last-layer mode, passed by
                the runtime alongside the model's own construction arguments. There is no final
                norm / LM-head cache to gate on them any more, so they do not change what is checked.
            model_cfg: Variant static-constants class, forwarded to the per-block check. Optional
                so existing callers are unaffected, but MUST be passed for a LatentMoE model
                (Kimi-K3): without it the block check cannot know to look for the
                latent-projection cache files and reports a cache missing them as complete.
            mtp_levels: K, the MTP levels this model runs (0 = none). A last rank running MTP loads
                the embedding table too, so pass the config value and let rank_loads_embedding() decide.

        Returns:
            True if all expected cache files exist, False otherwise
        """
        if not cache_path or not cache_path.exists():
            logger.debug(f"TTNN cache path does not exist: {cache_path}")
            return False

        # Initialize fast cache checker for this directory
        init_checker(cache_path)

        if rank_loads_embedding(
            is_first_rank, is_last_rank, mtp_levels
        ) and not TtParallelEmbedding.check_cache_complete(cache_path):
            return False

        # Per-layer blocks — cache keys are global, so index globally.
        for local_idx in range(num_layers):
            layer_idx = first_layer_idx + local_idx
            is_dense = layer_idx < first_k_dense
            if not TtPrefillBlock.check_cache_complete(
                cache_path,
                layer_idx,
                is_dense,
                experts_per_chip,
                model_cfg=model_cfg,
                routed_expert_weights_dtype=routed_expert_weights_dtype,
            ):
                return False

        if mtp_levels and is_last_rank and not kv_only_last_layer:
            if not TtDistributedRmsNorm.check_cache_complete(cache_path, "norm"):
                return False
            if not TtLMHead.check_cache_complete(cache_path):
                return False

        logger.info(f"TTNN cache complete at {cache_path} ({num_layers} layers)")
        return True

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        config: PretrainedConfig,
        model_cfg: type,
        state_dict: dict,
        num_layers: int,
        seq_len: int,
        dispatch_buffer_capacity_factor: int = 2,
        num_links: int = 1,
        topology: TopologyArg = ttnn.Topology.Linear,
        sp_axis: int = 0,
        tp_axis: int = 1,
        is_balanced: bool = False,
        padding_side: str = "right",
        gate_fallback_mode: GateComputeMode = GateComputeMode.HOST_ALL,
        routed_expert_activations_dtype=ttnn.bfloat8_b,
        routed_expert_weights_dtype=DEFAULT_ROUTED_EXPERT_WEIGHTS_DTYPE,
        shared_expert_activations_dtype=ttnn.bfloat16,
        shared_expert_weights_dtype=ttnn.bfloat8_b,
        weight_cache_path: Optional[Path] = None,
        is_chunked: bool = False,
        slot_num: int = 1,
        max_seq_len: Optional[int] = None,
        kv_only_last_layer: bool = False,
        routing_use_l1_small_for_semaphores: bool = False,
        tp_shard_kv: Optional[bool] = None,
        first_layer_idx: int = 0,
        is_first_rank: bool = True,
        is_last_rank: bool = True,
        sparse_kv_cache_format: MlaKvCacheFormat = MlaKvCacheFormat.BF16_RM,
        overlap_shared_expert_with_dispatch: bool = True,
        moe_impl: Optional[str] = None,
        lm_head_is_column_parallel: bool = True,
        mtp_predictor=None,
        use_fused_rmsnorm: Optional[bool] = None,
        forward_chunks: int = 1,
        loop_passes: Optional[tuple] = None,
    ):
        super().__init__()
        # GLM-5.4 stage placement: the loop passes this instance runs its loop layers in (None: every pass of the
        # loop it holds). A stage running only passes >= 2 (G2) builds its loop layers as 'shared' layers: it runs no
        # indexer and takes pass 1's top-k sets instead (A5), so its blocks see the stage's full/shared map.
        self._loop_passes = None if loop_passes is None else tuple(loop_passes)
        model_config = config  # the model's own full/shared map: pass 1's top-k sets are numbered by it
        config = stage_config(config, self._loop_passes)
        self.mesh_device = mesh_device
        self.seq_len = seq_len
        # Chunks per packed forward (forward(..., chunks=...)); seq_len stays the per-chunk size.
        self.forward_chunks = forward_chunks
        self.padding_side = padding_side
        self.is_chunked = is_chunked
        self.num_layers = num_layers
        self.kv_only_last_layer = kv_only_last_layer
        # Pipeline-parallel slicing. A rank owns layers [first_layer_idx, first_layer_idx+num_layers) and
        # builds the embedding only on the first rank. There is no norm / LM-head / sampling tail: on the
        # last rank the populated KV cache is the output. All default so a single-rank instance builds the
        # whole model unchanged.
        self.is_first_rank = is_first_rank
        self.is_last_rank = is_last_rank
        # A kv-only last layer produces no hidden state, so it only makes sense on the rank with no
        # downstream consumer of the activation (the runner sets kv_only_last_layer = is_last_rank and ...).
        assert not (kv_only_last_layer and not is_last_rank), (
            "kv_only_last_layer requires is_last_rank: a non-last pipeline rank must hand its hidden state "
            "to the next rank, which a kv-only last layer does not produce"
        )
        # GLM-5.3 indexer reuse: global per-layer full/shared map (None on models without it -> every
        # layer computes its own indexer, i.e. current behavior). first_layer_idx maps this rank's
        # local layer slice onto the global map.
        self.first_layer_idx = first_layer_idx
        self.indexer_types = getattr(config, "indexer_types", None)
        self.last_indexer_indices = None

        # A tuple is per mesh axis (tt_ccl.per_axis_topology), so index it by the TP / SP axis.
        tp_topology = topology[tp_axis] if isinstance(topology, tuple) else topology
        sp_topology = topology[sp_axis] if isinstance(topology, tuple) else topology

        if not state_dict and not (weight_cache_path and weight_cache_path.exists()):
            raise ValueError(
                "TtPrefillTransformer requires weights: pass a non-empty state_dict "
                f"or a weight_cache_path to an existing cache (got {weight_cache_path=})."
            )

        logger.info(f"Building TtPrefillTransformer with {num_layers} layers, seq_len={seq_len}")

        num_mtp_levels = 0 if mtp_predictor is None else int(mtp_predictor.num_levels)

        self.embed = (
            TtParallelEmbedding(
                mesh_device=mesh_device,
                vocab_size=config.vocab_size,
                emb_dim=config.hidden_size,
                torch_weight=state_dict.get("embed_weight"),  # None if cache exists
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                weight_cache_path=weight_cache_path,
            )
            if rank_loads_embedding(is_first_rank, is_last_rank, num_mtp_levels)
            else None
        )

        self.num_kvpe_cache_layers = num_layers + num_mtp_levels

        # GLM-5.4 loop pass 2 (two-bank attention, A2-A6): the loop layers this instance holds run it with the
        # pass-1 blocks (shared weights) when this stage runs pass 2 (all passes, or G2; not G1). Their window lives
        # in a ring past each cache slot's pass-1 positions, so the KVPE cache holds kv_cache_seq_len positions per
        # slot; allocate it (and the index cache) with that (pass2_kv_cache_seq_len).
        self._model_config = model_config
        self._pass2_layers = stage_pass2_layers(config, first_layer_idx, num_layers, self._loop_passes)
        assert not self._pass2_layers or is_chunked, "loop pass 2 runs chunked over a max_seq_len cache"
        self.kv_cache_seq_len = stage_kv_cache_seq_len(
            config, first_layer_idx, num_layers, self._loop_passes, max_seq_len, seq_len
        )

        # --- Transformer layers ---
        # layer_idx is the GLOBAL index (drives weight cache keys + dense/MoE selection);
        # sparse indexer which stage it is, so its (separately numbered) key cache is rank-local too.
        # With kv_only_last_layer, the last block is built kv_only=True (only attn_norm + the KV
        # branch of MLA).
        self.layers = []
        # One llama4 query-scale cache for every layer: its contents depend only on the chunk offset
        # and mesh/config geometry, all layer-invariant (see ttMLA._llama4_scale). Per-layer dicts held
        # 36 byte-identical copies of each offset's tensor.
        self._llama4_scale_cache: dict = {}
        for local_idx in range(num_layers):
            layer_idx = first_layer_idx + local_idx
            is_last = local_idx == num_layers - 1
            logger.info(f"Building layer {local_idx}/{num_layers} (global idx {layer_idx})...")
            # Get layer weights or empty dict if loading from cache. state_dict, when
            # provided, holds this instance's slice (local indexing).
            layer_state = state_dict["layers"][local_idx] if state_dict.get("layers") else {}
            layer = TtPrefillBlock(
                mesh_device=mesh_device,
                config=config,
                model_cfg=model_cfg,
                state_dict=layer_state,
                layer_idx=layer_idx,
                seq_len=seq_len,
                dispatch_buffer_capacity_factor=dispatch_buffer_capacity_factor,
                num_links=num_links,
                topology=topology,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                is_balanced=is_balanced,
                gate_fallback_mode=gate_fallback_mode,
                routed_expert_activations_dtype=routed_expert_activations_dtype,
                routed_expert_weights_dtype=routed_expert_weights_dtype,
                shared_expert_activations_dtype=shared_expert_activations_dtype,
                shared_expert_weights_dtype=shared_expert_weights_dtype,
                weight_cache_path=weight_cache_path,
                is_chunked=is_chunked,
                slot_num=slot_num,
                layer_num=self.num_kvpe_cache_layers,
                max_seq_len=self.kv_cache_seq_len,
                kv_only=kv_only_last_layer and is_last,
                next_kv_only=kv_only_last_layer and local_idx == num_layers - 2,
                routing_use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
                tp_shard_kv=tp_shard_kv,
                sparse_kv_cache_format=sparse_kv_cache_format,
                overlap_shared_expert_with_dispatch=overlap_shared_expert_with_dispatch,
                moe_impl=moe_impl,
                first_layer_idx=first_layer_idx,
                llama4_scale_cache=self._llama4_scale_cache,
                use_fused_rmsnorm=use_fused_rmsnorm,
                forward_chunks=forward_chunks,
                loop_pass2=layer_idx in self._pass2_layers,
            )
            self.layers.append(layer)

        # GLM-5.4 loop: the order the blocks run in, and one damp gate per loop pass (see _build_schedule).
        self.steps, self.loop_gates = self._build_schedule(config, state_dict, num_links, tp_topology, tp_axis)
        self._num_model_layers = config.num_hidden_layers
        self._loop_count = loop_count(config)
        # The loop's pass-1 top-k sets (A5), one persistent set per full loop layer in layer order, numbered by the
        # model's own indexer map (pass1_index_set). Pass 1 fills them as each full layer makes its top-k (its output
        # can alias scratch the next full layer reuses); pass 2 injects them into every layer of that reuse group;
        # the loop handoff sends them G1 -> G2 (tt.loop_handoff), so G2 receives straight into them.
        self.loop_index_sets = []
        if self.loop_gates:
            mla = self.layers[max(config.loop_first_layer, first_layer_idx) - first_layer_idx].mla
            num_sets = pass1_index_set(model_config, config.loop_last_layer) + 1
            spec = ttnn.TensorSpec(
                shape=ttnn.Shape(list(mla.indexer_indices_shape())),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                buffer_type=ttnn.BufferType.DRAM,
            )
            self.loop_index_sets = [ttnn.allocate_tensor_on_device(spec, mesh_device) for _ in range(num_sets)]

        build_tail = mtp_predictor is not None and is_last_rank and not kv_only_last_layer
        self.norm = (
            TtDistributedRmsNorm(
                mesh_device=mesh_device,
                emb_dim=config.hidden_size,
                torch_weight=state_dict.get("norm_weight"),
                epsilon=config.rms_norm_eps,
                cluster_axis=tp_axis,
                num_links=num_links,
                topology=tp_topology,
                weight_cache_path=weight_cache_path,
                cache_name_prefix="norm",
                use_fused=(
                    use_fused_rmsnorm
                    if use_fused_rmsnorm is not None
                    else getattr(model_cfg, "USE_FUSED_PREFILL_RMSNORM", False) and is_blackhole() and is_chunked
                ),
            )
            if build_tail
            else None
        )
        self.lm_head = (
            TtLMHead(
                mesh_device=mesh_device,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                emb_dim=config.hidden_size,
                vocab_size=config.vocab_size,
                torch_weight=state_dict.get("lm_head_weight"),
                num_links=num_links,
                topology=tp_topology,
                is_balanced=is_balanced,
                weight_cache_path=weight_cache_path,
                is_column_parallel=lm_head_is_column_parallel,
            )
            if build_tail
            else None
        )

        # --- RoPE (computed once, reused across all layers) ---
        self.rope_setup = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=is_balanced)

        # Chunked prefill uses the KV-pad-aware indexed rotated path: whole-cache cos/sin/trans built
        # once here and reused for every chunk (only the runtime kv_actual offset varies). seq_len is
        # the per-chunk size and max_seq_len the full per-user cache length.
        #
        # SPARSE (DSA) layers ALWAYS use the indexed rotated path — single-shot is folded onto the
        # block-cyclic path as one full-seq chunk (chunk_size_global == seq_len), so build the indexed
        # tables whenever the model is sparse too, not only when chunked. Dense single-shot keeps None
        # (rotary_embedding_llama via get_rope_tensors).
        self._has_indexer = resolve_has_indexer(config)
        self.indexed_rope = (
            self.rope_setup.get_rope_tensors_indexed(
                # Positions only: pass 2's window ring past them is written from already-rotated KV.
                cache_seq_len_global=max_seq_len if max_seq_len is not None else seq_len,
                chunk_size_global=seq_len,
                tail_slack=is_chunked,
            )
            if (is_chunked or self._has_indexer)
            else None
        )

        self.is_balanced = is_balanced
        self.chunk_order = create_balanced_chunk_order(mesh_device.shape[sp_axis]) if is_balanced else None

        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        self.mesh_shape = tuple(mesh_device.shape)
        self.sp_factor = mesh_device.shape[sp_axis]
        self.tp_factor = mesh_device.shape[tp_axis]
        self.emb_dim_per_chip = config.hidden_size // self.tp_factor
        self.num_links = num_links
        self.sp_topology = sp_topology

        self.mtp_predictor = mtp_predictor
        self.num_mtp_levels = num_mtp_levels
        # The MoE layers' implementation (tt/moe_impl.py; one for the whole model, the MTP layer's included): the MoE
        # block takes a packed forward's padding as a MoEBlockPacking, TtMoe as a PackedPadding (forward_packed;
        # TtPrefillRuntime's traced path).
        mtp_layer = getattr(getattr(mtp_predictor, "module", None), "layer", None)
        self.moe_is_block = any(getattr(layer, "moe_block", False) for layer in [*self.layers, mtp_layer])
        self._trace_controller = None
        self._zero_indices = {}  # _pack_chunk_indices: persistent zero top-k blocks for traced empty positions
        if mtp_predictor is not None:
            assert is_last_rank and not kv_only_last_layer, (
                "MTP is seeded by h^0 = model.norm(trunk output) and needs the LM head for the last "
                "chunk's generated tokens; both live only on a last rank that builds the tail"
            )
            assert padding_side == "right", (
                f"MTP assumes right padding, got padding_side={padding_side!r}. Under left padding "
                "the last chunk's generated ids are written at positions actual_end + k, which land "
                "in the middle of the padding instead of after the last real token. It does not "
                "raise -- it just produces the wrong embedding window."
            )
            assert mtp_predictor.first_cache_slot == num_layers, (
                f"MTP writes KV slots [first_cache_slot, first_cache_slot + K); it must start where "
                f"the trunk's slots end, at {num_layers}, not {mtp_predictor.first_cache_slot} -- "
                "otherwise the levels overwrite trunk layers or leave a hole"
            )
            if self.indexer_types is not None:
                assert len(self.indexer_types) > mtp_predictor.layer_idx, (
                    f"config.indexer_types has {len(self.indexer_types)} entries and does not cover "
                    f"MTP layer {mtp_predictor.layer_idx}. indexer_layer_is_reused() then falls "
                    "through its out-of-range guard, so the level gets a real indexer by accident "
                    "rather than by declaration, and full_indexer_rank() sizes the index cache one "
                    "slot short. Call enable_mtp_indexer_slot(config, layer_idx) before building the "
                    "predictor -- on a COPY, since config_only is lru_cached and this mutates."
                )
            mtp_rows = getattr(mtp_predictor.module.layer.mla, "max_seq_len", None)
            assert not is_chunked or mtp_rows in (None, self.kv_cache_seq_len), (
                f"the MTP block addresses {mtp_rows} positions per KVPE slot but the stage's slots hold "
                f"{self.kv_cache_seq_len}; build the predictor with max_seq_len=stage_kv_cache_seq_len(...)"
            )
            mtp_stride = getattr(mtp_predictor.module.layer.mla, "layer_num", None)
            assert mtp_stride in (None, self.num_kvpe_cache_layers), (
                f"the MTP block strides users by {mtp_stride} but the trunk blocks stride by "
                f"{self.num_kvpe_cache_layers}; build the predictor with "
                f"layer_num={self.num_kvpe_cache_layers} (it reaches TtPrefillBlock through "
                "TtMTPModule's **block_kwargs)"
            )
            assert self.embed is not None, "MTP needs the embedding table on this rank (see --- Embedding ---)"
        self._mtp_sp_rank = (
            build_sp_rank_tensor(mesh_device, self.sp_factor, self.mesh_shape, sp_axis)
            if mtp_predictor is not None and self.sp_factor > 1
            else None
        )

        logger.info(f"TtPrefillTransformer construction complete ({num_layers} layers)")

    def _build_schedule(self, config, state_dict: dict, num_links: int, tp_topology, tp_axis: int):
        """(steps, gates): the blocks' execution order as ``LoopStep``s and the damp gates, ``{loop pass: gate}``.

        Without loop fields in ``config`` every block runs once, in order. With them (GLM-5.4: layers
        loop_first_layer..loop_last_layer run loop_count times with shared weights), the order is the reference
        ``loop_schedule`` restricted to this instance's layers and loop passes: prelude, then per loop pass the
        loop's blocks (the same TtPrefillBlock objects every pass) and that pass's gate, then coda. Gate k reads the
        pass input x_{k-1} and the pass output h_k (A1c); its weights are ``state_dict["loop_gates"][k - 1]``
        (``synthetic_gates`` form), always host tensors.

        An instance holds the whole loop or none of it, and runs a contiguous run of its passes (``loop_passes``):
        a pipeline stage holds whole loop passes (GLM-5.4: G1 pass 1, G2 pass 2). Prelude layers need pass 1 to
        follow on the same instance, coda layers the last pass to precede them.
        """
        first, end = self.first_layer_idx, self.first_layer_idx + self.num_layers
        plain = [LoopStep("layer", 0, i) for i in range(first, end)]
        count = loop_count(config)
        holds_loop = count > 0 and not (config.loop_last_layer < first or config.loop_first_layer >= end)
        if not holds_loop:
            if self._loop_passes:
                raise ValueError(f"layers {first}..{end - 1} hold no loop layer to run passes {self._loop_passes} of")
            return plain, {}
        loop_first, loop_last = config.loop_first_layer, config.loop_last_layer
        if not (first <= loop_first and loop_last < end):
            raise NotImplementedError(
                f"layers {first}..{end - 1} hold part of the loop {loop_first}..{loop_last}; an instance runs the "
                "whole loop or none of it"
            )
        passes = tuple(range(1, count + 1)) if self._loop_passes is None else self._loop_passes
        if not passes or list(passes) != list(range(passes[0], passes[0] + len(passes))) or passes[-1] > count:
            raise ValueError(f"loop passes {passes} are not a contiguous run of 1..{count}")
        if first < loop_first and passes[0] != 1:
            raise ValueError(f"prelude layers {first}..{loop_first - 1} must precede loop pass 1, not {passes}")
        if end - 1 > loop_last and passes[-1] != count:
            raise ValueError(f"coda layers {loop_last + 1}..{end - 1} must follow loop pass {count}, not {passes}")
        if self.kv_only_last_layer and loop_last == end - 1:
            raise ValueError("a kv-only last layer cannot be a loop layer: its pass-1 output feeds pass 2")
        gate_weights = state_dict.get("loop_gates")
        if gate_weights is None or len(gate_weights) != count:
            raise ValueError(
                f"the loop runs {count} passes, so state_dict['loop_gates'] needs {count} gate weight "
                f"dicts, got {None if gate_weights is None else len(gate_weights)}"
            )
        steps = [
            s
            for s in loop_schedule(config.num_hidden_layers, loop_first, loop_last, count)
            if (s.loop_pass in passes if s.loop_pass else first <= s.layer < end)
        ]
        gates = {
            k: TtDampGate(
                self.mesh_device,
                gate_weights[k - 1],
                eps=config.rms_norm_eps,
                tp_axis=tp_axis,
                num_links=num_links,
                topology=tp_topology,
            )
            for k in passes
        }
        logger.info(
            f"GLM-5.4 loop: layers {loop_first}..{loop_last} x{count}, this instance runs passes {passes}, "
            f"gate widths {[g.width for g in gates.values()]}"
        )
        return steps, gates

    def set_trace_controller(self, controller):
        """Attach (or clear with None) a SubDeviceTraceController on every layer's MoE, so a ttnn
        trace captured over forward() is split at the shared-expert/dispatch sub-device boundaries
        (see utils/sub_device_trace.py). Pass None to restore plain eager load/clear.

        Both dense-MLA and sparse/DSA (indexer) models are traceable: the indexer ops
        (ring_indexer_score_dsa, topk_large_indices) read their per-chunk scalars on-device from the
        metadata tensors, so a replay derives each chunk's causal window instead of reusing the
        captured one."""
        self._trace_controller = controller
        for layer in self._trace_blocks():
            layer.set_trace_controller(controller)

    def set_tp_shard_kv(self, tp_shard_kv: Optional[bool]):
        """Switch every layer's KV layout; the cache passed to forward() must be allocated to match."""
        for layer in self.layers:
            layer.mla.set_tp_shard_kv(tp_shard_kv)

    def release_sub_device_managers(self):
        """Remove every MoE-created overlap sub-device manager and free the MTP SP-rank tensor before closing the
        mesh device. Ensures none is loaded first (clear is idempotent). Leaving managers registered at mesh close
        has been observed to segfault the teardown. Safe/idempotent — call once at end of a run."""
        self.mesh_device.clear_loaded_sub_device_manager()
        for layer in self._trace_blocks():
            layer.release_sub_device_managers()
        if self._mtp_sp_rank is not None:
            ttnn.deallocate(self._mtp_sp_rank)
            self._mtp_sp_rank = None

    def _trace_blocks(self) -> list:
        """Every block a captured forward runs, the shared MTP block included."""
        blocks = list(self.layers)
        if self.mtp_predictor is not None:
            blocks.append(self.mtp_predictor.module.layer)
        return blocks

    def _to_host(self, tt_tensor):
        """Bring SP+TP sharded tensor to host as [1, seq, emb] bfloat16."""
        # Sequence concatenates over the SP axis and the embedding over the TP axis.
        dims = (-2, -1) if self.sp_axis == 0 else (-1, -2)
        host = ttnn.to_torch(
            tt_tensor,
            mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh_device, dims=dims, mesh_shape=self.mesh_device.shape),
        ).to(torch.bfloat16)
        if len(tt_tensor.shape) == 4:
            host = host.squeeze(0)
        return host

    @property
    def num_layer_passes(self) -> int:
        """Block runs per forward, one layer ack each: num_layers, plus a loop's later passes."""
        return sum(1 for s in self.steps if s.kind == "layer")

    @property
    def receives_loop_handoff(self) -> bool:
        """A stage running the loop only in passes >= 2 (GLM-5.4 G2): its loop layers read pass 1's KV (a copy in
        this stage's cache) at pass 1's top-k, both sent by the previous pass's stage (tt/loop_handoff.py)."""
        return bool(self.loop_gates) and runs_only_later_loop_passes(self._loop_passes)

    @property
    def sends_loop_handoff(self) -> bool:
        """A stage whose last loop pass is not the loop's last (GLM-5.4 G1): the next pass runs downstream."""
        return bool(self.loop_gates) and max(self.loop_gates) < self._loop_count

    @property
    def receives_indexer_indices(self) -> bool:
        # A loop pass-2 stage receives its top-k in the loop handoff, not as one inherited set.
        return (
            self.indexer_types is not None
            and self.indexer_types[self.first_layer_idx] == "shared"
            and not self.receives_loop_handoff
        )

    def _pass2_presends_next(self, k: int) -> bool:
        """Whether loop pass-2 step ``k`` pre-sends for the next step: that step is this instance's pass-2 run of the
        next layer and reuses the same pass-1 top-k set (A5), so it pushes the same rows (ttMLA._two_bank_attn)."""
        step = self.steps[k]
        nxt = self.steps[k + 1] if k + 1 < len(self.steps) else None
        return (
            nxt is not None
            and nxt.kind == "layer"
            and nxt.loop_pass == step.loop_pass
            and nxt.layer == step.layer + 1
            and pass1_index_set(self._model_config, nxt.layer) == pass1_index_set(self._model_config, step.layer)
        )

    @property
    def forwards_indexer_indices(self) -> bool:
        next_idx = self.first_layer_idx + self.num_layers
        return (
            not self.is_last_rank
            and not self.sends_loop_handoff
            and self.indexer_types is not None
            and next_idx < len(self.indexer_types)
            and self.indexer_types[next_idx] == "shared"
        )

    def indexer_indices_shape(self) -> tuple:
        """Per-chip shape of the top-k indices one pipeline boundary carries: one chunk's, or for a packed
        forward its ``forward_chunks`` chunks' stacked chunk-major along rows (chunk k at rows
        [k * r, (k + 1) * r), r the one-chunk row count), in pack order."""
        _, _, rows, k = self.layers[0].mla.indexer_indices_shape()
        return (1, 1, rows * self.forward_chunks, k)

    def _pack_chunk_indices(self, per_chunk: list, traced: bool = False) -> ttnn.Tensor:
        """Stack per-chunk top-k indices chunk-major along rows (indexer_indices_shape()). An empty chunk has
        none; its rows are zeros, which the next rank never reads (it skips that chunk's attention, or runs it
        in the scratch slot in a traced forward with every position running)."""
        real = next(t for t in per_chunk if t is not None)
        if not traced or all(t is not None for t in per_chunk):
            parts = [t if t is not None else ttnn.zeros_like(real) for t in per_chunk]
            packed = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
            for t, part in zip(per_chunk, parts):
                if t is None:
                    ttnn.deallocate(part)
            return packed
        # Traced form with empty positions: zeros_like writes from the host, which a capture refuses, so empties take
        # one persistent read-only zero block, built by the warm pass of the same forward.
        key = (tuple(real.shape), real.dtype, real.layout)
        zero = self._zero_indices.get(key)
        if zero is None:
            zero = self._zero_indices[key] = ttnn.zeros_like(real)
        parts = [t if t is not None else zero for t in per_chunk]
        return parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)

    @staticmethod
    def _split_chunk_indices(packed: ttnn.Tensor, n: int) -> list:
        """Inverse of _pack_chunk_indices: chunk k's rows of a packed indices tensor."""
        rows = packed.shape[2] // n
        assert rows * n == packed.shape[2], f"{packed.shape[2]} index rows do not split into {n} chunks"
        if n == 1:
            return [packed]
        return [ttnn.slice(packed, (0, 0, k * rows, 0), (1, 1, (k + 1) * rows, packed.shape[-1])) for k in range(n)]

    def forward(
        self,
        token_ids: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        actual_isl: int,
        return_intermediates: bool = False,
        read_profiler: bool = False,
        d2h_service=None,
        metadata_msg: Optional[ttnn.Tensor] = None,
        on_layer_complete: Optional[Callable[[int], None]] = None,
        on_layer_hidden: Optional[Callable[[int, ttnn.Tensor], None]] = None,
        actual_start: Optional[int] = None,
        actual_end: Optional[int] = None,
        cache_user_id: int = 0,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        metadata: Optional[ttnn.Tensor] = None,
        mtp_union=None,
        on_mtp_complete: Optional[Callable] = None,
        input_is_embedded: bool = False,
        provided_levels: int = 0,
        mtp_geometry=None,
        seed_indexer_indices: Optional[ttnn.Tensor] = None,
        chunks: Optional[list] = None,
        mtp_unions: Optional[list] = None,
    ):
        """
        Forward pass: [embed] -> [block x N]. The populated KV cache is the output.

        Pipeline-parallel ranks run a slice of this: the embedding runs only on the
        first rank and only the last rank ends the forward (there is no norm / LM-head /
        sampling tail: decode owns the processing), so the input and output are dual-mode
        (see Args/Returns).

        Args:
            token_ids: on the first rank, [1, 1, seq_len_per_chip] uint32 SP-sharded
                token IDs to embed; on a non-first rank, the [1, 1, seq_per_chip,
                emb_dim/tp] hidden-state activation handed over from the previous rank.
                With `input_is_embedded` it is that activation on the first rank too.
            kvpe_cache: externally created KVPE cache [num_layers, 1, seq_len_local, head_dim];
                        each layer writes to its own slot via cache_layer_idx
            index_kv_cache: sparse-DSA (v3.2 / GLM) — the caller-owned, layer-stacked block-cyclic indexer
                        key cache [num_users * num_layers, 1, T, D_idx] (SP-sharded on the seq axis), same
                        ownership as kvpe_cache. Required for EVERY sparse forward — chunked AND single-shot
                        (folded onto the block-cyclic path); the indexer never self-allocates it. None only
                        for dense (non-sparse) variants.
            return_intermediates: if True, sync + snapshot to host after each stage
            read_profiler: if True, read TTNN profiler after each layer to avoid profiler buffer overflows
            d2h_service: optional service used to send a layer-ack completion signal back to host once
                        each layer's KV cache has been populated on device. When set, each block zeros the
                        cache pad window and enqueues the ack via the outbound_socket_service_sync device op
                        on the same CQ (no host sync). When None, no ack or zeroing.
            metadata_msg: the chunk's PrefillMetadata device tensor sent as each ack record; required when
                        d2h_service is set.
            on_layer_complete: the HOST-callback alternative to d2h_service (used by pipelined prefill's
                        layer-completion router). Called as on_layer_complete(layer_idx) after the same
                        pad-zero, but with a device sync first. Wire one or the other, never both.
            on_layer_hidden: optional tap fired at the END of each block with (GLOBAL layer index, block
                        output activation). Read-only — see tt_prefill_block.forward.
            mtp_union: an `MTPUnionEmbedding` holding this chunk's embedded trunk and lookahead rows
                        per chip, out of which each MTP level slices its own window. None disables MTP.
            provided_levels: how many leading MTP levels already have their lookahead token in the ids
                        that arrived; the levels above that generate one on device. Set by the runner.
            on_mtp_complete: tap fired once with (MTPPredictorOutput, generated_tokens), so the trunk's
                        return arity is the same whether or not MTP ran.
            input_is_embedded: the first rank's `token_ids` is ALREADY the embedding, so skip the
                        gather. Set by the device MTP path, which embeds the trunk rows itself.
            mtp_geometry: an `MTPTraceGeometry` the caller refreshed for this chunk. The MTP levels then
                        take every per-chunk decision from device tensors, so the forward can be captured;
                        `provided_levels` is ignored (the geometry carries it).
            seed_indexer_indices: GLM-5.3 indexer reuse across a pipeline boundary. When this rank's first
                        layer is ``shared``, the upstream rank's last ``full`` layer top-k indices (shape
                        indexer_indices_shape()), reused by every leading ``shared`` layer. When
                        forwards_indexer_indices is set, this rank's last ``full`` layer indices are left in
                        last_indexer_indices for the caller to send downstream.
            chunks: a packed forward's PrefillChunk list (forward_chunks of them, see forward_packed).
                        token_ids then holds every chunk's rows back to back on each SP chip, and the chunk
                        list replaces actual_isl / actual_start / actual_end / cache_user_id, and
                        on_layer_complete is called as (layer_idx, chunk), once per non-empty chunk. A
                        pipeline rank takes and leaves its indexer indices packed (indexer_indices_shape()).
                        d2h_service then sends nothing: it only has each chunk's KV pad window zeroed, the
                        caller sending the forward's acks once it is done.
            mtp_unions: a packed forward's MTP input, one `MTPUnionEmbedding` per chunk position (see
                        forward_packed); `provided_levels` is then one count per chunk.

        Returns:
            On a non-last rank: the hidden-state activation tensor to hand to the next rank.

            On the last rank (and single-rank): the intermediates dict when
            return_intermediates=True ("embed" on the first rank, then "layer_i" for every
            layer that produced a hidden state; a kv-only last layer adds none, and MTP adds
            "norm" for h^0), otherwise None. No token is produced: the populated KV cache is
            the output.
        """
        # The two ack transports are mutually exclusive: the block takes the d2h_service branch and would
        # silently drop on_layer_complete, so a caller wiring both would get half the acks it asked for
        # with no diagnostic. The runner's single-rank and pipeline branches are disjoint today; keep it so.
        assert d2h_service is None or on_layer_complete is None, (
            "d2h_service and on_layer_complete are mutually exclusive ack transports; the block takes "
            "d2h_service and would silently drop on_layer_complete"
        )
        if chunks is not None:
            assert (
                metadata is None and mtp_union is None
            ), "a packed forward reads no single-chunk metadata, and takes its MTP input per chunk (mtp_unions)"
            return self.forward_packed(
                token_ids,
                kvpe_cache,
                chunks,
                seed_indexer_indices=seed_indexer_indices,
                # A packed forward's D2H acks go out once it is done (TtPrefillRuntime.prefill_forward); here
                # the service only asks for each chunk's KV pad window to be zeroed as it is written.
                zero_pad=d2h_service is not None,
                index_kv_cache=index_kv_cache,
                return_intermediates=return_intermediates,
                read_profiler=read_profiler,
                on_layer_complete=on_layer_complete,
                on_layer_hidden=on_layer_hidden,
                input_is_embedded=input_is_embedded,
                mtp_unions=mtp_unions,
                provided_levels=provided_levels if mtp_unions is not None else None,
            )
        assert mtp_unions is None, "mtp_unions is a packed forward's (chunks=...) MTP input"

        if mtp_union is not None:
            assert self.mtp_predictor is not None, "MTP input passed but this transformer has no mtp_predictor"
            assert mtp_union.num_levels == self.num_mtp_levels, (
                f"union carries {mtp_union.num_levels} levels, predictor runs {self.num_mtp_levels}; "
                "the runner and the runtime disagree on PREFILL_MTP_LEVELS"
            )

        # Chunked prefill ([actual_start, actual_end) set) uses the prebuilt whole-cache indexed rope
        # and writes this chunk at the actual_start offset of user cache_user_id's slot; the single-shot
        # path builds per-call rope for this seq_len.
        if actual_start is not None or metadata is not None:
            # metadata path: per-chunk actual_start/actual_end live on-device in the metadata tensor
            # (read by the trace-safe MLA ops), so actual_start is None here -- still chunked prefill,
            # still the prebuilt whole-cache indexed rope.
            assert self.is_chunked, "chunked prefill (actual_start or metadata) requires is_chunked=True"
            rope_tensors = self.indexed_rope
        elif self._has_indexer:
            # Sparse single-shot is folded onto the block-cyclic path (one full-seq chunk at offset 0),
            # so it uses the indexed rope tables just like the chunked path.
            rope_tensors = self.indexed_rope
        else:
            rope_tensors = self.rope_setup.get_rope_tensors(self.seq_len)
        intermediates = {} if return_intermediates else None

        if self.is_first_rank and not input_is_embedded:
            h = self.embed(token_ids)  # [1, seq_per_chip, emb_dim/tp]
            h = ttnn.unsqueeze_to_4D(h)  # [1, 1, seq_per_chip, emb_dim/tp]
            if return_intermediates:
                ttnn.synchronize_device(self.mesh_device)
                intermediates["embed"] = self._to_host(h)
        else:
            h = token_ids

        # GLM-5.3 reuse: hold the most recent "full" layer's top-k indices and inject them into the
        # following "shared" layers. reuse=False (no indexer_types) leaves the call + 2-tuple return
        # exactly as before.
        reuse = self.indexer_types is not None
        if reuse:
            assert (
                self.indexer_types[self.first_layer_idx] == "full"
                or seed_indexer_indices is not None
                or self.receives_loop_handoff  # its loop layers take the received sets (self.loop_index_sets)
            ), (
                f"first layer {self.first_layer_idx} is '{self.indexer_types[self.first_layer_idx]}': "
                "a stack starting on a shared layer needs seed_indexer_indices from the upstream rank"
            )
        indexer_indices = seed_indexer_indices if reuse else None
        self.last_indexer_indices = None
        # GLM-5.4 loop: the input of the loop pass in flight (x_{k-1}), held for that pass's gate.
        pass_input = None
        for k, step in enumerate(self.steps):
            if step.kind == "gate":
                name = f"gate{step.loop_pass}"
                signpost(f"forward_{name}_start")
                h = self.loop_gates[step.loop_pass](pass_input, h)
                pass_input = None
                signpost(f"forward_{name}_end")
                if return_intermediates:
                    ttnn.synchronize_device(self.mesh_device)
                    intermediates[name] = self._to_host(h)
                continue
            i = step.layer - self.first_layer_idx
            layer = self.layers[i]
            if step.loop_pass and pass_input is None:  # first block of a loop pass
                pass_input = h
            # A later loop pass reruns the pass-1 block (shared weights) and names its output by pass.
            name = f"layer_{i}" if step.loop_pass <= 1 else f"layer_{i}.pass{step.loop_pass}"
            signpost(f"forward_{name}_start")
            if step.loop_pass >= 2:
                # Loop pass 2 (A2-A6): two-bank attention at the pass-1 group's top-k; no indexer, no pass-1 writes.
                h, _ = layer(
                    h,
                    rope_tensors,
                    kvpe_cache,
                    cache_layer_idx=i,
                    return_intermediates=return_intermediates,
                    on_layer_hidden=on_layer_hidden,
                    actual_start=actual_start,
                    actual_end=actual_end,
                    cache_user_id=cache_user_id,
                    actual_isl=actual_isl,
                    padding_side=self.padding_side,
                    indexer_indices=self.loop_index_sets[pass1_index_set(self._model_config, step.layer)],
                    metadata=metadata,
                    loop_pass2=True,
                    d2h_service=d2h_service,
                    metadata_msg=metadata_msg,
                    on_layer_complete=on_layer_complete,
                    # A later loop pass acks under its own id, never under the pass-1 layer's (pass_schedule).
                    ack_layer_idx=loop_ack_id(step.layer, step.loop_pass, self._num_model_layers),
                    next_step=PushStep(layer_offset=1) if self._pass2_presends_next(k) else None,
                )
                signpost(f"forward_{name}_end")
                if return_intermediates:
                    ttnn.synchronize_device(self.mesh_device)
                    intermediates[name] = self._to_host(h)
                if read_profiler:
                    ttnn.ReadDeviceProfiler(self.mesh_device)
                continue
            mode = self.indexer_types[step.layer] if reuse else "full"
            inject = indexer_indices if (reuse and mode == "shared") else None
            ret = layer(
                h,
                rope_tensors,
                kvpe_cache,
                cache_layer_idx=i,
                return_intermediates=return_intermediates,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
                on_layer_complete=on_layer_complete,
                on_layer_hidden=on_layer_hidden,
                actual_start=actual_start,
                actual_end=actual_end,
                cache_user_id=cache_user_id,
                actual_isl=actual_isl,
                padding_side=self.padding_side,
                indexer_indices=inject,
                return_indexer_indices=reuse,
                index_kv_cache=index_kv_cache,
                metadata=metadata,
            )
            if reuse:
                h, _, new_idx = ret
                if mode == "full" and step.loop_pass == 1:
                    ttnn.copy(new_idx, self.loop_index_sets[pass1_index_set(self._model_config, step.layer)])
                if mode == "full":
                    # Keep the full layer's indices alive through every shared consumer. TP sequence
                    # shards own their top-k allocation; reference replacement releases it when no
                    # consumer holds it. Gathered outputs can alias persistent scratch, so do not
                    # explicitly deallocate the old tensor (it may back new_idx as well).
                    indexer_indices = new_idx
            else:
                h, _ = ret
            signpost(f"forward_{name}_end")
            if self.kv_only_last_layer and i == len(self.layers) - 1:
                # Last layer was kv-only: KV cache filled, migration callback fired, no hidden state
                # produced. Nothing more to run or snapshot; the populated cache is the output.
                return intermediates
            if return_intermediates:
                ttnn.synchronize_device(self.mesh_device)
                intermediates[name] = self._to_host(h)
            if read_profiler:
                ttnn.ReadDeviceProfiler(self.mesh_device)
        if self.forwards_indexer_indices:
            self.last_indexer_indices = indexer_indices
        # Drop the held reference. Python reference counting releases owned top-k allocations after
        # their last consumer; any TP gather scratch remains owned by TT_CCL.
        indexer_indices = None

        # Non-last pipeline ranks stop here: the layer slice's output activation is
        # handed to the next rank, which continues from this hidden state.
        if not self.is_last_rank:
            return h

        if self.norm is not None:
            h = self.norm(h)

            if return_intermediates:
                ttnn.synchronize_device(self.mesh_device)
                intermediates["norm"] = self._to_host(h)

        if return_intermediates and self.is_balanced:
            # Balanced (zigzag) SP shards the sequence in a permuted chunk order; restore the natural
            # order for every host snapshot ("embed" and "layer_i" are all sequence tensors).
            for key, tensor in intermediates.items():
                if isinstance(tensor, torch.Tensor):
                    logger.debug(f"Reordering intermediate {key} with shape {tensor.shape}")
                    intermediates[key] = reverse_reorder_tensor_chunks(tensor, self.chunk_order, seq_dim=-2)

        if mtp_union is not None and mtp_geometry is not None:
            self.run_mtp_traced(
                h,
                kvpe_cache,
                rope_tensors,
                actual_isl,
                union=mtp_union,
                geometry=mtp_geometry,
                on_mtp_complete=on_mtp_complete,
                cache_user_id=cache_user_id,
                actual_start=actual_start,
                actual_end=actual_end,
                padding_side=self.padding_side,
                index_kv_cache=index_kv_cache,
                metadata=metadata,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
                on_layer_complete=on_layer_complete,
                layer_ack_base=self.first_layer_idx + self.mtp_predictor.first_cache_slot,
            )
        elif mtp_union is not None:
            assert actual_start is not None, (
                "MTP needs actual_start on the host to place the rows it generates; the on-device "
                "metadata path keeps actual_start on device and cannot answer that here; pass mtp_geometry"
            )
            mtp_out, mtp_generated = self.run_mtp(
                h,
                kvpe_cache,
                rope_tensors,
                actual_isl,
                union=mtp_union,
                provided_levels=provided_levels,
                cache_user_id=cache_user_id,
                actual_start=actual_start,
                actual_end=actual_end,
                padding_side=self.padding_side,
                index_kv_cache=index_kv_cache,
                metadata=metadata,
                d2h_service=d2h_service,
                metadata_msg=metadata_msg,
                on_layer_complete=on_layer_complete,
                layer_ack_base=self.first_layer_idx + self.mtp_predictor.first_cache_slot,
            )
            if on_mtp_complete is not None:
                on_mtp_complete(mtp_out, mtp_generated)

        return intermediates

    def forward_packed(
        self,
        token_ids: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        chunks: list,
        index_kv_cache: Optional[ttnn.Tensor] = None,
        return_intermediates: bool = False,
        read_profiler: bool = False,
        on_layer_complete: Optional[Callable[[int, object], None]] = None,
        on_layer_hidden: Optional[Callable[[int, ttnn.Tensor], None]] = None,
        input_is_embedded: bool = False,
        metadata: Optional[list] = None,
        padding_config: Optional[PackedPadding] = None,
        seed_indexer_indices: Optional[ttnn.Tensor] = None,
        zero_pad: bool = False,
        mtp_unions: Optional[list] = None,
        provided_levels: Optional[list] = None,
        mtp_geometries: Optional[list] = None,
        active_chunks: Optional[int] = None,
    ):
        """One packed forward of ``chunks`` (PrefillChunk, forward_chunks of them): every layer runs its
        attention half once per non-empty chunk against that chunk's slot and offset, then its FFN half once
        over all rows (TtPrefillBlock.forward_packed). Same inputs and returns as forward() otherwise.

        on_layer_complete fires as (global layer index, chunk) once per non-empty chunk per layer.
        GLM-5.3 indexer reuse is tracked per chunk: each "full" layer's top-k indices go to the following
        "shared" layers of the same chunk. Across a pipeline boundary they travel packed
        (indexer_indices_shape(), chunk-major): ``seed_indexer_indices`` seeds a rank that starts on a
        "shared" layer, and a rank whose successor starts on one leaves its last "full" layer's indices in
        last_indexer_indices.

        ``zero_pad``: zero each chunk's KV pad window after its write without acking it, for a caller that
        sends the D2H acks itself once the forward is done (TtPrefillRuntime.prefill_forward).

        Traced form: ``metadata`` (one ChunkMetadata per chunk position, read on device) and
        ``padding_config`` (the runtime's persistent PackedPadding) replace ``chunks``, which is then None.

        MTP (last rank): ``mtp_unions`` holds one MTPUnionEmbedding per chunk position. Eager, ``provided_levels`` is
        one count per chunk (run_mtp_packed); traced, ``mtp_geometries`` one MTPTraceGeometry per chunk position
        (run_mtp_packed_traced).

        ``active_chunks`` (traced form): only the first ``active_chunks`` positions run their trunk attention half;
        the empty tail passes through (TtPrefillBlock.forward_packed). The MTP layer still runs every position
        (empty ones in the scratch slot).
        """
        assert self.is_chunked, "a packed forward is chunked prefill; build with is_chunked=True"
        assert not self.loop_gates, "a packed forward does not run the GLM-5.4 loop; use forward() per chunk"
        n = len(metadata) if metadata is not None else len(chunks)
        assert n == self.forward_chunks, f"{n} chunks for a model built for {self.forward_chunks}"
        assert (mtp_unions is not None) == (
            self.mtp_predictor is not None and self.is_last_rank
        ), "a last rank running MTP takes mtp_unions, one per chunk position; any other rank takes none"
        assert mtp_unions is None or len(mtp_unions) == n, "packed MTP takes one union per chunk position"
        assert mtp_unions is None or (mtp_geometries is not None) == (
            metadata is not None
        ), "traced packed MTP (metadata) takes mtp_geometries, one per chunk position; eager takes none"
        rope_tensors = self.indexed_rope
        intermediates = {} if return_intermediates else None

        if self.is_first_rank and not input_is_embedded:
            h = ttnn.unsqueeze_to_4D(self.embed(token_ids))  # [1, 1, forward_chunks * chunk_local, emb_dim/tp]
            if return_intermediates:
                ttnn.synchronize_device(self.mesh_device)
                intermediates["embed"] = self._to_host(h)
        else:
            h = token_ids

        # Eager: one MoE padding for every layer of the forward, not one per layer's gate: the MoE block's planner
        # reads the chunks themselves (MoEBlockPacking), TtMoe takes a PackedPadding.
        owned_padding_config = None
        if metadata is None and padding_config is None:
            if self.moe_is_block:
                from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockPacking

                owned_padding_config = MoEBlockPacking(chunks=list(chunks))
            else:
                sp = self.mesh_device.shape[self.sp_axis]
                owned_padding_config = packed_padding(
                    self.mesh_device, chunks, sp, h.shape[2] // n, sp_axis=self.sp_axis
                )
            padding_config = owned_padding_config

        reuse = self.indexer_types is not None
        if reuse:
            assert self.indexer_types[self.first_layer_idx] == "full" or seed_indexer_indices is not None, (
                f"first layer {self.first_layer_idx} is '{self.indexer_types[self.first_layer_idx]}': "
                "a stack starting on a shared layer needs seed_indexer_indices from the upstream rank"
            )
        # Per chunk, from the most recent "full" layer (or the upstream rank's, unpacked).
        indexer_indices = (
            self._split_chunk_indices(seed_indexer_indices, n) if (reuse and seed_indexer_indices is not None) else None
        )
        self.last_indexer_indices = None
        for i, layer in enumerate(self.layers):
            signpost(f"forward_layer_{i}_start")
            mode = self.indexer_types[self.first_layer_idx + i] if reuse else "full"
            ret = layer.forward_packed(
                h,
                rope_tensors,
                kvpe_cache,
                chunks,
                cache_layer_idx=i,
                return_intermediates=return_intermediates,
                on_layer_complete=on_layer_complete,
                on_layer_hidden=on_layer_hidden,
                indexer_indices=indexer_indices if (reuse and mode == "shared") else None,
                return_indexer_indices=reuse,
                index_kv_cache=index_kv_cache,
                metadata=metadata,
                padding_config=padding_config,
                zero_pad=zero_pad,
                active_chunks=active_chunks,
            )
            if reuse:
                h, _, new_indices = ret
                if mode == "full":
                    indexer_indices = new_indices
            else:
                h, _ = ret
            signpost(f"forward_layer_{i}_end")
            if self.kv_only_last_layer and i == len(self.layers) - 1:
                if owned_padding_config is not None:
                    owned_padding_config.deallocate()
                return intermediates
            if return_intermediates:
                ttnn.synchronize_device(self.mesh_device)
                intermediates[f"layer_{i}"] = self._to_host(h)
            if read_profiler:
                ttnn.ReadDeviceProfiler(self.mesh_device)
        if self.forwards_indexer_indices:
            self.last_indexer_indices = self._pack_chunk_indices(indexer_indices, traced=metadata is not None)
        indexer_indices = None

        if mtp_unions is not None:
            # h^0 = model.norm(trunk output), as in forward(); the MTP layer's MoE uses the forward's padding config.
            h_normed = self.norm(h)
            ttnn.deallocate(h)
            if return_intermediates:
                ttnn.synchronize_device(self.mesh_device)
                intermediates["norm"] = self._to_host(h_normed)
            if mtp_geometries is not None:
                self.run_mtp_packed_traced(
                    h_normed,
                    kvpe_cache,
                    rope_tensors,
                    unions=mtp_unions,
                    geometries=mtp_geometries,
                    metadata=metadata,
                    padding_config=padding_config,
                    zero_pad=zero_pad,
                    index_kv_cache=index_kv_cache,
                )
            else:
                self.run_mtp_packed(
                    h_normed,
                    kvpe_cache,
                    rope_tensors,
                    chunks,
                    unions=mtp_unions,
                    provided_levels=provided_levels,
                    padding_config=padding_config,
                    zero_pad=zero_pad,
                    index_kv_cache=index_kv_cache,
                    on_layer_complete=on_layer_complete,
                )
            ttnn.deallocate(h_normed)
        if owned_padding_config is not None:
            owned_padding_config.deallocate()

        if not self.is_last_rank:
            return h
        return intermediates

    def mtp_embed_ids(self, tt_ids: ttnn.Tensor) -> ttnn.Tensor:
        """Gather ``[sp, 1, N]`` uint32 ids into ``[1, 1, N, H/tp]`` bf16 TILE. Does not consume ``tt_ids``."""
        return ttnn.unsqueeze_to_4D(self.embed(tt_ids))

    def mtp_generate_embedding(self, h_normed: ttnn.Tensor, last_row: int) -> ttnn.Tensor:
        """``H^k -> [1, 1, 32*sp, H/tp]``: the greedy next token at ``last_row``, embedded and
        SP-broadcast so every chip can read it. ``last_row`` is the chip-major flat row carrying the
        chunk's last real position, which is ``actual_isl - 1`` only when the chunk starts on a chunk boundary.
        """
        return self._mtp_embed_greedy(h_normed, last_row)

    def _mtp_embed_greedy(self, h_normed: ttnn.Tensor, last_row: Optional[int]) -> ttnn.Tensor:
        assert self.lm_head is not None, "MTP generation needs the LM head (last rank, build_tail)"
        logits, _ = self.lm_head(h_normed, last_row)
        if self.lm_head.is_column_parallel and self.tp_factor > 1:
            full = ttnn.all_gather(
                logits,
                dim=-1,
                cluster_axis=self.tp_axis,
                num_links=self.lm_head.num_links,
                topology=self.lm_head.topology,
            )
            ttnn.deallocate(logits)
            logits = full
        rm_logits = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        ids = ttnn.argmax(rm_logits, dim=-1, keepdim=False)
        ttnn.deallocate(rm_logits)
        emb = self.mtp_embed_ids(ids)
        ttnn.deallocate(ids)
        if self.sp_factor == 1:
            return emb
        gathered = self._mtp_all_gather_sp(emb)
        ttnn.deallocate(emb)
        return gathered

    def mtp_generate_embedding_selected(self, h_normed: ttnn.Tensor, lm_rows: ttnn.Tensor) -> ttnn.Tensor:
        """:meth:`mtp_generate_embedding` with the LM head's input picked on device by the one-hot ``lm_rows``.

        ``lm_rows`` copies the last real row into all 32 rows, so the argmax reads row 0 only.
        """
        assert self.lm_head is not None, "MTP generation needs the LM head (last rank, build_tail)"
        tile = select_rows(lm_rows, h_normed)
        logits, _ = self.lm_head(tile, None)
        ttnn.deallocate(tile)
        rm_logits = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        s = list(rm_logits.shape)
        row = ttnn.slice(rm_logits, [0, 0, 0, 0], [s[0], s[1], 1, s[3]])
        ttnn.deallocate(rm_logits)
        if self.lm_head.is_column_parallel and self.tp_factor > 1:
            # A row-major W gather caps pages at 64 KiB; fold the shard into rows, gather on H, unfold.
            shard = s[3]
            cols = _row_fold_width(shard)
            folded = ttnn.reshape(row, [s[0], s[1], shard // cols, cols])
            full = ttnn.all_gather(
                folded,
                dim=-2,
                cluster_axis=self.tp_axis,
                num_links=self.lm_head.num_links,
                topology=self.lm_head.topology,
            )
            ttnn.deallocate(folded)
            row = ttnn.reshape(full, [s[0], s[1], 1, shard * self.tp_factor])
        ids = ttnn.argmax(row, dim=-1, keepdim=False)
        ttnn.deallocate(row)
        tile_ids = ttnn.repeat(ids, ttnn.Shape([1] * (len(ids.shape) - 1) + [ttnn.TILE_SIZE]))
        ttnn.deallocate(ids)
        emb = self.mtp_embed_ids(tile_ids)
        ttnn.deallocate(tile_ids)
        if self.sp_factor == 1:
            return emb
        gathered = self._mtp_all_gather_sp(emb)
        ttnn.deallocate(emb)
        return gathered

    def _mtp_all_gather_sp(self, rows: ttnn.Tensor) -> ttnn.Tensor:
        """``[1, 1, 32, H/tp]`` per chip -> ``[1, 1, 32*sp, H/tp]`` on every chip, in SP order."""
        return ttnn.all_gather(
            rows, dim=-2, cluster_axis=self.sp_axis, num_links=self.num_links, topology=self.sp_topology
        )

    def _mtp_build_generation(
        self, union, actual_isl: int, actual_start: int, actual_end: int, *, provided_levels: int = 0
    ):
        """The :class:`MTPDeviceGeneration` for levels ``[provided_levels, K)``: one keep mask and one
        one-hot selector per generated level. A level below ``provided_levels`` gets no selector.
        """
        assert not self.is_balanced, (
            "MTP device generation is block-cyclic only: under is_balanced a chip's union is not a "
            "contiguous position range, so 'the rows holding position actual_end + k' is not one row "
            "per chip. Chunked prefill passes is_balanced=False throughout."
        )
        assert (
            actual_end - actual_start == actual_isl
        ), f"actual_end - actual_start = {actual_end - actual_start} != actual_isl {actual_isl}"
        last_row = rotated_row_of_position(actual_start, self.sp_factor, self.seq_len // self.sp_factor, actual_end - 1)
        assert (
            last_row is not None
        ), f"the chunk at {actual_start} does not carry its own last real position {actual_end - 1}"
        device_id, local_token_id = global_to_local_token_id(
            last_row, self.sp_factor, self.seq_len, is_balanced=self.is_balanced
        )
        source_row = device_id * ttnn.TILE_SIZE + local_token_id % ttnn.TILE_SIZE
        geom = dict(
            mesh_device=self.mesh_device,
            sp_factor=self.sp_factor,
            chunk_size=self.seq_len,
            mesh_shape=self.mesh_shape,
            sp_axis=self.sp_axis,
            num_mtp_tokens=union.num_mtp_tokens,
            num_levels=self.num_mtp_levels,
            chunk_start=actual_start,
            actual_end=actual_end,
        )
        generated = range(provided_levels, self.num_mtp_levels)
        keep_mask = build_mtp_generation_keep_mask(**geom, emb_dim_per_chip=self.emb_dim_per_chip, levels=generated)
        selects = [
            build_mtp_generation_select(**geom, level=k, source_row=source_row) if k in generated else None
            for k in range(self.num_mtp_levels)
        ]
        return MTPDeviceGeneration(keep_mask, selects, embed_fn=lambda h: self.mtp_generate_embedding(h, last_row))

    def run_mtp(
        self,
        h_normed: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        rope_tensors: dict,
        actual_isl: int,
        *,
        union,
        provided_levels: int = 0,
        **fwd_kwargs,
    ):
        """Run the K MTP levels off ``h^0``. Returns ``(MTPPredictorOutput, generated_tokens)``.

        Only levels ``[provided_levels, K)`` generate their lookahead token on device; the rest slice
        the union. ``fwd_kwargs`` reaches every level's block, minus the predictor-owned cache slot.
        """
        assert self.mtp_predictor is not None, "run_mtp called on a transformer built without an mtp_predictor"
        assert union is not None, "run_mtp needs this chunk's MTPUnionEmbedding"
        assert (
            0 <= provided_levels <= self.num_mtp_levels
        ), f"provided_levels {provided_levels} outside [0, {self.num_mtp_levels}]"
        split_lookahead = MTPSplitChipLookahead.for_chunk_start(
            fwd_kwargs["actual_start"],
            self.seq_len // self.sp_factor,
            self.sp_factor,
            self._mtp_sp_rank,
            self._mtp_all_gather_sp,
            chunk_end=fwd_kwargs["actual_end"],
            num_levels=self.num_mtp_levels,
        )
        generation = None
        try:
            union.set_split_chip_lookahead(split_lookahead)
            if provided_levels < self.num_mtp_levels:
                generation = self._mtp_build_generation(
                    union,
                    actual_isl,
                    fwd_kwargs["actual_start"],
                    fwd_kwargs["actual_end"],
                    provided_levels=provided_levels,
                )
            source = MTPDeviceEmbedSource(
                union,
                generation=generation,
                provided_levels=provided_levels,
            )
            fwd_kwargs["actual_isl"] = actual_isl
            out = self.mtp_predictor.forward(source, h_normed, rope_tensors, kvpe_cache, **fwd_kwargs)
        finally:
            if generation is not None:
                generation.deallocate()
            if split_lookahead is not None:
                union.set_split_chip_lookahead(None)
                split_lookahead.deallocate()
        return out, source.generated_tokens

    def run_mtp_packed(
        self,
        h_normed: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        rope_tensors: dict,
        chunks: list,
        *,
        unions: list,
        provided_levels: Optional[list] = None,
        **fwd_kwargs,
    ) -> None:
        """:meth:`run_mtp` over a packed forward's chunks, ``h_normed`` holding every chunk's rows back to back.

        Each level's input is built per chunk from that chunk's own union (and, from its ``provided_levels`` up, the
        token generated from its rows), so no window reads another user's rows. The level then runs once over every
        chunk's rows, attention per chunk (TtPrefillBlock.forward_packed). The level outputs are freed here.
        """
        assert self.mtp_predictor is not None, "run_mtp_packed called on a transformer built without an mtp_predictor"
        n = len(chunks)
        assert len(unions) == n, f"{len(unions)} unions for {n} chunks"
        num_levels = self.num_mtp_levels
        levels = [0] * n if provided_levels is None else list(provided_levels)
        assert len(levels) == n and all(
            0 <= p <= num_levels for p in levels
        ), f"provided_levels {levels} for {n} chunks outside [0, {num_levels}]"
        rows = h_normed.shape[2] // n
        assert rows * n == h_normed.shape[2], f"{h_normed.shape[2]} rows do not split into {n} chunks"

        sources, generations, lookaheads = [], [], []
        try:
            for chunk, union, provided in zip(chunks, unions, levels):
                if chunk.is_empty:
                    sources.append(MTPDeviceEmbedSource(union, provided_levels=num_levels))
                    continue
                split = MTPSplitChipLookahead.for_chunk_start(
                    chunk.actual_start,
                    self.seq_len // self.sp_factor,
                    self.sp_factor,
                    self._mtp_sp_rank,
                    self._mtp_all_gather_sp,
                    chunk_end=chunk.actual_end,
                    num_levels=num_levels,
                )
                union.set_split_chip_lookahead(split)
                lookaheads.append((union, split))
                generation = None
                if provided < num_levels:
                    generation = self._mtp_build_generation(
                        union,
                        chunk.actual_end - chunk.actual_start,
                        chunk.actual_start,
                        chunk.actual_end,
                        provided_levels=provided,
                    )
                    generations.append(generation)
                sources.append(MTPDeviceEmbedSource(union, generation=generation, provided_levels=provided))

            def get_embed(level, h):
                s = list(h.shape)
                parts = []
                for k, source in enumerate(sources):
                    generates = source.generation is not None and level >= source.provided_levels
                    # Generation reads the chunk's own rows: the LM head picks its last real row out of them.
                    h_k = ttnn.slice(h, [0, 0, k * rows, 0], [s[0], s[1], (k + 1) * rows, s[3]]) if generates else None
                    parts.append(source(level, h_k))
                    if h_k is not None:
                        ttnn.deallocate(h_k)
                embed = ttnn.concat(parts, dim=2)
                for part in parts:
                    ttnn.deallocate(part)
                return embed

            out = self.mtp_predictor.forward(
                get_embed,
                h_normed,
                rope_tensors,
                kvpe_cache,
                chunks=chunks,
                layer_ack_base=self.first_layer_idx + self.mtp_predictor.first_cache_slot,
                **fwd_kwargs,
            )
            for t in {id(t): t for t in (*out.x, *out.out, *out.out_head_normed) if t is not None}.values():
                if t.is_allocated():
                    ttnn.deallocate(t)
        finally:
            for generation in generations:
                generation.deallocate()
            for union, split in lookaheads:
                union.set_split_chip_lookahead(None)
                if split is not None:
                    split.deallocate()

    def run_mtp_packed_traced(
        self,
        h_normed: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        rope_tensors: dict,
        *,
        unions: list,
        geometries: list,
        **fwd_kwargs,
    ) -> None:
        """:meth:`run_mtp_packed` with no per-chunk host branch, as :meth:`run_mtp_traced` is to :meth:`run_mtp`.

        Chunk k's level input comes from its own union and ``geometries[k]``. Captured twice: "generate" (every
        chunk runs the generation chain; MTPTraceGeometry.write(full=True) zeroes what a provided level would not
        patch) and "provided" (no chunk generates). The level outputs are freed here."""
        assert self.mtp_predictor is not None, "run_mtp_packed_traced on a transformer built without an mtp_predictor"
        assert not self.is_balanced, "MTP device generation is block-cyclic only"
        n = len(unions)
        assert len(geometries) == n, f"{len(geometries)} geometries for {n} chunk positions"
        rows = h_normed.shape[2] // n
        assert rows * n == h_normed.shape[2], f"{h_normed.shape[2]} rows do not split into {n} chunks"
        all_gather_sp = self._mtp_all_gather_sp if self.sp_factor > 1 else None

        def run(generate: bool):
            sources = [
                MTPTraceEmbedSource(
                    union,
                    geometry,
                    embed_fn=(lambda h, g=geometry: self.mtp_generate_embedding_selected(h, g.lm_rows))
                    if generate
                    else None,
                    all_gather_sp=all_gather_sp,
                )
                for union, geometry in zip(unions, geometries)
            ]

            def get_embed(level, h):
                s = list(h.shape)
                parts = []
                for k, source in enumerate(sources):
                    h_k = ttnn.slice(h, [0, 0, k * rows, 0], [s[0], s[1], (k + 1) * rows, s[3]]) if generate else None
                    parts.append(source(level, h_k))
                    if h_k is not None:
                        ttnn.deallocate(h_k)
                embed = ttnn.concat(parts, dim=2)
                for part in parts:
                    ttnn.deallocate(part)
                return embed

            out = self.mtp_predictor.forward(
                get_embed,
                h_normed,
                rope_tensors,
                kvpe_cache,
                chunks=None,
                layer_ack_base=self.first_layer_idx + self.mtp_predictor.first_cache_slot,
                **fwd_kwargs,
            )
            for t in {id(t): t for t in (*out.x, *out.out, *out.out_head_normed) if t is not None}.values():
                if t.is_allocated():
                    ttnn.deallocate(t)
            # The next variant must start from the row blocks, not this one's temporaries.
            for union in unions:
                union.drop_derived()

        if self._trace_controller is None:
            run(generate=True)
            return
        assert not any(u.has_derived for u in unions), "the variants share the unions' row blocks only"
        self._trace_controller.capture_variants({"generate": lambda: run(True), "provided": lambda: run(False)})

    def run_mtp_traced(
        self,
        h_normed: ttnn.Tensor,
        kvpe_cache: MlaKvCache,
        rope_tensors: dict,
        actual_isl: int,
        *,
        union,
        geometry,
        on_mtp_complete: Optional[Callable] = None,
        **fwd_kwargs,
    ) -> None:
        """:meth:`run_mtp` with no per-chunk host branch: each level generates, and ``geometry`` masks
        what eager would have skipped. Under a trace controller it is captured twice, and the replay runs
        "provided" (no generation) for chunks whose levels are all provided, else "generate". The level
        outputs are freed here, so a capture holds none past its end.
        """
        assert self.mtp_predictor is not None, "run_mtp_traced called on a transformer built without an mtp_predictor"
        assert not self.is_balanced, "MTP device generation is block-cyclic only"
        fwd_kwargs["actual_isl"] = actual_isl
        all_gather_sp = self._mtp_all_gather_sp if self.sp_factor > 1 else None

        def run(embed_fn, blend=True):
            source = MTPTraceEmbedSource(union, geometry, embed_fn=embed_fn, all_gather_sp=all_gather_sp, blend=blend)
            out = self.mtp_predictor.forward(source, h_normed, rope_tensors, kvpe_cache, **fwd_kwargs)
            if on_mtp_complete is not None:
                on_mtp_complete(out, source.generated_tokens)
            for t in {id(t): t for t in (*out.x, *out.out, *out.out_head_normed) if t is not None}.values():
                if t.is_allocated():
                    ttnn.deallocate(t)
            # The next variant must start from the row blocks, not this one's temporaries.
            union.drop_derived()

        generate = lambda: run(lambda h: self.mtp_generate_embedding_selected(h, geometry.lm_rows))
        if self._trace_controller is None:
            generate()
            return
        assert not union.has_derived, "the variants share the union's row blocks only"
        variants = {"generate": generate, "provided": lambda: run(None)}
        if geometry.has_split_chip:
            # On chip-aligned chunks the split-chip blend is the identity, so skip it.
            variants["provided_aligned"] = lambda: run(None, blend=False)
        self._trace_controller.capture_variants(variants)
