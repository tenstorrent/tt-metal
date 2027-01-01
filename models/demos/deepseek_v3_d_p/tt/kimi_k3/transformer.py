# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Kimi-K3 layer stack.

Owns the three things a hybrid AttnRes model needs and `TtPrefillTransformer` has no place for: the
schedule that says which layers are MLA, the KDA carries, and the residual the blocks talk to. Every
leaf below it is the shared one — `TtParallelEmbedding`, `TtDistributedRmsNorm`, and the blocks' own
`ttMLA` / `TtMoe` / `TtFfn`. The LM head is deliberately absent so far: the bring-up gates compare
per-layer residuals and the KV cache against the golden traces, and logits only enter at the very
end.

The residual is injected rather than chosen here. `PlainResidualStream` is the bring-up arm: it
reproduces `ttnn.add` exactly, so a K3 run can be scored layer by layer with AttnRes out of the
picture, and a failure is then a KDA, norm, MoE or MLA failure and nothing else. The AttnRes arm
swaps in a walk. Nothing in the layer loop changes between them, which is the point.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.common.prefill.media.fetch import fetch_media, media_rows, report_failed
from models.demos.common.prefill.packed_activations import (
    PackedLayout,
    activation_prefix,
    pad_activation,
    tile_aligned_chunks,
)
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.attn_res.attn_res import TtAttnRes
from models.demos.deepseek_v3_d_p.tt.attn_res.attn_res_stream import BLOCK_SIZE, TtAttnResWalk
from models.demos.deepseek_v3_d_p.tt.attn_res.weights import CHECKPOINT_PREFIX, load_attn_res_weights
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates
from models.demos.deepseek_v3_d_p.tt.kimi_k3.attention import K3AttnContext, build_attention, build_kda_scalars
from models.demos.deepseek_v3_d_p.tt.kimi_k3.block import TtKimiK3Block
from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import KimiMediaSplice
from models.demos.deepseek_v3_d_p.tt.kimi_k3.residual import TtAttnResResidual
from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import mark_layer_cached
from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format


class TtKimiK3Transformer(LightweightModule):
    """A slice of Kimi-K3's layers, plus the tail when this rank holds it."""

    # forward_packed's traced form takes active_chunks (the empty tail skips its attention), so a traced packed
    # runtime captures one forward per real-chunk count (TtPrefillRuntime._capture_trace_packed).
    packed_trace_skips_empty_positions = True

    @staticmethod
    def check_cache_complete(
        cache_path,
        num_layers: int,
        experts_per_chip: int = 8,
        first_k_dense: int = 1,
        first_layer_idx: int = 0,
        is_first_rank: bool = True,
        is_last_rank: bool = True,
        kv_only_last_layer: bool = False,
        model_cfg: type | None = None,
        routed_expert_weights_dtype=None,
        mtp_levels: int = 0,  # TtKimiK3Runtime rejects nonzero before this runs
        hf_config=None,  # (the runtime passes it; this check does not depend on the per-layer schedules)
        moe_impl: str | None = None,  # (None: the model's default. A layer the block built is incomplete for TtMoe)
    ) -> bool:
        """Whether this rank's whole slice is on disk, in the signature the runtime calls.

        Deliberately conservative: it answers from the per-layer completion markers the cache
        generator writes, and a marker goes down only after that layer was built end to end from real
        weights. Composing each component's own `check_cache_complete` is the tempting alternative
        and the wrong one — those are easy to get subtly wrong, and being wrong here is not a failure
        but a silently wrong model, because `ttnn.as_tensor` writes whatever tensor it is handed when
        a file is absent and `TtDistributedRmsNorm` hands it `torch.empty` (#54841).
        """
        from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import layer_is_cached, layer_is_stale
        from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import FastCacheChecker

        if cache_path is None:
            return False
        model_cfg = model_cfg if model_cfg is not None else KimiK3Config
        layers = range(first_layer_idx, first_layer_idx + num_layers)
        root = Path(cache_path)
        listing = FastCacheChecker(root)  # one directory listing for the whole slice; nothing writes during the check
        stale = [idx for idx in layers if layer_is_stale(root, idx, model_cfg, listing=listing)]
        if stale:
            logger.warning(
                f"Kimi-K3 cache at {cache_path}: layers {stale} lack current-format attention weights (KDA or "
                f"indexer); rebuild them from the checkpoint (load_layer_state_dict_cached rebuilds only those)"
            )
        return all(
            layer_is_cached(
                root,
                idx,
                model_cfg,
                listing=listing,
                moe_impl=moe_impl,
                experts_per_chip=experts_per_chip,
                routed_expert_weights_dtype=routed_expert_weights_dtype,
            )
            for idx in layers
        )

    def __init__(
        self,
        mesh_device,
        config,
        model_cfg: type,
        state_dict: dict,
        num_layers: int,
        seq_len: int,
        *,
        first_layer_idx: int = 0,
        is_first_rank: bool = True,
        is_last_rank: bool = True,
        kv_only_last_layer: bool = False,
        residual_factory: Optional[Callable] = None,
        num_links: int = 1,
        topology=None,
        sp_axis: int = 0,
        tp_axis: int = 1,
        weight_cache_path=None,
        max_seq_len: Optional[int] = None,
        is_chunked: bool = False,
        slot_num: int = 1,
        gate_fallback_mode=None,
        is_balanced: bool = False,
        build_tail: bool = True,
        # Model-level knobs the shared runtime passes to every transformer. Named here rather than
        # left to `**block_kwargs`, which would forward them to `TtKimiK3Block` and raise.
        padding_side: str = "right",
        sparse_kv_cache_format=None,
        mtp_predictor=None,
        # KV dedup for the MLA layers only; must match the KVPE cache allocation.
        tp_shard_kv: Optional[bool] = None,
        # Chunks per packed forward (TtPrefillRuntime forward_tokens_budget); see forward_packed. Named so the
        # runtime's value reaches every block explicitly rather than through **block_kwargs.
        forward_chunks: int = 1,
        partial_counts: Optional[range] = None,
        # The MoE every MoE layer builds (tt/moe_impl.py: "block" - the MoE block's C++ ops, K3's default - or "ttmoe").
        moe_impl: Optional[str] = None,
        **block_kwargs,
    ):
        super().__init__()
        if mtp_predictor is not None:
            raise ValueError("Kimi-K3 has no MTP predictor; got a non-None mtp_predictor")
        assert forward_chunks >= 1, f"forward_chunks must be positive, got {forward_chunks}"
        # Chunks per packed forward; seq_len stays the per-chunk size.
        self.forward_chunks = forward_chunks
        # K3's MLA cache is dense: `zero_padded_kv_cache` asserts TILE layout, which a sparse kvpe
        # cache (bf16/fp8 ROW_MAJOR, read natively by sparse_sdpa) does not satisfy, so K3 refuses a
        # sparse format. K3.1 turns the same layers into Gated DSA (its config carries the indexer
        # fields): those read the sparse cache, and `zero_pad_and_ack` skips a ROW_MAJOR cache.
        self.has_indexer = resolve_has_indexer(config)
        if sparse_kv_cache_format is not None and not self.has_indexer:
            raise ValueError(
                f"Kimi-K3 uses a dense MLA KV cache; got sparse_kv_cache_format={sparse_kv_cache_format!r}"
            )
        self.padding_side = padding_side
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis  # the media splices shard hidden over it
        self.is_balanced = is_balanced
        # First rank only. TtKimiK3Runtime sets the reader, and the hook for one forward: the shared runtime's calls
        # into forward / forward_packed do not name media_refs. None leaves the token embedding as-is.
        self.media_embedding_reader = None
        self.media_refs_hook = None
        # Where a chunk whose media can't be served is reported (report_failed); None raises instead.
        self.chunk_failure_sink = None
        self.media_failures = Counter()
        self._media_splice: Optional[KimiMediaSplice] = None
        # A traced forward's splice (enable_traced_media): persistent buffers the runtime stages before each
        # replay, applied by every traced forward and forward_packed. None: a traced forward splices nothing.
        self.traced_media: Optional[KimiMediaSplice] = None
        # Resolve once, here, rather than letting `None` reach a collective. The MoE's
        # `reduce_scatter_minimal_async` validates `topology == Ring or Linear` and a None is a
        # TT_FATAL eight frames deep in `all_reduce_async`. Everything below wants the per-axis pair
        # the fabric actually opened, which is what `MLAPrefillAdapter.build_runtime` passes too.
        topology = topology if topology is not None else per_axis_topology(mesh_device=mesh_device)
        self.topology = topology
        self.schedule = KimiK3LayerSchedule.build(model_cfg, first_layer_idx, num_layers)
        self.first_layer_idx = first_layer_idx
        self.num_layers = num_layers
        self.is_first_rank = is_first_rank
        self.is_last_rank = is_last_rank
        # A rank boundary has to land on an AttnRes block edge. Off one, three things break at
        # once: local layer 0 fires a seal the architecture does not have there and suppresses
        # the real one; the boundary lands inside a read group, so the sealed set alone no
        # longer carries the handoff; and the plane count stops being a function of the
        # boundary. `KimiK3Adapter.layer_split_boundaries` already constrains this — repeated
        # here so a direct user of the module cannot route around the adapter.
        if not is_first_rank and first_layer_idx % BLOCK_SIZE != 0:
            raise ValueError(
                f"a non-first rank must start on an AttnRes block boundary (a multiple of "
                f"{BLOCK_SIZE}); got first_layer_idx={first_layer_idx}"
            )
        self.kv_only_last_layer = kv_only_last_layer
        # AttnRes is the model, not an option. Defaulting to a plain running sum would run, produce
        # 0.447 against the golden where AttnRes gives 0.99985, and issue none of the 2N reads — so it
        # would also under-report performance. `PlainResidualStream` exists for bisecting an AttnRes
        # bug from a KDA/MoE one and must be asked for explicitly.
        self._attn_res = None
        if residual_factory is None:
            self._attn_res = TtAttnRes(
                mesh_device,
                hidden_size=model_cfg.EMB_SIZE,
                eps=model_cfg.RMS_NORM_EPS,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                # The rows per chip every read of a forward carries, so the read's exchange is made here.
                num_tokens=seq_len * forward_chunks // tuple(mesh_device.shape)[sp_axis],
                weights=load_attn_res_weights(
                    mesh_device,
                    state_dict.get("attn_res_weights"),
                    weight_cache_path,
                    num_layers=num_layers,
                    # The cache and the checkpoint are keyed by GLOBAL layer index, and this
                    # rank holds a window into that range. Without the offset a rank starting
                    # at 36 loads layers 0..35's queries — and every name it asks for exists,
                    # so the completeness check passes and every read is silently mis-scored.
                    first_layer_idx=first_layer_idx,
                    tensor_parallel_axis=tp_axis,
                    prefix=state_dict.get("attn_res_prefix", CHECKPOINT_PREFIX),
                ),
            )
            attn_res = self._attn_res

            def residual_factory(hidden, block_residual=None, _n=num_layers):
                # A fresh walk per forward: AttnRes state is per token — every reduction is over the
                # hidden dimension and the token axis is a free batch axis — so there is nothing to
                # carry between chunks, unlike the KDA recurrence.
                #
                # `block_residual` is the one thing that DOES cross, and it crosses ranks rather
                # than chunks: the sealed set produced by layers this rank does not hold.
                return TtAttnResResidual(
                    TtAttnResWalk(
                        attn_res,
                        hidden,
                        list(attn_res.weights.pre),
                        list(attn_res.weights.post),
                        attn_res.weights.output,
                        _n,
                        inherited_block_residual=block_residual,
                    )
                )

        self._residual_factory = residual_factory

        if kv_only_last_layer:
            # Rejects a KDA last layer, which would compute a recurrence and write nothing.
            self.schedule.validate_kv_only_last_layer()

        if is_first_rank and first_layer_idx > 0:
            # A first rank past layer 0 exists only under the runner's PREFILL_PP_LAYER_OFFSET (capacity probes),
            # standing in for a stage whose input arrives over D2D and which holds no embedding. A one-tile
            # random table gives the same [1, 1, seq/sp, emb/tp] output (ids clamp to its last row), so the
            # stage's memory is measured without the 0.55 GiB of real embedding weights.
            import torch

            self.embed = TtParallelEmbedding(
                mesh_device=mesh_device,
                vocab_size=ttnn.TILE_SIZE,
                emb_dim=config.hidden_size,
                torch_weight=torch.randn(ttnn.TILE_SIZE, config.hidden_size, dtype=torch.bfloat16),
                sp_axis=sp_axis,
                tp_axis=tp_axis,
            )
        elif is_first_rank:
            self.embed = TtParallelEmbedding(
                mesh_device=mesh_device,
                vocab_size=config.vocab_size,
                emb_dim=config.hidden_size,
                torch_weight=state_dict.get("embed_weight"),
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                weight_cache_path=weight_cache_path,
            )

        # The KDA carries live in the engine-owned `KdaStates` slabs (one per rank, every slot and
        # layer), handed over by the runtime at `compile()`; the KDA layers read and write them in place.
        self.kda_states: KdaStates | None = None
        self.has_kda_layers = bool(self.schedule.rank_kda_layer_ids())

        # The compact stream must end on a tile boundary on every SP chip.
        self._compact_attn_res = (
            forward_chunks > 1
            and self._attn_res is not None
            and tile_aligned_chunks(seq_len, mesh_device.shape[sp_axis])
        )
        # Separate RMSNorm semaphore pairs for each live height crowd out ring_mla in packed K3.
        norm_row_capacity = seq_len * forward_chunks // mesh_device.shape[sp_axis] if self._compact_attn_res else None
        self.layers = []
        for local_idx in range(num_layers):
            layer_idx = first_layer_idx + local_idx
            is_last = local_idx == num_layers - 1
            layer_state = state_dict["layers"][local_idx] if state_dict.get("layers") else {}
            attention = build_attention(
                mesh_device,
                config,
                model_cfg,
                layer_state,
                layer_idx=layer_idx,
                schedule=self.schedule,
                seq_len=seq_len,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                num_links=num_links,
                topology=topology,
                weight_cache_path=weight_cache_path,
                max_seq_len=max_seq_len,
                is_chunked=is_chunked,
                slot_num=slot_num,
                kv_only=kv_only_last_layer and is_last,
                is_balanced=is_balanced,
                first_layer_idx=first_layer_idx,
                tp_shard_kv=tp_shard_kv,
                sparse_kv_cache_format=sparse_kv_cache_format,
            )
            self.layers.append(
                TtKimiK3Block(
                    mesh_device,
                    config,
                    model_cfg,
                    layer_state,
                    layer_idx=layer_idx,
                    local_idx=local_idx,
                    attention=attention,
                    seq_len=seq_len,
                    num_links=num_links,
                    topology=topology,
                    sp_axis=sp_axis,
                    tp_axis=tp_axis,
                    is_balanced=is_balanced,
                    gate_fallback_mode=gate_fallback_mode,
                    weight_cache_path=weight_cache_path,
                    kv_only=kv_only_last_layer and is_last,
                    forward_chunks=forward_chunks,
                    norm_row_capacity=norm_row_capacity,
                    moe_impl=moe_impl,
                    **block_kwargs,
                )
            )
            # A marker asserts one thing: every tensorbin for this layer was written from real
            # weights. Marking here rather than after the whole stack means an interrupted build
            # keeps the layers it finished -- a 24-layer run that dies at layer 22 would otherwise
            # leave 22 layers of tensorbins on disk with nothing recording that they are usable.
            #
            # Two builds do not satisfy the claim and must not stamp one:
            #   * kv_only -- the block returns before `ffn_norm` and `ffn` exist, so their
            #     tensorbins were never written. The runner and the traced driver both build their
            #     last layer this way, so without the guard a full-depth run at the same cache path
            #     later reports that layer complete and `ttnn.as_tensor` loads `torch.empty`
            #     placeholders for its FFN -- #54841, the hole this design exists to close.
            #   * no real weights for this layer -- the build read whatever the cache already held.
            #     If the cache was complete its marker is already on disk and nothing is lost; if it
            #     was not, the layer is placeholders and marking it would make them permanent.
            if layer_state and not (kv_only_last_layer and is_last):
                mark_layer_cached(weight_cache_path, layer_idx)

        if self._compact_attn_res:
            counts = range(1, forward_chunks) if partial_counts is None else partial_counts
            self._attn_res.prepare_packed_exchange(seq_len // mesh_device.shape[sp_axis], counts)
        self.moe_is_block = any(getattr(layer, "moe_block", False) for layer in self.layers)
        # Eager warmup already visits one and full. Intermediate occupancies
        # have their own residual shapes and, where enabled, MoE loop bounds.
        self.specialize_packed = self._compact_attn_res or self.moe_is_block
        self.norm = None
        if is_last_rank and build_tail and not kv_only_last_layer:
            self.norm = TtDistributedRmsNorm(
                mesh_device=mesh_device,
                emb_dim=config.hidden_size,
                torch_weight=state_dict.get("norm_weight"),
                epsilon=config.rms_norm_eps,
                cluster_axis=tp_axis,
                num_links=num_links,
                topology=topology[tp_axis] if isinstance(topology, (tuple, list)) else topology,
                weight_cache_path=weight_cache_path,
                cache_name_prefix="norm",
            )

    def set_trace_controller(self, controller):
        """Attach (or clear with None) a SubDeviceTraceController on every layer.

        Required by `TtPrefillRuntime._prepare_trace`, which calls this unconditionally when
        PREFILL_USE_TRACE=1; without it the runner dies with AttributeError during compile().

        Kimi-K3 is trace-eligible for the reasons `TtPrefillTransformer.set_trace_controller` gives
        for dense and sparse/DSA MLA (K3.1's indexer reads its per-chunk scalars on device). Its KDA carries are
        capture-safe for every user slot: they live at fixed addresses in the engine's `KdaStates`
        slabs and every load and store selects the slot on device from `metadata[0]`, the way MLA
        selects its KV slot, so one capture serves any slot the request is on (#59977).
        """
        for layer in self.layers:
            layer.set_trace_controller(controller)

    def set_tp_shard_kv(self, tp_shard_kv: Optional[bool]):
        """Switch the MLA layers' KV layout; the cache passed to forward() must be allocated to match."""
        for layer in self.layers:
            if layer.attention.writes_kv:
                layer.attention.set_tp_shard_kv(tp_shard_kv)

    def release_sub_device_managers(self):
        """Remove every MoE-created overlap sub-device manager before closing the mesh device.
        Leaving them registered at mesh close has been observed to segfault teardown. Idempotent."""
        self.mesh_device.clear_loaded_sub_device_manager()
        for layer in self.layers:
            layer.release_sub_device_managers()

    @property
    def inbound_planes(self) -> int:
        """Planes this rank receives: one live stream plus the snapshots sealed before it.

        A seal fires every `BLOCK_SIZE` layers starting at layer 0, so a boundary at layer F
        has `F // BLOCK_SIZE` snapshots behind it. A function of the boundary alone, which is
        what keeps the transfer a static shape and therefore trace-capturable.
        """
        return 1 + self.first_layer_idx // BLOCK_SIZE

    @property
    def outbound_planes(self) -> int:
        """Planes this rank sends on — the same count evaluated at the far edge of its slice."""
        return 1 + (self.first_layer_idx + self.num_layers) // BLOCK_SIZE

    def _pack_handoff(self, live, sealed):
        """Fuse the live stream and the sealed set into the one tensor the D2D socket carries.

        `sealed` is the list of snapshot tensors in seal order, `[1,S_i,N,d]` each, so with the
        live stream they concatenate on dim 1 into `[1,k+1,N,d]`: plane 0 is the
        live stream at a constant offset, planes `1..k` the sealed set in seal order. The mesh
        mapper shards dims 2 and 3, so dim 1 only widens the per-chip shard and the global
        tensor still means what it says.

        Both inputs are owned here (`handoff` transferred them) and are freed once copied.
        """
        packed = live if sealed is None else ttnn.concat([live, *sealed], dim=1)
        if sealed is not None:
            ttnn.deallocate(live)
            for snapshot in sealed:
                ttnn.deallocate(snapshot)
        assert packed.shape[1] == self.outbound_planes, (
            f"handoff packed {packed.shape[1]} planes, but this rank's outbound spec is "
            f"{self.outbound_planes}; the socket would reject it far from here"
        )
        return packed

    def _unpack_handoff(self, packed, live_rows=None):
        """Split the received tensor into `(live_stream, sealed_set)`.

        Slices rather than aliases, deliberately. `TtAttnResStream` takes ownership of what it
        is given and frees it on the first read — and under trace the received tensor is the
        address-stable `_trace_input`, so handing it over directly frees a buffer the capture
        baked in and corrupts every chunk after the first. `packed` stays the runtime's.
        """
        planes, tokens, width = packed.shape[1], packed.shape[2], packed.shape[3]
        assert planes == self.inbound_planes, (
            f"received {planes} planes, expected {self.inbound_planes} for a rank starting at "
            f"layer {self.first_layer_idx}"
        )
        if live_rows is not None:
            tokens = live_rows
        live = ttnn.slice(packed, [0, 0, 0, 0], [1, 1, tokens, width])
        sealed = ttnn.slice(packed, [0, 1, 0, 0], [1, planes, tokens, width]) if planes > 1 else None
        return live, sealed

    def _take_media_hook(self, media_refs):
        """The runtime's one-shot ``media_refs_hook``, or the explicit argument. The hook is cleared first, so a
        refused forward does not leave it armed for the next one."""
        hooked, self.media_refs_hook = self.media_refs_hook, None
        if hooked and media_refs:
            raise ValueError("media refs were passed as an argument and on the runtime hook")
        return hooked or media_refs

    def _check_media(self, media_refs) -> None:
        """Refuse media refs this rank cannot splice, before any device work."""
        if not media_refs:
            return
        if not self.is_first_rank:
            raise ValueError("media is spliced on the first rank only")
        if self.is_balanced:
            # plan_media_splice places rows by the block-cyclic chunk layout; a balanced layout reorders positions.
            raise ValueError("a Kimi media splice needs the block-cyclic layout; is_balanced=True does not take media")

    def _splice_media(self, hidden, chunks, media_refs, rows_of=None):
        """Replace token embeddings at ``media_refs`` with image rows. First rank only.

        ``hidden`` is the 1D embedding, ``[1, 1, rows, emb/tp]``. DeepSeek's embedding looks up each SP rank's own
        positions, so the splice is ``by_position`` (no extra collective). ``rows_of(ref)`` gives a ref's rows; by
        default they are read from ``media_embedding_reader``, and a chunk whose media can't be served fails alone
        (fetch_media, report_failed).
        """
        if not media_refs:
            return hidden
        self._check_media(media_refs)
        failed = {}
        if rows_of is None:
            if self.media_embedding_reader is None:
                raise ValueError("media refs need a media_embedding_reader")
            media_refs, rows_of, failed = fetch_media(
                self.media_embedding_reader,
                media_refs,
                media_rows(media_format, self.embed.emb_dim),
                self.chunk_failure_sink,
                self.media_failures,
            )
        if self._media_splice is None:
            shape = tuple(self.mesh_device.shape)
            self._media_splice = KimiMediaSplice(
                self.mesh_device,
                hidden=self.embed.emb_dim,
                sp=shape[self.sp_axis],
                mesh_shape=shape,
                sp_axis=self.sp_axis,
                tp_axis=self.tp_axis,
                reader=self.media_embedding_reader,
            )
        out = self._media_splice.apply(hidden, chunks, media_refs, rows_of=rows_of)
        report_failed(chunks, failed, self.chunk_failure_sink, self.media_failures)
        return out

    def enable_traced_media(self, s_total: int) -> None:
        """Allocate the traced splice's persistent buffers for a forward of ``s_total`` positions. First rank
        only, and before the runtime's warm passes and capture: a buffer allocated after a capture can land on the
        trace's intermediates, and the warm pass compiles the splice against these buffers."""
        if not self.is_first_rank:
            raise ValueError("media is spliced on the first rank only")
        if self.is_balanced:
            raise ValueError("a Kimi media splice needs the block-cyclic layout; is_balanced=True does not take media")
        if self.traced_media is None:
            shape = tuple(self.mesh_device.shape)
            self.traced_media = KimiMediaSplice(
                self.mesh_device,
                hidden=self.embed.emb_dim,
                sp=shape[self.sp_axis],
                mesh_shape=shape,
                sp_axis=self.sp_axis,
                tp_axis=self.tp_axis,
                reader=self.media_embedding_reader,
                s_total=s_total,
            )

    def warm_media(self, refs, chunk_size: int, n_chunks: int) -> None:
        """Compile the splice for the table shape ``refs`` need: embed zeros, splice zero rows, free the result. Does
        not run the layers or read the store: the program cache keys on shapes only. The splice's buffers stay
        allocated for serving.

        The id block is ``[sp, 1, n * chunk_size / sp]``, sharded on dim 0, the same upload as
        ``input_prep._upload_ids``.
        """
        shape = tuple(self.mesh_device.shape)
        sp = shape[self.sp_axis]
        local = n_chunks * chunk_size // sp
        ids = ttnn.from_torch(
            torch.zeros(sp, 1, local, dtype=torch.int32),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=shape, dims=mesh_shard_dims(0, self.sp_axis)
            ),
        )
        zeros = np.zeros((chunk_size, self.embed.emb_dim), np.uint16)
        hidden = ttnn.unsqueeze_to_4D(self.embed(ids))
        hidden = self._splice_media(
            hidden,
            [PrefillChunk(k, 0, chunk_size) for k in range(n_chunks)],
            refs,
            rows_of=lambda ref: zeros[: ref.num_tokens],
        )
        ttnn.deallocate(hidden)
        ttnn.deallocate(ids)

    def forward(
        self,
        token_ids,
        kvpe_cache=None,
        actual_isl: Optional[int] = None,
        return_intermediates: bool = False,
        read_profiler: bool = False,
        temperature: Optional[float] = None,
        d2h_service=None,
        metadata_msg=None,
        on_layer_complete=None,
        on_layer_hidden: Optional[Callable] = None,
        actual_start: Optional[int] = None,
        actual_end: Optional[int] = None,
        cache_user_id: int = 0,
        index_kv_cache=None,
        metadata: Optional[tuple] = None,
        *,
        rope_tensors=None,
        padding_side: Optional[str] = None,
        layer_tap: Optional[Callable] = None,
        mtp_union=None,
        on_mtp_complete: Optional[Callable] = None,
        input_is_embedded: bool = False,
        provided_levels: int = 0,
        mtp_geometry=None,
        chunks: Optional[list] = None,
        mtp_unions: Optional[list] = None,
        ack_records: Optional[list] = None,
        media_refs=(),
    ):
        """Run this rank's layers. Returns the post-norm hidden state, or the raw one mid-pipeline.

        ``media_refs``: first rank only, the forward's MediaRefs. Their positions take stored image
        rows instead of the token embedding. Empty leaves the embedding unchanged.

        `layer_tap(local_idx, hidden)` fires after each layer with the LIVE residual — which under
        AttnRes is the running sum, and is exactly what the vLLM traces record as
        `decoder_output_layer_i` (pinned by `tests/kimi_k3/test_golden_contract.py`). That makes the
        per-layer PCC curve a tap rather than a separate forward.

        `on_layer_hidden(global_idx, hidden)` is the drafter hook. DSpark taps target layer L at layer
        L+1's AttnRes read before attention (the input of `attn_norm`), so it fires inside each layer
        with that read, reported as the layer before it: under AttnRes a new read site would need its
        own query. `hidden` is borrowed from the stream, so use or copy it before returning.
        """
        media_refs = self._take_media_hook(media_refs)
        attn_input_tap = None
        if on_layer_hidden is not None:
            first = self.first_layer_idx

            def attn_input_tap(local_idx, hidden):
                on_layer_hidden(first + local_idx - 1, hidden)

        if return_intermediates:
            raise NotImplementedError("Kimi-K3 does not implement return_intermediates")
        if (
            mtp_union is not None
            or on_mtp_complete is not None
            or input_is_embedded
            or provided_levels
            or mtp_geometry is not None
        ):
            raise ValueError("Kimi-K3 has no MTP predictor; MTP forward arguments must be left at their defaults")
        if chunks is not None:
            if metadata is not None or metadata_msg is not None:
                raise ValueError("a Kimi-K3 packed forward reads no single-chunk metadata")
            return self.forward_packed(
                token_ids,
                kvpe_cache,
                chunks,
                d2h_service=d2h_service,
                ack_records=ack_records,
                index_kv_cache=index_kv_cache,
                on_layer_complete=on_layer_complete,
                on_layer_hidden=on_layer_hidden,
                rope_tensors=rope_tensors,
                layer_tap=layer_tap,
                media_refs=media_refs,
            )
        if index_kv_cache is not None and not self.has_indexer:
            raise ValueError("Kimi-K3 has no DSA indexer; index_kv_cache must be None")
        if index_kv_cache is None and self.has_indexer and self.schedule.num_mla_layers:
            raise ValueError("Kimi-K3.1's DSA layers write and read an indexer key cache; pass index_kv_cache")
        # The constructor argument is the channel `TtPrefillTransformer` uses (it reads
        # `self.padding_side` and takes no per-call value), so defaulting the keyword to "right"
        # here made a `padding_side="left"` model mask the wrong end of every chunk.
        if padding_side is None:
            padding_side = self.padding_side
        traced = metadata is not None
        if media_refs and traced:
            raise ValueError(
                "a traced Kimi forward takes no media refs; the runtime stages them into traced_media before the replay"
            )
        self._check_media(media_refs)
        if media_refs and (actual_start is None or actual_end is None):
            raise ValueError("a Kimi media splice needs the chunk's host bounds (actual_start, actual_end)")

        if self.is_first_rank:
            hidden, inherited = ttnn.unsqueeze_to_4D(self.embed(token_ids)), None
            if media_refs:
                hidden = self._splice_media(hidden, [PrefillChunk(cache_user_id, actual_start, actual_end)], media_refs)
            elif traced and self.traced_media is not None:
                embedded, hidden = hidden, self.traced_media.splice(hidden)
                ttnn.deallocate(embedded)
            if self.inbound_planes > 1:
                # A first rank past layer 0 exists only under the runner's PREFILL_PP_LAYER_OFFSET (capacity
                # probes): it takes tokens, so no upstream rank sends the sealed snapshots. Stand copies of the
                # live stream in for them, at the shape and sharding the D2D receive would give.
                inherited = ttnn.concat([hidden] * (self.inbound_planes - 1), dim=1)
        else:
            hidden, inherited = self._unpack_handoff(token_ids)
        residual = self._residual_factory(hidden, inherited)
        # The regression guard for the bug this handoff exists to fix: a rank that starts with
        # nothing sealed silently believes it is the start of the model and reads every layer
        # against an empty set. Host metadata only (the sealed snapshots' `shape[1]`), so it is safe
        # inside a trace capture.
        assert residual.num_sealed == self.inbound_planes - 1, (
            f"rank starting at layer {self.first_layer_idx} opened with {residual.num_sealed} sealed "
            f"snapshots, expected {self.inbound_planes - 1}"
        )

        # The KDA layers' slot and bounds, built once per chunk: borrowed
        # from `metadata` when traced, uploaded from the host ints when eager; what was built here is freed
        # below. A rank without KDA layers builds nothing.
        kda_scalars, owned_scalars = (
            build_kda_scalars(self.mesh_device, metadata, cache_user_id, actual_start, actual_end)
            if self.has_kda_layers
            else (None, ())
        )
        try:
            for local_idx, layer in enumerate(self.layers):
                ctx = K3AttnContext(
                    rope_tensors=rope_tensors,
                    kvpe_cache=kvpe_cache,
                    index_kv_cache=index_kv_cache,
                    cache_layer_idx=self.schedule.kv_slot(local_idx),
                    cache_user_id=cache_user_id,
                    actual_start=actual_start,
                    actual_end=actual_end,
                    metadata=metadata,
                    kda_scalars=kda_scalars,
                    kda_states=self.kda_states,
                )
                layer.forward(
                    residual,
                    ctx,
                    d2h_service=d2h_service,
                    metadata_msg=metadata_msg,
                    on_layer_complete=on_layer_complete,
                    actual_end=actual_end,
                    actual_isl=actual_isl,
                    padding_side=padding_side,
                    attn_input_tap=attn_input_tap,
                )
                if layer_tap is not None and not layer.kv_only:
                    layer_tap(local_idx, residual.current())
        finally:
            for scalar in owned_scalars:
                ttnn.deallocate(scalar)

        if self.kv_only_last_layer:
            # Nothing downstream reads the output; the walk's remaining sites go unconsumed.
            residual.discard()
            return None

        if not self.is_last_rank:
            # `finish` would spend `q_out`, and the stack has exactly one of those — it belongs
            # to the last rank. Hand the live stream and the sealed set on instead.
            return self._pack_handoff(*residual.handoff())

        hidden = residual.finish()
        return self.norm(hidden) if self.norm is not None else hidden

    def forward_packed(
        self,
        token_ids,
        kvpe_cache,
        chunks: Optional[list],
        index_kv_cache=None,
        on_layer_complete: Optional[Callable] = None,
        on_layer_hidden: Optional[Callable] = None,
        metadata: Optional[list] = None,
        padding_config=None,
        rope_tensors=None,
        layer_tap: Optional[Callable] = None,
        seed_indexer_indices=None,
        zero_pad: bool = False,
        active_chunks: Optional[int] = None,
        d2h_service=None,
        ack_records: Optional[list] = None,
        media_refs=(),
    ):
        """One packed forward of ``chunks`` (PrefillChunk, forward_chunks of them, any users at any depth): every
        layer runs its attention once per non-empty chunk against that chunk's slot and offset (MLA: its KV slab;
        KDA: its slot's carry in the engine's slabs), then its FFN once for the packed forward
        (TtKimiK3Block.forward_packed). AttnRes is per token, so the walk can omit trailing empty chunks.

        Any pipeline rank. The handoff is forward()'s with every chunk's rows: a first rank embeds the forward's
        tokens, a later rank takes the upstream packed activation (``[1, planes, n * chunk_local, emb/tp]``: the live
        stream and the sealed AttnRes snapshots, each over all n chunks' rows back to back per SP chip), and a
        non-last rank returns its own the same way. AttnRes state is per token, so the planes need nothing per chunk;
        the KDA carries live per slot in this rank's own slabs.

        on_layer_complete: ``(global layer index, chunk)`` once per non-empty chunk per layer.
        layer_tap: ``(local_idx, hidden)`` after each layer with the live residual over every chunk's rows, as in
            forward().
        zero_pad: zero each chunk's KV pad window as it is written, acking only through d2h_service.
        d2h_service / ack_records: one persistent 12 B record per chunk position, sent by each layer for every
            running position (TtKimiK3Block.forward_packed).
        index_kv_cache: K3.1's DSA indexer key cache (None on K3). Each DSA layer runs its own indexer per chunk, as
            in forward(): the chunk's index-key write and top-k against that chunk's slot and prefix.
        seed_indexer_indices: part of the shared packed contract (GLM-5.3's indexer reuse). No K3 or K3.1 layer reuses
            another's top-k, so none cross a pipeline boundary and it must be None.
        media_refs: first rank only, stored image rows spliced over the token embeddings at those positions.
            Empty leaves the embedding unchanged. A traced packed forward takes none: with ``traced_media`` it
            splices what the runtime staged into those buffers before the replay (TtKimiK3Runtime.prefill_forward).
        metadata / padding_config: the traced form. One ``(slot, actual_start, actual_end)`` device triple per
            chunk position replaces ``chunks`` (then None), and the runtime's persistent MoEBlockPacking replaces the
            one built from the chunks. No host acks. Without ``active_chunks`` every position runs (an empty one points
            at a scratch slot and its ack record names no chunk).
        active_chunks: traced form only. The first ``active_chunks`` positions hold the forward's real chunks and the
            rest are empty (validate_chunks puts empties at the tail). The empty tail skips its attention, so it
            writes no KV, index key or KDA state. The optional chunk-aligned MoE uses that same prefix for
            its head and tail. With None every position runs (TtPrefillRuntime captures one forward per real-chunk count when
            packed_trace_skips_empty_positions).

        Returns the post-norm hidden state over all rows, or None with kv_only_last_layer.
        """
        media_refs = self._take_media_hook(media_refs)
        traced = metadata is not None
        n = len(metadata) if traced else len(chunks)
        if n != self.forward_chunks:
            raise ValueError(f"{n} chunks for a model built for {self.forward_chunks}")
        if seed_indexer_indices is not None:
            raise ValueError("Kimi-K3 passes no indexer indices between ranks; seed_indexer_indices must be None")
        if index_kv_cache is not None and not self.has_indexer:
            raise ValueError("Kimi-K3 has no DSA indexer; index_kv_cache must be None")
        if index_kv_cache is None and self.has_indexer and self.schedule.num_mla_layers:
            raise ValueError("Kimi-K3.1's DSA layers write and read an indexer key cache; pass index_kv_cache")
        if traced and self.moe_is_block and padding_config is None:
            raise ValueError("A traced packed MoE forward requires the persistent padding_config")
        if traced and on_layer_complete is not None:
            raise ValueError("A traced packed forward cannot use host acks")
        if active_chunks is not None and not (traced and 1 <= active_chunks <= n):
            raise ValueError(f"active_chunks={active_chunks} needs the traced form and 1..{n}")
        if d2h_service is not None and on_layer_complete is not None:
            raise ValueError("d2h_service and on_layer_complete are mutually exclusive ack transports")
        if media_refs and traced:
            raise ValueError(
                "a traced Kimi forward takes no media refs; the runtime stages them into traced_media before the replay"
            )
        self._check_media(media_refs)

        attn_input_tap = None
        if on_layer_hidden is not None:
            first = self.first_layer_idx

            def attn_input_tap(local_idx, hidden):
                on_layer_hidden(first + local_idx - 1, hidden)

        layout = PackedLayout.for_forward(
            n,
            chunks=None if traced else chunks,
            active_chunks=active_chunks,
            compact=self._compact_attn_res and on_layer_hidden is None and layer_tap is None,
        )
        empty = [k >= layout.live for k in range(n)]
        if self.is_first_rank:
            hidden, inherited = ttnn.unsqueeze_to_4D(self.embed(token_ids)), None  # [1, 1, n * chunk_local, emb/tp]
            if media_refs:
                hidden = self._splice_media(hidden, chunks, media_refs)
            elif traced and self.traced_media is not None:
                embedded, hidden = hidden, self.traced_media.splice(hidden)
                ttnn.deallocate(embedded)
            if layout.compact:
                rows = hidden.shape[2] // n
                hidden = activation_prefix(hidden, layout.retained * rows, consume=True)
            if self.inbound_planes > 1:
                # A capacity probe past layer 0 (PREFILL_PP_LAYER_OFFSET), as in forward: no upstream rank sends the
                # sealed snapshots, so copies of the live stream stand in for them.
                inherited = ttnn.concat([hidden] * (self.inbound_planes - 1), dim=1)
        else:
            rows = token_ids.shape[2] // n
            hidden, inherited = self._unpack_handoff(token_ids, layout.retained * rows if layout.compact else None)
        residual = self._residual_factory(hidden, inherited)
        assert residual.num_sealed == self.inbound_planes - 1, (
            f"rank starting at layer {self.first_layer_idx} opened with {residual.num_sealed} sealed snapshots, "
            f"expected {self.inbound_planes - 1}"
        )
        if not traced and self.moe_is_block:
            from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockPacking

            padding_config = MoEBlockPacking(chunks=list(chunks))

        # Each chunk's KDA scalars, built once per forward like the single-chunk path builds them once per
        # chunk: borrowed from its metadata when traced, uploaded from its host ints when eager.
        ctxs, owned = [], []
        try:
            for k in range(n):
                chunk = None if traced else chunks[k]
                if empty[k]:
                    ctxs.append(None)
                    continue
                slot = 0 if traced else chunk.slot_id
                start = None if traced else chunk.actual_start
                end = None if traced else chunk.actual_end
                kda_scalars = None
                if self.has_kda_layers:
                    kda_scalars, owned_k = build_kda_scalars(
                        self.mesh_device, metadata[k] if traced else None, slot, start, end
                    )
                    owned.extend(owned_k)
                ctxs.append(
                    dict(
                        rope_tensors=rope_tensors,
                        kvpe_cache=kvpe_cache,
                        # K3.1: each DSA layer writes this chunk's indexer keys to its own slot and runs its own
                        # top-k over the chunk's prefix, so nothing indexer-related crosses chunks or layers.
                        index_kv_cache=index_kv_cache,
                        cache_user_id=slot,
                        actual_start=start,
                        actual_end=end,
                        metadata=metadata[k] if traced else None,
                        kda_scalars=kda_scalars,
                        kda_states=self.kda_states,
                    )
                )

            for local_idx, layer in enumerate(self.layers):
                cache_layer_idx = self.schedule.kv_slot(local_idx)
                layer_ctxs = [None if c is None else K3AttnContext(cache_layer_idx=cache_layer_idx, **c) for c in ctxs]
                layer.forward_packed(
                    residual,
                    layer_ctxs,
                    empty,
                    on_layer_complete=(
                        None
                        if on_layer_complete is None
                        else (lambda layer_idx, k: on_layer_complete(layer_idx, chunks[k]))
                    ),
                    residual_chunks=layout.retained,
                    packed_padding_config=padding_config,
                    attn_input_tap=attn_input_tap,
                    zero_pad=zero_pad,
                    d2h_service=d2h_service,
                    ack_records=ack_records,
                )
                if layer_tap is not None and not layer.kv_only:
                    layer_tap(local_idx, residual.current())
        finally:
            for scalar in owned:
                ttnn.deallocate(scalar)

        if self.kv_only_last_layer:
            residual.discard()
            return None
        # Restore the external layout only once. Both the output buffer and
        # the inter-stage socket have fixed strides across all trace variants.
        hidden = residual.finish() if self.is_last_rank else self._pack_handoff(*residual.handoff())
        if self.is_last_rank and self.norm is not None:
            hidden = self.norm(hidden)
        return pad_activation(hidden, n * rows) if layout.compact else hidden
