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

from pathlib import Path
from typing import Callable, Optional

from loguru import logger

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.attn_res.attn_res import TtAttnRes
from models.demos.deepseek_v3_d_p.tt.attn_res.attn_res_stream import TtAttnResWalk, attn_res_planes
from models.demos.deepseek_v3_d_p.tt.attn_res.weights import CHECKPOINT_PREFIX, load_attn_res_weights
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates
from models.demos.deepseek_v3_d_p.tt.kimi_k3.attention import K3AttnContext, build_attention, build_kda_scalars
from models.demos.deepseek_v3_d_p.tt.kimi_k3 import weight_override
from models.demos.deepseek_v3_d_p.tt.kimi_k3.block import TtKimiK3Block
from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule
from models.demos.deepseek_v3_d_p.tt.kimi_k3.residual import TtAttnResResidual
from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import mark_layer_cached
from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import packed_padding
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding


def _probe_sealed_planes(hidden, count: int):
    """`count` copies of the live stream standing in for a capacity probe's sealed snapshots (a first rank past layer 0).

    A clone for one plane: concat of a one-tensor list hands back the input itself, so the live stream and the sealed
    plane were one buffer, and attn_res_block_stats, cached from that call, then failed on the next chunk ("program
    cache hit on an entry built from a call that passed the same buffer in more than one tensor slot") for probes
    starting at layers 12-23.
    """
    if count == 1:
        return ttnn.clone(hidden)
    return ttnn.concat([hidden] * count, dim=1)


class TtKimiK3Transformer(LightweightModule):
    """A slice of Kimi-K3's layers, plus the tail when this rank holds it."""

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
        return all(layer_is_cached(root, idx, model_cfg, listing=listing) for idx in layers)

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
        # A rank may start at any layer. Inside an AttnRes block it inherits that block's live partial
        # sum plus every snapshot sealed before it (`attn_res_planes`); the walk seals on the GLOBAL
        # layer index and batches the rest of the block's read group over the inherited set, so every
        # read is the undivided walk's. On a block edge that exact read is opt-in (K3_ATTN_RES_EXACT_BOUNDARY=1,
        # see `TtAttnResWalk`); the default keeps main's closed-site read. `KimiK3Adapter.layer_split_boundaries`
        # still keeps the runner's pipeline splits on block edges, which is what its traced socket sizing was
        # measured with.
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
                        first_layer_idx=first_layer_idx,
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

        self.layers = []
        for local_idx in range(num_layers):
            layer_idx = first_layer_idx + local_idx
            is_last = local_idx == num_layers - 1
            layer_state = state_dict["layers"][local_idx] if state_dict.get("layers") else {}
            # K3_WEIGHT_OVERRIDE_DIR (tt/kimi_k3/weight_override.py; production: never): an overridden layer is built
            # from its state dict alone, the TTNN weight cache neither read nor written, and with
            # K3_WEIGHT_OVERRIDE_VERIFY its bf4/bf8 conversions are checked while it is built.
            layer_cache = None if weight_override.has_layer(layer_idx) else weight_cache_path
            verifying = weight_override.building(layer_idx).__enter__()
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
                weight_cache_path=layer_cache,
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
                    weight_cache_path=layer_cache,
                    routed_cache_path=weight_cache_path,  # (an overridden layer's experts: carriers, else the cache)
                    kv_only=kv_only_last_layer and is_last,
                    forward_chunks=forward_chunks,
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
            verifying.__exit__(None, None, None)
            if layer_state and layer_cache is not None and not (kv_only_last_layer and is_last):
                mark_layer_cached(weight_cache_path, layer_idx)

        # The MoE layers' implementation (tt/moe_impl.py; one for the whole model): the MoE block takes a packed forward's
        # padding as a MoEBlockPacking, TtMoe as a PackedPadding (forward_packed; TtPrefillRuntime's traced path).
        self.moe_is_block = any(getattr(layer, "moe_block", False) for layer in self.layers)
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

        A seal fires at every layer `L % BLOCK_SIZE == 0` (layer 0 seals the embedding), so a
        boundary at layer F has `ceil(F / BLOCK_SIZE)` snapshots behind it. A function of the
        boundary alone, which is what keeps the transfer a static shape and therefore
        trace-capturable.
        """
        return attn_res_planes(self.first_layer_idx)

    @property
    def outbound_planes(self) -> int:
        """Planes this rank sends on — the same count evaluated at the far edge of its slice."""
        return attn_res_planes(self.first_layer_idx + self.num_layers)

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

    def _unpack_handoff(self, packed):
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
        live = ttnn.slice(packed, [0, 0, 0, 0], [1, 1, tokens, width])
        sealed = ttnn.slice(packed, [0, 1, 0, 0], [1, planes, tokens, width]) if planes > 1 else None
        return live, sealed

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
    ):
        """Run this rank's layers. Returns the post-norm hidden state, or the raw one mid-pipeline.

        `layer_tap(local_idx, hidden)` fires after each layer with the LIVE residual — which under
        AttnRes is the running sum, and is exactly what the vLLM traces record as
        `decoder_output_layer_i` (pinned by `tests/kimi_k3/test_golden_contract.py`). That makes the
        per-layer PCC curve a tap rather than a separate forward.

        `on_layer_hidden(global_idx, hidden)` is the drafter hook. DSpark taps target layer L at layer
        L+1's AttnRes read before attention (the input of `attn_norm`), so it fires inside each layer
        with that read, reported as the layer before it: under AttnRes a new read site would need its
        own query. `hidden` is borrowed from the stream, so use or copy it before returning.
        """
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
                # A packed forward's D2H acks go out once it is done (TtPrefillRuntime.prefill_forward); here the
                # service only asks for each chunk's KV pad window to be zeroed as it is written.
                zero_pad=d2h_service is not None,
                index_kv_cache=index_kv_cache,
                on_layer_complete=on_layer_complete,
                on_layer_hidden=on_layer_hidden,
                rope_tensors=rope_tensors,
                layer_tap=layer_tap,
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

        if self.is_first_rank:
            hidden, inherited = ttnn.unsqueeze_to_4D(self.embed(token_ids)), None
            if self.inbound_planes > 1:
                # A first rank past layer 0 exists only under the runner's PREFILL_PP_LAYER_OFFSET (capacity
                # probes): it takes tokens, so no upstream rank sends the sealed snapshots. Stand copies of the
                # live stream in for them, at the shape and sharding the D2D receive would give.
                inherited = _probe_sealed_planes(hidden, self.inbound_planes - 1)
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
        if self.norm is None:
            return hidden
        out = self.norm(hidden)
        from models.demos.deepseek_v3_d_p.tt.kimi_k3 import capture, logits

        if not capture.PAUSED:  # (the GPTQ teacher capture's lm_head_in; K3_LOGITS_DIR's logits of every position)
            if capture.CAPTURE is not None:
                capture.CAPTURE.tap(capture.LM_HEAD, "lm_head_in", out)
            if logits.LOGITS is not None:
                logits.LOGITS.write(out)
        return out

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
    ):
        """One packed forward of ``chunks`` (PrefillChunk, forward_chunks of them, any users at any depth): every
        layer runs its attention once per non-empty chunk against that chunk's slot and offset (MLA: its KV slab;
        KDA: its slot's carry in the engine's slabs), then its FFN once over every chunk's rows
        (TtKimiK3Block.forward_packed). One AttnRes walk covers all rows: its state is per token.

        Any pipeline rank. The handoff is forward()'s with every chunk's rows: a first rank embeds the forward's
        tokens, a later rank takes the upstream packed activation (``[1, planes, n * chunk_local, emb/tp]``: the live
        stream and the sealed AttnRes snapshots, each over all n chunks' rows back to back per SP chip), and a
        non-last rank returns its own the same way. AttnRes state is per token, so the planes need nothing per chunk;
        the KDA carries live per slot in this rank's own slabs.

        on_layer_complete: ``(global layer index, chunk)`` once per non-empty chunk per layer.
        layer_tap: ``(local_idx, hidden)`` after each layer with the live residual over every chunk's rows, as in
            forward().
        zero_pad: zero each chunk's KV pad window as it is written without acking it, for a caller that sends the
            acks itself once the forward is done (TtPrefillRuntime.prefill_forward; always on the traced path).
        index_kv_cache: K3.1's DSA indexer key cache (None on K3). Each DSA layer runs its own indexer per chunk, as
            in forward(): the chunk's index-key write and top-k against that chunk's slot and prefix.
        seed_indexer_indices: part of the shared packed contract (GLM-5.3's indexer reuse). No K3 or K3.1 layer reuses
            another's top-k, so none cross a pipeline boundary and it must be None.
        metadata / padding_config: the traced form. One ``(slot, actual_start, actual_end)`` device triple per
            chunk position replaces ``chunks`` (then None), and the runtime's persistent PackedPadding replaces the
            one built from the chunks. Every position runs (an empty one points at a scratch slot); no acks.

        Returns the post-norm hidden state over all rows, or None with kv_only_last_layer.
        """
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
        if traced and (padding_config is None or on_layer_complete is not None):
            raise ValueError("a traced packed forward takes the persistent padding_config and no host acks")

        attn_input_tap = None
        if on_layer_hidden is not None:
            first = self.first_layer_idx

            def attn_input_tap(local_idx, hidden):
                on_layer_hidden(first + local_idx - 1, hidden)

        if self.is_first_rank:
            hidden, inherited = ttnn.unsqueeze_to_4D(self.embed(token_ids)), None  # [1, 1, n * chunk_local, emb/tp]
            if self.inbound_planes > 1:
                # A capacity probe past layer 0 (PREFILL_PP_LAYER_OFFSET), as in forward: no upstream rank sends the
                # sealed snapshots, so copies of the live stream stand in for them.
                inherited = _probe_sealed_planes(hidden, self.inbound_planes - 1)
        else:
            hidden, inherited = self._unpack_handoff(token_ids)
        residual = self._residual_factory(hidden, inherited)
        assert residual.num_sealed == self.inbound_planes - 1, (
            f"rank starting at layer {self.first_layer_idx} opened with {residual.num_sealed} sealed snapshots, "
            f"expected {self.inbound_planes - 1}"
        )
        rows = hidden.shape[2] // n
        sp_factor = tuple(self.mesh_device.shape)[self.sp_axis]
        empty = [False] * n if traced else [c.is_empty for c in chunks]
        if not traced:
            # One MoE padding for every layer of the forward: the MoE block's planner reads the chunks themselves
            # (MoEBlockPacking); TtMoe's PackedPadding is None when every row is real.
            if self.moe_is_block:
                from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockPacking

                padding_config = MoEBlockPacking(chunks=list(chunks))
            else:
                padding_config = packed_padding(self.mesh_device, chunks, sp_factor, rows, sp_axis=self.sp_axis)

        # Each chunk's KDA scalars, built once per forward like the single-chunk path builds them once per
        # chunk: borrowed from its metadata when traced, uploaded from its host ints when eager.
        ctxs, owned = [], []
        try:
            for k in range(n):
                chunk = None if traced else chunks[k]
                if not traced and chunk.is_empty:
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
                    packed_padding_config=padding_config,
                    attn_input_tap=attn_input_tap,
                    zero_pad=zero_pad,
                )
                if layer_tap is not None and not layer.kv_only:
                    layer_tap(local_idx, residual.current())
        finally:
            for scalar in owned:
                ttnn.deallocate(scalar)
            if not traced and padding_config is not None:
                padding_config.deallocate()

        if self.kv_only_last_layer:
            residual.discard()
            return None
        if not self.is_last_rank:
            return self._pack_handoff(*residual.handoff())
        hidden = residual.finish()
        return self.norm(hidden) if self.norm is not None else hidden
