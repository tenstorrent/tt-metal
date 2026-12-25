# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill runtime for Kimi-K3.

`TtPrefillRuntime` is reused with Kimi-K3-specific transformer, carry and interval handling:

* the transformer it drives is `TtKimiK3Transformer` (the `MODEL_CLS` seam), because only 24 of
  Kimi-K3's 93 layers write a KV slab and its residual is block-structured, so it cannot reuse the
  shared block; and
* the chunk start must be 32-token aligned for KDA; the end may be any real length. Host bounds
  are checked before execution; device-only trace metadata must satisfy the same contract on
  every replay.
"""

from __future__ import annotations

import inspect

from loguru import logger

import ttnn
from models.demos.common.prefill.media.fetch import fetch_media, media_rows, report_failed
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import (
    MediaRef,
    PrefillChunk,
    partial_chunk_counts,
    validate_chunks,
    validate_media_refs,
)
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.tt.kimi_k3.attention import validate_kda_bounds
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format


class TtKimiK3Runtime(TtPrefillRuntime):
    MODEL_CLS = TtKimiK3Transformer

    def __init__(self, mesh_device, hf_config, state_dict, config, media_embedding_reader=None):
        """media_embedding_reader: the first rank's EmbeddingReader, or None when this run splices no images. The
        model's splice reads it, and release_trace closes it."""
        super().__init__(mesh_device, hf_config, state_dict, config)
        self.media_embedding_reader = media_embedding_reader
        if media_embedding_reader is not None:
            self.model.media_embedding_reader = media_embedding_reader

    def _new_model(self, **kwargs):
        return super()._new_model(partial_counts=partial_chunk_counts(self.config), **kwargs)

    def _build_model(self, state_dict: dict) -> None:
        # The shared build starts GLM-5.3's MTP predictor before MODEL_CLS runs, so reject here.
        if self.config.mtp_levels:
            raise ValueError(f"Kimi-K3 has no MTP predictor; got mtp_levels={self.config.mtp_levels}")
        super()._build_model(state_dict)

    @property
    def activation_planes(self) -> int:
        """The live stream plus every AttnRes snapshot sealed before this rank's first layer.

        A read scores the live sum against the whole sealed set, and the snapshots for upstream
        layers exist only on the rank that produced them, so they arrive in the payload. Mirrors
        `KimiK3Adapter.pipeline_activation_planes`, which sizes the socket — the two are read at the
        same boundary and disagreeing shows up as a rendezvous failure, not a wrong answer.
        """
        return 1 + self.config.first_layer_idx // KimiK3Config.ATTN_RES_BLOCK_SIZE

    @property
    def dflash_partial_separate_segment(self) -> bool:
        """Send the drafter partial as its own D2D segment instead of concatenating onto the AttnRes planes,
        eliminating the per-hop concat/slice/copy of up to 8 hidden planes."""
        return self.config.dflash_enabled

    def make_placeholder_activation(self, dflash_packed=True):
        """Hidden AttnRes planes only; under DFlash the partial travels in its own D2D segment."""
        return super().make_placeholder_activation(dflash_packed=False)

    def _make_partial_placeholder(self):
        """One plane at the hidden's width: the partial alone, without the AttnRes planes beside it."""
        hidden = super().make_placeholder_activation(dflash_packed=False)
        partial = ttnn.slice(hidden, [0, 0, 0, 0], [1, 1, hidden.shape[2], hidden.shape[3]])
        ttnn.deallocate(hidden)
        return partial

    def _dflash_owned_targets(self, dcfg):
        # Both verifiers have 93 layers of width 7168. Only K3.1 has a DSA indexer.
        if dcfg.base_model:
            parent = dcfg.base_model.rstrip("/").split("/")[-1].lower()
            expected = "kimi-k3.1" if self._has_index_cache else "kimi-k3"
            if parent != expected and not parent.startswith(expected + "-"):
                raise ValueError(f"DFlash base_model {dcfg.base_model!r} does not match verifier {expected}")
        return super()._dflash_owned_targets(dcfg)

    def _dflash_tap_layer(self, target_layer_idx: int) -> int:
        """DSpark and DFlash2 (MLA, K3.1 taps 7/23/51/67/83/91) tap target t at layer t+1's attention input
        (``aggregate_stream``, verified against blaze ``generate_k31_mla_trace.py`` and SGLang's K3 attn_res
        read before attn_norm)."""
        return target_layer_idx + 1

    @property
    def _has_index_cache(self) -> bool:
        """Whether the full-attention layers are DSA layers with an indexer key cache (Kimi-K3.1): the table
        then carries it as config 1. Read from the config, not the caches, so every rank agrees, including
        one with no MLA layer and hence no caches to look at."""
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer

        return resolve_has_indexer(self.hf_config)

    def _my_mla_layer_ids(self):
        """The GLOBAL model layers in this rank's slice that own a KV slab."""
        first = int(self.config.first_layer_idx)
        end = first + int(self.config.num_layers)
        return [layer for layer in KimiK3Config.mla_layer_ids() if first <= layer < end]

    def _schedule(self, first_layer_idx=None, num_my_layers=None):
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule

        first = self.config.first_layer_idx if first_layer_idx is None else int(first_layer_idx)
        count = self.config.num_layers if num_my_layers is None else int(num_my_layers)
        return KimiK3LayerSchedule.build(KimiK3Config, first, count)

    def compile(self, kv_caches) -> None:
        """Hand the engine-owned KDA state slabs to the model, then warm up as usual.

        The slabs are the KDA carries' only store, so they must be on the model before the first
        forward: under trace `compile()` runs `_prepare_trace`, whose warm pass is the first time a
        KDA layer loads and stores, and the capture bakes the slab addresses in. The shared runtime
        passes the model only `kv_caches.kvpe`, which is why this is an attribute and not a forward
        argument.
        """
        slabs = getattr(kv_caches, "kda_states", None)
        has_kda_layers = self.model.has_kda_layers
        if (slabs is not None) != has_kda_layers:
            raise RuntimeError(
                "Kimi-K3 KDA state is split: the engine allocated "
                f"{'the' if slabs is not None else 'no'} slabs and the model has "
                f"{'its' if has_kda_layers else 'no'} KDA layers; allocate_kv_cache and build_runtime "
                "disagree on which layers are KDA"
            )
        if slabs is not None:
            self._check_kda_slabs(slabs, self.model.schedule.rank_kda_layer_ids())
        self.model.kda_states = slabs
        self._enable_traced_media()
        super().compile(kv_caches)
        self._warm_media()

    def _traces_media(self) -> bool:
        """Whether this rank splices media under trace: a traced forward on the first rank with a reader."""
        if getattr(self, "media_embedding_reader", None) is None:
            return False
        cfg = self.config
        return bool(cfg.use_trace and cfg.is_first_rank)

    def _enable_traced_media(self) -> None:
        """Allocate the traced splice's buffers before the shared compile() warms and prepares the capture, which
        then records the splice in every traced forward, packed or one chunk per forward."""
        if not self._traces_media():
            return
        cfg = self.config
        self.model.media_embedding_reader = self.media_embedding_reader
        self.model.enable_traced_media(cfg.forward_chunks * cfg.chunk_size)
        logger.info("Kimi media splice traced: one fixed table per chip, staged in place before each replay")

    def _arm_media(self, media_refs) -> bool:
        """Publish this forward's refs on the model for its one embed. Empty refs publish nothing: returns False."""
        if not media_refs:
            return False
        if not self.config.is_first_rank:
            raise ValueError("media is spliced on the first rank only; a non-first rank must not be given media refs")
        if self.media_embedding_reader is None:
            raise ValueError("media refs need a media_embedding_reader")
        if self.config.use_trace:
            raise ValueError(
                "traced media refs need the traced splice's buffers (TtKimiK3Runtime.compile); "
                "this traced runtime has none"
            )
        self.model.media_refs_hook = tuple(media_refs)
        return True

    def set_layer_completion_sink(self, sink) -> None:
        super().set_layer_completion_sink(sink)
        self.model.chunk_failure_sink = sink

    def set_chunk_failure_sink(self, sink) -> None:
        """Register where chunk_failed goes when layer acks travel as D2H records rather than through a sink."""
        self.model.chunk_failure_sink = sink

    def _warm_media(self) -> None:
        """Compile the eager splice once, at the largest load, as MiniMax-M3's runtime does: one image per chunk over
        the first SP rank's positions of that chunk, so that rank's table holds every position it has. The rows are
        zeros, so the store need not be reachable at compile time. The splice's buffers stay allocated for serving. A
        traced runtime has one fixed table, which compile()'s warm passes already ran."""
        cfg = self.config
        if self.media_embedding_reader is None or not cfg.is_first_rank:
            return
        if cfg.use_trace:
            return
        n = cfg.chunk_size // cfg.sp_factor
        refs = [MediaRef(k, 0, n, stub_media_key(n, k)) for k in range(cfg.forward_chunks)]
        self.model.warm_media(refs, cfg.chunk_size, cfg.forward_chunks)
        logger.info(
            f"Kimi media splice warmed at the largest load: {cfg.forward_chunks} x {n} image rows on one SP rank"
        )

    def release_trace(self) -> None:
        """The runner's pre-close hook: the shared release, then close the media embedding reader. Idempotent.
        A failed close is logged, not raised, so it cannot abort device teardown."""
        try:
            super().release_trace()
        finally:
            model = getattr(self, "model", None)
            traced = getattr(model, "traced_media", None)
            try:
                if traced is not None:
                    model.traced_media = None
                    traced.release()
            finally:
                reader, self.media_embedding_reader = self.media_embedding_reader, None
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        logger.exception("[kimi_k3] closing the media embedding reader")

    def kv_migration_stages(self, kv_caches, first_layer_idx=None, num_my_layers=None):
        """One stage per table config, always, in config order: kvpe, the DSA index cache when the model has
        an indexer (Kimi-K3.1), KDA recurrent, KDA convolution. Under DFlash the drafter's stages follow, as
        in the shared runtime: K and V for DSpark (GQA), one latent stage for DFlash2 (MLA). The index cache
        shares the kvpe cache's slabs, so its stage is numbered the same way.

        Kimi-K3 writes a KV slab on 24 of its 93 layers, so a 12-layer rank owns 3. The shared
        implementation reports the rank's LAYER span, which disagrees with the cache it describes
        (`cache batch dim 3 != num_users(1) * num_my_layers(12)`) and, past that assert, would step
        the DRAM bank round-robin once per layer instead of once per slab and address every slab
        wrongly. So the kvpe stage is numbered in compacted MLA-slot space, and the two KDA stages in
        compacted KDA-slot space, each over one consolidated slab (`KdaStates`). The per-stage
        allgather is collective, so every rank returns exactly three, with `KvCacheStage(0, 0, 0)`
        standing in for a cache this rank does not hold.

        The compacted numberings are internal: `kv_table_layer_rows` and `kda_table_layer_rows` map
        them back to the model's layer axis before anything is published.
        """
        from models.demos.common.prefill.runners.migration import KvCacheStage

        schedule = self._schedule(first_layer_idx, num_my_layers)
        first_layer_idx, last = schedule.first_layer_idx, schedule.first_layer_idx + schedule.num_layers
        # Compacted slot spaces: how many slabs / carries the ranks before this one own.
        first_slot = sum(1 for layer in schedule.mla_layer_ids if layer < first_layer_idx)
        my_slots = [layer for layer in schedule.mla_layer_ids if first_layer_idx <= layer < last]
        first_kda = sum(1 for layer in KimiK3Config.kda_layer_ids() if layer < first_layer_idx)
        my_kda = list(schedule.rank_kda_layer_ids())

        if (kv_caches.index is not None) != (self._has_index_cache and kv_caches.kvpe is not None):
            raise RuntimeError(
                f"the index cache is {'present' if kv_caches.index is not None else 'absent'} but the model "
                f"{'has' if self._has_index_cache else 'has no'} DSA indexer and the kvpe cache is "
                f"{'present' if kv_caches.kvpe is not None else 'absent'}; allocate_kv_cache disagrees with the runtime"
            )
        # An empty stage still sits at this rank's slot offset: the merged table requires the gathered
        # stages to tile [0, total), and one at 0 would break that on any later rank.
        null_kda = KvCacheStage(0, first_kda, 0)
        # `allocate_kv_cache` returns kvpe=None for a rank that owns no full-attention layer, which
        # is reachable: a 1-layer bring-up run is layer 0, and layer 0 is KDA. No slabs, no stage.
        if kv_caches.kvpe is None:
            if my_slots:
                raise RuntimeError(f"no KVPE cache allocated but layers {my_slots} own MLA slabs")
            token_stages = [KvCacheStage(0, first_slot, 0)] * (1 + self._has_index_cache)
        else:
            # The KVPE cache also holds a traced packed forward's scratch slot (cache_num_users); the KDA slabs do not.
            slabs_per_user = kv_caches.kvpe.storage.shape[0] // self.config.cache_num_users
            if slabs_per_user != len(my_slots):
                raise RuntimeError(
                    f"KVPE cache holds {slabs_per_user} slabs per slot but layers "
                    f"[{first_layer_idx}, {last}) own {len(my_slots)} MLA layers "
                    f"({my_slots}); the table cannot place them unless the cache is sized to the stage"
                )
            token_stages = [KvCacheStage(self._kvpe_base_address(kv_caches), first_slot, len(my_slots))]
            if self._has_index_cache:
                # Every DSA layer owns its indexer, so the index cache has the kvpe cache's slabs.
                token_stages.append(KvCacheStage(int(kv_caches.index.buffer_address()), first_slot, len(my_slots)))

        kda = getattr(kv_caches, "kda_states", None)
        if kda is None:
            if my_kda:
                raise RuntimeError(f"no KDA state slabs allocated but layers {my_kda} are KDA layers")
            return [*token_stages, null_kda, null_kda, *self._dflash_stages(last)]
        self._check_kda_slabs(kda, my_kda)
        return [
            *token_stages,
            KvCacheStage(int(kda.recurrent.buffer_address()), first_kda, len(my_kda)),
            KvCacheStage(int(kda.convolution.buffer_address()), first_kda, len(my_kda)),
            *self._dflash_stages(last),
        ]

    def _check_kda_slabs(self, slabs, layer_ids) -> None:
        """The slabs must hold exactly `layer_ids` and every slot the runtime admits: the copies skip an
        out-of-range slot on device without an error."""
        if tuple(slabs.layer_ids) != tuple(layer_ids):
            raise RuntimeError(f"KDA slabs cover layers {slabs.layer_ids} but the runtime owns {tuple(layer_ids)}")
        if slabs.num_slots != self.config.num_users:
            raise RuntimeError(f"KDA slabs hold {slabs.num_slots} slots but the runtime serves {self.config.num_users}")

    def _dflash_stages(self, end_layer: int):
        """The drafter's stages after the model's stages (K and V, or the MLA latent). Their rows continue the
        model's layer axis (93..97 on the tail), where the drafter's layer completions are numbered too."""
        return self._dflash_migration_stages(end_layer) if self.config.dflash_enabled else []

    def kv_table_layer_rows(self, stage_layouts):
        """Publish slab i at its model layer, so table rows stay on the layer axis.

        Golden traces and every consumer are keyed by model layer, so widening here means the
        read-back side needs no knowledge of the compacted numbering.
        """
        mla_ids = KimiK3Config.mla_layer_ids()
        if stage_layouts:
            total_slabs = sum(stage["count"] for stage in stage_layouts[0])
        else:
            total_slabs = len(self._my_mla_layer_ids())
        return list(mla_ids[:total_slabs])

    def kda_table_layer_rows(self, stage_layout):
        """The KDA analogue of `kv_table_layer_rows`: compacted KDA slot i -> model layer."""
        total = sum(stage["count"] for stage in stage_layout) if stage_layout else self._schedule().num_kda_layers
        return list(KimiK3Config.kda_layer_ids()[:total])

    def build_kv_chunk_table(
        self,
        kv_caches,
        path: str,
        *,
        first_layer_idx: int = 0,
        num_my_layers=None,
        stage_layouts=None,
    ) -> str:
        """One merged table over kvpe (config "00"), the DSA index cache when the model has one (K3.1,
        "01"), and the KDA slabs (the next two configs: "01"/"02" on K3, "02"/"03" on K3.1).

        `stage_layouts` is one gathered layout per stage of `kv_migration_stages`, in order; None
        (single-rank / tests) gathers them here. The kvpe and index layouts go to the shared builder as
        block-cyclic stages, both published on the model's layer axis (the index cache sits on the MLA
        layers, as GLM's on its full-indexer layers); the KDA layouts travel inside `KdaTableSpec`, since their configs sit on
        the contract's synthetic position axis, not the token axis. Under pipeline parallelism rank 0
        builds the table and may hold different KDA layers than a stage it describes, which is why the
        spec carries the geometry and the gathered layouts rather than only this rank's tensors.
        """
        from models.demos.common.prefill.runners.migration import allgather_kv_stage_layout
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.kda_geometry import kimi_k3_kda_geometry
        from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import (
            KdaTableSpec,
            build_and_serialize_kv_chunk_table,
        )

        if kv_caches.kvpe is None:
            raise RuntimeError(
                "Kimi-K3 cannot publish a KV chunk table from a rank without an MLA layer; run at least "
                f"through layer {KimiK3Config.mla_layer_ids()[0]} or disable migration"
            )
        if stage_layouts is None:
            stage_layouts = [
                allgather_kv_stage_layout(
                    self.mesh_device, stage.base_addr, self.config.mesh_shape, stage.first_layer, stage.count
                )
                for stage in self.kv_migration_stages(kv_caches, first_layer_idx, num_my_layers)
            ]
        n_model_stages = 3 + self._has_index_cache
        stage_layouts, dflash_caches, dflash_spec, dflash_first_layer = self._dflash_table_args(
            stage_layouts, n_model_stages
        )
        if len(stage_layouts) != n_model_stages:
            raise RuntimeError(
                f"Kimi-K3 declares {n_model_stages} migration stages but {len(stage_layouts)} "
                "layouts were gathered; the caller must gather one per stage of kv_migration_stages"
            )
        *token_layouts, recurrent_layout, convolution_layout = stage_layouts
        kvpe_layout = token_layouts[0]

        # The gathered kvpe stage is authoritative for this rank's slab range (compacted MLA-slot space),
        # not the caller's model-layer span. Mirrors the shared implementation.
        my_rank = int(ttnn.distributed_context_get_rank())
        mine = [stage for stage in kvpe_layout if stage["rank"] == my_rank]
        if mine:
            first_layer_idx = int(mine[0]["first_layer"])
            num_my_layers = int(mine[0]["count"])

        kda = None
        if sum(stage["count"] for stage in recurrent_layout) > 0:
            slabs = getattr(kv_caches, "kda_states", None)
            # The one K3 geometry builder, shared with the slab allocation, so the published layout is the
            # one the slabs were allocated with.
            geometry = kimi_k3_kda_geometry(self.config.mesh_shape, self.config.sp_axis, self.config.tp_axis)
            if slabs is not None and slabs.geometry != geometry:
                raise RuntimeError(f"KDA slab geometry {slabs.geometry} != runtime geometry {geometry}")
            kda = KdaTableSpec(
                geometry=geometry,
                recurrent=None if slabs is None else slabs.recurrent,
                convolution=None if slabs is None else slabs.convolution,
                recurrent_layout=recurrent_layout,
                convolution_layout=convolution_layout,
                layer_rows=self.kda_table_layer_rows(recurrent_layout),
            )

        mla_rows = self.kv_table_layer_rows([kvpe_layout])
        return build_and_serialize_kv_chunk_table(
            mesh_device=self.mesh_device,
            kvpe_cache=kv_caches.kvpe,
            seq_len=self.config.max_seq_len,
            num_layers=self.config.num_layers,
            mesh_shape=self.config.mesh_shape,
            sp_axis=self.config.sp_axis,
            tp_axis=self.config.tp_axis,
            num_users=self.config.num_users,
            # The KVPE cache also holds a traced packed forward's scratch slot, which the table does not publish.
            cache_num_users=self.config.cache_num_users,
            chunk_size_global=self.config.chunk_size,
            path=path,
            first_layer_idx=first_layer_idx,
            num_my_layers=num_my_layers,
            stage_layouts=token_layouts,
            layer_rows=mla_rows,
            index_kv_cache=kv_caches.index,
            index_layer_ids=mla_rows if self._has_index_cache else None,  # the index cache shares kvpe's slabs
            kda=kda,
            dflash_caches=dflash_caches,
            dflash_spec=dflash_spec,
            dflash_first_layer=dflash_first_layer,
        )

    def prefill_chunk(self, *args, **kwargs):
        """Validate the KDA bounds, then defer to the shared runtime.

        ``media_refs`` is popped before bind_partial: the shared signature does not name it, and the
        runner passes it whenever the forward has media. Eager forwards take it from a one-shot
        hook; traced forwards stage the rows before replay and use the host slot to report fetch failures.
        """
        media_refs = kwargs.pop("media_refs", ())
        # Bound from the real signature rather than by counting positions: `actual_start` is the
        # fourth positional parameter, and the third is `slot_id`.
        bound = inspect.signature(TtPrefillRuntime.prefill_chunk).bind_partial(self, *args, **kwargs)
        # Validate before replaying a trace. Device-only metadata must satisfy the same
        # aligned-start, nonempty-interval contract.
        start, end = bound.arguments.get("actual_start"), bound.arguments.get("actual_end")
        validate_kda_bounds(start, end)
        if self._traces_media() and self.model.traced_media is not None:
            chunks = None
            if media_refs:
                slot_id = bound.arguments.get("slot_id")
                if slot_id is None or start is None or end is None:
                    raise ValueError(
                        "traced media refs need the chunk's host slot and bounds (slot_id, actual_start, actual_end)"
                    )
                chunks = [PrefillChunk(slot_id, start, end)]
            self._stage_traced_media(chunks, media_refs)
            return super().prefill_chunk(*args, **kwargs)
        armed = self._arm_media(media_refs)
        try:
            return super().prefill_chunk(*args, **kwargs)
        finally:
            if armed:  # the forward takes the hook; this covers a failure before it does
                self.model.media_refs_hook = None

    def prefill_forward(self, input_tensor, kv_caches, chunks, *args, **kwargs):
        """Validate the chunks, pop ``media_refs`` (the shared signature does not take them), then run it.

        The chunks are checked against the shared chunk rules (validate_chunks) and each non-empty chunk against the
        KDA bounds contract (32-aligned start, end past it), all before any device work. A chunk at
        `actual_start == 0` starts its request from zero KDA state on device: each chunk position's start scalar is
        the `zero_fill_at_zero` of its state import (#62926), so no host reset is needed, traced or eager.
        """
        cfg = self.config
        validate_chunks(
            chunks,
            chunk_size=cfg.chunk_size,
            forward_chunks=cfg.forward_chunks,
            num_users=cfg.num_users,
            max_seq_len=cfg.max_seq_len,
        )
        for c in chunks:
            if not c.is_empty:
                validate_kda_bounds(c.actual_start, c.actual_end)
        media_refs = kwargs.pop("media_refs", ())
        if cfg.use_trace and self.model.traced_media is not None:
            self._check_traced_media_metadata(kwargs.get("metadata_msg"))
            self._stage_traced_media(chunks, media_refs)
            return super().prefill_forward(input_tensor, kv_caches, chunks, *args, **kwargs)
        armed = self._arm_media(media_refs)
        try:
            return super().prefill_forward(input_tensor, kv_caches, chunks, *args, **kwargs)
        finally:
            if armed:  # the forward takes the hook; this covers a failure before it does
                self.model.media_refs_hook = None

    def _stage_traced_media(self, chunks, media_refs) -> None:
        """Write one traced forward's media rows into the splice's persistent buffers before its replay. Every
        forward, refs or not: a refless one clears what the previous forward staged. After the chunk and ref checks,
        so a refused forward leaves the buffers as the last replay read them."""
        traced_media = self.model.traced_media
        rows_of, failed = None, {}
        sink, failures = self.model.chunk_failure_sink, self.model.media_failures
        if media_refs:
            validate_media_refs(media_refs, chunks)
            media_refs, rows_of, failed = fetch_media(
                self.media_embedding_reader,
                media_refs,
                media_rows(media_format, traced_media.hidden),
                sink,
                failures,
            )
        traced_media.stage(chunks, media_refs, rows_of)
        report_failed(chunks, failed, sink, failures)

    def _check_traced_media_metadata(self, metadata_msg) -> None:
        """A traced packed forward copies metadata_msg into the fixed-size record its D2D send forwards. The first
        rank's received H2D metadata also carries the media refs and is longer; the runner passes the forward's chunk
        metadata alone, in its pre-allocated record (prefill_runner._ack_metadata). Refuse a longer record here, on
        host, rather than let the copy fail on device."""
        record = getattr(self, "trace_metadata_msg", None)
        if metadata_msg is None or record is None or metadata_msg is record:
            return
        if tuple(metadata_msg.shape) != tuple(record.shape):
            raise ValueError(
                f"traced media: the forward's metadata {tuple(metadata_msg.shape)} is not the chunk record "
                f"{tuple(record.shape)}; the runner passes a traced first rank's chunk metadata without the refs"
            )
