# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TtPrefillRuntime with stored image rows spliced over the first rank's token embeddings, eager or traced.

Kimi-K3's runtime (kimi_k3/runtime.py) is the precedent, over TtPrefillTransformer, whose ByPositionMediaSplicing
(tt/media_splice.py) does the splice. An adapter that sets ``supports_media`` builds this runtime instead of
TtPrefillRuntime (MistralLarge4Adapter._new_runtime); every other MLA model keeps the plain one.

The runtime owns the reader (the adapter opens it, release_trace closes it) and hands it to the model.

Eager: the shared prefill_chunk / prefill_forward signatures do not take media refs, so they are popped here and
published on the model as a one-shot hook for that forward's embed.

Traced (PREFILL_USE_TRACE=1, first rank, with a reader): compile() allocates the model's fixed splice buffers
(``traced_media``) before the shared compile warms and captures, so every captured forward splices after its embedding.
Before each replay prefill_chunk (one chunk a forward, Kimi's runtime has only the packed form) or prefill_forward
(packed) fetches the refs and stages their rows into those buffers on the replay's command queue, or clears the
previous forward's when it has none; a chunk whose media can't be served is reported failed, as eagerly. Without a
reader (no PREFILL_MEDIA_MAX_REFS) or off the first rank nothing is allocated and the captures record no splice.
"""

from __future__ import annotations

import inspect

from loguru import logger

from models.demos.common.prefill.media.fetch import fetch_media, image_rows, report_failed
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, validate_media_refs
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format

# The shared prefill_chunk's parameters, to read a call's host bounds whether they come by position or keyword.
_PREFILL_CHUNK_SIGNATURE = inspect.signature(TtPrefillRuntime.prefill_chunk)


class TtMediaPrefillRuntime(TtPrefillRuntime):
    def __init__(self, mesh_device, hf_config, state_dict, config, media_embedding_reader=None):
        """media_embedding_reader: the first rank's EmbeddingReader (tt/media_reader.py), or None when this run splices
        no images. The model's splice reads it, and release_trace closes it."""
        super().__init__(mesh_device, hf_config, state_dict, config)
        self.media_embedding_reader = media_embedding_reader
        if media_embedding_reader is not None:
            self.model.media_embedding_reader = media_embedding_reader

    def compile(self, kv_caches) -> None:
        self._enable_traced_media()
        super().compile(kv_caches)
        self._warm_media()

    def _traced_media(self):
        """The model's traced splice (KimiMediaSplice on fixed buffers) when this forward replays a trace, else None."""
        return getattr(self.model, "traced_media", None) if self.config.use_trace else None

    def _enable_traced_media(self) -> None:
        """Under trace, on the first rank with a reader: allocate the splice's buffers for one forward
        (forward_chunks * chunk_size positions) before the shared compile() warms and prepares the capture, which then
        records the splice in every traced forward. Otherwise nothing: no buffer, and no op in the captures."""
        cfg = self.config
        if self.media_embedding_reader is None or not (cfg.use_trace and cfg.is_first_rank):
            return
        if cfg.mtp_levels:
            raise ValueError("traced media: an MTP first rank embeds its own rows (input_is_embedded); no splice")
        self.model.enable_traced_media(cfg.forward_chunks * cfg.chunk_size)
        logger.info(
            f"media splice traced: one fixed table per chip for {cfg.forward_chunks} x {cfg.chunk_size} positions, "
            "staged in place before each replay"
        )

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
                "traced media refs need the traced splice's buffers (TtMediaPrefillRuntime.compile on a traced first "
                "rank with a reader); this traced runtime has none"
            )
        self.model.media_refs_hook = tuple(media_refs)
        return True

    def _stage_traced_media(self, traced, chunks, media_refs) -> None:
        """Write one traced forward's rows into the splice's buffers ahead of its replay (the same command queue), or
        clear the previous forward's when it has no refs. The refs are checked against ``chunks`` and fetched first,
        so a refused forward leaves the buffers as the last replay read them. A chunk whose media can't be served
        keeps its token embeddings and is reported through the failure sink (fetch_media, report_failed)."""
        rows_of, failed = None, {}
        sink, failures = self.model.chunk_failure_sink, self.model.media_failures
        if media_refs:
            validate_media_refs(media_refs, chunks)
            media_refs, rows_of, failed = fetch_media(
                self.media_embedding_reader, media_refs, image_rows(media_format, traced.hidden), sink, failures
            )
        traced.stage(chunks, media_refs, rows_of)
        report_failed(chunks, failed, sink, failures)

    def _metadata_from_msg(self, metadata_msg) -> None:
        """The shared copy into the persistent chunk record, refused on host when the record is wider: a traced first
        rank's received H2D metadata also carries the media refs, and the runner passes the chunk's words alone
        (prefill_runner._ack_metadata) and does not stage the received record ahead."""
        record = getattr(self, "_trace_metadata_msg", None)
        if (
            self._traced_media() is not None
            and record is not None
            and metadata_msg is not record
            and tuple(metadata_msg.shape) != tuple(record.shape)
        ):
            raise ValueError(
                f"traced media: the chunk's metadata {tuple(metadata_msg.shape)} is not the chunk record "
                f"{tuple(record.shape)}; the runner passes a traced first rank's chunk metadata without the refs"
            )
        super()._metadata_from_msg(metadata_msg)

    def set_layer_completion_sink(self, sink) -> None:
        super().set_layer_completion_sink(sink)
        self.model.chunk_failure_sink = sink

    def set_chunk_failure_sink(self, sink) -> None:
        """Register where chunk_failed goes when layer acks travel as D2H records rather than through a sink."""
        self.model.chunk_failure_sink = sink

    def _warm_media(self) -> None:
        """Compile the eager splice once, at the largest load, as Kimi's runtime does: one image per chunk over the
        first SP rank's positions of that chunk, so that rank's table holds every position it has. The rows are zeros,
        so the store need not be reachable at compile time. The splice's buffers stay allocated for serving. A traced
        runtime has one fixed table, which compile()'s warm passes already ran."""
        cfg = self.config
        if self.media_embedding_reader is None or not cfg.is_first_rank or cfg.use_trace:
            return
        n = cfg.chunk_size // cfg.sp_factor
        refs = [MediaRef(k, 0, n, stub_media_key(n, k)) for k in range(cfg.forward_chunks)]
        self.model.warm_media(refs, cfg.chunk_size, cfg.forward_chunks)
        logger.info(f"media splice warmed at the largest load: {cfg.forward_chunks} x {n} image rows on one SP rank")

    def release_trace(self) -> None:
        """The runner's pre-close hook: the shared release, then the traced splice's buffers (once no trace reads
        them), then close the media embedding reader. Idempotent. A failed close is logged, not raised, so it cannot
        abort device teardown."""
        try:
            super().release_trace()
        finally:
            model = getattr(self, "model", None)
            try:
                if getattr(model, "traced_media", None) is not None:
                    model.release_traced_media()
            finally:
                reader, self.media_embedding_reader = self.media_embedding_reader, None
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        logger.exception("closing the media embedding reader")

    def prefill_chunk(self, *args, **kwargs):
        """The shared prefill_chunk, with ``media_refs`` popped (the shared signature does not name it; the runner
        passes it whenever the chunk has images). Eager: handed to the model's one embed through its hook. Traced:
        staged into the splice's buffers before the replay; every traced chunk stages, so one without refs clears
        what the previous chunk staged. The chunk's host bounds (slot_id, actual_start, actual_end) place the rows."""
        media_refs = kwargs.pop("media_refs", ())
        traced = self._traced_media()
        if traced is not None:
            if media_refs:
                bound = _PREFILL_CHUNK_SIGNATURE.bind_partial(self, *args, **kwargs).arguments
                slot_id, start, end = (bound.get(k) for k in ("slot_id", "actual_start", "actual_end"))
                if None in (slot_id, start, end):
                    raise ValueError(
                        "traced media refs need the chunk's host bounds (slot_id, actual_start, actual_end)"
                    )
                self._stage_traced_media(traced, [PrefillChunk(slot_id, start, end)], media_refs)
            else:
                traced.stage((), ())
            return super().prefill_chunk(*args, **kwargs)
        armed = self._arm_media(media_refs)
        try:
            return super().prefill_chunk(*args, **kwargs)
        finally:
            if armed:  # the forward takes the hook; this covers a failure before it does
                self.model.media_refs_hook = None

    def prefill_forward(self, input_tensor, kv_caches, chunks, *args, **kwargs):
        """The shared prefill_forward, with ``media_refs`` popped and handled as in prefill_chunk (traced: staged for
        the forward's chunks before the replay)."""
        media_refs = kwargs.pop("media_refs", ())
        traced = self._traced_media()
        if traced is not None:
            self._stage_traced_media(traced, list(chunks), media_refs)
            return super().prefill_forward(input_tensor, kv_caches, chunks, *args, **kwargs)
        armed = self._arm_media(media_refs)
        try:
            return super().prefill_forward(input_tensor, kv_caches, chunks, *args, **kwargs)
        finally:
            if armed:
                self.model.media_refs_hook = None
