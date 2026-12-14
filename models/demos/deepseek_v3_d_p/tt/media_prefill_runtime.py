# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TtPrefillRuntime with stored image rows spliced over the first rank's token embeddings, eagerly.

Kimi-K3's runtime (kimi_k3/runtime.py) is the precedent; this is its eager half over TtPrefillTransformer, whose
ByPositionMediaSplicing (tt/media_splice.py) does the splice. An adapter that sets ``supports_media`` builds this
runtime instead of TtPrefillRuntime (MistralLarge4Adapter._new_runtime); every other MLA model keeps the plain one.

The runtime owns the reader (the adapter opens it, release_trace closes it) and hands it to the model. The shared
prefill_chunk / prefill_forward signatures do not take media refs, so they are popped here and published on the model
as a one-shot hook for that forward's embed. Traced media is not served: the runner refuses PREFILL_MEDIA_MAX_REFS
with PREFILL_USE_TRACE unless the adapter sets ``supports_traced_media``, and _arm_media refuses them here too.
"""

from __future__ import annotations

from loguru import logger

from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime


class TtMediaPrefillRuntime(TtPrefillRuntime):
    def __init__(self, mesh_device, hf_config, state_dict, config, media_embedding_reader=None):
        """media_embedding_reader: the first rank's EmbeddingReader (tt/media_reader.py), or None when this run splices
        no images. The model's splice reads it, and release_trace closes it."""
        super().__init__(mesh_device, hf_config, state_dict, config)
        self.media_embedding_reader = media_embedding_reader
        if media_embedding_reader is not None:
            self.model.media_embedding_reader = media_embedding_reader

    def compile(self, kv_caches) -> None:
        super().compile(kv_caches)
        self._warm_media()

    def _arm_media(self, media_refs) -> bool:
        """Publish this forward's refs on the model for its one embed. Empty refs publish nothing: returns False."""
        if not media_refs:
            return False
        if not self.config.is_first_rank:
            raise ValueError("media is spliced on the first rank only; a non-first rank must not be given media refs")
        if self.media_embedding_reader is None:
            raise ValueError("media refs need a media_embedding_reader")
        if self.config.use_trace:
            raise ValueError("this runtime splices media eagerly only; a traced forward takes no media refs")
        self.model.media_refs_hook = tuple(media_refs)
        return True

    def set_layer_completion_sink(self, sink) -> None:
        super().set_layer_completion_sink(sink)
        self.model.chunk_failure_sink = sink

    def set_chunk_failure_sink(self, sink) -> None:
        """Register where chunk_failed goes when layer acks travel as D2H records rather than through a sink."""
        self.model.chunk_failure_sink = sink

    def _warm_media(self) -> None:
        """Compile the eager splice once, at the largest load, as Kimi's runtime does: one image per chunk over the
        first SP rank's positions of that chunk, so that rank's table holds every position it has. The rows are zeros,
        so the store need not be reachable at compile time. The splice's buffers stay allocated for serving."""
        cfg = self.config
        if self.media_embedding_reader is None or not cfg.is_first_rank or cfg.use_trace:
            return
        n = cfg.chunk_size // cfg.sp_factor
        refs = [MediaRef(k, 0, n, stub_media_key(n, k)) for k in range(cfg.forward_chunks)]
        self.model.warm_media(refs, cfg.chunk_size, cfg.forward_chunks)
        logger.info(f"media splice warmed at the largest load: {cfg.forward_chunks} x {n} image rows on one SP rank")

    def release_trace(self) -> None:
        """The runner's pre-close hook: the shared release, then close the media embedding reader. Idempotent.
        A failed close is logged, not raised, so it cannot abort device teardown."""
        try:
            super().release_trace()
        finally:
            reader, self.media_embedding_reader = self.media_embedding_reader, None
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    logger.exception("closing the media embedding reader")

    def prefill_chunk(self, *args, **kwargs):
        """The shared prefill_chunk, with ``media_refs`` popped (the shared signature does not name it; the runner
        passes it whenever the chunk has images) and handed to the model's one embed through its hook."""
        armed = self._arm_media(kwargs.pop("media_refs", ()))
        try:
            return super().prefill_chunk(*args, **kwargs)
        finally:
            if armed:  # the forward takes the hook; this covers a failure before it does
                self.model.media_refs_hook = None

    def prefill_forward(self, *args, **kwargs):
        """The shared prefill_forward, with ``media_refs`` popped and handed on as in prefill_chunk."""
        armed = self._arm_media(kwargs.pop("media_refs", ()))
        try:
            return super().prefill_forward(*args, **kwargs)
        finally:
            if armed:
                self.model.media_refs_hook = None
