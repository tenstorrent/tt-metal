# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The eager image splice on TtPrefillTransformer's first rank (Mistral Large 4), as Kimi-K3's transformer does it.

TtPrefillTransformer embeds with DeepSeek's 1D ``TtParallelEmbedding``, as Kimi does: the full vocabulary is on every SP
rank, each rank looks up only its own positions, and there is no vocab reduce-scatter. So the splice is Kimi's
by-position one (``KimiMediaSplice``, on ``models/demos/common/prefill/media/splice.py``), fed by the shared fetch
(``media/fetch.py``). The image rows are an encoder service's stored value in the format of
``kimi_k3_moonvit_v2/service/format.py``: a 16-byte "image" header, then ``n`` bf16 rows of width ``hidden``.

The runtime trusts the refs' positions: the runner checks each ref against its chunk's bounds (``validate_media_refs``),
and the engine that tokenized the prompt placed the placeholders.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

import ttnn
from models.demos.common.prefill.media.fetch import fetch_media, image_rows, report_failed
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import KimiMediaSplice
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format


class ByPositionMediaSplicing:
    """The eager splice on a transformer that embeds with ``TtParallelEmbedding`` (``self.embed``) on its first rank.

    The host reads ``mesh_device``, ``sp_axis``, ``tp_axis``, ``is_first_rank``, ``is_balanced`` and ``embed``, and
    calls ``_init_media_splicing()`` in ``__init__``. Its runtime (TtMediaPrefillRuntime) sets
    ``media_embedding_reader``, the one-shot ``media_refs_hook`` for a forward (the shared runtime's calls into
    forward / forward_packed do not name media_refs) and ``chunk_failure_sink``.

    The class defaults leave a model that takes no media (or one built without ``__init__``) splicing nothing.
    """

    media_embedding_reader = None
    media_refs_hook = None
    chunk_failure_sink = None
    _media_splice = None

    def _init_media_splicing(self) -> None:
        # First rank only. None leaves the token embedding as-is.
        self.media_embedding_reader = None
        self.media_refs_hook = None
        # Where a chunk whose media can't be served is reported (report_failed); None raises instead.
        self.chunk_failure_sink = None
        self.media_failures = Counter()
        self._media_splice = None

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
            raise ValueError("a media splice needs the block-cyclic layout; is_balanced=True does not take media")

    def _splice_media(self, hidden, chunks, media_refs, rows_of=None):
        """Replace token embeddings at ``media_refs`` with image rows. First rank only.

        ``hidden`` is the 1D embedding, ``[1, 1, rows, emb/tp]``. ``rows_of(ref)`` gives a ref's rows; by default they
        are read from ``media_embedding_reader``, and a chunk whose media can't be served fails alone (fetch_media,
        report_failed).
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
                image_rows(media_format, self.embed.emb_dim),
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

    def warm_media(self, refs, chunk_size: int, n_chunks: int) -> None:
        """Compile the splice: embed zeros, splice zero rows, free the result. Does not run the layers or read the
        store. The splice's buffers stay allocated for serving.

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
