# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Splice stored image embeddings into Kimi-K3.1's token embeddings (Kimi-K3 shares the code).

Kimi's first rank embeds with DeepSeek's 1D ``TtParallelEmbedding``: the full vocabulary is on every
SP rank, each rank looks up only its own positions, and there is no vocab reduce-scatter. That is the
``by_position=True`` layout of ``models/demos/common/prefill/media_splice.py``. The image rows are the
MoonViT-V2 encoder service's stored value (``kimi_k3_moonvit_v2/service/format.py``: a 16-byte header,
then ``n`` bf16 rows of width ``hidden``). Image is the only kind. The Mooncake reader, or the stub reader
(``PREFILL_MEDIA_STUB_EMBEDDINGS=1``), supplies them. Nothing here runs the vision encoder.

The runtime trusts the refs' positions, as MiniMax-M3's does: the runner checks each ref against its chunk's
bounds (``validate_media_refs``), and the engine that tokenized the prompt placed the placeholders. The token
ids reach the device over H2D, so the first rank has no host copy to check them against.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

import ttnn
from models.common.multimedia_store.reader import FetchRequest
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.experimental.kimi_k3_moonvit_v2.service.format import Header, embeddings


def media_rows_of(reader, hidden: int, refs) -> Callable:
    """``rows_of(ref)`` for ``plan_media_splice``, decoding the encoder's stored value.

    One ``fetch_batch`` for the forward's keys. Each value is copied out before the function
    returns: a reader's view may point into a buffer the next fetch overwrites. Every ref's token
    count is checked against its value before any device work.
    """
    keys = list(dict.fromkeys(ref.media_key for ref in refs))
    bufs = reader.fetch_batch([FetchRequest(key) for key in keys])
    values = {}
    for key, buf in zip(keys, bufs, strict=True):
        kind = Header.read(buf).kind
        if kind != "image":
            raise ValueError(f"media key {key.hex()} holds {kind!r}; Kimi prefill splices image rows only")
        values[key] = np.copy(embeddings(buf, hidden))
    for ref in refs:
        if len(values[ref.media_key]) != ref.num_tokens:
            raise ValueError(
                f"{ref}: stored value has {len(values[ref.media_key])} tokens, the ref names {ref.num_tokens}"
            )
    return lambda ref: values[ref.media_key]


class KimiMediaSplice:
    """Device splice for one first rank. Eager (apply): buffers are allocated on the first forward and reused.
    Traced (allocate_fixed, then stage before each replay): fixed buffers, allocated before the capture.

    ``s_local`` is fixed by the runtime's chunk shape (one chunk, or a packed forward's rows). A
    later eager forward with a different width raises rather than writing a lookup of the wrong length.
    """

    def __init__(self, mesh_device, *, hidden: int, sp: int, mesh_shape, sp_axis: int, tp_axis: int, reader):
        self.mesh_device = mesh_device
        self.hidden = hidden
        self.sp = sp
        self.mesh_shape = tuple(mesh_shape)
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        self.reader = reader
        self.buffers: MediaSpliceBuffers | None = None
        self._s_local: int | None = None

    def allocate_fixed(self, s_total: int) -> None:
        """Buffers a trace can capture: one table tall enough for any forward of s_total positions, allocated now."""
        self.buffers = MediaSpliceBuffers(
            self.mesh_device,
            sp=self.sp,
            hidden=self.hidden,
            s_total=s_total,
            mesh_shape=self.mesh_shape,
            sp_axis=self.sp_axis,
            tp_axis=self.tp_axis,
            by_position=True,
            fixed_height=True,
        )
        self._s_local = s_total // self.sp

    def stage(self, chunks, refs) -> None:
        """Write a forward's image rows into the fixed buffers, before the replay that reads them. Without refs the
        lookup is all zeros, so the captured splice keeps every token embedding."""
        rows_of = media_rows_of(self.reader, self.hidden, refs) if refs else None
        plan = plan_media_splice(
            list(refs), list(chunks), rows_of, self.sp, self._s_local // len(chunks), by_position=True
        )
        self.buffers.refill(plan)

    def apply(self, emb: ttnn.Tensor, chunks, refs, rows_of=None) -> ttnn.Tensor:
        """``emb`` [1, 1, n * chunk_local, hidden/tp] with ``refs``' image rows written over the image positions.

        ``rows_of(ref)`` gives a ref's rows; by default they are read from ``reader`` (the warm-up passes zeros).
        """
        if not refs:
            return emb
        if rows_of is None:
            rows_of = media_rows_of(self.reader, self.hidden, refs)
        chunk_local = emb.shape[2] // len(chunks)
        plan = plan_media_splice(
            list(refs),
            list(chunks),
            rows_of,
            self.sp,
            chunk_local,
            by_position=True,
        )
        s_local = plan.lookup.shape[-1]
        if self.buffers is None:
            self.buffers = MediaSpliceBuffers(
                self.mesh_device,
                sp=self.sp,
                hidden=self.hidden,
                s_total=plan.is_img.numel(),
                mesh_shape=self.mesh_shape,
                sp_axis=self.sp_axis,
                tp_axis=self.tp_axis,
                by_position=True,
            )
            self._s_local = s_local
        elif self._s_local != s_local:
            raise ValueError(
                f"media splice buffers were built for {self._s_local} positions per SP rank; this forward has {s_local}"
            )
        self.buffers.refill(plan)
        return splice_media(emb, self.buffers)
