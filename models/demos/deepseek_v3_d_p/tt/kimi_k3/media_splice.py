# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Splice stored image embeddings into Kimi-K3.1's token embeddings (Kimi-K3 shares the code).

Kimi's first rank embeds with DeepSeek's 1D ``TtParallelEmbedding``: the full vocabulary is on every
SP rank, each rank looks up only its own positions, and there is no vocab reduce-scatter. That is the
``by_position=True`` layout of ``models/demos/common/prefill/media/splice.py``. The image rows are the
MoonViT-V2 encoder service's stored value (``kimi_k3_moonvit_v2/service/format.py``: a 16-byte header,
then ``n`` bf16 rows of width ``hidden``). Image is the only kind. The Mooncake reader, or the stub reader
(``PREFILL_MEDIA_STUB_EMBEDDINGS=1``), supplies them. Nothing here runs the vision encoder.

The runtime trusts the refs' positions, as MiniMax-M3's does: the runner checks each ref against its chunk's
bounds (``validate_media_refs``), and the engine that tokenized the prompt placed the placeholders. The token
ids reach the device over H2D, so the first rank has no host copy to check them against.
"""

from __future__ import annotations

import ttnn
from models.demos.common.prefill.media.fetch import fetch_media, image_rows
from models.demos.common.prefill.media.plan import SplicePlan, plan_media_splice
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format


class KimiMediaSplice:
    """Device splice for one first rank, on MediaSpliceBuffers (by_position).

    Eager: the buffers are allocated on the first forward with images and reused; a later forward of another width
    raises rather than writing a lookup of the wrong length. Traced (``s_total`` given): they are allocated here,
    before compile()'s warm passes and the capture. The runtime stages each forward before its replay, and the
    capture reads them with splice().
    """

    def __init__(
        self,
        mesh_device,
        *,
        hidden: int,
        sp: int,
        mesh_shape,
        sp_axis: int,
        tp_axis: int,
        reader,
        s_total: int | None = None,
    ):
        self.mesh_device = mesh_device
        self.hidden = hidden
        self.sp = sp
        self.mesh_shape = tuple(mesh_shape)
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        self.reader = reader
        self.buffers: MediaSpliceBuffers | None = None
        self._s_local: int | None = None
        if s_total is not None:
            self._allocate(s_total)

    def _allocate(self, s_total: int) -> None:
        self.buffers = MediaSpliceBuffers(
            self.mesh_device,
            sp=self.sp,
            hidden=self.hidden,
            s_total=s_total,
            mesh_shape=self.mesh_shape,
            sp_axis=self.sp_axis,
            tp_axis=self.tp_axis,
            by_position=True,
        )
        self._s_local = s_total // self.sp

    def plan(self, chunks, refs, rows_of=None) -> SplicePlan:
        """Host only: the forward's rows (read from ``reader`` unless ``rows_of`` is given) and where they go."""
        if not chunks:
            raise ValueError("a forward needs at least one chunk")
        if self._s_local % len(chunks):
            raise ValueError(f"{len(chunks)} chunks do not split the {self._s_local} positions of one SP rank")
        if rows_of is None:
            if self.reader is None:
                raise ValueError("media refs need a media_embedding_reader")
            refs, rows_of, _ = fetch_media(self.reader, refs, image_rows(media_format, self.hidden))
        chunk_local = self._s_local // len(chunks)
        plan = plan_media_splice(list(refs), list(chunks), rows_of, self.sp, chunk_local, by_position=True)
        if plan.lookup.shape != (self.sp, self._s_local):
            raise ValueError(
                f"splice plan covers {tuple(plan.lookup.shape)} positions, buffers {self.sp, self._s_local}"
            )
        top = int(plan.lookup.max()) if plan.lookup.numel() else 0
        if top > self._s_local:  # by_position bounds a SP rank's slots by s_local, so this is a planner bug
            raise ValueError(f"splice plan uses table slot {top}; the table has {self._s_local + 1} rows in use")
        return plan

    def stage(self, chunks, refs, rows_of=None) -> None:
        """Write one forward's splice into the buffers, ahead of the splice that reads them (same CQ). A forward
        without refs clears the previous one's."""
        if not refs:
            self.buffers.clear()
            return
        self.buffers.refill(self.plan(chunks, refs, rows_of))

    def apply(self, emb: ttnn.Tensor, chunks, refs, rows_of=None) -> ttnn.Tensor:
        """Eager: ``emb`` [1, 1, n * chunk_local, hidden/tp] with ``refs``' image rows written over the image
        positions. ``rows_of(ref)`` gives a ref's rows; by default they are read from ``reader`` (the warm-up passes
        zeros)."""
        if not refs:
            return emb
        s_local = emb.shape[2]
        if self.buffers is None:
            self._s_local = s_local
        elif self._s_local != s_local:
            raise ValueError(
                f"media splice buffers were built for {self._s_local} positions per SP rank; this forward has {s_local}"
            )
        plan = self.plan(chunks, refs, rows_of)
        if self.buffers is None:  # only once a forward is planned: a refused one allocates nothing
            self._allocate(s_local * self.sp)
        self.buffers.refill(plan)
        return self.splice(emb)

    def splice(self, emb: ttnn.Tensor) -> ttnn.Tensor:
        """``emb`` with the staged image rows at their positions: the ops a trace captures."""
        return splice_media(emb, self.buffers)

    def release(self) -> None:
        """Free the device buffers, after the traces that read them are released."""
        self.buffers.release()
        self.buffers = None
