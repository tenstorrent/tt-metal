# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Splice stored media embeddings into Kimi-K3.1's token embeddings (Kimi-K3 shares the code).

Kimi's first rank embeds with DeepSeek's 1D ``TtParallelEmbedding``: the full vocabulary is on every
SP rank, each rank looks up only its own positions, and there is no vocab reduce-scatter. That is the
``by_position=True`` layout of ``models/demos/common/prefill/media/splice.py``. Each ref names one whole
MoonViT-V2 value: an image or a video block, with a 16-byte kind header and ``n`` bf16 rows of width
``hidden``. A video's timestamp-separated blocks have separate keys; timestamp tokens keep their text
embeddings. Nothing here runs the vision encoder.

The runtime trusts the refs' positions, as MiniMax-M3's does: the runner checks each ref against its chunk's
bounds (``validate_media_refs``), and the engine that tokenized the prompt placed the placeholders. The token
ids reach the device over H2D, so the first rank has no host copy to check them against.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np
from loguru import logger

import ttnn
from models.common.multimedia_store.reader import FetchRequest, StoreUnavailable
from models.demos.common.prefill.media.plan import SplicePlan, plan_media_splice
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.experimental.kimi_k3_moonvit_v2.service.format import Header, embeddings


def _media_rows(buf, hidden: int) -> np.ndarray | ValueError:
    """A view of the rows of one stored value, an image or a video block (they share the row format), or the
    error that refuses it: ``Header.read`` rejects any other kind. Nothing is copied here, so a value of the wrong
    size costs no copy."""
    try:
        Header.read(buf)
        return embeddings(buf, hidden)
    except ValueError as e:
        return e.with_traceback(None)  # kept past this call: drop the frames


def fetch_media(reader, hidden: int, refs, sink=None, failures: Counter | None = None) -> tuple[list, Callable, dict]:
    """The refs to splice, ``rows_of(ref)`` for ``plan_media_splice`` and the failed chunks, decoding the encoder's
    stored values.

    One ``fetch_batch`` for the forward's keys. Every ref's token count is checked against its value's view, before
    any copy and before any device work; then each value a kept ref names is copied out before the function returns:
    a reader's view may point into a buffer the next fetch overwrites.

    A chunk with a ref that can't be served (the reader's error for its key, a value of an unknown kind, or a
    token count other than the ref's) fails its request alone: its refs are left out, so its media positions keep
    their token embeddings, and it comes back in the failed chunks, by chunk index with its first error, for
    report_failed. Without a sink the first such error is raised. ``failures`` counts fetches that failed as a whole
    as batch_failed.
    """
    failures = Counter() if failures is None else failures
    keys = list(dict.fromkeys(ref.media_key for ref in refs))
    try:
        bufs = reader.fetch_batch([FetchRequest(key) for key in keys])
    except StoreUnavailable as e:
        failures["batch_failed"] += 1
        got = dict.fromkeys(keys, StoreUnavailable(str(e)))  # kept past this call: a copy without frames
    else:
        got = {k: b if isinstance(b, Exception) else _media_rows(b, hidden) for k, b in zip(keys, bufs, strict=True)}
    failed = {}
    for ref in refs:
        rows = got[ref.media_key]
        if isinstance(rows, Exception):
            failed.setdefault(ref.chunk_index, rows)
        elif len(rows) != ref.num_tokens:
            failed.setdefault(
                ref.chunk_index,
                ValueError(f"{ref}: stored value has {len(rows)} tokens, the ref names {ref.num_tokens}"),
            )
    if failed and sink is None:
        raise next(iter(failed.values()))
    kept = [ref for ref in refs if ref.chunk_index not in failed]
    rows = {key: np.copy(got[key]) for key in dict.fromkeys(ref.media_key for ref in kept)}
    return kept, lambda ref: rows[ref.media_key], failed


def report_failed(chunks, failed: dict, sink, failures: Counter) -> None:
    """Report each chunk fetch_media failed through ``sink.chunk_failed``, once the other chunks' rows are staged, and
    count it in ``failures`` by its error's class."""
    for k, e in failed.items():
        c = chunks[k]
        failures[type(e).__name__] += 1
        logger.error(
            f"prefill: failing slot {c.slot_id} chunk [{c.actual_start}, {c.actual_end}): {e!r}; "
            f"media failures so far: {dict(failures)}"
        )
        sink.chunk_failed(c.slot_id, c.actual_start, c.actual_end)


class KimiMediaSplice:
    """Device splice for one first rank, on MediaSpliceBuffers (by_position).

    Eager: the buffers are allocated on the first forward with images and reused; a later forward of another width
    raises rather than writing a lookup of the wrong length. Traced (``s_total`` given): they are allocated here,
    before compile()'s warm passes and the capture. The runtime stages each forward before its replay, and the
    capture reads them with splice_media.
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
            refs, rows_of, _ = fetch_media(self.reader, self.hidden, refs)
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
        """Eager: ``emb`` [1, 1, n * chunk_local, hidden/tp] with ``refs``' media rows written over the pad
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
        return splice_media(emb, self.buffers)

    def release(self) -> None:
        """Free the device buffers, after the traces that read them are released."""
        self.buffers.release()
        self.buffers = None
