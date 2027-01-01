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

import itertools
import math
from collections import Counter
from typing import Callable

import numpy as np
import torch
from loguru import logger

import ttnn
from models.common.multimedia_store.reader import FetchRequest, StoreUnavailable
from models.demos.common.prefill.media.plan import SplicePlan, plan_media_splice
from models.demos.common.prefill.media.splice import MediaSpliceBuffers, splice_media
from models.experimental.kimi_k3_moonvit_v2.service.format import Header, embeddings


def _image_rows(key: bytes, buf, hidden: int) -> np.ndarray | ValueError:
    try:
        kind = Header.read(buf).kind
        if kind != "image":
            raise ValueError(f"media key {key.hex()} holds {kind!r}; Kimi prefill splices image rows only")
        return np.copy(embeddings(buf, hidden))
    except ValueError as e:
        return e.with_traceback(None)  # kept past this call: drop the frames


def fetch_media(
    reader, hidden: int, refs, sink=None, failures: Counter | None = None, decode: Callable = _image_rows
) -> tuple[list, Callable, dict]:
    """The refs to splice, ``rows_of(ref)`` for ``plan_media_splice`` and the failed chunks, decoding the encoder's
    stored values.

    One ``fetch_batch`` for the forward's keys. Each value is copied out before the function returns: a reader's view
    may point into a buffer the next fetch overwrites. Every ref's token count is checked against its value before
    any device work.

    A chunk with a ref that can't be served (the reader's error for its key, a value that is not image rows, or a
    token count other than the ref's) fails its request alone: its refs are left out, so its image positions keep
    their token embeddings, and it comes back in the failed chunks, by chunk index with its first error, for
    report_failed. Without a sink the first such error is raised. ``failures`` counts fetches that failed as a whole
    as batch_failed. ``decode(key, value, hidden)`` gives a stored value's rows, or the error that says why not.
    """
    failures = Counter() if failures is None else failures
    keys = list(dict.fromkeys(ref.media_key for ref in refs))
    try:
        bufs = reader.fetch_batch([FetchRequest(key) for key in keys])
    except StoreUnavailable as e:
        failures["batch_failed"] += 1
        got = dict.fromkeys(keys, StoreUnavailable(str(e)))  # kept past this call: a copy without frames
    else:
        got = {k: b if isinstance(b, Exception) else decode(k, b, hidden) for k, b in zip(keys, bufs, strict=True)}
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
    return [ref for ref in refs if ref.chunk_index not in failed], lambda ref: got[ref.media_key], failed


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
    """Device splice for one first rank. Buffers are allocated on the first forward and reused.

    ``s_local`` is fixed by the runtime's chunk shape (one chunk, or a packed forward's rows). A
    later forward with a different width raises rather than writing a lookup of the wrong length.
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

    def apply(self, emb: ttnn.Tensor, chunks, refs, rows_of=None) -> ttnn.Tensor:
        """``emb`` [1, 1, n * chunk_local, hidden/tp] with ``refs``' image rows written over the image positions.

        ``rows_of(ref)`` gives a ref's rows; by default they are read from ``reader`` (the warm-up passes zeros).
        """
        if not refs:
            return emb
        if rows_of is None:
            refs, rows_of, _ = fetch_media(self.reader, self.hidden, refs)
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


def traced_table_height(s_local: int) -> int:
    """Rows of a traced splice table: every position of one SP rank, plus the zero row, in whole tiles. A trace
    replays one table shape at one address, so the table is sized once for the most image rows a forward can give
    one SP rank (by_position: its s_local)."""
    return math.ceil((s_local + 1) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE


class TracedMediaSplice:
    """The splice for a traced forward: persistent device buffers the capture reads, rewritten in place from host
    before each replay, the way the shared traced runtime refreshes its packed padding (_write_sp_sharded).

    Per chip, all allocated once, before compile()'s warm passes and the capture:
      table   ROW_MAJOR bf16 [1, height, hidden/tp], height = traced_table_height(s_local); row 0 zeros
      lookup  ROW_MAJOR uint32 [1, 1, s_local], SP-sharded (0 = keep the token)
      is_img  ROW_MAJOR uint32 [1, 1, s_local, 1], SP-sharded

    stage() (host side, before the replay) plans the forward's rows (plan_media_splice, by_position; the runtime
    fetches them) and copies table, lookup and is_img in place. apply() is captured: is_img is tilized inside the
    trace, then the embedding gather and the where, all on fixed shapes and fixed addresses. A forward without refs
    only has to clear is_img, and only if the previous forward spliced: where() ignores the stale lookup and table
    rows.
    """

    def __init__(
        self, mesh_device, *, hidden: int, sp: int, s_total: int, mesh_shape, sp_axis: int, tp_axis: int, reader
    ):
        if s_total % sp:
            raise ValueError(f"{s_total} positions do not split over {sp} SP ranks")
        if tuple(mesh_shape)[sp_axis] != sp:
            raise ValueError(
                f"SP group of {sp} ranks, but mesh {tuple(mesh_shape)} has {mesh_shape[sp_axis]} on axis {sp_axis}"
            )
        self.mesh_device, self.hidden, self.sp, self.reader = mesh_device, hidden, sp, reader
        self.mesh_shape, self.sp_axis, self.tp_axis = tuple(mesh_shape), sp_axis, tp_axis
        self.tp = self.mesh_shape[tp_axis]
        if hidden % self.tp:
            raise ValueError(f"hidden {hidden} does not split over a TP group of {self.tp}")
        self.s_total, self.s_local = s_total, s_total // sp
        self.height = traced_table_height(self.s_local)
        sp_tp, seq_on_sp = [None, None], [None, None]
        sp_tp[sp_axis], sp_tp[tp_axis] = 0, 1
        seq_on_sp[sp_axis] = 2
        self._sp_tp, self._sp_only, self._seq_on_sp = tuple(sp_tp), self._dims(sp_axis, 0), tuple(seq_on_sp)

        cols = hidden // self.tp
        host = self._host(
            torch.zeros(sp, self.tp * self.height, cols, dtype=torch.bfloat16), ttnn.bfloat16, self._sp_tp
        )
        shards = host.host_buffer()
        self._views = {}
        for coord in itertools.product(*map(range, self.mesh_shape)):
            shard = torch.from_dlpack(shards.get_shard(ttnn.MeshCoordinate(*coord)))
            self._views[coord[sp_axis], coord[tp_axis]] = shard.view(torch.int16).view(self.height, -1).numpy()
        self._host_table = host
        self.table = self._device(host)
        self.lookup = self._device(self._lookup_host(torch.zeros(sp, self.s_local, dtype=torch.int32)))
        self.is_img = self._device(self._is_img_host(torch.zeros(s_total, dtype=torch.bool)))
        self._dirty = False

    @staticmethod
    def _dims(axis: int, dim: int) -> tuple:
        dims = [None, None]
        dims[axis] = dim
        return tuple(dims)

    def _host(self, t, dtype, dims):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=dims, mesh_shape=self.mesh_shape),
        )

    def _device(self, host):
        return ttnn.to_device(host, self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _lookup_host(self, lookup: torch.Tensor):
        return self._host(lookup.reshape(self.sp, 1, self.s_local), ttnn.uint32, self._sp_only)

    def _is_img_host(self, is_img: torch.Tensor):
        return self._host(is_img.reshape(1, 1, -1, 1).to(torch.int32), ttnn.uint32, self._seq_on_sp)

    @staticmethod
    def _write(host, dst) -> None:
        # CQ 0, the queue the replay runs on: the write lands after the previous replay's reads and before the next
        # replay's, with no events. Moving it to another CQ needs events both ways.
        # copy_host_to_device_tensor replaces the destination's declared topology; keep the original
        # (TtPrefillRuntime._write_sp_sharded does the same).
        topology = dst.tensor_topology()
        ttnn.copy_host_to_device_tensor(host, dst, cq_id=0)
        dst.update_tensor_topology(topology)

    def plan(self, chunks, refs, rows_of=None) -> SplicePlan:
        """Host only: the forward's rows (read from ``reader`` unless ``rows_of`` is given) and where they go."""
        if not chunks:
            raise ValueError("a forward needs at least one chunk")
        if self.s_local % len(chunks):
            raise ValueError(f"{len(chunks)} chunks do not split the {self.s_local} positions of one SP rank")
        if rows_of is None:
            if self.reader is None:
                raise ValueError("traced media refs need a media_embedding_reader")
            refs, rows_of, _ = fetch_media(self.reader, self.hidden, refs)
        chunk_local = self.s_local // len(chunks)
        plan = plan_media_splice(list(refs), list(chunks), rows_of, self.sp, chunk_local, by_position=True)
        if plan.lookup.shape != (self.sp, self.s_local):
            raise ValueError(
                f"splice plan covers {tuple(plan.lookup.shape)} positions, buffers {self.sp, self.s_local}"
            )
        top = int(plan.lookup.max()) if plan.lookup.numel() else 0
        if top >= self.height:  # by_position bounds a SP rank's slots by s_local, so this is a planner bug
            raise ValueError(f"splice plan uses table slot {top}; the traced table has {self.height} rows")
        return plan

    def stage(self, chunks, refs, rows_of=None) -> None:
        """Write one forward's splice into the persistent buffers, ahead of its replay (same CQ, so in order behind
        the previous replay that read them). Every refless forward after a spliced one clears is_img."""
        if not refs:
            if self._dirty:
                self._write(self._is_img_host(torch.zeros(self.s_total, dtype=torch.bool)), self.is_img)
                self._dirty = False
            return
        plan = self.plan(chunks, refs, rows_of)
        cols = self.hidden // self.tp
        for sp_rank, slot, rows in plan.runs:
            for t in range(self.tp):
                self._views[sp_rank, t][slot : slot + len(rows)] = rows[:, t * cols : (t + 1) * cols].view(np.int16)
        self._write(self._host_table, self.table)
        self._write(self._lookup_host(plan.lookup), self.lookup)
        self._write(self._is_img_host(plan.is_img), self.is_img)
        self._dirty = True

    def apply(self, emb: ttnn.Tensor) -> ttnn.Tensor:
        """Captured: ``emb`` [1, 1, s_local, hidden/tp] with the staged image rows at the staged positions. Every
        tensor it allocates is a trace intermediate; the buffers it reads keep their addresses."""
        is_img = ttnn.to_layout(self.is_img, ttnn.TILE_LAYOUT)
        gathered = ttnn.embedding(self.lookup, self.table, layout=ttnn.TILE_LAYOUT, dtype=emb.dtype)
        if len(gathered.shape) == 3:
            gathered = ttnn.unsqueeze_to_4D(gathered)
        out = ttnn.where(is_img, gathered, emb)
        ttnn.deallocate(is_img)
        ttnn.deallocate(gathered)
        return out

    def release(self) -> None:
        """Free the device buffers (after the traces that read them are released) and the host table."""
        for t in (self.table, self.lookup, self.is_img):
            ttnn.deallocate(t)
        self._views.clear()
        self._host_table = None
        self._dirty = False
