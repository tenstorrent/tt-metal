# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage-0 image-embedding splice on the device: the image rows plan_media_splice (media/plan.py) lays out per
chip of the SP group, and the lookup and where that put them over the token embeddings at a chunk's image
positions."""

import itertools
import math
from collections import Counter

import numpy as np
import torch

import ttnn
from models.demos.common.prefill.media.plan import SplicePlan, plan_media_splice
from models.demos.common.prefill.media.serve import fetch_media_values, serve_media_refs


class MediaSpliceBuffers:
    """Per-chip image rows, on device, for splice_media.

    Per chip: a ROW_MAJOR table [h, hidden/tp] (ttnn.embedding's weight layout) with row 0 zeros, and a lookup
    (0 = not this chip's). With the vocab sharded over the SP group, lookup [1,1,s_total] and is_img [1,1,s_total,1]
    cover every gathered position: lookup is sharded over the SP group (each chip has its own slots) and replicated
    over the TP group, and is_img is replicated. By position, both cover the chip's own s_local and are sharded
    over the SP group.

    lookup and is_img are allocated once and refilled in place. Each table height's device table and host table are
    allocated on first use and kept; refill writes the rows into the host table's shards in place, which is safe
    because copy_host_to_device_tensor is done with them when it returns.

    fixed_height: one table, allocated here, tall enough for any forward of s_total positions, so a trace can capture
    splice_media: refill then only writes into buffers that never move, and release_tables keeps that table.

    refill overwrites buffers a queued splice may still read, so it must go on the command queue that runs the splice.
    """

    def __init__(
        self,
        mesh_device,
        *,
        sp: int,
        hidden: int,
        s_total: int,
        mesh_shape,
        sp_axis,
        tp_axis,
        by_position: bool,
        fixed_height: bool = False,
    ):
        self.sp, self.hidden = sp, hidden
        self._mesh_device = mesh_device
        sp_tp, sp_only, seq_on_sp = [None, None], [None, None], [None, None]
        sp_tp[sp_axis], sp_tp[tp_axis] = 0, 1
        sp_only[sp_axis] = 0
        seq_on_sp[sp_axis] = 2
        self._sp_tp, self._sp_only = tuple(sp_tp), tuple(sp_only)
        self._is_img_dims = tuple(seq_on_sp) if by_position else (None, None)
        self._mapper = lambda dims: ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=mesh_shape)
        self._mesh_shape, self._axes, self.tp = tuple(mesh_shape), (sp_axis, tp_axis), mesh_shape[tp_axis]

        self._tables = {}
        self.table = None
        looked_up = s_total // sp if by_position else s_total
        self.lookup = self._to_device(
            torch.zeros(sp, 1, looked_up, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._sp_only
        )
        self.is_img = self._to_device(
            torch.zeros(1, 1, s_total, 1, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._is_img_dims
        )
        self._fixed_height = None
        if fixed_height:
            # Row 0, then at most one slot per position one chip holds.
            self._fixed_height = math.ceil((s_total // sp + 1) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
            self.table, host, _ = self.table_for(self._fixed_height)
            ttnn.copy_host_to_device_tensor(host, self.table)

    def _to_device(self, t, dtype, layout, dims):
        return ttnn.from_torch(
            t,
            device=self._mesh_device,
            dtype=dtype,
            layout=layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._mapper(dims),
        )

    def _host(self, t, dtype, layout, dims):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=self._mapper(dims))

    def table_for(self, height: int) -> tuple:
        """(device table, host table, {(sp_row, tp_col): [h, hidden/tp] view of that chip's host shard}) of
        this height, allocated on first use. Only row 0 of each shard is zeroed: runs start at slot 1, and
        lookup never points above the slots a forward fills. The device table is allocated without data; refill's
        upload writes all of it, row 0 included."""
        entry = self._tables.get(height)
        if entry is None:
            empty = torch.empty(self.sp, self.tp * height, self.hidden // self.tp, dtype=torch.bfloat16)
            host = self._host(empty, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self._sp_tp)
            shards = host.host_buffer()
            views = {}
            for coord in itertools.product(*map(range, self._mesh_shape)):
                shard = torch.from_dlpack(shards.get_shard(ttnn.MeshCoordinate(*coord)))
                view = shard.view(torch.int16).view(height, -1).numpy()
                view[0] = 0
                views[coord[self._axes[0]], coord[self._axes[1]]] = view
            device = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, height, self.hidden // self.tp]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self._mesh_device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            entry = self._tables[height] = (device, host, views)
        return entry

    def release_tables(self) -> None:
        """Free every per-height table, and with each host table its pin. A fixed-height one stays: a captured splice
        reads it."""
        for height in [h for h in self._tables if h != self._fixed_height]:
            ttnn.deallocate(self._tables.pop(height)[0])
        fixed = self._tables.get(self._fixed_height)
        self.table = fixed[0] if fixed else None

    # TODO(#66176): write each forward's image rows straight to each chip's shard, without the host table.
    def refill(self, plan: SplicePlan) -> None:
        # Without images, where() keeps every token once is_img is all zeros, whatever lookup and the table hold.
        if not plan.runs and self.table is not None:
            self._write_is_img(plan.is_img)
            return
        self.table, host, views = self.table_for(self._fixed_height or plan.height)
        cols = self.hidden // self.tp
        for sp_row, slot, rows in plan.runs:
            for t in range(self.tp):
                views[sp_row, t][slot : slot + len(rows)] = rows[:, t * cols : (t + 1) * cols].view(np.int16)
        ttnn.copy_host_to_device_tensor(host, self.table)
        ttnn.copy_host_to_device_tensor(
            self._host(plan.lookup.reshape(self.sp, 1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._sp_only),
            self.lookup,
        )
        self._write_is_img(plan.is_img)

    def _write_is_img(self, is_img: torch.Tensor) -> None:
        ttnn.copy_host_to_device_tensor(
            self._host(
                is_img.reshape(1, 1, -1, 1).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._is_img_dims
            ),
            self.is_img,
        )


def fixed_table_height(s_local: int) -> int:
    """Rows of one chip's splice table: every position that chip holds, plus the zero row, in whole tiles.

    One height for every forward, eager or traced, so the table is allocated once before compile. Padding
    past the positions a forward fills is never read: lookup is 0 there, and 0 is the zero row.
    """
    if s_local < 1:
        raise ValueError(f"a splice table needs at least one position per chip, got {s_local}")
    return math.ceil((s_local + 1) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE


def _copy_on_cq0(host, dst) -> None:
    """Upload ``host`` into ``dst`` on CQ 0 and put ``dst``'s mesh topology back.

    The eager forward and the traced replay both run on CQ 0, so the upload lands after the previous
    forward's reads and before the next one's. ``copy_host_to_device_tensor`` replaces the destination's
    declared topology (``TtPrefillRuntime._write_sp_sharded`` restores it the same way).
    """
    topology = dst.tensor_topology()
    ttnn.copy_host_to_device_tensor(host, dst, cq_id=0)
    dst.update_tensor_topology(topology)


class MediaSplice:
    """One splice for an eager forward and a traced one.

    Allocated once, before compile. Per chip:
      table   ROW_MAJOR bf16 [1, height, hidden/tp], height = fixed_table_height(s_local); row 0 is zeros
      lookup  ROW_MAJOR uint32, the chip's own positions (0 = keep the token)
      is_img  ROW_MAJOR uint32, 1 where this forward writes an image row

    ``stage(chunks, refs)`` runs on the host before the forward and writes those buffers in place on CQ 0.
    ``apply(emb)`` runs inside the forward: the same gather and where as ``splice_media``. A trace captures
    ``apply`` only. A forward with no refs does not call ``apply`` (an eager caller skips it; a traced
    caller replays a second capture that never recorded it, when ``PREFILL_MEDIA_DUAL_TRACE`` is on).

    The table upload sends the whole table. ``_upload_table`` is the one place a later per-chip region
    write replaces that (``ttnn.copy_host_to_device_tensor_regions``, TODO #66176).

    A fused op that reads the image count on device and returns immediately when it is zero (option B)
    would retire the second capture. It is not this class.
    """

    def __init__(
        self,
        mesh_device,
        *,
        hidden: int,
        sp: int,
        s_total: int,
        mesh_shape,
        sp_axis: int,
        tp_axis: int,
        reader=None,
        decode=None,
        by_position: bool = True,
    ):
        if not by_position:
            raise ValueError(
                "MediaSplice stages one chip's own positions; the vocab-sharded layout stays on MediaSpliceBuffers"
            )
        if s_total % sp:
            raise ValueError(f"{s_total} positions do not split over an SP group of {sp}")
        mesh_shape = tuple(mesh_shape)
        if mesh_shape[sp_axis] != sp:
            raise ValueError(f"SP group of {sp}, but mesh {mesh_shape} has {mesh_shape[sp_axis]} on axis {sp_axis}")
        tp = mesh_shape[tp_axis]
        if hidden % tp:
            raise ValueError(f"hidden {hidden} does not split over a TP group of {tp}")
        self.mesh_device, self.hidden, self.sp, self.tp = mesh_device, hidden, sp, tp
        self.mesh_shape, self.sp_axis, self.tp_axis = mesh_shape, sp_axis, tp_axis
        self.reader, self.decode = reader, decode
        self.s_total, self.s_local = s_total, s_total // sp
        self.height = fixed_table_height(self.s_local)
        self.sink = None
        self.failures = Counter()
        sp_tp, seq_on_sp = [None, None], [None, None]
        sp_tp[sp_axis], sp_tp[tp_axis] = 0, 1
        seq_on_sp[sp_axis] = 2
        self._sp_tp, self._sp_only, self._seq_on_sp = tuple(sp_tp), self._axis_dims(sp_axis, 0), tuple(seq_on_sp)

        width = hidden // tp
        host = self._host(torch.zeros(sp, tp * self.height, width, dtype=torch.bfloat16), ttnn.bfloat16, self._sp_tp)
        shards = host.host_buffer()
        self._views = {}
        for coord in itertools.product(*map(range, mesh_shape)):
            shard = torch.from_dlpack(shards.get_shard(ttnn.MeshCoordinate(*coord)))
            self._views[coord[sp_axis], coord[tp_axis]] = shard.view(torch.int16).view(self.height, -1).numpy()
        self._host_table = host
        self.table = self._device(host)
        self.lookup = self._device(self._lookup_host(torch.zeros(sp, self.s_local, dtype=torch.int32)))
        self.is_img = self._device(self._is_img_host(torch.zeros(s_total, dtype=torch.bool)))
        self._dirty = False

    @staticmethod
    def _axis_dims(axis: int, dim: int) -> tuple:
        dims = [None, None]
        dims[axis] = dim
        return tuple(dims)

    def _mesh(self, dims):
        return ttnn.ShardTensor2dMesh(self.mesh_device, dims=dims, mesh_shape=self.mesh_shape)

    def _host(self, tensor, dtype, dims):
        return ttnn.from_torch(tensor, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._mesh(dims))

    def _device(self, host):
        return ttnn.to_device(host, self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _lookup_host(self, lookup: torch.Tensor):
        return self._host(lookup.reshape(self.sp, 1, self.s_local), ttnn.uint32, self._sp_only)

    def _is_img_host(self, is_img: torch.Tensor):
        return self._host(is_img.reshape(1, 1, -1, 1).to(torch.int32), ttnn.uint32, self._seq_on_sp)

    def _write(self, host, dst) -> None:
        _copy_on_cq0(host, dst)

    def plan(self, chunks, refs, rows_of=None) -> SplicePlan:
        """Host only: where ``rows_of``' rows go. Does not fetch; ``stage`` does, so a refused fetch never
        reaches here."""
        if not chunks:
            raise ValueError("a forward needs at least one chunk")
        if self.s_local % len(chunks):
            raise ValueError(f"{len(chunks)} chunks do not split the {self.s_local} positions of one chip")
        if rows_of is None:
            raise ValueError("media refs need a media_embedding_reader")
        chunk_local = self.s_local // len(chunks)
        plan = plan_media_splice(list(refs), list(chunks), rows_of, self.sp, chunk_local, by_position=True)
        if plan.lookup.shape != (self.sp, self.s_local):
            raise ValueError(
                f"splice plan covers {tuple(plan.lookup.shape)} positions, buffers cover {(self.sp, self.s_local)}"
            )
        top = int(plan.lookup.max()) if plan.lookup.numel() else 0
        if top >= self.height:  # one chip's slots are bounded by s_local, so this is a planner bug
            raise ValueError(f"splice plan uses table slot {top}; the table has {self.height} rows")
        return plan

    def _upload_table(self, runs) -> None:
        """Copy this forward's image rows into the host table and upload the whole table on CQ 0.

        The whole-table upload is what #68136 measured at about 18-31 ms per forward. Replacing this
        body with one region write per run and chip is #67988 (unmerged, TODO #66176):

            writes = [(MeshCoordinate(chip), slot * width * 2, rows[:, tp * width:(tp + 1) * width]) ...]
            ttnn.copy_host_to_device_tensor_regions(self.table, writes)

        That binding is not on main. ``copy_host_to_device_tensor`` refuses a shape mismatch, and
        ``copy_host_to_device_tensor_partial`` filters cores of a sharded buffer, not row ranges of this
        interleaved table, so used rows cannot be uploaded with what is merged.
        """
        width = self.hidden // self.tp
        for sp_index, slot, rows in runs:
            for tp_index in range(self.tp):
                self._views[sp_index, tp_index][slot : slot + len(rows)] = rows[
                    :, tp_index * width : (tp_index + 1) * width
                ].view(np.int16)
        self._write(self._host_table, self.table)

    def stage(self, chunks, refs, rows_of=None, *, clear_when_idle: bool = True) -> bool:
        """Write one forward's splice into the persistent buffers. Returns whether ``apply`` has rows to write.

        ``rows_of(ref)`` skips the fetch (a warm-up, a test). Otherwise the reader is fetched once and a
        chunk whose media cannot be served is dropped (``serve_media_refs``): raised when no sink is set,
        reported through the sink after the kept rows are uploaded when one is. ``clear_when_idle`` writes
        an all-zero is_img after a spliced forward when this one keeps nothing, which a trace that always
        runs ``apply`` needs. An eager caller passes False and skips ``apply`` instead.
        """
        refs = list(refs)
        if not refs:
            if clear_when_idle and self._dirty:
                self._write(self._is_img_host(torch.zeros(self.s_total, dtype=torch.bool)), self.is_img)
                self._dirty = False
            return False
        served = None
        if rows_of is None:
            if self.reader is None or self.decode is None:
                raise ValueError("media refs need a media_embedding_reader")
            keys = list(dict.fromkeys(ref.media_key for ref in refs))
            got = fetch_media_values(self.reader, keys, self.decode, self.failures)
            served = serve_media_refs(refs, chunks, got, sink=self.sink, failures=self.failures)
            refs, rows_of = served.refs, served.rows_of
        if not refs:
            if clear_when_idle and self._dirty:
                self._write(self._is_img_host(torch.zeros(self.s_total, dtype=torch.bool)), self.is_img)
                self._dirty = False
            served.report()
            return False
        plan = self.plan(chunks, refs, rows_of=rows_of)
        self._upload_table(plan.runs)
        self._write(self._lookup_host(plan.lookup), self.lookup)
        self._write(self._is_img_host(plan.is_img), self.is_img)
        self._dirty = True
        if served is not None:
            served.report()
        return True

    def apply(self, emb: ttnn.Tensor) -> ttnn.Tensor:
        """Inside the forward: ``emb`` [1, 1, s_local, hidden/tp] with the staged image rows in place.

        The same ops as ``splice_media``. The gather is freed before the forward continues, so a trace
        does not keep it. Every tensor allocated here is a trace intermediate; the buffers stay put.
        """
        is_img = ttnn.to_layout(self.is_img, ttnn.TILE_LAYOUT)  # where needs a TILE condition
        gathered = ttnn.embedding(self.lookup, self.table, layout=ttnn.TILE_LAYOUT, dtype=emb.dtype)
        if len(gathered.shape) == 3:
            gathered = ttnn.unsqueeze_to_4D(gathered)
        out = ttnn.where(is_img, gathered, emb)
        ttnn.deallocate(is_img)
        ttnn.deallocate(gathered)
        return out

    def release(self) -> None:
        """Free the device buffers (after the traces that read them are released) and the host table."""
        for tensor in (self.table, self.lookup, self.is_img):
            ttnn.deallocate(tensor)
        self._views.clear()
        self._host_table = None
        self._dirty = False


def splice_media(emb: ttnn.Tensor, media: MediaSpliceBuffers) -> ttnn.Tensor:
    """emb [1, 1, s, hidden/tp] with media's image rows at its image positions. ttnn.embedding returns zeros where
    lookup is 0 (row 0 of the table), so one where() both supplies this chip's image rows and, before a
    reduce-scatter, suppresses the token embedding where another row supplies them."""
    gathered = ttnn.embedding(media.lookup, media.table, layout=ttnn.TILE_LAYOUT, dtype=emb.dtype)
    if len(gathered.shape) == 3:
        gathered = ttnn.unsqueeze_to_4D(gathered)
    is_img = ttnn.to_layout(media.is_img, ttnn.TILE_LAYOUT)  # where needs a TILE condition
    out = ttnn.where(is_img, gathered, emb)
    ttnn.deallocate(is_img)
    return out
