# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage-0 image-embedding splice on the device: the image rows plan_media_splice (media/plan.py) lays out per
SP row, and the lookup and where that put them over the token embeddings at a chunk's image positions."""

import itertools
import math

import numpy as np
import torch

import ttnn
from models.demos.common.prefill.media.plan import SplicePlan


class MediaSpliceBuffers:
    """Per-SP-row image rows, on device, for splice_media.

    Per chip: a ROW_MAJOR table [h, hidden/tp] of its SP row's image rows, that chip's columns, row 0 zeros, and a
    lookup (0 = not this SP row's). With the vocab sharded over SP, lookup [1,1,s_total] and is_img [1,1,s_total,1]
    cover every gathered position: lookup is SP-sharded (each SP row has its own slots) and TP-replicated, is_img is
    replicated. By position, both cover the chip's own s_local and are SP-sharded.

    All three are allocated here and refilled in place, so a trace can capture splice_media. The table has a row 0,
    then one slot per position an SP row holds, in whole tiles. refill writes each run of image rows straight from the
    fetched value, one region write per run and chip of its SP row, of that chip's columns. The writes are queued in
    order with the device work, and their data is copied before refill returns.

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
    ):
        if tuple(mesh_shape)[sp_axis] != sp:
            raise ValueError(
                f"SP group of {sp}, but mesh {tuple(mesh_shape)} has {mesh_shape[sp_axis]} on axis {sp_axis}"
            )
        if s_total % sp:
            raise ValueError(f"{s_total} positions do not split over {sp} SP rows")
        if hidden % mesh_shape[tp_axis]:
            raise ValueError(f"hidden {hidden} does not split over a TP group of {mesh_shape[tp_axis]}")
        self.sp, self.hidden, self._s_total = sp, hidden, s_total
        self._mesh_device = mesh_device
        self._spliced = False
        sp_only, seq_on_sp = [None, None], [None, None]
        sp_only[sp_axis] = 0
        seq_on_sp[sp_axis] = 2
        self._sp_only = tuple(sp_only)
        self._is_img_dims = tuple(seq_on_sp) if by_position else (None, None)
        self._mapper = lambda dims: ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=mesh_shape)
        self._sp_axis, self._tp_axis, self.tp = sp_axis, tp_axis, mesh_shape[tp_axis]

        looked_up = s_total // sp if by_position else s_total
        self.lookup = self._to_device(
            torch.zeros(sp, 1, looked_up, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._sp_only
        )
        self.is_img = self._to_device(
            torch.zeros(1, 1, s_total, 1, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._is_img_dims
        )
        height = math.ceil((s_total // sp + 1) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        self._cols = hidden // self.tp
        self.table = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, height, self._cols]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        zeros = np.zeros((1, self._cols), np.uint16)
        coords = itertools.product(*map(range, tuple(mesh_device.shape)))
        ttnn.copy_host_to_device_tensor_regions(self.table, [(ttnn.MeshCoordinate(*c), 0, zeros) for c in coords])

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

    def refill(self, plan: SplicePlan) -> None:
        if not plan.runs:
            self.clear()
            return
        cols = self._cols
        writes = []
        for sp_row, slot, rows in plan.runs:
            if rows.dtype not in (np.uint16, np.int16) or rows.ndim != 2 or rows.shape[1] != self.hidden:
                raise ValueError(
                    f"image rows must be [n, {self.hidden}] bf16 bits (uint16 or int16), got {rows.dtype} {rows.shape}"
                )
            for t in range(self.tp):
                coord = [0, 0]
                coord[self._sp_axis], coord[self._tp_axis] = sp_row, t
                writes.append((ttnn.MeshCoordinate(*coord), slot * cols * 2, rows[:, t * cols : (t + 1) * cols]))
        # rows may be views into the reader's buffer: this copies them out before it returns, ahead of the next fetch.
        ttnn.copy_host_to_device_tensor_regions(self.table, writes)
        self._copy(
            self._host(plan.lookup.reshape(self.sp, 1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._sp_only),
            self.lookup,
        )
        self._write_is_img(plan.is_img)
        self._spliced = True

    def clear(self) -> None:
        """Splice nothing until the next refill with images. Without images, where() keeps every token once is_img
        is all zeros, whatever lookup and the table hold, so only the first clear after a splice writes."""
        if self._spliced:
            self._write_is_img(torch.zeros(self._s_total, dtype=torch.bool))
            self._spliced = False

    def release(self) -> None:
        """Free the device buffers, after every trace that reads them is released."""
        for t in (self.table, self.lookup, self.is_img):
            ttnn.deallocate(t)

    def _write_is_img(self, is_img: torch.Tensor) -> None:
        self._copy(
            self._host(
                is_img.reshape(1, 1, -1, 1).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._is_img_dims
            ),
            self.is_img,
        )

    @staticmethod
    def _copy(host, dst) -> None:
        # copy_host_to_device_tensor replaces the destination's declared topology; keep the original.
        topology = dst.tensor_topology()
        ttnn.copy_host_to_device_tensor(host, dst)
        dst.update_tensor_topology(topology)


def splice_media(emb: ttnn.Tensor, media: MediaSpliceBuffers) -> ttnn.Tensor:
    """emb [1, 1, s, hidden/tp] with media's image rows at its image positions. ttnn.embedding returns zeros where
    lookup is 0 (row 0 of the table), so one where() both supplies this SP row's image rows and, before a
    reduce-scatter, suppresses the token embedding where another row supplies them."""
    gathered = ttnn.embedding(media.lookup, media.table, layout=ttnn.TILE_LAYOUT, dtype=emb.dtype)
    if len(gathered.shape) == 3:
        gathered = ttnn.unsqueeze_to_4D(gathered)
    is_img = ttnn.to_layout(media.is_img, ttnn.TILE_LAYOUT)  # where needs a TILE condition
    out = ttnn.where(is_img, gathered, emb)
    ttnn.deallocate(is_img)
    return out
