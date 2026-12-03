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

    Per chip: a ROW_MAJOR staging table [h, hidden] of its SP row's full image rows, row 0 zeros, the same on every
    TP column (splice_media cuts each chip's hidden/tp columns on device), and a lookup (0 = not this SP row's).
    With the vocab sharded over SP, lookup [1,1,s_total] and is_img [1,1,s_total,1] cover every gathered position:
    lookup is SP-sharded (each SP row has its own slots) and TP-replicated, is_img is replicated. By position, both
    cover the chip's own s_local and are SP-sharded.

    lookup and is_img are allocated once and refilled in place. Each height's staging table is allocated on first
    use and kept; refill writes each run of image rows straight from the fetched value into it, one region write
    per run and chip of its SP row. The writes are queued in order with the device work, and their data is copied
    before refill returns.

    fixed_height: one staging table, allocated here, tall enough for any forward of s_total positions, so a trace
    can capture splice_media: refill then only writes into buffers that never move, and release_tables keeps it.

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
        sp_only, seq_on_sp = [None, None], [None, None]
        sp_only[sp_axis] = 0
        seq_on_sp[sp_axis] = 2
        self._sp_only = tuple(sp_only)
        self._is_img_dims = tuple(seq_on_sp) if by_position else (None, None)
        self._mapper = lambda dims: ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=mesh_shape)
        self._sp_axis, self.tp_axis, self.tp = sp_axis, tp_axis, mesh_shape[tp_axis]

        self._staging = {}
        self.staging = None
        looked_up = s_total // sp if by_position else s_total
        self.lookup = self._to_device(
            torch.zeros(sp, 1, looked_up, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._sp_only
        )
        self.is_img = self._to_device(
            torch.zeros(1, 1, s_total, 1, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self._is_img_dims
        )
        self._fixed_height = None
        if fixed_height:
            # Row 0, then at most one slot per position an SP row holds.
            self._fixed_height = math.ceil((s_total // sp + 1) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
            self.staging = self.staging_for(self._fixed_height)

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

    def staging_for(self, height: int) -> ttnn.Tensor:
        """The staging table of this height, allocated on first use with only row 0 written (zeros): runs start at
        slot 1, and lookup never points above the slots a forward fills."""
        staging = self._staging.get(height)
        if staging is None:
            staging = self._staging[height] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, height, self.hidden]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self._mesh_device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            zeros = np.zeros((1, self.hidden), np.uint16)
            coords = itertools.product(*map(range, tuple(self._mesh_device.shape)))
            ttnn.copy_host_to_device_tensor_regions(staging, [(ttnn.MeshCoordinate(*c), 0, zeros) for c in coords])
        return staging

    def release_tables(self) -> None:
        """Free every per-height staging table. A fixed-height one stays: a captured splice reads it."""
        for height in [h for h in self._staging if h != self._fixed_height]:
            ttnn.deallocate(self._staging.pop(height))
        self.staging = self._staging.get(self._fixed_height)

    def refill(self, plan: SplicePlan) -> None:
        # Without images, where() keeps every token once is_img is all zeros, whatever lookup and the table hold.
        if not plan.runs and self.staging is not None:
            self._write_is_img(plan.is_img)
            return
        self.staging = self.staging_for(self._fixed_height or plan.height)
        writes = []
        for sp_row, slot, rows in plan.runs:
            if rows.dtype not in (np.uint16, np.int16) or rows.ndim != 2 or rows.shape[1] != self.hidden:
                raise ValueError(
                    f"image rows must be [n, {self.hidden}] bf16 bits (uint16 or int16), got {rows.dtype} {rows.shape}"
                )
            for t in range(self.tp):
                coord = [0, 0]
                coord[self._sp_axis], coord[self.tp_axis] = sp_row, t
                writes.append((ttnn.MeshCoordinate(*coord), slot * self.hidden * 2, rows))
        # rows may be views into the reader's buffer: this copies them out before it returns, ahead of the next fetch.
        if writes:
            ttnn.copy_host_to_device_tensor_regions(self.staging, writes)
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


def splice_media(emb: ttnn.Tensor, media: MediaSpliceBuffers) -> ttnn.Tensor:
    """emb [1, 1, s, hidden/tp] with media's image rows at its image positions. ttnn.embedding returns zeros where
    lookup is 0 (row 0 of the table), so one where() both supplies this SP row's image rows and, before a
    reduce-scatter, suppresses the token embedding where another row supplies them."""
    table = ttnn.mesh_partition(media.staging, dim=-1, cluster_axis=media.tp_axis)  # this chip's hidden/tp columns
    gathered = ttnn.embedding(media.lookup, table, layout=ttnn.TILE_LAYOUT, dtype=emb.dtype)
    if media.tp > 1:  # with one TP column, mesh_partition returns the staging table itself
        ttnn.deallocate(table)
    if len(gathered.shape) == 3:
        gathered = ttnn.unsqueeze_to_4D(gathered)
    is_img = ttnn.to_layout(media.is_img, ttnn.TILE_LAYOUT)  # where needs a TILE condition
    out = ttnn.where(is_img, gathered, emb)
    ttnn.deallocate(is_img)
    return out
