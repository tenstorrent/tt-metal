# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device inputs with a fixed address, refilled from the host for each image.

A captured trace replays the device addresses it recorded, so every per-image input (patches,
position embeddings, RoPE tables, `logical_n`) must live in one device tensor that is written in
place, never reallocated. `DeviceInput` allocates on its first write and copies into the same
tensor on every later one (`ttnn.copy_host_to_device_tensor`).

The host side is a staging buffer allocated once, in the device's byte layout (tiled for TILE), that a
host tensor borrows (`ttnn.host_tensor_from_bytes`, one shard per chip, `ttnn.from_local_host_shards`).
A write fills the staging buffer in place and copies it to the chips: no host tensor is built and nothing
is converted or tilized by ttnn per image. `write_rows` and `fill_rows` fill only the rows they are given
and zero the rows a previous write left behind, so the rows after them are zero as with `write`, at the
cost of the rows that changed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

import ttnn

from .bucket_config import TILE_SIZE

# Element type of the staging buffer per device dtype. uint32 is held as int32: the same bits for the values used.
_STORAGE_DTYPES = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.uint32: torch.int32}
FACE = 16


def sp_mesh_mapper(mesh_device: ttnn.MeshDevice, sp_axis: int | None):
    """Splits dim 2 (the sequence) along mesh axis `sp_axis`, or replicates when `sp_axis` is None."""
    if sp_axis is None:
        return ttnn.ReplicateTensorToMesh(mesh_device)
    dims = [None, None]
    dims[sp_axis] = 2
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)


def tiles_view(flat: torch.Tensor, width: int) -> torch.Tensor:
    """A flat buffer in ttnn's TILE layout -> view [tile rows, tile cols, 2, 2, 16, 16]: 32x32 tiles in row-major
    order, each four 16x16 faces in row-major order, each face row major."""
    return flat.view(-1, width // TILE_SIZE, 2, 2, FACE, FACE)


def tilize_into(dst: torch.Tensor, rows: torch.Tensor) -> None:
    """Write `rows` [m, width], m a multiple of 32, into the tiles view `dst` (`tiles_view`) of m / 32 tile rows,
    converting to dst's dtype."""
    m, width = rows.shape
    dst.copy_(rows.view(m // TILE_SIZE, 2, FACE, width // TILE_SIZE, 2, FACE).permute(0, 3, 1, 4, 2, 5))


def untilize(flat: torch.Tensor, width: int) -> torch.Tensor:
    """The inverse of `tilize_into` for a whole buffer -> [rows, width]."""
    tiles = tiles_view(flat, width)
    return tiles.permute(0, 2, 4, 1, 3, 5).reshape(-1, width)


class DeviceInput:
    """One fixed-shape [1, 1, rows, width] input, split along `sp_axis` on dim 2 or replicated when `sp_axis` is None.

    TILE inputs need rows per chip and width to be multiples of 32."""

    def __init__(
        self,
        shape: Sequence[int],
        *,
        mesh_device: ttnn.MeshDevice,
        sp_axis: int | None,
        dtype: ttnn.DataType = ttnn.bfloat16,
        layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    ) -> None:
        self.shape = tuple(shape)
        if len(self.shape) != 4 or self.shape[:2] != (1, 1):
            raise ValueError(f"expected a [1, 1, rows, width] input, got {self.shape}")
        if dtype not in _STORAGE_DTYPES:
            raise ValueError(f"unsupported device input dtype {dtype}")
        self.rows, self.width = self.shape[2:]
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.dtype = dtype
        self.layout = layout
        self.tiled = layout == ttnn.TILE_LAYOUT
        if self.tiled and (self.rows % TILE_SIZE or self.width % TILE_SIZE):
            raise ValueError(f"a TILE input needs whole tiles, got {self.shape}")
        self.storage_dtype = _STORAGE_DTYPES[dtype]
        self.tensor: ttnn.Tensor | None = None
        self._staging = torch.zeros(self.rows * self.width, dtype=self.storage_dtype)  # flat, in the device's layout
        self._host: ttnn.Tensor | None = None  # borrows _staging
        # Rows of the staging buffer, from the top, that may hold non-zero values (whole tile rows for TILE).
        self._dirty = 0

    def host_value(self) -> torch.Tensor:
        """The staging buffer as the logical [1, 1, rows, width] tensor: what the last write sent to the chips."""
        flat = self._staging
        rows = untilize(flat, self.width) if self.tiled else flat.view(self.rows, self.width)
        return rows.reshape(self.shape)

    def write(self, value: torch.Tensor) -> ttnn.Tensor:
        """Fill the tensor with `value` (any shape with `prod(shape)` elements) and return it.

        A float `value` is cast to the device dtype in torch: ttnn's own fp32 -> bf16 conversion is much slower."""
        return self.write_rows(value.reshape(self.rows, self.width))

    def write_rows(self, rows: torch.Tensor) -> ttnn.Tensor:
        """Fill the first `len(rows)` rows with `rows` [n, width] and zero the rest, then copy to the chips and return
        the device tensor. Only the rows a previous write left non-zero are cleared."""
        n = rows.shape[0]
        if rows.ndim != 2 or rows.shape[1] != self.width or n > self.rows:
            raise ValueError(f"expected at most {self.rows} rows of width {self.width}, got {tuple(rows.shape)}")
        # Marked before writing: if the write stops part way, the next one still clears these rows.
        self._dirty = max(self._dirty, self._whole_rows(n))
        if not self.tiled:
            self._staging.view(self.rows, self.width)[:n].copy_(rows)
            return self._finish(n)
        whole = n - n % TILE_SIZE
        tiles = tiles_view(self._staging, self.width)
        if whole:
            tilize_into(tiles[: whole // TILE_SIZE], rows[:whole])
        if whole < n:
            last = torch.zeros(TILE_SIZE, self.width, dtype=rows.dtype)
            last[: n - whole] = rows[whole:]
            tilize_into(tiles[whole // TILE_SIZE : whole // TILE_SIZE + 1], last)
        return self._finish(n)

    def fill_rows(self, n: int, fill: Callable[[torch.Tensor], None]) -> ttnn.Tensor:
        """ROW_MAJOR only: `fill(view)` writes the first `n` rows in place through `view` [n, width] of the staging
        buffer; the rest is zeroed as in `write_rows`. Saves the copy of a separate [n, width] tensor."""
        if self.tiled:
            raise ValueError("fill_rows writes row-major inputs; use write_rows for TILE")
        if not 0 <= n <= self.rows:
            raise ValueError(f"{n} rows for an input of {self.rows}")
        self._dirty = max(self._dirty, n)  # before writing, as in write_rows
        fill(self._staging.view(self.rows, self.width)[:n])
        return self._finish(n)

    def _whole_rows(self, n: int) -> int:
        """Staging rows that n logical rows occupy: whole tile rows for TILE."""
        return -(-n // TILE_SIZE) * TILE_SIZE if self.tiled else n

    def _finish(self, n: int) -> ttnn.Tensor:
        """Zero the stale rows after the first n, then upload."""
        n = self._whole_rows(n)
        if n < self._dirty:
            self._staging.view(self.rows, self.width)[n : self._dirty].zero_()
        self._dirty = n
        return self._upload()

    def _upload(self) -> ttnn.Tensor:
        if self.tensor is None:
            # Allocated once, from the logical value, so the tensor's topology is ttnn's own. DRAM interleaved: its rows
            # are packed, so later copies can come straight from the staging buffer (see `_borrowing_host_tensor`).
            self.tensor = ttnn.from_torch(
                self.host_value(),
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=self.dtype,
                layout=self.layout,
                mesh_mapper=sp_mesh_mapper(self.mesh_device, self.sp_axis),
            )
        else:
            if self._host is None:
                self._host = self._borrowing_host_tensor()
            ttnn.copy_host_to_device_tensor(self._host, self.tensor)
        return self.tensor

    def _borrowing_host_tensor(self) -> ttnn.Tensor:
        """A host tensor over the staging buffer, with no copy: one shard per chip under the device tensor's topology,
        or, replicated, one tensor that the copy writes to every chip. The uint8 view is the same bytes, not a cast.

        It uses the device tensor's own per-chip spec, so the staging bytes must be exactly that spec's host bytes.
        They are for DRAM interleaved, which `_upload` allocates. A row-major tensor sharded with uneven shard widths
        pads its rows, so the staging bytes no longer match: `host_tensor_from_bytes` rejects them, where a copy from
        a spec built by hand would land the rows in the wrong place without an error."""
        raw = self._staging.view(torch.uint8).numpy()
        spec = self.tensor.spec  # per chip: [1, 1, rows / sp, width], or the whole shape when replicated
        if self.sp_axis is None:
            return ttnn.host_tensor_from_bytes(raw, spec)
        sp = tuple(self.mesh_device.shape)[self.sp_axis]
        # Rows are contiguous in both layouts (TILE: whole tile rows), so chip k's shard is the k-th slice.
        shard_bytes = raw.size // sp
        shards = {}
        for coord in self.tensor.device_coords():
            k = coord[self.sp_axis]
            shards[coord] = ttnn.host_tensor_from_bytes(raw[k * shard_bytes : (k + 1) * shard_bytes], spec)
        return ttnn.from_local_host_shards(shards, self.mesh_device, self.tensor.tensor_topology())
