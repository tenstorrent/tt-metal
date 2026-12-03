# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# dnij port (DS41F-0183): the bodies below are TtCSA._write_rm / _piece_rows / _rm_pieces / _write_rm_pieces, copied from
# tt-metal-1017-serve, branch sdawle/dsv41p_1017_tt-d-gen, commit fddc0529841, models/demos/deepseek_v3_d_p/tt/v4/attention/
# csa.py:915-960, unchanged except that sp_factor / sp_axis are this object's (TtCSA reads them off its mesh the same way).
"""The export's bf16 ROW_MAJOR cache writer, without the rest of TtCSA.

``kv_export`` writes its RM caches (``win`` / ``ent2`` / ``ent1``) through ``attn._write_rm(cache, block_tile, batch, row)``,
where ``attn`` is one of our TtCSA layers. The dnij port has no TtCSA (their model computes the rows), so the shim hands
kv_export this object instead: the same four methods, the same ``update_padded_kv_cache`` calls."""

from __future__ import annotations

import ttnn


class RmWriter:
    """``_write_rm`` for kv_export, on a mesh whose SP axis is ``sp_axis`` (``sp_factor`` = mesh.shape[sp_axis])."""

    def __init__(self, mesh_device, sp_axis: int = 0):
        self.sp_axis = int(sp_axis)
        self.sp_factor = int(mesh_device.shape[self.sp_axis]) if hasattr(mesh_device, "shape") else 1

    def _write_rm(self, cache, block_tile, batch_idx: int, row: int):
        """Write ``block_tile`` [1, 1, H, W] (TILE, module dtype) at unified row ``row`` of batch ``batch_idx`` of a
        bf16 ROW_MAJOR ND-sharded cache, identically on every chip. ``update_padded_kv_cache`` derives a per-chip
        offset from ``kv_actual_global`` and the chip's SP coordinate; with ``kv_actual_global = r * sp`` and
        ``r % piece == 0`` every chip lands on local row ``r`` (the writer kernel's slab arithmetic), so the block is
        cut into ``piece``-row pieces, the largest of 128 / 64 / 32 that divides both ``row`` and ``H`` (128 for the
        engine's 5120-token chunks: 1280 entries per chunk)."""
        H = int(block_tile.shape[2])
        assert row + H <= int(cache.shape[2]), f"unified cache too small: rows [{row}, {row + H}) into {cache.shape[2]}"
        piece = self._piece_rows(H, row, int(cache.shape[2]))
        self._write_rm_pieces(cache, self._rm_pieces(block_tile, piece, cache.dtype), batch_idx, row)

    @staticmethod
    def _piece_rows(H: int, row: int, cache_rows: int) -> int:
        """Rows per ``update_padded_kv_cache`` call for an H-row block at ``row``: the whole block when it is aligned
        (row % H == 0 and cache rows % H == 0: the chunk at slab row 0, an entries block at a multiple of its height,
        the carry at S + CAP), else the largest of 128 / 64 / 32 dividing both."""
        assert row % ttnn.TILE_SIZE == 0 and H % ttnn.TILE_SIZE == 0, (row, H)
        if row % H == 0 and cache_rows % H == 0:
            return H
        piece = 128
        while row % piece or H % piece:
            piece //= 2
        return piece

    def _rm_pieces(self, block_tile, piece: int, dtype) -> list:
        """The chunk-invariant half of a unified-cache write (device ops only, so an island can prepare them): typecast
        to the cache dtype, TILE -> ROW_MAJOR, cut into ``piece``-row pieces."""
        H, W = int(block_tile.shape[2]), int(block_tile.shape[3])
        assert H % piece == 0, (H, piece)
        src = block_tile if block_tile.dtype == dtype else ttnn.typecast(block_tile, dtype)
        rm = ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT)
        if H == piece:
            return [rm]
        return [ttnn.slice(rm, [0, 0, j * piece, 0], [1, 1, (j + 1) * piece, W]) for j in range(H // piece)]

    def _write_rm_pieces(self, cache, pieces: list, batch_idx: int, row: int) -> None:
        """The eager half: one ``update_padded_kv_cache`` per piece at rows ``row + j * piece`` of batch ``batch_idx``."""
        piece = int(pieces[0].shape[2])
        assert row % piece == 0 and int(cache.shape[2]) % piece == 0, (row, piece, cache.shape)
        for j, part in enumerate(pieces):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                part,
                slot_idx=int(batch_idx),
                layer_idx=0,
                num_layers=1,
                kv_actual_global=(row + j * piece) * self.sp_factor,
                cluster_axis=self.sp_axis,
            )
