# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A prefill pass of fewer rows than the cache's block-cyclic period (the "short" stack; Hy4, SP on mesh axis 0).

The stack's chunk decides two geometries at once: where a pass's rows sit on the mesh while it computes (an SP rank
holds ``chunk / sp`` rows of the pass, rotated by the pass's start) and where the cache keeps a token
(``tt/hy4/kv_cache.py`` KvStripe: blocks of ``chunk / (sp * tp)`` tokens block-cyclic over the chips). Decode reads
the cache in the 4,096 geometry (128-token blocks over 32 chips). A stack built for a shorter chunk (1,024 or 2,048
rows) computes on a quarter or half of the rows; with ``cache_chunk`` it reads and writes the caches in the
geometry of ``cache_chunk`` all the same:

  reads   the index keys (``ring_indexer_score_dsa``: the key stripe apart from the query slab, ``query_slab_rows``),
          the KV prefix gather and ``sparse_sdpa`` (``block_cyclic_cache_chunk_local``), the sparse row push
          (``stripe_chunk``): each takes the cache's geometry as a parameter of its own (tt/mla/mla.py, indexer.py).
  writes  ``update_padded_kv_cache`` derives the cache geometry from its input's rows, so the short pass hands it
          the input a pass of ``cache_chunk`` rows from the same start would: per chip the SP rank's slab of the
          CACHE geometry (``cache_chunk / sp`` rows), holding the short pass's rows at the slab rows that carry its
          positions and anything at the others (they lie at or above the pass's end: the writer's ``valid_global``
          clamp never writes them). ``CacheRestripe.rows`` makes that input: the pass's rows gathered over SP (a
          persistent buffer), then a row gather (``ttnn.embedding``) by an index tensor a chip that the host writes
          once a pass (``write(start)``), before the pass's programs run.

The index is a function of the pass's start alone (``index_host``); the rows' values are the short stack's own.
"""

from __future__ import annotations

import torch

from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_chip_position, rotated_row_of_position


def rank_positions(start: int, sp: int, chunk_local: int) -> torch.Tensor:
    """``[sp, chunk_local]`` int64: the position row j of SP rank r carries in a pass of ``sp * chunk_local`` rows from
    ``start`` (``mla/utils.py rotated_chip_positions``, the cache writer's rotation, as one tensor expression)."""
    chunk_global = sp * chunk_local
    split_chunk, split_chip, offset = start // chunk_global, (start // chunk_local) % sp, start % chunk_local
    rank = torch.arange(sp, dtype=torch.int64).unsqueeze(1)
    first = torch.where(
        rank < split_chip,
        torch.full_like(rank, (split_chunk + 1) * chunk_local),
        torch.where(
            rank == split_chip,
            torch.full_like(rank, split_chunk * chunk_local + offset),
            torch.full_like(rank, split_chunk * chunk_local),
        ),
    )
    lr = first + torch.arange(chunk_local, dtype=torch.int64).unsqueeze(0)
    return (lr // chunk_local) * chunk_global + rank * chunk_local + lr % chunk_local


def index_host(start: int, sp: int, slab: int, cache_slab: int) -> torch.Tensor:
    """``[sp, cache_slab]`` int64: for SP rank r, row j of the slab a pass of ``sp * cache_slab`` rows from ``start``
    would hand the cache writer, the row of the SHORT pass's SP-gathered rows (rank-major, ``sp * slab`` of them)
    that carries the same position; 0 where that position is not one of the short pass's
    (``>= start + sp * slab``: never written). A tensor expression (a pass computes it once: well under a ms);
    ``index_host_reference`` is the same by the stack's own scalar helpers."""
    assert start >= 0 and start % 32 == 0, start
    assert slab % 32 == 0 and cache_slab % slab == 0 and cache_slab >= slab, (slab, cache_slab)
    chunk = sp * slab
    pos = rank_positions(start, sp, cache_slab)  # the position of every row of the cache geometry's slabs
    mine = (pos >= start) & (pos < start + chunk)
    # the short pass's rank that carries a position, and the row inside that rank's rotated slab
    rank = (pos % chunk) // slab
    first = rank_positions(start, sp, slab)[:, 0]  # the position of row 0 of every short rank
    first_lr = (first // chunk) * slab + first % slab
    lr = (pos // chunk) * slab + pos % slab
    row = lr - first_lr[rank]
    assert bool(((row >= 0) & (row < slab))[mine].all()), (start, slab, cache_slab)
    return torch.where(mine, rank * slab + row, torch.zeros_like(pos))


def index_host_reference(start: int, sp: int, slab: int, cache_slab: int) -> torch.Tensor:
    """``index_host`` row by row with ``mla/utils.py``'s scalar helpers (tests)."""
    end = start + sp * slab
    out = torch.zeros((sp, cache_slab), dtype=torch.int64)
    for r in range(sp):
        for j in range(cache_slab):
            pos = rotated_chip_position(start, sp, cache_slab, r, j)
            if start <= pos < end:
                row = rotated_row_of_position(start, sp, slab, pos)
                assert row is not None, (start, r, j, pos)
                out[r, j] = row
    return out


def positions_host(start: int, sp: int, slab: int) -> torch.Tensor:
    """``[sp * slab]``: the position each row of a pass's SP-gathered rows carries (rank-major)."""
    return rank_positions(start, sp, slab).reshape(-1)


class CacheRestripe:
    """The short pass's cache-facing geometry and its re-striped writes, one object a stack (it lives on the stack's
    TT_CCL: ``tt_ccl.cache_restripe``; None on a stack whose chunk is the cache's)."""

    def __init__(
        self, mesh_device, tt_ccl, *, sp_axis: int, tp_axis: int, chunk: int, cache_chunk: int, num_links: int
    ):
        import ttnn

        assert sp_axis == 0 and tp_axis == 1, "the short pass's re-stripe is built for SP on mesh axis 0 (Hy4)"
        self.mesh, self.tt_ccl, self.sp_axis, self.num_links = mesh_device, tt_ccl, sp_axis, num_links
        self.sp, self.tp = mesh_device.shape[sp_axis], mesh_device.shape[tp_axis]
        n = self.sp * self.tp
        assert chunk % (n * ttnn.TILE_SIZE) == 0 and cache_chunk % chunk == 0 and cache_chunk > chunk, (
            chunk,
            cache_chunk,
        )
        self.chunk, self.cache_chunk = int(chunk), int(cache_chunk)
        self.slab = self.chunk // self.sp  # rows an SP rank holds of a pass
        self.cache_slab = self.cache_chunk // self.sp  # rows of an SP rank's slab of the cache's period
        self.cache_block = self.cache_chunk // n  # the cache's block: a chip's rows of a period
        self.start = 0
        self.index = self._upload(0)  # persistent: a captured trace reads it at this address
        self.writes = 0
        ready, data_valid = tt_ccl.get_mla_high_bw_gather_semaphores()
        self._semaphores = dict(ready_semaphore=ready, data_valid_semaphore=data_valid)
        self.write(0)  # (the per-pass write once here: a host write into the tensor, nothing to compile)

    def _host(self, start: int):
        """The index of a pass from ``start`` as a host tensor of one shard a chip."""
        import ttnn

        host = index_host(start, self.sp, self.slab, self.cache_slab)  # [sp, cache_slab]
        per_chip = host.repeat_interleave(self.tp, dim=0).to(torch.int32)  # row-major chips: chip = sp rank * tp + t
        return ttnn.from_torch(
            per_chip,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def _upload(self, start: int):
        import ttnn

        return ttnn.to_device(self._host(start), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def write(self, start: int) -> None:
        """The index for a pass from ``start``, written by the host into the persistent tensor in place (on the
        pass's queue, ahead of its programs; no program, no allocation)."""
        import ttnn

        ttnn.copy_host_to_device_tensor(self._host(int(start)), self.index)
        self.start = int(start)
        self.writes += 1

    def ensure(self, start: int) -> None:
        """Eager passes (host scalars): the index of this pass's start."""
        if int(start) != self.start:
            self.write(start)

    def rows(self, t, name: str):
        """``t``: ``[1, 1, slab, W]`` bf16, an SP rank's rows of the pass (the same on every chip of the rank) ->
        ``[1, 1, cache_slab, W]`` bf16 TILE, DRAM: the slab the cache writer takes (module docstring). ``name`` keys
        the persistent gather buffer (one a width; layers run in turn)."""
        import ttnn

        assert tuple(t.shape)[:3] == (1, 1, self.slab), f"{name}: {tuple(t.shape)}, an SP rank holds {self.slab} rows"
        width = t.shape[3]
        rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT) if t.layout != ttnn.ROW_MAJOR_LAYOUT else t
        if rm.memory_config().buffer_type != ttnn.BufferType.DRAM:  # (the gather streams its source from DRAM)
            moved = ttnn.to_memory_config(rm, ttnn.DRAM_MEMORY_CONFIG)
            if rm is not t:
                ttnn.deallocate(rm)
            rm = moved
        table = ttnn.experimental.high_bw_all_gather(
            rm,
            dim=2,
            output_tensor=self.tt_ccl.get_mla_high_bw_all_gather_buffer(
                name=f"restripe_{name}",
                shape=[1, 1, self.chunk, width],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            ),
            cluster_axis=self.sp_axis,
            num_links=self.num_links,
            **self._semaphores,
        )  # [1, 1, chunk, W] row-major, rank-major rows; aliases the persistent buffer: not freed
        if rm is not t:
            ttnn.deallocate(rm)
        out = ttnn.embedding(self.index, table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(out, (1, 1, self.cache_slab, width))
