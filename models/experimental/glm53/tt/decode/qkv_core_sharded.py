# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``mla.qkv_decode``'s weights L1 WIDTH_SHARDED in the op's core layout ("core-sharded"): each core's shard is exactly
the tiles that core multiplies, in the order its compute reads them, and the op places the core's circular buffer on
its shard -- the weight is never read over the NoC nor copied, and takes no circular-buffer space.

The core roles (``qkv_decode_program_factory.cpp``), on the op's whole ``n_cores`` grid in row-major core order:

* ``w_q_b``: the q tiles then the indexer query's, ``total_q`` columns; core ``i`` takes ``[i * t_q, (i + 1) * t_q)``,
  ``t_q = ceil(total_q / n_cores)`` -> ``[q_lora, n_cores * t_q * 32]`` = ``[w_q_b | idx_wq_b | 0]``.
* ``w_uk`` (absorb): ``heads * kv_lora / 32`` q_lat columns; core ``i`` takes ``t_a`` of them, ``nope`` rows ->
  ``[1, 1, nope, n_cores * t_a * 32]`` = ``[W_uk_cat | 0]``.
* ``w_qkv_a`` (``qkv_a_split``): the chip's ``per`` columns, each column's K split ``ks`` ways when ``2 * per <= n_cores``
  (``ks = min(8, n_cores // per, K tiles)``, pieces of ``k_piece = ceil(K tiles / ks)``); piece ``s`` of column ``c``
  on core ``c * ks + s`` -> ``[k_piece * 32, n_cores * 32]``, core ``c * ks + s``'s column the rows
  ``[s * k_piece, (s + 1) * k_piece)`` of column ``c``. The chip's slice must be ``ceil(row tiles / tp)`` columns.

The rearrangement runs on the host from each chip's slice; for bfp8 / bfp4 it is exact (whole 32-wide tile columns
move, so every 16-element shared-exponent block keeps its members).

:func:`prefetch_source` keeps the same shards in DRAM instead, one ND shard a core, for ``persistent_moe_request`` to
copy into an L1 tensor of the layouts above (:func:`prefetch_slot`) while the MoE server runs."""

from __future__ import annotations

import torch

import ttnn
from models.experimental.glm53.tt.common import DRAM, _dram_banks, bank_local_shard_order, permute_shards

TILE = 32
MAX_KS = 8  # the factory's kMaxKs


def _grid(device):
    g = device.compute_with_storage_grid_size()
    return g.x * g.y, ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})


def _per_chip(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _upload(ctx, slices: list[torch.Tensor], dtype, cores, shard_w: int) -> ttnn.Tensor:
    """Per-chip [..., rows, cols] host slices -> one mesh tensor, WIDTH_SHARDED in L1 [rows, shard_w] per core."""
    rows = slices[0].shape[-2]
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, [rows, shard_w], ttnn.ShardOrientation.ROW_MAJOR),
    )
    full = torch.cat([s.reshape(1, 1, rows, -1) for s in slices], dim=0) if ctx.tp > 1 else slices[0]
    return ttnn.from_torch(
        full.reshape(ctx.tp, 1, rows, -1) if ctx.tp > 1 else full.reshape(1, 1, rows, -1),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=ctx.device,
        memory_config=mem,
        mesh_mapper=ctx.shard(0),
    )


def prefetch_slot(ctx, rows: int, shard_w: int, dtype) -> ttnn.Tensor:
    """A zeroed L1 WIDTH_SHARDED ``[rows, n_cores * shard_w]`` tensor in the op's core layout, to prefetch into."""
    n_cores, cores = _grid(ctx.device)
    return _upload(ctx, [torch.zeros(rows, n_cores * shard_w)] * ctx.tp, dtype, cores, shard_w)


def prefetch_source(ctx, slices: list[torch.Tensor], shard_w: int, dtype) -> tuple[ttnn.Tensor, list[int]]:
    """Per-chip arranged slices (whole shards; the cores past them hold no weight) -> (the DRAM tensor, one ND shard
    ``[rows, shard_w]`` a core, each in a bank near its core; the shard each core reads)."""
    grid = ctx.device.compute_with_storage_grid_size()
    rows, n = slices[0].shape[-2], slices[0].shape[-1] // shard_w
    banks = _dram_banks(ctx)
    order = bank_local_shard_order(ctx, [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)], banks)
    nd = ttnn.NdShardSpec(
        ttnn.Shape([rows, shard_w]),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    w = ttnn.from_torch(
        torch.stack([permute_shards(s, order) for s in slices])[:, None],
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=ctx.device,
        memory_config=DRAM,
        mesh_mapper=ctx.shard(0),
    )
    out = ttnn.to_memory_config(w, ttnn.MemoryConfig(ttnn.BufferType.DRAM, nd))
    ttnn.deallocate(w)
    return out, order


def _pad(slices: list[torch.Tensor], cols: int) -> list[torch.Tensor]:
    return [torch.nn.functional.pad(s, (0, cols - s.shape[-1])) for s in slices]


def arrange_w_q_b(ctx, w_q_b: ttnn.Tensor, idx_wq_b: ttnn.Tensor | None) -> tuple[list[torch.Tensor], int]:
    """-> (per chip the columns of the cores that hold any, the shard width)."""
    n_cores, _ = _grid(ctx.device)
    parts = _per_chip(w_q_b)
    if idx_wq_b is not None:
        parts = [
            torch.cat([a.reshape(a.shape[-2], -1), b.reshape(b.shape[-2], -1)], dim=-1)
            for a, b in zip(parts, _per_chip(idx_wq_b))
        ]
    total_q = parts[0].shape[-1] // TILE
    t_q = -(-total_q // n_cores)
    return _pad([p.reshape(p.shape[-2], -1) for p in parts], -(-total_q // t_q) * t_q * TILE), t_q * TILE


def core_sharded_w_q_b(ctx, w_q_b: ttnn.Tensor, idx_wq_b: ttnn.Tensor | None) -> ttnn.Tensor:
    n_cores, cores = _grid(ctx.device)
    parts, shard_w = arrange_w_q_b(ctx, w_q_b, idx_wq_b)
    return _upload(ctx, _pad(parts, n_cores * shard_w), w_q_b.dtype, cores, shard_w)


def arrange_w_uk(ctx, w_uk: ttnn.Tensor) -> tuple[list[torch.Tensor], int]:
    n_cores, _ = _grid(ctx.device)
    parts = [p.reshape(p.shape[-2], -1) for p in _per_chip(w_uk)]
    cols = parts[0].shape[-1] // TILE
    t_a = -(-cols // n_cores)
    return _pad(parts, -(-cols // t_a) * t_a * TILE), t_a * TILE


def core_sharded_w_uk(ctx, w_uk: ttnn.Tensor) -> ttnn.Tensor:
    n_cores, cores = _grid(ctx.device)
    parts, shard_w = arrange_w_uk(ctx, w_uk)
    return _upload(ctx, _pad(parts, n_cores * shard_w), w_uk.dtype, cores, shard_w)


def arrange_w_qkv_a_split(ctx, w: ttnn.Tensor) -> tuple[list[torch.Tensor], int]:
    n_cores, _ = _grid(ctx.device)
    parts = [p.reshape(p.shape[-2], -1) for p in _per_chip(w)]
    k, per = parts[0].shape[-2], parts[0].shape[-1] // TILE
    k_t = k // TILE
    ks = min(MAX_KS, n_cores // per, k_t) if 2 * per <= n_cores else 1
    assert ks > 1 or per <= n_cores, f"core-sharded w_qkv_a needs one phase-1 column per core ({per} > {n_cores})"
    kp = -(-k_t // ks)
    out = []
    for p in parts:
        o = torch.zeros(kp * TILE, per * ks * TILE)
        for c in range(per):
            for s in range(ks):
                r0, r1 = min(s * kp, k_t) * TILE, min((s + 1) * kp, k_t) * TILE
                core = c * ks + s
                o[: r1 - r0, core * TILE : (core + 1) * TILE] = p[r0:r1, c * TILE : (c + 1) * TILE]
        out.append(o)
    return out, TILE


def core_sharded_w_qkv_a_split(ctx, w: ttnn.Tensor) -> ttnn.Tensor:
    n_cores, cores = _grid(ctx.device)
    parts, shard_w = arrange_w_qkv_a_split(ctx, w)
    return _upload(ctx, _pad(parts, n_cores * shard_w), w.dtype, cores, shard_w)
