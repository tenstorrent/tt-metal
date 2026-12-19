"""Paged caches of the sparse MQA layers (8 per model), sharded by SEQUENCE over the nd chips of the mesh.

A block of the page table holds SUB * nd = 32 * nd positions (vLLM block_size: 128 on the 1x4 mesh); chip c stores
positions [32c, 32c + 32) of every block, so one block id indexes all chips alike and each chip holds 1/nd of every
sequence (DRAM: weights leave ~5 GB per chip; replicated caches would hold ~0.5 M tokens, sharded ~2 M).

Per layer and chip:
  kv  : ROW_MAJOR bf16 [num_blocks * 32, 512], one 1 KB page per token: [K (256) | V (256)].
        Position p: chip (p % B) // 32, row  page_table[p // B] * 32 + p % 32  (B = 32 * nd).
        Row-major so the decode attention gathers one contiguous 1 KB read per selected token.
  idx : TILE [num_blocks, 1, 32, 128], the LayerNormed indexer keys: one tile row (4 tiles) per block. Default
        (IDX_FP8, NEMOCHONK_MQA_FP8IDX, read once at import; one switch for prefill, decode and this format): bf16
        holding the checkpoint's fp8 e4m3 keys (fp8idx.qdq_rows of bf16(kI), exact in bf16); NEMOCHONK_MQA_FP8IDX=0:
        bfp8_b (the old indexer).
Bytes per token per layer: 1160 (bfp8_b idx) or 1280 (bf16 idx) over the mesh, / nd per chip.

The paged-copy op (page_copy_role.cpp) fills a cache from contiguous rows/tiles (each chip writes its own positions)
and gathers a chip's share back into contiguous form (prefill continuing from cached positions; all-gathered).
"""
from __future__ import annotations

from dataclasses import dataclass

import os

import torch

import ttnn

from ..fused.program import FusedProgram, Role, Variant

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")  # absolute: snapshot jobs
KV_ROW = 512  # [K | V] bf16
IDX_D = 128
KV_ROW_BYTES = KV_ROW * 2
IDX_FP8 = os.environ.get("NEMOCHONK_MQA_FP8IDX", "1") != "0"
IDX_DTYPE = ttnn.bfloat16 if IDX_FP8 else ttnn.bfloat8_b
IDX_TILE_BYTES = 2048 if IDX_FP8 else 1088  # bf16 / bfp8_b tile
N_MQA_LAYERS = 8
SUB = 32  # positions per chip per block


def block_size_for(nd: int) -> int:
    return SUB * nd


def bytes_per_token_per_layer(nd: int = 4) -> float:
    """Per chip."""
    return (KV_ROW_BYTES + IDX_D * IDX_TILE_BYTES // 1024) / nd


def bytes_per_block(layers: int = N_MQA_LAYERS) -> int:
    """Per chip and block (any nd: a block holds SUB positions per chip)."""
    return SUB * (KV_ROW_BYTES + IDX_D * IDX_TILE_BYTES // 1024) * layers


def num_blocks_for(free_bytes_per_chip: int, reserve_frac: float = 0.0, layers: int = N_MQA_LAYERS) -> int:
    """Blocks that fit in `free_bytes_per_chip` (measured free DRAM after weights), less a reserve fraction."""
    return int(free_bytes_per_chip * (1.0 - reserve_frac)) // bytes_per_block(layers)


@dataclass
class MQACache:
    kv: object  # ttnn tensor, see module doc
    idx: object
    block_size: int  # positions per block over the mesh (SUB * nd)
    num_blocks: int
    nd: int  # chips the sequence is sharded over


def allocate(mesh, num_blocks: int, block_size: int | None = None) -> MQACache:
    nd = mesh.shape[1]
    if block_size is None:
        block_size = block_size_for(nd)
    assert block_size == block_size_for(nd), f"block_size must be {SUB} x chips = {block_size_for(nd)}"
    kv = ttnn.allocate_tensor_on_device(
        ttnn.Shape([num_blocks * SUB, KV_ROW]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    idx = ttnn.allocate_tensor_on_device(
        ttnn.Shape([num_blocks, 1, SUB, IDX_D]), IDX_DTYPE, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    return MQACache(kv=kv, idx=idx, block_size=block_size, num_blocks=num_blocks, nd=nd)


def allocate_all(mesh, num_blocks: int, layers: int = N_MQA_LAYERS) -> list[MQACache]:
    return [allocate(mesh, num_blocks) for _ in range(layers)]


def page_table_tensor(mesh, page_table_row) -> object:
    """A sequence's block table as a replicated int32 ROW_MAJOR [1, n] device tensor (n padded to a multiple of 16)."""
    if isinstance(page_table_row, ttnn.Tensor):
        return page_table_row
    pt = torch.as_tensor(page_table_row, dtype=torch.int32).reshape(1, -1)
    n = pt.shape[1]
    npad = (n + 15) // 16 * 16
    if npad != n:
        pt = torch.cat([pt, torch.zeros(1, npad - n, dtype=torch.int32)], 1)
    return ttnn.from_torch(
        pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _cores(mesh, n):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n)]


def page_copy(mesh, src, dst, pt, *, page_bytes: int, S: int, nd: int, logical_start: int, count: int,
              direction: int, max_cores: int = 32):
    """Copy `count` pages between a contiguous tensor and a paged cache (see page_copy_role.cpp)."""
    if count == 0:
        return
    ncores = max(1, min(max_cores, count // 4 or 1))
    cores = _cores(mesh, ncores)
    per = (count + ncores - 1) // ncores
    batch = max(1, min(per, 16384 // page_bytes))
    p = FusedProgram(mesh, "mqa_page_copy")
    cb_s = p.cb("scratch", cores, ttnn.bfloat16, pages=1, page=batch * page_bytes)
    pt_bytes = int(pt.shape[-1]) * 4
    cb_pt = p.cb("pt", cores, ttnn.bfloat16, pages=1, page=(pt_bytes + 31) // 32 * 32)
    base = [src.buffer_address(), dst.buffer_address(), pt.buffer_address(), pt_bytes, logical_start]
    common = lambda chip: base + [chip[1]]  # noqa: E731

    def per_core(chip, c):
        k = c.y * mesh.compute_with_storage_grid_size().x + c.x
        f = min(count, k * per)
        return [f, max(0, min(count, f + per) - f)]

    p.add_role(Role(
        name="copy", source=f"{KERNEL_DIR}/page_copy_role.cpp",
        named=dict(page_bytes=page_bytes, S=S, nd=nd, direction=direction, batch=batch, cb_scratch=cb_s, cb_pt=cb_pt),
        variants=[Variant(cores=cores)], common={"ncrisc": common}, per_core={"ncrisc": per_core},
    ))
    p.run(extra_tensors=[src, dst, pt])


def fill_kv(mesh, cache: MQACache, kv_rows, pt, start_pos: int, n_rows: int):
    """kv_rows: ROW_MAJOR bf16 [.., T, 512] (same on every chip); writes rows 0..n_rows-1 at positions start_pos..,
    each chip its own positions."""
    page_copy(mesh, kv_rows, cache.kv, pt, page_bytes=KV_ROW_BYTES, S=SUB, nd=cache.nd, logical_start=start_pos,
              count=n_rows, direction=0)


def fill_idx(mesh, cache: MQACache, k_tiles, pt, start_pos: int, n_rows: int):
    """k_tiles: TILE IDX_DTYPE [1, 1, T, 128]; start_pos % 32 == 0; writes the tile rows covering n_rows positions."""
    assert start_pos % 32 == 0
    tile_rows = (n_rows + 31) // 32
    page_copy(mesh, k_tiles, cache.idx, pt, page_bytes=IDX_TILE_BYTES, S=4, nd=cache.nd,
              logical_start=start_pos // 32 * 4, count=tile_rows * 4, direction=0)


def _gather_blocks(mesh, cache, pt, b0, nb, kv: bool):
    """Each chip's share of blocks b0..b0+nb-1, all-gathered: [1, nb, B, 512] RM (kv) or [1, nb, B, 128] IDX_DTYPE."""
    if kv:
        local = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nb, SUB, KV_ROW]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                               mesh, ttnn.DRAM_MEMORY_CONFIG)
        page_copy(mesh, cache.kv, local, pt, page_bytes=KV_ROW_BYTES, S=SUB, nd=1, logical_start=b0 * SUB,
                  count=nb * SUB, direction=1)
    else:
        local = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nb, SUB, IDX_D]), IDX_DTYPE, ttnn.TILE_LAYOUT,
                                               mesh, ttnn.DRAM_MEMORY_CONFIG)
        page_copy(mesh, cache.idx, local, pt, page_bytes=IDX_TILE_BYTES, S=4, nd=1, logical_start=b0 * 4,
                  count=nb * 4, direction=1)
    if cache.nd == 1:
        return local
    full = ttnn.all_gather(local, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear)
    ttnn.deallocate(local)
    return full


def gather_kv(mesh, cache: MQACache, pt, n_rows: int, start: int = 0):
    """K|V of positions start..start+n_rows-1 as a contiguous ROW_MAJOR bf16 [n_rows, 512] tensor (every chip)."""
    B = cache.block_size
    b0, b1 = start // B, (start + n_rows + B - 1) // B
    full = ttnn.reshape(_gather_blocks(mesh, cache, pt, b0, b1 - b0, True), [(b1 - b0) * B, KV_ROW])
    o = start - b0 * B
    return full if (o == 0 and n_rows == (b1 - b0) * B) else ttnn.slice(full, [o, 0], [o + n_rows, KV_ROW])


def gather_idx(mesh, cache: MQACache, pt, n_rows: int, start: int = 0):
    """Indexer keys of positions start..start+n_rows-1 (both % 32 == 0) as TILE IDX_DTYPE [1, 1, n_rows, 128]."""
    assert n_rows % 32 == 0 and start % 32 == 0
    B = cache.block_size
    b0, b1 = start // B, (start + n_rows + B - 1) // B
    full = ttnn.reshape(_gather_blocks(mesh, cache, pt, b0, b1 - b0, False), [1, 1, (b1 - b0) * B, IDX_D])
    o = start - b0 * B
    return full if (o == 0 and n_rows == (b1 - b0) * B) else ttnn.slice(full, [0, 0, o, 0], [1, 1, o + n_rows, IDX_D])


def allocate_mqa_caches(mesh, mqa_blocks, num_kv_blocks: int, block_size: int | None = None) -> dict:
    """{block.idx: MQACache} for the model's MQA blocks; block ids of vLLM's block tables index every one of them.
    block_size (vLLM's) must be 32 x chips (128 on the 1x4 mesh)."""
    return {b.idx: allocate(mesh, num_kv_blocks, block_size) for b in mqa_blocks}

