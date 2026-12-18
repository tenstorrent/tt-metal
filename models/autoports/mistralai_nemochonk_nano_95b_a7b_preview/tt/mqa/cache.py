"""Paged caches of the sparse MQA layers (8 per model), replicated on every chip of the 1x4 mesh.

Per layer:
  kv  : ROW_MAJOR bf16 [num_blocks * block_size, 512], one 1 KB page per token: [K (256) | V (256)].
        Token at logical position p of a sequence lives in row  page_table[p // B] * B + p % B.
        Row-major so the decode attention gathers one contiguous 1 KB read per selected token.
  idx : TILE bfp8 [num_blocks, 1, block_size, 128], the LayerNormed indexer keys (vLLM paged-K layout).
        Tiles of 32 keys x 32 dims; a block holds block_size/32 tile rows of 4 tiles.
Bytes per token per layer per chip: 1024 + 136 = 1160 (x 8 layers = 9280).

The paged-copy op (page_copy_role.cpp) fills a cache from contiguous rows/tiles (prefill) and gathers a sequence's
prefix back into contiguous form (prefill continuing from cached positions).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn

from ..fused.program import FusedProgram, Role, Variant

KERNEL_DIR = "models/autoports/mistralai_nemochonk_nano_95b_a7b_preview/tt/mqa/kernels"
KV_ROW = 512  # [K | V] bf16
IDX_D = 128
KV_ROW_BYTES = KV_ROW * 2
IDX_TILE_BYTES = 1088  # bfp8_b tile
N_MQA_LAYERS = 8


def bytes_per_token_per_layer() -> int:
    return KV_ROW_BYTES + IDX_D * IDX_TILE_BYTES // 1024


def bytes_per_block(block_size: int, layers: int = N_MQA_LAYERS) -> int:
    return block_size * bytes_per_token_per_layer() * layers


def num_blocks_for(free_bytes_per_chip: int, block_size: int, reserve_frac: float = 0.0) -> int:
    """Blocks that fit in `free_bytes_per_chip` (measured free DRAM after weights), less a reserve fraction."""
    return int(free_bytes_per_chip * (1.0 - reserve_frac)) // bytes_per_block(block_size)


@dataclass
class MQACache:
    kv: object  # ttnn tensor, see module doc
    idx: object
    block_size: int
    num_blocks: int


def allocate(mesh, num_blocks: int, block_size: int = 64) -> MQACache:
    assert block_size % 32 == 0
    rep = ttnn.ReplicateTensorToMesh(mesh)
    kv = ttnn.allocate_tensor_on_device(
        ttnn.Shape([num_blocks * block_size, KV_ROW]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    idx = ttnn.allocate_tensor_on_device(
        ttnn.Shape([num_blocks, 1, block_size, IDX_D]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    del rep
    return MQACache(kv=kv, idx=idx, block_size=block_size, num_blocks=num_blocks)


def allocate_all(mesh, num_blocks: int, block_size: int = 64, layers: int = N_MQA_LAYERS) -> list[MQACache]:
    return [allocate(mesh, num_blocks, block_size) for _ in range(layers)]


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


def page_copy(mesh, src, dst, pt, *, page_bytes: int, ppb: int, logical_start: int, count: int, direction: int,
              max_cores: int = 32):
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
    common = [src.buffer_address(), dst.buffer_address(), pt.buffer_address(), pt_bytes, logical_start]

    def per_core(chip, c):
        k = c.y * mesh.compute_with_storage_grid_size().x + c.x
        f = min(count, k * per)
        return [f, max(0, min(count, f + per) - f)]

    p.add_role(Role(
        name="copy", source=f"{KERNEL_DIR}/page_copy_role.cpp",
        named=dict(page_bytes=page_bytes, ppb=ppb, direction=direction, batch=batch, cb_scratch=cb_s, cb_pt=cb_pt),
        variants=[Variant(cores=cores)], common={"ncrisc": common}, per_core={"ncrisc": per_core},
    ))
    p.run(extra_tensors=[src, dst, pt])


def fill_kv(mesh, cache: MQACache, kv_rows, pt, start_pos: int, n_rows: int):
    """kv_rows: ROW_MAJOR bf16 [.., T, 512] interleaved DRAM; writes rows 0..n_rows-1 at positions start_pos.."""
    page_copy(mesh, kv_rows, cache.kv, pt, page_bytes=KV_ROW_BYTES, ppb=cache.block_size, logical_start=start_pos,
              count=n_rows, direction=0)


def fill_idx(mesh, cache: MQACache, k_tiles, pt, start_pos: int, n_rows: int):
    """k_tiles: TILE bfp8 [1, 1, T, 128]; start_pos % 32 == 0; writes the tile rows covering n_rows positions."""
    assert start_pos % 32 == 0
    tile_rows = (n_rows + 31) // 32
    page_copy(mesh, k_tiles, cache.idx, pt, page_bytes=IDX_TILE_BYTES, ppb=cache.block_size // 32 * 4,
              logical_start=start_pos // 32 * 4, count=tile_rows * 4, direction=0)


def gather_kv(mesh, cache: MQACache, pt, n_rows: int, start: int = 0):
    """Rows of positions start..start+n_rows-1 as a contiguous ROW_MAJOR bf16 [n_rows, 512] tensor."""
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([n_rows, KV_ROW]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    page_copy(mesh, cache.kv, out, pt, page_bytes=KV_ROW_BYTES, ppb=cache.block_size, logical_start=start,
              count=n_rows, direction=1)
    return out


def gather_idx(mesh, cache: MQACache, pt, n_rows: int, start: int = 0):
    """Indexer keys of positions start..start+n_rows-1 (both % 32 == 0) as TILE bfp8 [1, 1, n_rows, 128]."""
    assert n_rows % 32 == 0 and start % 32 == 0
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n_rows, IDX_D]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    page_copy(mesh, cache.idx, out, pt, page_bytes=IDX_TILE_BYTES, ppb=cache.block_size // 32 * 4,
              logical_start=start // 32 * 4, count=n_rows // 32 * 4, direction=1)
    return out


def allocate_mqa_caches(mesh, mqa_blocks, num_kv_blocks: int, block_size: int = 64) -> dict:
    """{block.idx: MQACache} for the model's MQA blocks; block ids of vLLM's block tables index every one of them."""
    return {b.idx: allocate(mesh, num_kv_blocks, block_size) for b in mqa_blocks}
