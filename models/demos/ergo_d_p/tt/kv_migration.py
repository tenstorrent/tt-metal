# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill's P/D KV migration for the window-only cache: the local layers' rings and the migration table.

The local (sliding) layers keep their KV in gpt-oss's bounded circular slabs, which hold the last two chunks spread
block-cyclically over the SP rows. Decode keeps each local layer as a ring of ``window`` rows: row r holds the newest
position q < P with q % window == r, P being the positions applied. After every chunk the runtime rebuilds each local
layer's ring from the slabs: every chip looks up the ring rows it holds (an embedding over its slab rows), zeroes the
rows other chips hold, and a sum reduce-scatter over the SP axis leaves ring rows [c * window / SP, (c + 1) * window /
SP) on SP row c. The sum is exact (one nonzero term per element) and bfp8 -> bf16 -> bfp8 is lossless for whole rows,
since a bfp8 tile shares exponents only within 16-element face rows. The ring tensor uses the cache's 32-row ND shard,
so every 32 ring rows are one 4,352-byte chunk in one DRAM bank: the chunk the migration table points at.

The KV manager can also load a slot's rings (store read, decode pull, slot copy) without telling prefill, so a chunk
that resumes at P rebuilds the slabs from the rings, which hold P's window whether an export or a load wrote them. The
import runs the export backwards: the rings are all-gathered over SP and each chip gathers its slab rows from them
(``ring_slab_rows`` inverted), every slab row outside the window zeroed, so the slot's slabs hold exactly P's window and
nothing of a previous occupant. A chunk the engine moved back below its slot's end to fit the cache keeps its slabs
instead, when an on-device compare shows the rings still equal an export of them at that end.

The table pairs config i with decode's config i: ``k_h0..k_h7`` and ``v_h0..v_h7`` hold the global layers at full
depth, one strided row per (slot, layer) whose period is one chunk group; ``k_window_h0..7`` and ``v_window_h0..7``
hold the local layers' rings as ``window``-token snapshots.

With a paged pool (``GptOssKVCache.paged``) the global configs describe the pool, per tt-d-gen's chunk table contract
for paged pools: slots [0, R) are the request slots and [R, R + N) the pool's N backing slots of ``max_seq_len``
tokens, paged by ``page_tokens`` = one block. Backing slot k's page j is pool block k * W + j (W blocks per backing
slot), whose rows are the pool tensor's batch (block * n_global + ordinal), so the KV Manager pages are exactly the
device blocks a block table names. Request slots' global rows point at the trash block (no command names them), and
the rings become ``Window`` configs of the R request slots.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.runners.migration import _host_tag_int, get_num_dram_banks
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, GptOssKVCache
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager
from models.demos.gpt_oss_d_p.tt.runners.kv_chunk_table import _chunk_size_bytes, _make_config, _stable_config_name

SP_AXIS = 0


@dataclass
class WindowRings:
    """Per chip ``[num_users, 1, n_local * window / SP, head_dim]`` K and V rings, plus the per-chunk lookup buffers."""

    k: ttnn.Tensor
    v: ttnn.Tensor
    index: ttnn.Tensor
    mask: ttnn.Tensor
    window: int


def allocate_window_rings(mesh_device: ttnn.MeshDevice, kv: GptOssKVCache, window: int) -> WindowRings:
    """Zeroed rings for every user's local layers in the slabs' memory layout, and the lookup buffers."""
    sp = mesh_device.shape[SP_AXIS]
    n_local = kv.k_sliding.shape[0] // kv.num_users
    head_dim = kv.k_sliding.shape[-1]
    assert window % (sp * NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK) == 0, f"window {window} must split into 32-row chunks"
    shard_dims = [None, None]
    shard_dims[SP_AXIS] = 0
    by_row = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)
    k, v = (
        ttnn.from_torch(
            torch.zeros(kv.num_users, 1, n_local * window // sp, head_dim),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=kv.k_sliding.memory_config(),
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        for _ in range(2)
    )
    index = ttnn.from_torch(
        torch.zeros(sp, n_local * window, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=by_row,
    )
    mask = ttnn.from_torch(
        torch.zeros(sp, 1, window, head_dim),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=by_row,
    )
    return WindowRings(k=k, v=v, index=index, mask=mask, window=window)


def ring_slab_rows(end: int, sp: int, chunk_size: int, capacity: int, window: int) -> torch.Tensor:
    """``[sp, window]``: the slab row holding ring row r's position on SP row c, or -1 where c does not hold it."""
    local = chunk_size // sp
    r = torch.arange(window)
    q = end - 1 - torch.remainder(end - 1 - r, window)
    owner = torch.where(q >= 0, torch.remainder(q, chunk_size) // local, -1)
    row = torch.remainder(q // chunk_size, capacity // chunk_size) * local + torch.remainder(q, local)
    return torch.stack([torch.where(owner == c, row, -1) for c in range(sp)])


def _rings_from_slabs(
    mesh_device: ttnn.MeshDevice,
    kv: GptOssKVCache,
    rings: WindowRings,
    ccl: CCLManager,
    *,
    slot: int,
    end: int,
    chunk_size: int,
) -> Iterator[tuple[ttnn.Tensor, ttnn.Tensor]]:
    """Yield ``(ring, rows)`` for K then V: ``slot``'s ring rows at ``end`` rebuilt from its slabs, valid until next."""
    sp = mesh_device.shape[SP_AXIS]
    n_local = kv.k_sliding.shape[0] // kv.num_users
    cap_local = kv.sliding_capacity // sp
    head_dim = kv.k_sliding.shape[-1]
    rows = ring_slab_rows(end, sp, chunk_size, kv.sliding_capacity, rings.window)
    index = rows.clamp(min=0)[:, None, :] + (torch.arange(n_local) * cap_local)[None, :, None]
    mask = (rows >= 0).to(torch.bfloat16)[:, None, :, None].expand(sp, 1, rings.window, head_dim)
    shard_dims = [None, None]
    shard_dims[SP_AXIS] = 0
    by_row = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(index.reshape(sp, -1).to(torch.int32), dtype=ttnn.uint32, mesh_mapper=by_row), rings.index
    )
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(mask.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=by_row), rings.mask
    )
    for cache, ring in ((kv.k_sliding, rings.k), (kv.v_sliding, rings.v)):
        slab = ttnn.slice(
            cache,
            [slot * n_local, 0, 0, 0],
            [(slot + 1) * n_local, 1, cap_local, head_dim],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        table = ttnn.to_layout(ttnn.typecast(slab, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        slab.deallocate(True)
        picked = ttnn.embedding(
            rings.index,
            ttnn.reshape(table, [n_local * cap_local, head_dim]),
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
        )
        table.deallocate(True)
        held = ttnn.multiply(ttnn.reshape(picked, [n_local, 1, rings.window, head_dim]), rings.mask)
        picked.deallocate(True)
        mine = ttnn.experimental.reduce_scatter_minimal_async(
            held,
            dim=2,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(),
            num_links=ccl.num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ccl.topology,
            cluster_axis=SP_AXIS,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )
        held.deallocate(True)
        packed = ttnn.typecast(mine, ring.dtype)
        mine.deallocate(True)
        yield ring, ttnn.reshape(packed, [1, 1, n_local * rings.window // sp, head_dim])
        packed.deallocate(True)


def export_window_rings(
    mesh_device: ttnn.MeshDevice,
    kv: GptOssKVCache,
    rings: WindowRings,
    ccl: CCLManager,
    *,
    slot: int,
    end: int,
    chunk_size: int,
) -> None:
    """Rebuild ``slot``'s local-layer rings from its slabs for positions applied up to ``end``."""
    for ring, rows in _rings_from_slabs(mesh_device, kv, rings, ccl, slot=slot, end=end, chunk_size=chunk_size):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            ring, rows, slot_idx=slot, layer_idx=0, num_layers=1, kv_actual_global=0, cluster_axis=SP_AXIS
        )


def rings_hold_slabs(
    mesh_device: ttnn.MeshDevice,
    kv: GptOssKVCache,
    rings: WindowRings,
    ccl: CCLManager,
    *,
    slot: int,
    end: int,
    chunk_size: int,
) -> bool:
    """Whether ``slot``'s rings still equal an export of its slabs at ``end``: nothing has loaded them since."""
    marker = None
    for ring, rows in _rings_from_slabs(mesh_device, kv, rings, ccl, slot=slot, end=end, chunk_size=chunk_size):
        held = ttnn.slice(
            ring, [slot, 0, 0, 0], [slot + 1, *list(rows.shape)[1:]], memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        differs = ttnn.ne(rows, held, dtype=ttnn.bfloat16)
        held.deallocate(True)
        worst = ttnn.max(differs)
        differs.deallocate(True)
        if marker is not None:
            worst = ttnn.maximum(marker, worst)
        marker = worst
    return all(ttnn.to_torch(chip).max().item() == 0 for chip in ttnn.get_device_tensors(marker))


def slab_ring_rows(end: int, sp: int, chunk_size: int, capacity: int, window: int) -> torch.Tensor:
    """``[sp, capacity / sp]``: the ring row each slab row of SP row c holds, or -1; inverts ``ring_slab_rows``."""
    rows = ring_slab_rows(end, sp, chunk_size, capacity, window)
    inverse = torch.full((sp, capacity // sp), -1, dtype=torch.long)
    for c in range(sp):
        held = rows[c] >= 0
        inverse[c, rows[c][held]] = torch.arange(window)[held]
    return inverse


def import_window_rings(
    mesh_device: ttnn.MeshDevice,
    kv: GptOssKVCache,
    rings: WindowRings,
    ccl: CCLManager,
    *,
    slot: int,
    end: int,
    chunk_size: int,
) -> None:
    """Rewrite ``slot``'s local-layer slabs from its rings at ``end``: ring rows in place, every other row zero."""
    sp = mesh_device.shape[SP_AXIS]
    n_local = kv.k_sliding.shape[0] // kv.num_users
    cap_local = kv.sliding_capacity // sp
    head_dim = kv.k_sliding.shape[-1]
    zero_row = n_local * rings.window
    source = slab_ring_rows(end, sp, chunk_size, kv.sliding_capacity, rings.window)
    index = torch.where(
        source[:, None, :] >= 0, source[:, None, :] + (torch.arange(n_local) * rings.window)[None, :, None], zero_row
    )
    shard_dims = [None, None]
    shard_dims[SP_AXIS] = 0
    index = ttnn.from_torch(
        index.reshape(sp * n_local, cap_local).to(torch.int32),
        dtype=ttnn.uint32,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )
    zeros = ttnn.from_torch(
        torch.zeros(1, head_dim),
        dtype=ttnn.bfloat16,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    for cache, ring in ((kv.k_sliding, rings.k), (kv.v_sliding, rings.v)):
        held = ttnn.slice(
            ring, [slot, 0, 0, 0], [slot + 1, 1, zero_row // sp, head_dim], memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        wide = ttnn.typecast(held, ttnn.bfloat16)
        held.deallocate(True)
        gathered = ttnn.experimental.all_gather_async(
            ttnn.reshape(wide, [n_local, 1, rings.window // sp, head_dim]),
            dim=2,
            cluster_axis=SP_AXIS,
            mesh_device=mesh_device,
            topology=ccl.topology,
            multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(),
            num_links=ccl.num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )
        wide.deallocate(True)
        rows = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT)
        gathered.deallocate(True)
        table = ttnn.concat([ttnn.reshape(rows, [zero_row, head_dim]), zeros], dim=0)
        rows.deallocate(True)
        picked = ttnn.embedding(index, table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        table.deallocate(True)
        image = ttnn.typecast(ttnn.reshape(picked, [n_local, 1, cap_local, head_dim]), cache.dtype)
        picked.deallocate(True)
        for layer in range(n_local):
            slab = ttnn.slice(image, [layer, 0, 0, 0], [layer + 1, 1, cap_local, head_dim])
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                slab,
                slot_idx=slot * n_local + layer,
                layer_idx=0,
                num_layers=1,
                kv_actual_global=0,
                cluster_axis=SP_AXIS,
            )
            slab.deallocate(True)
        image.deallocate(True)
    index.deallocate(True)
    zeros.deallocate(True)


def build_window_kv_chunk_table(
    mesh_device: ttnn.MeshDevice, kv: GptOssKVCache, rings: WindowRings, *, chunk_size: int
) -> ttnn.experimental.disaggregation.KvChunkAddressTable:
    """The 32-config table: global layers' full-depth rows, then the local layers' rings, per kv head."""
    disagg = ttnn.experimental.disaggregation
    rows, cols = tuple(mesh_device.shape)
    banks = get_num_dram_banks(mesh_device)
    head_dim = kv.k.shape[-1]
    chunk_bytes = _chunk_size_bytes(kv.k.dtype, head_dim)
    tokens = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    local_blocks = chunk_size // rows // tokens
    assert local_blocks % banks == 0, f"a chunk's {local_blocks} blocks per chip must fill whole bank sweeps"
    ring_blocks = rings.window // rows // tokens
    global_layers = [(layer, ordinal) for (layer, (sliding, ordinal, _)) in enumerate(kv.layer_map) if not sliding]
    local_layers = [(layer, ordinal) for (layer, (sliding, ordinal, _)) in enumerate(kv.layer_map) if sliding]

    specs = [(f"{which}_h{h}", h, False, getattr(kv, which)) for which in ("k", "v") for h in range(cols)]
    specs += [(f"{which}_window_h{h}", h, True, getattr(rings, which)) for which in ("k", "v") for h in range(cols)]
    names = [_stable_config_name(i, len(specs)) for i in range(len(specs))]
    # Paged: N backing slots after the R request slots, W blocks each.
    backing = kv.pool_blocks // (kv.max_seq_len // kv.block_tokens) if kv.paged else 0
    configs = {}
    for name, (_, _, is_ring, _) in zip(names, specs):
        configs[name] = _make_config(
            num_layers=kv.num_layers,
            max_seq_len=rings.window if is_ring else kv.max_seq_len,
            num_users=kv.num_users if is_ring else kv.num_users + backing,
            chunk_size_bytes=chunk_bytes,
        )
        if is_ring:
            ring_type = disagg.KvChunkTensorType.Window if kv.paged else disagg.KvChunkTensorType.Snapshot
            configs[name].tensor_type = ring_type
        else:
            configs[name].tensor_type = disagg.KvChunkTensorType.Kv
            configs[name].page_tokens = kv.block_tokens if kv.paged else 0
    table = disagg.KvChunkAddressTable(configs, {name: disagg.ChunkCompression.STRIDED_ROWS for name in names})

    host_name = f"host-{_host_tag_int():08x}"
    groups = {}
    for r in range(rows):
        for c in range(cols):
            fid = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            groups[r, c] = table.add_device_group([fid])
            table.set_fabric_node_host(fid, host_name=host_name)

    def location(base: int, block: int) -> int:
        return ((block % banks) << 32) | (base + block // banks * chunk_bytes)

    for config_id, (_, h, is_ring, tensor) in enumerate(specs):
        base = tensor.buffer_address()
        blocks = tensor.shape[2] // tokens
        for slot in range(kv.num_users):
            if is_ring:
                # Ring chunk t: SP row t // ring_blocks.
                for layer, ordinal in local_layers:
                    first = slot * blocks + ordinal * ring_blocks
                    table.set_strided_row(
                        layer,
                        slot,
                        chunk_bytes,
                        [location(base, first + t % ring_blocks) for t in range(rows * ring_blocks)],
                        [0] * (rows * ring_blocks),
                        [groups[t // ring_blocks, h] for t in range(rows * ring_blocks)],
                        config_id,
                    )
                continue
            # Chunk j: SP row j // local_blocks.
            group = rows * local_blocks
            n_global = len(global_layers)
            for layer, ordinal in global_layers:
                if kv.paged:
                    # Request slot rows sit on the trash block; the period is one block.
                    first = (kv.pool_blocks * n_global + ordinal) * blocks
                    stride = 0
                else:
                    first = (slot * n_global + ordinal) * blocks
                    stride = local_blocks // banks * chunk_bytes
                table.set_strided_row(
                    layer,
                    slot,
                    chunk_bytes,
                    [location(base, first + j % local_blocks) for j in range(group)],
                    [stride] * group,
                    [groups[j // local_blocks, h] for j in range(group)],
                    config_id,
                )
        if is_ring or not kv.paged:
            continue
        # Backing slot k, page j: pool block k * W + j, the next block n_global batches on.
        group = rows * local_blocks
        n_global = len(global_layers)
        width = kv.max_seq_len // kv.block_tokens
        assert blocks == local_blocks, f"a pool block holds {blocks} 32-row blocks a chip, a chunk {local_blocks}"
        for k in range(backing):
            for layer, ordinal in global_layers:
                first = (k * width * n_global + ordinal) * blocks
                table.set_strided_row(
                    layer,
                    kv.num_users + k,
                    chunk_bytes,
                    [location(base, first + j % local_blocks) for j in range(group)],
                    [n_global * blocks // banks * chunk_bytes] * group,
                    [groups[j // local_blocks, h] for j in range(group)],
                    config_id,
                )
    logger.info(
        f"[ergo-kv-table] {len(specs)} configs ({', '.join(s[0] for s in specs)}), {len(global_layers)} global and "
        f"{len(local_layers)} local layers, {kv.num_users} slots + {backing} backing slots, window {rings.window}, "
        f"chunk {chunk_bytes} B"
    )
    return table
