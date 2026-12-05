# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill's P/D KV export for the window-only cache: the local layers' rings and the migration table.

The local (sliding) layers keep their KV in gpt-oss's bounded circular slabs, which hold the last two chunks spread
block-cyclically over the SP rows. Decode keeps each local layer as a ring of ``window`` rows: row r holds the newest
position q < P with q % window == r, P being the positions applied. After every chunk the runtime rebuilds each local
layer's ring from the slabs: every chip looks up the ring rows it holds (an embedding over its slab rows), zeroes the
rows other chips hold, and a sum reduce-scatter over the SP axis leaves ring rows [c * window / SP, (c + 1) * window /
SP) on SP row c. The sum is exact (one nonzero term per element) and bfp8 -> bf16 -> bfp8 is lossless for whole rows,
since a bfp8 tile shares exponents only within 16-element face rows. The ring tensor uses the cache's 32-row ND shard,
so every 32 ring rows are one 4,352-byte chunk in one DRAM bank: the chunk the migration table points at.

The table pairs config i with decode's config i: ``k_h0..k_h7`` and ``v_h0..v_h7`` hold the global layers at full
depth, one strided row per (slot, layer) whose period is one chunk group; ``k_window_h0..7`` and ``v_window_h0..7``
hold the local layers' rings as ``window``-token snapshots.
"""

from dataclasses import dataclass

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.runners.migration import _host_tag_int, get_num_dram_banks
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, GptOssKVCache

TILE_BYTES = 1088


@dataclass
class WindowRings:
    """Per chip ``[num_users, 1, n_local * window / SP, head_dim]`` K and V rings, plus the per-chunk lookup buffers."""

    k: ttnn.Tensor
    v: ttnn.Tensor
    index: ttnn.Tensor
    mask: ttnn.Tensor
    window: int


def allocate_window_rings(mesh_device, kv: GptOssKVCache, window: int, sp_axis: int = 0) -> WindowRings:
    """Zeroed rings for every user's local layers in the slabs' memory layout, and the lookup buffers."""
    sp = mesh_device.shape[sp_axis]
    n_local = kv.k_sliding.shape[0] // kv.num_users
    head_dim = kv.k_sliding.shape[-1]
    assert window % (sp * NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK) == 0, f"window {window} must split into 32-row chunks"
    shard_dims = [None, None]
    shard_dims[sp_axis] = 0

    def device_tensor(host: torch.Tensor, dtype, layout, memory_config, mapper) -> ttnn.Tensor:
        return ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh_device, memory_config=memory_config, mesh_mapper=mapper
        )

    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    by_row = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)
    ring_shape = (kv.num_users, 1, n_local * window // sp, head_dim)
    k, v = (
        device_tensor(
            torch.zeros(ring_shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, kv.k_sliding.memory_config(), replicate
        )
        for _ in range(2)
    )
    index = device_tensor(
        torch.zeros(sp, n_local * window, dtype=torch.int32),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.DRAM_MEMORY_CONFIG,
        by_row,
    )
    mask = device_tensor(
        torch.zeros(sp, 1, window, head_dim), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, by_row
    )
    return WindowRings(k=k, v=v, index=index, mask=mask, window=window)


def ring_slab_rows(end: int, sp: int, chunk: int, capacity: int, window: int) -> torch.Tensor:
    """``[sp, window]``: the slab row holding ring row r's position on SP row c, or -1 where c does not hold it.

    Ring row r holds q_r, the newest position below ``end`` with q_r % window == r (none while end <= r). Position q
    lives on SP row (q % chunk) // (chunk / sp) at slab row ((q // chunk) % (capacity / chunk)) * (chunk / sp) +
    q % (chunk / sp), the writer's block-cyclic layout wrapped onto the circular slabs.
    """
    local = chunk // sp
    r = torch.arange(window)
    q = end - 1 - torch.remainder(end - 1 - r, window)
    owner = torch.where(q >= 0, torch.remainder(q, chunk) // local, -1)
    row = torch.remainder(q // chunk, capacity // chunk) * local + torch.remainder(q, local)
    return torch.stack([torch.where(owner == c, row, -1) for c in range(sp)])


def export_window_rings(mesh_device, kv: GptOssKVCache, rings: WindowRings, ccl, *, slot: int, end: int, chunk: int):
    """Rebuild ``slot``'s local-layer rings from its slabs for positions applied up to ``end``."""
    sp_axis = 0
    sp = mesh_device.shape[sp_axis]
    n_local = kv.k_sliding.shape[0] // kv.num_users
    cap_local = kv.sliding_capacity // sp
    head_dim = kv.k_sliding.shape[-1]
    rows = ring_slab_rows(end, sp, chunk, kv.sliding_capacity, rings.window)
    index = rows.clamp(min=0)[:, None, :] + (torch.arange(n_local) * cap_local)[None, :, None]
    mask = (rows >= 0).to(torch.bfloat16)[:, None, :, None].expand(sp, 1, rings.window, head_dim)
    shard_dims = [None, None]
    shard_dims[sp_axis] = 0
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
            cluster_axis=sp_axis,
            barrier_semaphore=ccl.get_barrier_semaphore(),
        )
        held.deallocate(True)
        packed = ttnn.typecast(mine, ring.dtype)
        mine.deallocate(True)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            ring,
            ttnn.reshape(packed, [1, 1, n_local * rings.window // sp, head_dim]),
            slot_idx=slot,
            layer_idx=0,
            num_layers=1,
            kv_actual_global=0,
            cluster_axis=sp_axis,
        )
        packed.deallocate(True)


def _config(*, num_layers, max_seq_len, num_users, chunk_bytes, tensor_type):
    cfg = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
    cfg.num_layers = num_layers
    cfg.max_sequence_length = max_seq_len
    cfg.num_slots = num_users
    cfg.chunk_n_tokens = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    cfg.chunk_size_bytes = chunk_bytes
    cfg.tensor_type = tensor_type
    return cfg


def _blocks(tensor: ttnn.Tensor) -> int:
    """32-row ND shards per batch entry of a cache-layout tensor."""
    return tensor.shape[2] // NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK


def build_kv_chunk_table(mesh_device, kv: GptOssKVCache, rings: WindowRings, *, chunk: int, sp_axis: int = 0):
    """The 32-config table: global layers' full-depth rows, then the local layers' rings, per kv head."""
    disagg = ttnn.experimental.disaggregation
    rows, cols = tuple(mesh_device.shape)
    assert sp_axis == 0, "Ergo prefill runs SP on mesh axis 0"
    banks = get_num_dram_banks(mesh_device)
    head_dim = kv.k.shape[-1]
    chunk_bytes = head_dim // ttnn.TILE_SIZE * TILE_BYTES
    tokens = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    local_blocks = chunk // rows // tokens
    assert local_blocks % banks == 0, f"a chunk's {local_blocks} blocks per chip must fill whole bank sweeps"
    ring_blocks = rings.window // rows // tokens
    global_layers = [(layer, ordinal) for (layer, (sliding, ordinal, _)) in enumerate(kv.layer_map) if not sliding]
    local_layers = [(layer, ordinal) for (layer, (sliding, ordinal, _)) in enumerate(kv.layer_map) if sliding]

    specs = [(f"{which}_h{h}", h, False, getattr(kv, which)) for which in ("k", "v") for h in range(cols)]
    specs += [(f"{which}_window_h{h}", h, True, getattr(rings, which)) for which in ("k", "v") for h in range(cols)]
    names = [f"{i:02d}" for i in range(len(specs))]
    configs = {
        name: _config(
            num_layers=kv.num_layers,
            max_seq_len=rings.window if window else kv.max_seq_len,
            num_users=kv.num_users,
            chunk_bytes=chunk_bytes,
            tensor_type=disagg.KvChunkTensorType.Snapshot if window else disagg.KvChunkTensorType.Kv,
        )
        for name, (_, _, window, _) in zip(names, specs)
    }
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

    for config_id, (_, h, window, tensor) in enumerate(specs):
        base = tensor.buffer_address()
        blocks = _blocks(tensor)
        for slot in range(kv.num_users):
            if window:
                # Ring chunk t: rows 32t..32t+31, on SP row t // ring_blocks.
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
            # Chunk c: SP row (c % group) // local_blocks, block (c // group) * local_blocks + c % local_blocks.
            group = rows * local_blocks
            n_global = len(global_layers)
            for layer, ordinal in global_layers:
                first = (slot * n_global + ordinal) * blocks
                table.set_strided_row(
                    layer,
                    slot,
                    chunk_bytes,
                    [location(base, first + j % local_blocks) for j in range(group)],
                    [local_blocks // banks * chunk_bytes] * group,
                    [groups[j // local_blocks, h] for j in range(group)],
                    config_id,
                )
    logger.info(
        f"[ergo-kv-table] {len(specs)} configs ({', '.join(s[0] for s in specs)}), {len(global_layers)} global and "
        f"{len(local_layers)} local layers, {kv.num_users} slots, window {rings.window}, chunk {chunk_bytes} B"
    )
    return table
