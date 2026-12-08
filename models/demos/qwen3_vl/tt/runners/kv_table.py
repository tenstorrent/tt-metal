# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL-8B prefill's engine-owned caches and their KV chunk address table (what tt-d-gen's KV manager migrates).

Attention (36 layers, 8 KV heads, head_dim 128) on one (1, 4) column: 2 KV heads per chip, KV head ``h`` on chip
``h // 2``. Per chip one K and one V tensor ``[slots * 36 * 2, 1, max_seq_len, 128]`` bf8, DRAM ND-sharded with shard
``[1, 1, 32, 128]`` round robin over the banks (MiniMax-M3's GQA layout), so one 32-token chunk of one head is 4
contiguous bf8 tiles (4352 B) in one bank. Batch row ``(slot * 36 + layer) * 2 + local head``, written by
``ttnn.experimental.deepseek_prefill.update_padded_kv_cache`` with ``num_layers = 72``. K is post k-norm + M-RoPE in the
meta interleaved-pair order the model's cache already holds, which is the decode ring's order (tt-blaze
``blaze.weights.qwen3_vl_8b.rope.head_perm``); V raw.

Table configs (id order is the prefill <-> decode contract, tt-blaze ``blaze.models.qwen3_vl_8b.cache_migration``)::

    00..07  k head 0..7    Kv        chunk 32 tokens, 4352 B (4 bf8 tiles)   rows: layers 0..35
    08..15  v head 0..7    Kv        same
    16      slot_params    Snapshot  chunk 32, 64 B: one per TP chip       rows: layers 0..35

Config 16 is the request's per-slot record (:func:`write_slot_params`): word 0 the int32 M-RoPE position offset decode
applies after the prompt, word 1 the fp32 presence penalty (unused by the Qwen3-VL ring). One page per (layer, slot)
on each chip, window 128 = one 32-position chunk per chip (tt-blaze ``blaze.models.qwen35_9b.slot_params``).
"""

from __future__ import annotations

import socket
from dataclasses import dataclass

NUM_BANKS_BH = 8
CHUNK_TOKENS = 32
BF8_TILE_BYTES = 1088
NUM_KV_HEADS = 8
TP = 4
KV_HEADS_PER_CHIP = NUM_KV_HEADS // TP
SLOT_PAGE_BYTES = 64
SLOT_WORDS = SLOT_PAGE_BYTES // 4
SLOT_WINDOW = CHUNK_TOKENS * TP  # one chunk per TP chip


def kv_chunk_bytes(head_dim: int) -> int:
    return (head_dim // 32) * BF8_TILE_BYTES


def config_specs(num_kv_heads: int = NUM_KV_HEADS):
    """[(name, kind, head or None)] in config-id order."""
    specs = [(f"{h:02d}", "k", h) for h in range(num_kv_heads)]
    specs += [(f"{num_kv_heads + h:02d}", "v", h) for h in range(num_kv_heads)]
    specs += [(f"{2 * num_kv_heads:02d}", "slot_params", None)]
    return specs


def cache_kind(config_id: int, num_kv_heads: int = NUM_KV_HEADS) -> str:
    specs = config_specs(num_kv_heads)
    if not 0 <= config_id < len(specs):
        return "other"
    kind = specs[config_id][1]
    return "kv" if kind in ("k", "v") else kind


@dataclass
class Qwen3VLKvCaches:
    """``KvCaches`` of the Qwen3-VL prefill (registered with the runner's ABC at import time when available)."""

    k: object
    v: object
    slot_params: object
    num_users: int
    max_seq_len: int
    head_dim: int
    num_layers: int
    kv_heads_per_chip: int = KV_HEADS_PER_CHIP

    @property
    def num_rows(self) -> int:
        """``num_layers`` of update_padded_kv_cache: one batch row per (layer, local head)."""
        return self.num_layers * self.kv_heads_per_chip

    def deallocate(self):
        import ttnn

        for t in (self.k, self.v, self.slot_params):
            ttnn.deallocate(t)


try:
    from models.demos.common.prefill.adapter import KvCaches as _KvCaches

    _KvCaches.register(Qwen3VLKvCaches)
except Exception:  # noqa: BLE001  (host-only import)
    pass


def allocate(mesh_device, *, num_layers, num_users, max_seq_len, head_dim, kv_heads_per_chip=KV_HEADS_PER_CHIP):
    import torch

    import ttnn
    from models.demos.common.prefill.runners.kv_bank_alignment import check_kv_bank_aligned

    banks = mesh_device.dram_grid_size().x
    check_kv_bank_aligned(max_seq_len, max_seq_len, banks)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)})
    mc = ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.DRAM,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape=[1, 1, CHUNK_TOKENS, head_dim],
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )
    rows = num_users * num_layers * kv_heads_per_chip

    def _alloc():
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, 1, max_seq_len, head_dim]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh_device, mc
        )

    slot_params = ttnn.from_torch(
        torch.zeros(num_layers * num_users, SLOT_WORDS, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return Qwen3VLKvCaches(
        k=_alloc(),
        v=_alloc(),
        slot_params=slot_params,
        num_users=num_users,
        max_seq_len=max_seq_len,
        head_dim=head_dim,
        num_layers=num_layers,
        kv_heads_per_chip=kv_heads_per_chip,
    )


def slot_record(rope_delta: int, presence_penalty: float = 0.0):
    import torch

    r = torch.zeros(SLOT_WORDS, dtype=torch.int32)
    r[0] = int(rope_delta)
    r[1] = torch.tensor([float(presence_penalty)], dtype=torch.float32).view(torch.int32)[0]
    return r


def write_slot_params(mesh_device, caches: Qwen3VLKvCaches, slot: int, rope_delta: int, host, presence_penalty=0.0):
    """``slot``'s record into every layer's page (``host`` [num_layers * num_users, 16] int32 is kept by the caller and
    updated in place); one small host -> device copy, before the request's first layer completion."""
    import ttnn

    rec = slot_record(rope_delta, presence_penalty)
    for layer in range(caches.num_layers):
        host[layer * caches.num_users + slot] = rec
    h = ttnn.from_torch(
        host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
    )
    ttnn.copy_host_to_device_tensor(h, caches.slot_params)


def migration_stages(caches: Qwen3VLKvCaches):
    """One ``KvCacheStage`` per kind (k, v, slot_params), all on the model's layer axis."""
    from models.demos.common.prefill.runners.migration import KvCacheStage

    return [
        KvCacheStage(int(caches.k.buffer_address()), 0, caches.num_layers),
        KvCacheStage(int(caches.v.buffer_address()), 0, caches.num_layers),
        KvCacheStage(int(caches.slot_params.buffer_address()), 0, caches.num_layers),
    ]


def local_layouts(mesh_device, caches: Qwen3VLKvCaches, num_banks: int = NUM_BANKS_BH):
    """Single-rank stage layouts (the shape the runner's all-gather returns), one per kind."""
    import ttnn

    rows, cols = tuple(mesh_device.shape)
    fnids = [[mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for c in range(cols)] for r in range(rows)]
    host = socket.gethostname()
    return [
        [
            {
                "first_layer": s.first_layer,
                "count": s.count,
                "base_addr": s.base_addr,
                "num_banks": num_banks,
                "host_name": host,
                "fnids": fnids,
            }
        ]
        for s in migration_stages(caches)
    ]


def build_table(
    *,
    stage_layouts,
    num_users: int,
    max_seq_len: int,
    head_dim: int,
    num_layers: int,
    num_kv_heads: int = NUM_KV_HEADS,
    disagg=None,
):
    """The KV chunk address table. ``stage_layouts``: one gathered layout per kind (``local_layouts`` single-rank).
    ``disagg`` defaults to ``ttnn.experimental.disaggregation`` (tests pass a recorder)."""
    if disagg is None:
        import ttnn

        disagg = ttnn.experimental.disaggregation
    assert len(stage_layouts) == 3, "one layout per kind: k, v, slot_params"
    assert max_seq_len % CHUNK_TOKENS == 0
    specs = config_specs(num_kv_heads)

    def _cfg(kind):
        cfg = disagg.KvChunkAddressTableConfig()
        cfg.num_layers = num_layers
        cfg.num_slots = num_users
        cfg.chunk_n_tokens = CHUNK_TOKENS
        if kind == "slot_params":
            cfg.max_sequence_length = SLOT_WINDOW
            cfg.chunk_size_bytes = SLOT_PAGE_BYTES
            cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
        else:
            cfg.max_sequence_length = max_seq_len
            cfg.chunk_size_bytes = kv_chunk_bytes(head_dim)
        return cfg

    table = disagg.KvChunkAddressTable({name: _cfg(kind) for name, kind, _ in specs})
    hosts = set()

    def _group(stage, members):
        idx = table.add_device_group(members)
        host = stage.get("host_name") or f"host-{stage['host_tag']:08x}"
        for fid in members:
            key = (int(fid.mesh_id), int(fid.chip_id)) if hasattr(fid, "chip_id") else id(fid)
            if key not in hosts:
                table.set_fabric_node_host(fid, host_name=host)
                hosts.add(key)
        return idx

    kv_chunk = kv_chunk_bytes(head_dim)
    chunks_per_seq = max_seq_len // CHUNK_TOKENS
    kvh_chip = num_kv_heads // TP
    kind_index = {"k": 0, "v": 1, "slot_params": 2}
    for config_id, (_, kind, head) in enumerate(specs):
        for stage in stage_layouts[kind_index[kind]]:
            count = int(stage["count"])
            if count == 0:
                continue
            base, nb, first, fnids = (
                int(stage["base_addr"]),
                int(stage["num_banks"]),
                int(stage["first_layer"]),
                stage["fnids"],
            )
            assert len(fnids) == 1 and len(fnids[0]) == TP, "one (1, 4) column: no sequence parallelism"
            if kind == "slot_params":
                # page (layer, slot) on every chip; chunk c of the 128-position window = chip c's copy
                for tp_col in range(TP):
                    g = _group(stage, [fnids[0][tp_col]])
                    for slot in range(num_users):
                        for layer in range(count):
                            page = (first + layer) * num_users + slot
                            loc = disagg.KvCacheLocation()
                            loc.noc_addr = ((page % nb) << 32) | (base + (page // nb) * SLOT_PAGE_BYTES)
                            loc.size_bytes = SLOT_PAGE_BYTES
                            loc.device_group_index = g
                            table.set(first + layer, tp_col * CHUNK_TOKENS, slot, loc, config_id)
                continue
            chip, local = divmod(head, kvh_chip)
            g = _group(stage, [fnids[0][chip]])
            for slot in range(num_users):
                for li in range(count):
                    layer = first + li
                    batch = (slot * num_layers + layer) * kvh_chip + local
                    for c in range(chunks_per_seq):
                        s = batch * chunks_per_seq + c
                        loc = disagg.KvCacheLocation()
                        loc.noc_addr = ((s % nb) << 32) | (base + (s // nb) * kv_chunk)
                        loc.size_bytes = kv_chunk
                        loc.device_group_index = g
                        table.set(layer, c * CHUNK_TOKENS, slot, loc, config_id)
    return table
