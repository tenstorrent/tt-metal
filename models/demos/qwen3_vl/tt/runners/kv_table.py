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

Config 16 is the per-slot record decode reads (word 0 the int32 M-RoPE position offset decode applies after the
prompt, word 1 the fp32 presence penalty, unused by the Qwen3-VL ring). One page per (layer, slot) on each chip,
window 128 = one 32-position chunk per chip (tt-blaze ``blaze.models.qwen35_9b.slot_params``). It stays in the table
because the KV manager pairs this table with decode's by config name and id, and decode's has it. A text prompt's
offset is 0, so the record is the zeros it is allocated with and the runtime never writes it.

Model-specific because no shared builder covers it: the common runner helpers (``migration.KvCacheStage``,
``serialize_prebuilt_kv_chunk_table``, ``validate_stage_layout_contiguous``, ``get_num_dram_banks``,
``kv_bank_alignment``) are used below; the per-head walk with 2 KV heads per chip and the Snapshot slot record are
this model's (MiniMax-M3's builder maps one head per TP column, Llama's has no slot record).
"""

from __future__ import annotations

from dataclasses import dataclass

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
    from models.demos.common.prefill.runners.migration import get_num_dram_banks

    banks = get_num_dram_banks(mesh_device)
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


def migration_stages(caches: Qwen3VLKvCaches):
    """One ``KvCacheStage`` per kind (k, v, slot_params), all on the model's layer axis."""
    from models.demos.common.prefill.runners.migration import KvCacheStage

    return [
        KvCacheStage(int(caches.k.buffer_address()), 0, caches.num_layers),
        KvCacheStage(int(caches.v.buffer_address()), 0, caches.num_layers),
        KvCacheStage(int(caches.slot_params.buffer_address()), 0, caches.num_layers),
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
    """The KV chunk address table. ``stage_layouts``: one gathered layout per kind (k, v, slot_params), as the runner's
    ``setup_kv_chunk_table`` passes them. ``disagg`` defaults to ``ttnn.experimental.disaggregation`` (tests pass a
    recorder)."""
    if disagg is None:
        import ttnn

        disagg = ttnn.experimental.disaggregation
    from models.demos.common.prefill.runners.migration import validate_stage_layout_contiguous

    assert len(stage_layouts) == 3, "one layout per kind: k, v, slot_params"
    for layout in stage_layouts:
        assert validate_stage_layout_contiguous(layout) == num_layers, (num_layers, layout)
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


def read_slot_kv_and_check_pcc(
    table,
    device_map: dict,
    slot_id: int,
    real_len: int,
    trace_dir,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = 128,
) -> dict:
    """The producer's read-back (``ADDING_A_PREFILL_MODEL.md`` section 4): every layer's K / V heads of positions
    ``[0, real_len)`` of ``slot_id`` through the table (configs ``00..07`` K, ``08..15`` V), each 32-token chunk read from
    the chip ``device_map`` ({(mesh_id, chip_id): unique id}) gives for its device group, decoded from bf8 tiles and
    compared with the golden trace ``trace_dir/kv_cache/layer_<i>.safetensors`` (``key_cache_layer_<i>`` /
    ``value_cache_layer_<i>`` ``[1, num_kv_heads, >= real_len, head_dim]``; K in HF rotate-half order unless
    ``metadata.json`` says the meta frame) -> {"k": min PCC, "v": min PCC} over layers and heads."""
    import math
    from pathlib import Path

    import torch
    from loguru import logger
    from safetensors import safe_open

    from models.demos.common.prefill.runners.prefill_producer import _decode_bfp8_chunk, _read_kv_slice
    from models.demos.common.prefill.runners.trace_utils import golden_key_frame
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    num_layers = table.config(0).num_layers
    half = head_dim // 2
    hf_to_meta = torch.tensor([half * (i % 2) + i // 2 for i in range(head_dim)], dtype=torch.long)
    hf_keys = golden_key_frame(trace_dir) == "hf"
    end = math.ceil(real_len / CHUNK_TOKENS) * CHUNK_TOKENS

    def read(config_id, layer):
        return _read_kv_slice(table, device_map, config_id, layer, slot_id, end, head_dim, _decode_bfp8_chunk)[
            :real_len
        ]

    mins = {"k": 1.0, "v": 1.0}
    for layer in range(num_layers):
        with safe_open(str(Path(trace_dir) / "kv_cache" / f"layer_{layer}.safetensors"), framework="pt") as h:
            gk = h.get_slice(f"key_cache_layer_{layer}")[:, :, :real_len, :].float()[0]
            gv = h.get_slice(f"value_cache_layer_{layer}")[:, :, :real_len, :].float()[0]
        if hf_keys:
            gk = gk[..., hf_to_meta]  # the cache holds K in the meta interleaved order
        line = []
        for kind, gold, first_config in (("k", gk, 0), ("v", gv, num_kv_heads)):
            dev = torch.stack([read(first_config + head, layer) for head in range(num_kv_heads)])
            pcc = float(comp_pcc(gold, dev, 0.0)[1])
            mins[kind] = min(mins[kind], pcc)
            line.append(f"{kind.upper()}={pcc:.5f}")
        logger.info(f"  layer {layer:>2}: " + " ".join(line))
    logger.info(
        f"[producer] slot {slot_id} Qwen3-VL KV PCC over [0, {real_len}) across {num_layers} layers -> "
        f"K={mins['k']:.5f} V={mins['v']:.5f}"
    )
    return mins
