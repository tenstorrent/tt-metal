# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""KV chunk address table for the MiniMax-M4 prefill caches (the P/D byte contract, reports/03_runner_plan.md).

Two configs, named by position like the M3 / blaze decode tables (the KV manager pairs tables by name and id):

    "00" latent  [V192 | rope64 interleaved pairs], ROW_MAJOR fp8_e4m3 (or bf16), 256 wide.
                 One entry = 16 tokens = half of a 32-row bank shard: 16 * 256 * 1 B = 4096 B (8192 B bf16). A
                 chip's 32-row shard is 32 consecutive tokens stored contiguously on one bank, so its two entries
                 are (pos, addr) and (pos + 16, addr + 4096). 16 tokens is decode's stripe / page / indexer block
                 (M4_BLOCK_TOKENS), and the KVM pairs equal-sized chunks (COORD 12:50Z, P11).
    "01" index_k pooled 4:1 index keys in rotary_permutation(128, 64) order, bfp8 TILE, 128 wide.
                 One chunk = one 32-row tile row = 32 pooled keys = 128 tokens; 4 tiles * 1088 B = 4352 B.

Both configs address positions in TOKENS (index_k with chunk_n_tokens = 128), so one (layer, slot, position) means
the same token span on both sides whatever their pooling granularity.

The stage is an (SP, 1) ring: every chip holds a distinct block-cyclic slice, so each SP row is a single-member
device group. Per chip and per cache, the bank-aligned ND shard places [1, 1, 32, W] blocks round-robin over the
DRAM banks, slot-major over the fold slot = user * num_layers + local_layer; chip r's rows of chunk n are tokens
n*C + r*cl + [0, cl) (cl = C / sp), i.e. cl/32 latent chunks and cl/128 index_k chunks. This replays that walk the
way M3's / DeepSeek's block-cyclic builders do. Every M4 layer writes index keys, so every layer is published.
"""

from __future__ import annotations

import os
import socket

from loguru import logger

import ttnn

BH_NUM_DRAM_BANKS = 8
ROWS_PER_BANK_CHUNK = 32  # [1, 1, 32, W] ND-shard block (init_kvpe_cache bank_aligned=True)
_TILE_BYTES = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}
_RM_BYTES = {ttnn.fp8_e4m3: 1, ttnn.bfloat16: 2}

CONFIGS = ("latent", "index_k")  # id order = migration contract


def migrate_index_k() -> bool:
    """PREFILL_M4_MIGRATE_INDEX_K (default 1): export config "01" index_k next to "00" latent. 0 = latent only (the
    pre-restripe interim roster). Must be identical on every rank (set it in the rank binding's global_env)."""
    v = os.environ.get("PREFILL_M4_MIGRATE_INDEX_K", "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"PREFILL_M4_MIGRATE_INDEX_K must be 0 or 1, got {v!r}")
    return v == "1"
LATENT_ENTRY_TOKENS = 16  # entries per 32-row latent shard: ROWS_PER_BANK_CHUNK // LATENT_ENTRY_TOKENS


def latent_chunk_bytes(dtype, width: int = 256) -> int:
    return ROWS_PER_BANK_CHUNK * width * _RM_BYTES[dtype]


def index_k_chunk_bytes(dtype, width: int = 128) -> int:
    assert width % 32 == 0
    return (width // 32) * _TILE_BYTES[dtype]


def config_name(i: int) -> str:
    return f"{i:02d}"


def _make_config(num_layers, max_seq_len, num_users, chunk_n_tokens, chunk_size_bytes):
    c = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
    c.num_layers = num_layers
    c.max_sequence_length = max_seq_len
    c.num_slots = num_users
    c.chunk_n_tokens = chunk_n_tokens
    c.chunk_size_bytes = chunk_size_bytes
    return c


def chunk_locations(*, base_addr, num_banks, num_users, stage_count, first_layer, sp_row, sp, chunk_size,
                    max_seq_len, tokens_per_bank_chunk, chunk_bytes):
    """Yield (global_layer, slot, token_position, bank, byte_offset) for one chip / one cache, in walk order.
    Pure python so the walk can be unit-checked against a device read-back."""
    cl = chunk_size // sp
    assert cl % tokens_per_bank_chunk == 0, f"chunk_local {cl} not a multiple of {tokens_per_bank_chunk}"
    bank, off = 0, 0
    for slot in range(num_users):
        for local_layer in range(stage_count):
            for n in range(max_seq_len // chunk_size):
                t0 = n * chunk_size + sp_row * cl
                for pos in range(t0, t0 + cl, tokens_per_bank_chunk):
                    yield first_layer + local_layer, slot, pos, bank, base_addr + off
                    bank = (bank + 1) % num_banks
                    if bank == 0:
                        off += chunk_bytes


def build_and_serialize_kv_chunk_table(*, mesh_device, kv_cache, num_layers, sp, chunk_size, pool_ratio, path,
                                       stage_layouts=None, include_index_k: bool = True) -> str:
    """Build the M4 table ("00" latent, plus "01" index_k when include_index_k) and export it to ``path``.
    ``stage_layouts``: one gathered layout per ``kv_migration_stages`` entry (latent[, index_k]); None = this rank's
    mesh alone."""
    seq = kv_cache.max_seq_len
    users = kv_cache.num_users
    pool = pool_ratio
    assert seq % chunk_size == 0, f"max_seq_len {seq} must be a multiple of chunk_size {chunk_size}"
    caches = [("latent", kv_cache.latent)] + ([("index_k", kv_cache.keys)] if include_index_k else [])
    for name, t in caches:
        assert t.shape[0] == users * kv_cache.num_layers, f"{name} batch dim {t.shape[0]} != users * layers"
    if include_index_k and kv_cache.keys.dtype != ttnn.bfloat8_b:
        raise ValueError(f"index_k must be bfloat8_b for migration, got {kv_cache.keys.dtype}")

    # (label, tokens per bank shard, bytes per bank shard, table entries per shard)
    specs = [
        ("latent", ROWS_PER_BANK_CHUNK, latent_chunk_bytes(kv_cache.latent.dtype, kv_cache.latent.shape[-1]),
         ROWS_PER_BANK_CHUNK // LATENT_ENTRY_TOKENS),
        ("index_k", ROWS_PER_BANK_CHUNK * pool, index_k_chunk_bytes(kv_cache.keys.dtype, kv_cache.keys.shape[-1]), 1),
    ][: len(caches)]

    if stage_layouts is None:
        fnids = [[mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, 0))] for r in range(sp)]
        stage_layouts = [
            [{"first_layer": 0, "count": num_layers, "base_addr": int(t.buffer_address()),
              "num_banks": BH_NUM_DRAM_BANKS, "host_name": socket.gethostname(), "fnids": fnids}]
            for _, t in caches
        ]

    from models.demos.common.prefill.runners.migration import validate_stage_layout_contiguous

    assert len(stage_layouts) == len(specs), f"expected {len(specs)} gathered layouts, got {len(stage_layouts)}"
    total = validate_stage_layout_contiguous(stage_layouts[0])
    if len(specs) > 1 and (validate_stage_layout_contiguous(stage_layouts[1]) != total or any(
            (a["first_layer"], a["count"]) != (b["first_layer"], b["count"])
            for a, b in zip(stage_layouts[0], stage_layouts[1]))):
        raise RuntimeError("latent and index_k layouts must cover the same per-stage layer ranges")

    table = ttnn.experimental.disaggregation.KvChunkAddressTable({
        config_name(i): _make_config(total, seq, users, tok // k, nbytes // k) for i, (_, tok, nbytes, k) in enumerate(specs)})

    hosts = set()
    for cid, (label, tok, nbytes, k) in enumerate(specs):
        etok, ebytes = tok // k, nbytes // k
        for stage in stage_layouts[cid]:
            host_name = stage.get("host_name") or f"host-{stage['host_tag']:08x}"
            for row in range(sp):
                fid = stage["fnids"][row][0]
                group = table.add_device_group([fid])
                key = (int(fid.mesh_id), int(fid.chip_id))
                if key not in hosts:
                    table.set_fabric_node_host(fid, host_name=host_name)
                    hosts.add(key)
                for layer, slot, pos, bank, addr in chunk_locations(
                        base_addr=stage["base_addr"], num_banks=stage["num_banks"], num_users=users,
                        stage_count=stage["count"], first_layer=stage["first_layer"], sp_row=row, sp=sp,
                        chunk_size=chunk_size, max_seq_len=seq, tokens_per_bank_chunk=tok, chunk_bytes=nbytes):
                    for e in range(k):  # a shard's rows are its tokens in order: entry e = rows [e*etok, +etok)
                        loc = ttnn.experimental.disaggregation.KvCacheLocation()
                        loc.noc_addr = (bank << 32) | (addr + e * ebytes)
                        loc.size_bytes = ebytes
                        loc.device_group_index = group
                        table.set(layer, pos + e * etok, slot, loc, cid)

    ttnn.experimental.disaggregation.export_to_protobuf_file(table, path)
    k01 = f", 01 index_k {specs[1][1]} tok/{specs[1][2]} B" if len(specs) > 1 else ", index_k NOT exported"
    logger.info(f"[migration] M4 KV chunk table -> {path} (configs 00 latent {specs[0][1] // specs[0][3]} tok/"
                f"{specs[0][2] // specs[0][3]} B{k01}; stages={len(stage_layouts[0])}, layers={total}, "
                f"entries={table.total_entries()})")
    return path
