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

    "02" pool_state (PREFILL_M4_MIGRATE_POOL_STATE=1; "ALIAS 02", t4 decision 12-16): the open 4-token index
                 group's raw keys (x @ Wkey, fp32 -> BF16, no norm / RoPE) for a hand-off of n tokens (n = len - 1):
                 rows 0..k-1 = positions 4*(n//4) .. n-1 (k = n % 4), rows >= k zero; row 3 (never used by decode)
                 carries decode's stamp. One 1 KiB window per (layer, slot) in decode's byte order
                 [shard 0-3][face 0-1][row 0-3][16 ch] BF16. A plain Kv config of 128-token chunks over
                 [0, max_seq_len) (store-compatible at store_blob_tokens 128): EVERY chunk of a (layer, slot) points
                 at that one window on SP chip 0. Decode's destination is position-keyed and it reads only chunk
                 (len - 1) // 128, which only the request's final migrate writes, after the final chunk's in-layer
                 window write (order-safe by construction; the engine holds the slot until the burst completes).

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
POOL_STATE_CHUNK_TOKENS = 128  # config "02": token-paged like index_k; every chunk aliases the (layer, slot) window
POOL_WINDOW_ROWS, POOL_WINDOW_WIDTH = 4, 128  # one index group (pool 4) x idx_dim
POOL_WINDOW_BYTES = POOL_WINDOW_ROWS * POOL_WINDOW_WIDTH * 2  # BF16: 1 KiB, one ROW_MAJOR page per (layer, slot)


def migrate_pool_state() -> bool:
    """PREFILL_M4_MIGRATE_POOL_STATE (default 0): export config "02" pool_state (the open index group). Must match
    decode's M4_KV_POOL_STATE roster and be identical on every rank (rank binding global_env)."""
    v = os.environ.get("PREFILL_M4_MIGRATE_POOL_STATE", "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"PREFILL_M4_MIGRATE_POOL_STATE must be 0 or 1, got {v!r}")
    return v == "1"


def open_group(n_tokens: int) -> tuple[int, int]:
    """(first position 4g, k) of the open index group after n_tokens: rows 0..k-1 = positions 4g .. n_tokens - 1."""
    assert n_tokens >= 0
    return n_tokens - n_tokens % POOL_WINDOW_ROWS, n_tokens % POOL_WINDOW_ROWS


def pack_pool_window(raw):
    """[k, 128] raw index keys (fp32, k < 4) -> the 1 KiB window as 512 BF16 in decode's byte order: the 4 (4, 32)
    shard tiles back to back, each [face 0-1][row 0-3][16 ch]; element (row r, channel c) sits at
    ((c // 32 * 2 + c % 32 // 16) * 4 + r) * 16 + c % 16. fp32 -> BF16 is round-to-nearest-even (torch). Rows >= k
    are zero."""
    import torch

    k = raw.shape[0]
    assert 0 <= k < POOL_WINDOW_ROWS and (k == 0 or raw.shape[1] == POOL_WINDOW_WIDTH), f"raw {tuple(raw.shape)}"
    w = torch.zeros(POOL_WINDOW_ROWS, POOL_WINDOW_WIDTH, dtype=torch.bfloat16)
    w[:k] = raw.to(torch.float32).to(torch.bfloat16)
    return w.view(POOL_WINDOW_ROWS, 4, 2, 16).permute(1, 2, 0, 3).reshape(-1)


STAMP_MAGIC = b"M4PS"


def stamp_row(P: int, layer: int, token_ids=None, version: int | None = None):
    """Row 3 of the window ([128] bf16): decode's stamp (reports/1m/pool_state/stamp.py). Every stamp word is
    0x3F00 | byte. ch0-3 'M4PS', ch4 version, ch5 k = P % 4, ch6-9 P (uint32 LE), ch10-11 model layer id (uint16 LE),
    ch12-27 the token ids of positions P-k..P (uint32 LE each; unused / unknown slots byte 0), ch28-127 zero.
    token_ids None (prefill ranks never see host token ids in serving): every id slot unused, version 2."""
    import struct

    import torch

    k = P % 4
    if token_ids is not None and len(list(token_ids)) != k + 1:
        raise ValueError(f"need the {k + 1} token ids of positions {P - k}..{P}")
    ver = version if version is not None else (1 if token_ids is not None else 2)
    payload = STAMP_MAGIC + bytes([ver, k]) + struct.pack("<IH", P, layer)
    ids = list(token_ids) if token_ids is not None else []
    payload += b"".join(struct.pack("<I", t) for t in ids) + bytes(4 * (4 - len(ids)))
    words = torch.zeros(128, dtype=torch.int32)
    words[:28] = torch.tensor([0x3F00 | b for b in payload], dtype=torch.int32)
    return words.to(torch.int16).view(torch.bfloat16)


def stamp_window(P: int, layer: int, token_ids=None, version: int | None = None):
    """The 1 KiB window with only row 3 (the stamp) set, in decode's byte order ([512] bf16): added on device to the
    data window, whose row 3 is always zero (k <= 3), so the sum is exact."""
    import torch

    w = torch.zeros(POOL_WINDOW_ROWS, POOL_WINDOW_WIDTH, dtype=torch.bfloat16)
    w[3] = stamp_row(P, layer, token_ids, version)
    return w.view(POOL_WINDOW_ROWS, 4, 2, 16).permute(1, 2, 0, 3).reshape(-1)


def unpack_pool_window(flat):
    """Inverse of pack_pool_window: 512 BF16 -> [4, 128]."""
    return flat.reshape(4, 2, POOL_WINDOW_ROWS, 16).permute(2, 0, 1, 3).reshape(POOL_WINDOW_ROWS, POOL_WINDOW_WIDTH)


def pool_window_locations(*, base_addr, num_banks, num_users, stage_count, first_layer, page_bytes=POOL_WINDOW_BYTES):
    """Yield (global_layer, slot, bank, byte_offset) of each (layer, slot) window in an interleaved DRAM buffer of
    one page per (layer, slot), LAYER-major: page i = local_layer * num_users + slot (so a layer's slots are one
    contiguous row range the layer rewrites in place), on bank i % num_banks at base + i // num_banks pages."""
    for local_layer in range(stage_count):
        for slot in range(num_users):
            fold = local_layer * num_users + slot
            yield first_layer + local_layer, slot, fold % num_banks, base_addr + (fold // num_banks) * page_bytes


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
                                       stage_layouts=None, include_index_k: bool = True,
                                       include_pool_state: bool = False) -> str:
    """Build the M4 table ("00" latent, plus "01" index_k when include_index_k, plus "02" pool_state (Kv, 128-token
    chunks aliasing one window per (layer, slot)) when include_pool_state) and export it to ``path``. ``stage_layouts``: one gathered layout per
    ``kv_migration_stages`` entry (latent[, index_k][, pool_window]); None = this rank's mesh alone."""
    seq = kv_cache.max_seq_len
    users = kv_cache.num_users
    pool = pool_ratio
    assert seq % chunk_size == 0, f"max_seq_len {seq} must be a multiple of chunk_size {chunk_size}"
    caches = [("latent", kv_cache.latent)] + ([("index_k", kv_cache.keys)] if include_index_k else [])
    if include_pool_state:
        if not include_index_k:
            raise ValueError("pool_state config 02 comes after 00 latent and 01 index_k: enable index_k too")
        pw = getattr(kv_cache, "pool_window", None)
        if pw is None:
            raise ValueError("include_pool_state needs kv_cache.pool_window (allocate_m4_caches(pool_window=True))")
        if pw.dtype != ttnn.bfloat16 or pw.layout != ttnn.ROW_MAJOR_LAYOUT or pw.shape[-1] * 2 != POOL_WINDOW_BYTES:
            raise ValueError(f"pool_window must be ROW_MAJOR bf16 rows of {POOL_WINDOW_BYTES} B, got {pw}")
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
            for _, t in caches + ([("pool_window", kv_cache.pool_window)] if include_pool_state else [])
        ]

    from models.demos.common.prefill.runners.migration import validate_stage_layout_contiguous

    n_layouts = len(specs) + int(include_pool_state)
    assert len(stage_layouts) == n_layouts, f"expected {n_layouts} gathered layouts, got {len(stage_layouts)}"
    total = validate_stage_layout_contiguous(stage_layouts[0])
    if len(specs) > 1 and (validate_stage_layout_contiguous(stage_layouts[1]) != total or any(
            (a["first_layer"], a["count"]) != (b["first_layer"], b["count"])
            for a, b in zip(stage_layouts[0], stage_layouts[1]))):
        raise RuntimeError("latent and index_k layouts must cover the same per-stage layer ranges")
    if include_pool_state and (validate_stage_layout_contiguous(stage_layouts[-1]) != total or any(
            (a["first_layer"], a["count"]) != (b["first_layer"], b["count"])
            for a, b in zip(stage_layouts[0], stage_layouts[-1]))):
        raise RuntimeError("latent and pool_window layouts must cover the same per-stage layer ranges")

    table = ttnn.experimental.disaggregation.KvChunkAddressTable({
        **{config_name(i): _make_config(total, seq, users, tok // k, nbytes // k)
           for i, (_, tok, nbytes, k) in enumerate(specs)},
        **({config_name(len(specs)): _make_config(total, seq, users, POOL_STATE_CHUNK_TOKENS, POOL_WINDOW_BYTES)}
           if include_pool_state else {})})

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

    if include_pool_state:  # every 128-token chunk of a (layer, slot) reads that slot's one window on SP chip 0
        for stage in stage_layouts[-1]:
            fid = stage["fnids"][0][0]
            group = table.add_device_group([fid])
            key = (int(fid.mesh_id), int(fid.chip_id))
            if key not in hosts:
                table.set_fabric_node_host(fid, host_name=stage.get("host_name") or f"host-{stage['host_tag']:08x}")
                hosts.add(key)
            for layer, slot, bank, addr in pool_window_locations(
                    base_addr=stage["base_addr"], num_banks=stage["num_banks"], num_users=users,
                    stage_count=stage["count"], first_layer=stage["first_layer"]):
                for pos in range(0, seq, POOL_STATE_CHUNK_TOKENS):
                    loc = ttnn.experimental.disaggregation.KvCacheLocation()
                    loc.noc_addr = (bank << 32) | addr
                    loc.size_bytes = POOL_WINDOW_BYTES
                    loc.device_group_index = group
                    table.set(layer, pos, slot, loc, len(specs))

    ttnn.experimental.disaggregation.export_to_protobuf_file(table, path)
    k01 = f", 01 index_k {specs[1][1]} tok/{specs[1][2]} B" if len(specs) > 1 else ", index_k NOT exported"
    if include_pool_state:
        k01 += f", 02 pool_state {POOL_STATE_CHUNK_TOKENS} tok/{POOL_WINDOW_BYTES} B (all chunks alias one window)"
    logger.info(f"[migration] M4 KV chunk table -> {path} (configs 00 latent {specs[0][1] // specs[0][3]} tok/"
                f"{specs[0][2] // specs[0][3]} B{k01}; stages={len(stage_layouts[0])}, layers={total}, "
                f"entries={table.total_entries()})")
    return path
