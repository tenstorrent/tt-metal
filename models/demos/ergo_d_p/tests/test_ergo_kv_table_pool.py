# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the Ergo migration table over a paged pool, against the pool tensor's own address layout.

``build_window_kv_chunk_table`` runs on a fake mesh and a recording table. Every position of every backing slot must
resolve, through its strided row, to the DRAM bank and offset where the pool tensor keeps that row: pool block
k * W + j for page j of backing slot k, batch (block * n_global + ordinal), 32-row chunks dealt round-robin over the
banks. Request slots' global rows must sit on the trash block, and the rings must be Window configs of the request
slots only (tt-d-gen's chunk table contract for paged pools).
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.ergo_d_p.tt import kv_migration
from models.demos.ergo_d_p.tt.kv_migration import WindowRings, build_window_kv_chunk_table
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import GptOssKVCache, build_layer_map

ROWS, COLS, BANKS = 4, 8, 8
CHUNK = 5120
WIDTH = 3
USERS = 2
BACKING = 2
WINDOW = 512
HEAD_DIM = 128
LAYER_TYPES = ["sliding_attention"] * 3 + ["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"]
TOKENS = 32
LOCAL_BLOCKS = CHUNK // ROWS // TOKENS


class _Tensor:
    def __init__(self, shape, address):
        self.shape, self.dtype, self.address = shape, ttnn.bfloat8_b, address

    def buffer_address(self):
        return self.address


class _Table:
    def __init__(self, configs, compressions):
        self.configs, self.rows = configs, {}

    def add_device_group(self, fabric_ids):
        return fabric_ids[0]

    def set_fabric_node_host(self, fid, host_name):
        pass

    def set_strided_row(self, layer, slot, chunk_bytes, bases, strides, groups, config_id):
        self.rows[config_id, layer, slot] = (bases, strides, groups)


@pytest.fixture
def table(monkeypatch):
    disagg = SimpleNamespace(
        KvChunkTensorType=SimpleNamespace(Kv="kv", Snapshot="snapshot", Window="window"),
        ChunkCompression=SimpleNamespace(STRIDED_ROWS="strided"),
        KvChunkAddressTableConfig=SimpleNamespace,
        KvChunkAddressTable=_Table,
    )
    monkeypatch.setattr(ttnn.experimental, "disaggregation", disagg, raising=False)
    monkeypatch.setattr(kv_migration.ttnn, "MeshCoordinate", lambda r, c: (r, c))
    monkeypatch.setattr(kv_migration, "get_num_dram_banks", lambda mesh: BANKS)
    monkeypatch.setattr(kv_migration, "_host_tag_int", lambda: 0)
    layer_map = build_layer_map(LAYER_TYPES)
    n_global = sum(not sliding for sliding, _, _ in layer_map)
    n_local = len(layer_map) - n_global
    pool_blocks = BACKING * WIDTH
    pool = (pool_blocks + 1) * n_global, 1, CHUNK // ROWS, HEAD_DIM
    kv = GptOssKVCache(
        k=_Tensor(pool, 1 << 20),
        v=_Tensor(pool, 1 << 24),
        num_users=USERS,
        num_layers=len(layer_map),
        max_seq_len=WIDTH * CHUNK,
        sp=ROWS,
        layer_map=layer_map,
        bounded_sliding=True,
        pool_blocks=pool_blocks,
        block_tokens=CHUNK,
        page_table=object(),
    )
    ring = (USERS, 1, n_local * WINDOW // ROWS, HEAD_DIM)
    rings = WindowRings(k=_Tensor(ring, 1 << 26), v=_Tensor(ring, 1 << 27), index=None, mask=None, window=WINDOW)
    mesh = SimpleNamespace(shape=(ROWS, COLS), get_fabric_node_id=lambda coord: coord)
    return build_window_kv_chunk_table(mesh, kv, rings, chunk_size=CHUNK), kv, n_global


def _pool_location(base, n_global, ordinal, block, chunk_in_chip):
    """Bank and address of a pool row's 32-row chunk: chunks of one chip dealt round-robin over the banks."""
    index = (block * n_global + ordinal) * LOCAL_BLOCKS + chunk_in_chip
    return ((index % BANKS) << 32) | (base + index // BANKS * 4352)


def _resolve(row, position):
    bases, strides, groups = row
    chunk = position // TOKENS
    residue, period = chunk % len(bases), chunk // len(bases)
    return bases[residue] + period * strides[residue], groups[residue]


def test_backing_slots_resolve_to_pool_blocks(table):
    tab, kv, n_global = table
    for config_id, (which, head) in enumerate((w, h) for w in ("k", "v") for h in range(COLS)):
        base = getattr(kv, which).buffer_address()
        for layer, (sliding, ordinal, _) in enumerate(kv.layer_map):
            if sliding:
                continue
            for k in range(BACKING):
                row = tab.rows[config_id, layer, USERS + k]
                for position in range(0, WIDTH * CHUNK, TOKENS):
                    page, in_block = divmod(position, CHUNK)
                    chip_row, chunk_in_chip = divmod(in_block // TOKENS, LOCAL_BLOCKS)
                    expected = _pool_location(base, n_global, ordinal, k * WIDTH + page, chunk_in_chip)
                    assert _resolve(row, position) == (expected, (chip_row, head)), (which, head, layer, k, position)


def test_request_slots_sit_on_the_trash_block(table):
    tab, kv, n_global = table
    base = kv.k.buffer_address()
    layer, (_, ordinal, _) = next((i, m) for i, m in enumerate(kv.layer_map) if not m[0])
    for slot in range(USERS):
        row = tab.rows[0, layer, slot]
        for position in (0, CHUNK + 33 * TOKENS, 2 * CHUNK + 159 * TOKENS):
            chunk_in_chip = (position % CHUNK) // TOKENS % LOCAL_BLOCKS
            assert _resolve(row, position)[0] == _pool_location(base, n_global, ordinal, kv.pool_blocks, chunk_in_chip)


def test_configs_follow_the_paged_contract(table):
    tab, kv, _ = table
    configs = [tab.configs[name] for name in sorted(tab.configs)]
    for config in configs[: 2 * COLS]:
        assert (config.tensor_type, config.page_tokens) == ("kv", CHUNK)
        assert (config.num_slots, config.max_sequence_length) == (USERS + BACKING, WIDTH * CHUNK)
    for config in configs[2 * COLS :]:
        assert (config.tensor_type, config.num_slots, config.max_sequence_length) == ("window", USERS, WINDOW)
    assert not any(slot >= USERS for (config_id, _, slot) in tab.rows if config_id >= 2 * COLS)
    n_rows_per_global_config = len([1 for m in kv.layer_map if not m[0]]) * (USERS + BACKING)
    assert sum(1 for (config_id, _, _) in tab.rows if config_id == 0) == n_rows_per_global_config
