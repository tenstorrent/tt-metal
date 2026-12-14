# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: prefill's side of the KV migration contract (tt/runners/kv_chunk_table.py). No device.

The migration spec is owned by Decode; this pins what prefill exports: config ids ("00" latent, "01" index_k), entry
sizes (latent 32-row shards of 256 B fp8 / 512 B bf16 rows; index_k bfp8 tiles), and the block-cyclic walk the table
encodes (chunk_locations), which test_m4_kv_chunk_table checks against live caches on silicon.
"""

from __future__ import annotations

import ttnn
from models.demos.minimax_m4.tt.runners import kv_chunk_table as kt


def test_config_ids_and_env(monkeypatch, expect_error):
    assert kt.CONFIGS == ("latent", "index_k")
    assert [kt.config_name(i) for i in range(2)] == ["00", "01"]
    monkeypatch.delenv("PREFILL_M4_MIGRATE_INDEX_K", raising=False)
    assert kt.migrate_index_k() is True
    monkeypatch.setenv("PREFILL_M4_MIGRATE_INDEX_K", "0")
    assert kt.migrate_index_k() is False
    monkeypatch.setenv("PREFILL_M4_MIGRATE_INDEX_K", "yes")
    with expect_error(ValueError, ""):
        kt.migrate_index_k()


def test_entry_sizes():
    assert kt.latent_chunk_bytes(ttnn.fp8_e4m3) == 32 * 256
    assert kt.latent_chunk_bytes(ttnn.bfloat16) == 32 * 512
    assert kt.index_k_chunk_bytes(ttnn.bfloat8_b) == 4 * 1088
    assert kt.ROWS_PER_BANK_CHUNK // kt.LATENT_ENTRY_TOKENS == 2


def test_chunk_locations_walk(expect_error):
    """One chip (sp_row 3 of 8), 2 users x 2 layers, chunk 5120, max_seq 10240: positions are this chip's rows of
    each chunk; banks round-robin; offsets advance once per full bank sweep; layer ids are global."""
    kw = dict(
        base_addr=1000,
        num_banks=8,
        num_users=2,
        stage_count=2,
        first_layer=20,
        sp_row=3,
        sp=8,
        chunk_size=5120,
        max_seq_len=10240,
        tokens_per_bank_chunk=32,
        chunk_bytes=8192,
    )
    locs = list(kt.chunk_locations(**kw))
    per_chunk = (5120 // 8) // 32
    assert len(locs) == 2 * 2 * 2 * per_chunk
    layers = sorted({l for l, *_ in locs})
    assert layers == [20, 21]
    first = [p for l, s, p, b, o in locs if (l, s) == (20, 0)]
    assert first[0] == 3 * 640 and first[per_chunk] == 5120 + 3 * 640
    assert all(b == i % 8 for i, (_, _, _, b, _) in enumerate(locs))
    offs = [o for *_, o in locs]
    assert offs[:8] == [1000] * 8 and offs[8] == 1000 + 8192
    with expect_error(AssertionError, ""):
        list(kt.chunk_locations(**{**kw, "chunk_size": 5000}))
