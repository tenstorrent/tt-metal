# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: prefill's side of the open index-group hand-off (config "02" pool_state, "ALIAS 02"; decode's
reports/1m/pool_state). No device.

Pins: the 1 KiB window byte order [shard 0-3][face 0-1][row 0-3][16 ch] BF16 (RNE from fp32, rows >= k zero) against
decode's test vectors (pool_state_ref/pool_state_vectors.pt = reports/1m/pool_state/vectors.pt, from its
pool_state_cache_rows), the open group of an n-token hand-off, the interleaved page walk, and the table: 00/01
unchanged, 02 appended as a plain Kv config of 128-token 1024 B chunks, every chunk of a (layer, slot) at the same
address on SP chip 0.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.minimax_m4.tt.runners import kv_chunk_table as kt


def test_env(monkeypatch, expect_error):
    monkeypatch.delenv("PREFILL_M4_MIGRATE_POOL_STATE", raising=False)
    assert kt.migrate_pool_state() is False
    monkeypatch.setenv("PREFILL_M4_MIGRATE_POOL_STATE", "1")
    assert kt.migrate_pool_state() is True
    monkeypatch.setenv("PREFILL_M4_MIGRATE_POOL_STATE", "on")
    with expect_error(ValueError, ""):
        kt.migrate_pool_state()


@pytest.mark.parametrize("n, first, k", [(0, 0, 0), (1, 0, 1), (4, 4, 0), (5951, 5948, 3), (5952, 5952, 0), (6, 4, 2)])
def test_open_group(n, first, k):
    assert kt.open_group(n) == (first, k)


def test_window_byte_order():
    """Element (r, c) lands at ((c//32*2 + c%32//16)*4 + r)*16 + c%16; 512 BF16 = 1 KiB; inverse round-trips."""
    raw = torch.randn(3, 128, generator=torch.Generator().manual_seed(4))
    # 384 distinct values exact in BF16 (3 mantissa bits x 48 exponents), so a misplaced element cannot hide
    code = torch.tensor([[2.0 ** (i // 8 - 24) * (1 + i % 8 / 8) for i in range(r * 128, r * 128 + 128)]
                         for r in range(3)], dtype=torch.float32)
    assert torch.equal(code.to(torch.bfloat16).float(), code) and code.unique().numel() == 384
    flat = kt.pack_pool_window(code)
    assert flat.dtype == torch.bfloat16 and flat.numel() * 2 == kt.POOL_WINDOW_BYTES == 1024
    bf = code.to(torch.bfloat16)
    for r in range(4):
        for c in range(128):
            want = bf[r, c] if r < 3 else torch.tensor(0, dtype=torch.bfloat16)
            assert flat[((c // 32 * 2 + c % 32 // 16) * 4 + r) * 16 + c % 16] == want, (r, c)
    back = kt.unpack_pool_window(flat)
    assert torch.equal(back[:3], bf) and not back[3].any()
    assert torch.equal(kt.unpack_pool_window(kt.pack_pool_window(raw)).float()[:3], raw.to(torch.bfloat16).float())


def test_decode_vectors():
    """Decode's vectors (pool_state_cache_rows): window [4,128] bf16 with rows >= k zero -> the 1024-byte chunk."""
    from pathlib import Path

    vec = torch.load(Path(__file__).parent / "pool_state_ref/pool_state_vectors.pt")
    assert sorted(vec) == [0, 1, 2, 3]
    for k, v in vec.items():
        win = v["window"]
        assert not win[k:].any()
        got = kt.pack_pool_window(win[:k].float()).contiguous().view(torch.uint8)
        assert torch.equal(got, v["chunk"]), f"k={k}"


def test_window_rne_and_zero_rows():
    x = torch.tensor([1.0 + 2**-8, 1.0 + 3 * 2**-8, -(1.0 + 2**-8)], dtype=torch.float32)  # ties: to even
    raw = torch.zeros(2, 128)
    raw[0, :3] = x
    w = kt.unpack_pool_window(kt.pack_pool_window(raw))
    assert w[0, :3].tolist() == [1.0, 1.0 + 2**-6, -1.0]
    assert not w[1:].any()
    assert not kt.pack_pool_window(torch.zeros(0, 128)).any()  # k = 0: all zeros
    with pytest.raises(AssertionError):
        kt.pack_pool_window(torch.zeros(4, 128))  # a full group is closed, never handed off open


def test_window_walk():
    got = list(kt.pool_window_locations(base_addr=4096, num_banks=8, num_users=3, stage_count=5, first_layer=20))
    assert len(got) == 15
    for i, (layer, slot, bank, addr) in enumerate(got):  # layer-major: page i = local_layer * users + slot
        assert (layer, slot) == (20 + i // 3, i % 3) and bank == i % 8 and addr == 4096 + (i // 8) * 1024


def _caches(users, layers, seq, pool=True):
    t = lambda shape, dtype, layout: SimpleNamespace(shape=shape, dtype=dtype, layout=layout)  # noqa: E731
    return SimpleNamespace(
        latent=t((users * layers, 1, seq // 8, 256), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT),
        keys=t((users * layers, 1, seq // 32, 128), ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
        pool_window=t((users * layers, 1, 1, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) if pool else None,
        max_seq_len=seq,
        num_users=users,
        num_layers=layers,
    )


def _layouts(stages, base, sp=8):
    return [
        {"first_layer": f, "count": n, "base_addr": base, "num_banks": 8, "host_name": f"h{rank}",
         "fnids": [[ttnn.FabricNodeId(ttnn.MeshId(rank), r)] for r in range(sp)]}
        for rank, (f, n) in enumerate(stages)
    ]


def _build(tmp_path, name, pool):
    users, seq, stages = 2, 10240, [(0, 3), (3, 2)]
    kw = dict(mesh_device=None, kv_cache=_caches(users, 3, seq, pool), num_layers=3, sp=8, chunk_size=5120,
              pool_ratio=4, path=str(tmp_path / f"{name}.pb"))
    lay = [_layouts(stages, 1 << 20), _layouts(stages, 2 << 20)] + ([_layouts(stages, 3 << 20)] if pool else [])
    kt.build_and_serialize_kv_chunk_table(stage_layouts=lay, include_index_k=True, include_pool_state=pool, **kw)
    return ttnn.experimental.disaggregation.import_from_protobuf_file(kw["path"]), users, seq


def _rows(table, cid, layers, users, seq):
    out = {}
    for layer in range(layers):
        for slot in range(users):
            out[(layer, slot)] = [
                (loc.noc_addr, loc.size_bytes,
                 tuple(repr(f) for f in table.get_device_group(loc.device_group_index).fabric_node_ids))
                for loc in table.lookup_range(layer, 0, seq, slot, cid) if loc.size_bytes
            ]
    return out


def test_table_appends_pool_state_alias(tmp_path):
    """02 = plain Kv, 128-token chunks over [0, max_seq), 1024 B each; every chunk of a (layer, slot) is the SAME
    window (layer-major page on SP chip 0 of the owning stage); 00/01 identical to a table without 02."""
    t, users, seq = _build(tmp_path, "pool", True)
    ref, _, _ = _build(tmp_path, "ref", False)
    assert [t.config_name(i) for i in range(t.num_configs())] == ["00", "01", "02"]
    for cid in (0, 1):
        assert _rows(t, cid, 5, users, seq) == _rows(ref, cid, 5, users, seq)
    kind = ttnn.experimental.disaggregation.KvChunkTensorType
    assert [t.config(i).tensor_type for i in range(3)] == [kind.Kv] * 3
    c = t.config(2)
    assert (c.num_layers, c.max_sequence_length, c.num_slots, c.chunk_n_tokens, c.chunk_size_bytes) == (
        5, seq, users, 128, 1024)
    seen = set()
    for (layer, slot), locs in _rows(t, 2, 5, users, seq).items():
        assert len(locs) == seq // 128 and len(set(locs)) == 1, (layer, slot, len(locs))  # all chunks alias
        addr, size, fids = locs[0]
        rank, local = (0, layer) if layer < 3 else (1, layer - 3)
        fold = local * users + slot
        assert size == 1024 and addr == ((fold % 8) << 32) | ((3 << 20) + (fold // 8) * 1024)
        assert fids == (repr(ttnn.FabricNodeId(ttnn.MeshId(rank), 0)),)  # SP chip 0 of the owning stage
        seen.add((rank, addr))
    assert len(seen) == 5 * users  # distinct windows per (layer, slot)
    # a partial range (what one migrate command names) resolves to the same window
    part = t.lookup_range(1, 5248, 9000, 0, 2)
    assert {(l.noc_addr, l.size_bytes) for l in part if l.size_bytes} == {_rows(t, 2, 5, users, seq)[(1, 0)][0][:2]}


def test_pool_state_needs_index_k_and_buffer(tmp_path, expect_error):
    kw = dict(mesh_device=None, num_layers=3, sp=8, chunk_size=5120, pool_ratio=4, path=str(tmp_path / "x.pb"),
              stage_layouts=None)
    with expect_error(ValueError, "enable index_k"):
        kt.build_and_serialize_kv_chunk_table(kv_cache=_caches(2, 3, 10240), include_index_k=False,
                                              include_pool_state=True, **kw)
    with expect_error(ValueError, "pool_window"):
        kt.build_and_serialize_kv_chunk_table(kv_cache=_caches(2, 3, 10240, pool=False), include_pool_state=True, **kw)


@pytest.mark.parametrize("start", [0, 128, 5120, 5888, 20352])
@pytest.mark.parametrize("tail", [1, 2, 3, 4, 5119, 5120])
def test_open_group_select_picks_the_open_group(start, tail):
    """Through the rotated layout: sum over chips of S @ raw == raw rows of positions [4g, end), rows >= k zero."""
    from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
    from models.demos.minimax_m4.tt.chunked import open_group_select

    sp, C = 8, 5120
    if tail > C:
        pytest.skip("chunk holds at most C tokens")
    end = start + tail
    pos = torch.tensor(rotated_chunk_positions(start, sp, C // sp), dtype=torch.long)
    raw = pos[..., None].float() * 1000 + torch.arange(128).float()  # row content encodes its position
    S = open_group_select(pos, end)
    assert S.shape == (sp, 4, C // sp) and (S.sum(dim=(1, 2)) > 0).sum() <= 1  # at most one chip owns the group
    win = torch.einsum("cij,cjd->id", S, raw)
    first, k = kt.open_group(end)
    for i in range(4):
        want = (first + i) * 1000 + torch.arange(128).float() if i < k else torch.zeros(128)
        assert torch.equal(win[i], want), (start, end, i)


def test_stamp_v2_matches_decode_reference():
    """kt.stamp_row(P, layer) == decode's stamp.py v2 (pool_state_ref/pool_state_stamp_ref.py, copied 12-16) and passes its
    check_row; stamp_window places it in row 3 of the packed window and nowhere else."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("stamp_ref", Path(__file__).parent / "pool_state_ref/pool_state_stamp_ref.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    assert ref.VERSION == 2
    for P in (0, 1, 2, 3, 4097, 4098, 4099, 4100, 1048574, (1 << 20) - 1):
        for layer in (0, 7, 67):
            row = kt.stamp_row(P, layer)
            assert torch.equal(row.view(torch.int16), ref.stamp_row(P, layer).view(torch.int16)), (P, layer)
            win = kt.unpack_pool_window(kt.stamp_window(P, layer))
            assert not ref.check_row(win[3], P, layer) and not win[:3].any()
            assert ref.check_row(win[3], P + 4, layer) and ref.check_row(win[3], P, layer + 1)
    data = kt.pack_pool_window(torch.randn(3, 128))
    both = (data.float() + kt.stamp_window(4099, 5).float()).bfloat16()  # what the device add produces
    assert torch.equal(kt.unpack_pool_window(both)[:3], kt.unpack_pool_window(data)[:3])
    assert not ref.check_row(kt.unpack_pool_window(both)[3], 4099, 5)
