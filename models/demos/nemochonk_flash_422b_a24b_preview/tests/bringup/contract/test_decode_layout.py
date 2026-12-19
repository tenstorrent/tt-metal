# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Serving contract, "Adapter and table" (gates adapter), host only: the P/D record layouts are decode's
(agentic-models #514 @ 312fa9ba, migration.py). Byte-level checks of the decode_ref ports against the facts of decode's
docstring, and the adapter's host decoder (adapter.snapshot_state) against records built the way decode lays them out
(S as 8 face-ordered tiles, conv records by conv_record_channels). No device.
"""

from __future__ import annotations

import importlib.util
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.tests.bringup.contract import decode_ref as D

RNG = np.random.default_rng(1234)


def test_positions_and_strides():
    assert D.GDP_WINDOW == 14080 and D.S_STRIDE == 352 and D.CONV_STRIDE == 32 and D.GDP_EXTENT == 28160
    assert 40 * D.S_STRIDE == 14080 == 440 * D.CONV_STRIDE
    assert D.gdp_s_position(version=0, global_head=3) == 3 * 352
    assert D.gdp_s_position(version=1, global_head=3) == 14080 + 3 * 352
    assert D.gdp_conv_position(version=0, global_head=2, x=5) == (2 * 11 + 5) * 32
    assert D.gdp_conv_position(version=1, global_head=2, x=5) == 14080 + (2 * 11 + 5) * 32
    assert D.gdp_conv_record(14080 + (39 * 11 + 10) * 32) == (1, 39, 10)
    with pytest.raises(ValueError):
        D.gdp_conv_record(33)


def test_kv_record_tokens():
    assert D.kv_record_tokens(64, 0) == (64, 65, 66, 67)
    assert D.kv_record_tokens(64, 3) == (76, 77, 78, 79)
    assert D.kv_record_tokens(0, 7) == (28, 29, 30, 31)
    all_tokens = sorted(t for j in range(8) for t in D.kv_record_tokens(32, j))
    assert all_tokens == list(range(32, 64))


def test_conv_channels_partition_exactly_once():
    seen = np.zeros(D.CONV_CHANNELS, dtype=int)
    for c in range(D.CONV_RECORDS):
        ch = D.conv_record_channels(c * 32)
        assert len(ch) == 64 and ch == D.conv_record_channels(D.GDP_WINDOW + c * 32)  # both versions
        seen[ch] += 1
    assert (seen == 1).all()
    for g in range(D.GDP_HEADS):
        per_head = [ch for x in range(11) for ch in D.conv_record_channels(D.gdp_conv_position(version=0, global_head=g, x=x))]
        assert len(per_head) == 704 == len(set(per_head))
    # spot checks of decode's formula: q halves, Householder k halves, v
    assert D.conv_record_channels(D.gdp_conv_position(version=0, global_head=1, x=1))[0] == 128 + 64
    assert D.conv_record_channels(D.gdp_conv_position(version=0, global_head=1, x=2))[0] == 5120 + 3 * 128
    assert D.conv_record_channels(D.gdp_conv_position(version=0, global_head=1, x=3))[0] == 5120 + 3 * 128 + 64
    assert D.conv_record_channels(D.gdp_conv_position(version=0, global_head=1, x=4))[0] == 5120 + 3 * 128 + 128
    assert D.conv_record_channels(D.gdp_conv_position(version=0, global_head=1, x=8))[0] == 5120 + 15360 + 3 * 64
    assert D.conv_record_channels(D.gdp_conv_position(version=0, global_head=39, x=10))[-1] == 28159


def test_kv_page_offsets_hand_built():
    # token f's row: values 1.0 in face-row 0..15 scaled per row so each row's exponent is distinct
    rows = np.zeros((4, 256), dtype=np.float32)
    for f in range(4):
        for r in range(16):
            rows[f, r * 16 : (r + 1) * 16] = (f + 1) * 2.0 ** (r - 8)  # (f+1) in {1,2,3,4}
        rows[f, 5] = -rows[f, 5]  # a negative value in face row 0, column 5
    page = D.kv_page_from_tokens(rows)
    assert len(page) == 1088
    for f in range(4):
        for r in range(16):
            mx = max(abs(rows[f, r * 16 : (r + 1) * 16]))
            biased = int(np.frexp(mx)[1]) + 126
            assert page[16 * f + r] == biased, (f, r)
            # mantissa of the first value of the row: face f, row r, col 0 at 64 + 256 f + 16 r
            mag = page[64 + 256 * f + 16 * r] & 127
            assert mag == round(abs(rows[f, r * 16]) / 2.0 ** (biased - 127) * 64)
    assert page[64 + 5] & 128 and not page[64 + 4] & 128  # sign bit of token 0 row 0 col 5
    # the decode math of kv_dump_compare.decode_chunk (face f of a tile = token f)
    back = D.kv_page_tokens(page)
    assert back.shape == (4, 256) and np.allclose(back, rows, rtol=2 ** -6, atol=0)


def test_kv_page_matches_kv_dump_compare_decode():
    from pathlib import Path

    for p in Path(__file__).resolve().parents:
        tool = p / "third_party" / "tt-d-gen" / "kv_manager" / "tools" / "kv_dump_compare.py"
        if tool.exists():
            break
    else:
        pytest.skip("tt-d-gen's kv_dump_compare.py is not in this checkout")
    spec = importlib.util.spec_from_file_location("kv_dump_compare", tool)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = RNG.standard_normal((4, 256)).astype(np.float32)
    page = D.kv_page_from_tokens(rows)
    tile = mod.decode_chunk(page, dtype="bfp8", width=32, storage="tile")  # [32, 32]
    faces = tile.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(4, 16, 16)  # face f = token f
    assert np.array_equal(faces.reshape(4, 256), D.kv_page_tokens(page))


def test_kv_page_round_trip_within_bfp8_tolerance():
    rows = (RNG.standard_normal((4, 256)) * np.exp(RNG.standard_normal((4, 256)))).astype(np.float32)
    back = D.kv_page_tokens(D.kv_page_from_tokens(rows))
    for f in range(4):
        for r in range(16):
            seg = slice(r * 16, r * 16 + 16)
            scale = np.abs(rows[f, seg]).max()
            assert np.abs(back[f, seg] - rows[f, seg]).max() <= scale * (0.5 / 64 + 2 ** -8) + 1e-30  # half a bfp8 step + the bf16 rounding
    # a second pack of the decoded values is stable
    assert D.kv_page_from_tokens(back) == D.kv_page_from_tokens(rows) or np.allclose(
        D.kv_page_tokens(D.kv_page_from_tokens(back)), back
    )
    assert D.kv_page_from_tokens(np.zeros((4, 256))) == bytes(1088)


def test_kv_records_order():
    rows = RNG.standard_normal((64, 256)).astype(np.float32)
    recs = {j: D.kv_records_from_rows(rows, j) for j in range(8)}
    got = D.rows_from_kv_records(lambda j, c: recs[j][c], 2)
    for t in range(64):
        a, b = got[t], rows[t]
        assert np.corrcoef(a, b)[0, 1] > 0.999, t  # every token's own row, in token order
    # config j, record c holds exactly tokens 32 c + 4 j + t
    for j, c, t in ((0, 0, 0), (3, 1, 2), (7, 1, 3)):
        page = D.kv_page_tokens(recs[j][c])
        assert np.corrcoef(page[t], rows[32 * c + 4 * j + t])[0, 1] > 0.999


def test_device_recipe_tile_column_is_page():
    """X'[r, 32 j + 16 cb + c] = K[4 j + 2 (r // 16) + cb][(r % 16) * 16 + c]: tile column j of X' is page j."""
    k = np.arange(32 * 256, dtype=np.float32).reshape(32, 256)
    x = D.kv_device_view(k)
    assert sorted(x.ravel()) == sorted(k.ravel())
    for j in range(8):
        tile = x[:, 32 * j : 32 * j + 32]
        faces = tile.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(4, 256)  # f0, f1, f2, f3 of the tile
        assert np.array_equal(faces, k[4 * j : 4 * j + 4]), j


def test_tilize_head_round_trip_and_tile_order():
    s = RNG.standard_normal((64, 128)).astype(np.float32)
    raw = D.tilize_head(s)
    assert len(raw) == 16384
    assert np.array_equal(D.untilize_head(raw), D.bf16_round(s))
    bits = np.frombuffer(raw, dtype="<u2")
    sb = D.bf16_bits(s)
    # tile (i, jk) at tile index 4 i + jk; face f = (fr, fc) at 256 f; row-major inside a face
    for (i, jk, f, r, c) in ((0, 0, 0, 0, 0), (0, 1, 1, 3, 7), (1, 2, 2, 15, 15), (1, 3, 3, 4, 9)):
        fr, fc = divmod(f, 2)
        got = bits[(4 * i + jk) * 1024 + 256 * f + 16 * r + c]
        assert got == sb[32 * i + 16 * fr + r, 32 * jk + 16 * fc + c]


def test_conv_record_bytes_layout():
    conv = RNG.standard_normal((D.CONV_CHANNELS, 3)).astype(np.float32)
    c = 7 * 11 + 9  # head 7, x = 9 (v)
    raw = D.conv_record_bytes(conv, c)
    assert len(raw) == 384
    vals = D.bf16_values(np.frombuffer(raw, dtype="<u2")).reshape(3, 64)
    ch = D.conv_record_channels(c * 32)
    for t in range(3):  # oldest first, row-major [3, 64]
        assert np.array_equal(vals[t], D.bf16_round(conv[ch, t]))
    back = D.conv_state_from_records(lambda c: D.conv_record_bytes(conv, c))
    assert np.array_equal(back, D.bf16_round(conv))


def _fake_table(read_len):
    """What adapter.snapshot_state asks of the table: config(cid).{chunk_n_tokens, max_sequence_length} and
    lookup(layer, pos, slot, cid).device_group_index (TP column of the record's head: 10 heads per column)."""
    def config(cid):
        if cid == 17:
            return SimpleNamespace(chunk_n_tokens=352, max_sequence_length=28160)
        if cid == 18:
            return SimpleNamespace(chunk_n_tokens=32, max_sequence_length=28160)
        raise AssertionError(cid)

    def lookup(layer, pos, slot, cid):
        version, rest = divmod(pos, D.GDP_WINDOW)
        head = rest // 352 if cid == 17 else rest // 32 // 11
        return SimpleNamespace(device_group_index=head // 10)

    return SimpleNamespace(config=config, lookup=lookup)


def test_adapter_snapshot_state_decodes_decode_layout(monkeypatch):
    if importlib.util.find_spec("ttnn") is None:
        pytest.skip("ttnn is not importable here: the adapter's module needs tt-metal's prefill package")
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import NemoChonkPrefillAdapter

    adapter = NemoChonkPrefillAdapter()
    cfg = {
        "linear_num_value_heads": 40, "linear_num_key_heads": 40, "linear_key_head_dim": 128,
        "linear_value_head_dim": 64, "linear_num_householder": 3, "linear_conv_kernel_dim": 4,
    }
    monkeypatch.setattr(adapter, "load_hf_config", lambda: SimpleNamespace(raw=cfg), raising=False)
    s_all = RNG.standard_normal((40, 64, 128)).astype(np.float32)
    conv = RNG.standard_normal((28160, 3)).astype(np.float32)
    s_recs, c_recs = D.gdp_s_records(s_all), D.conv_records(conv)

    def read(cid, pos):
        if cid == 17:
            version, rest = divmod(pos, D.GDP_WINDOW)
            assert rest % 352 == 0
            return s_recs[(version, rest // 352)]
        assert cid == 18
        version, rest = divmod(pos, D.GDP_WINDOW)
        assert rest % 32 == 0
        return c_recs[(version, rest // 32)]

    got = adapter.snapshot_state(_fake_table(None), read, 0, 0)
    gs = got["gdp_state"].float().numpy()
    gc = got["conv_state"].float().numpy()
    assert gs.shape == (40, 64, 128) and gc.shape == (28160, 3)
    fails = []
    nbad = int((gs != D.bf16_round(s_all)).any(axis=(1, 2)).sum())
    if nbad:
        fails.append(f"gdp_state differs from the decode-layout S records (8 face-ordered tiles) in {nbad} of 40 heads")
    bad = np.nonzero((gc != D.bf16_round(conv)).any(axis=1))[0]
    if bad.size:
        fails.append(
            f"conv_state differs from the decode-layout conv records (record g * 11 + x, conv_record_channels) in "
            f"{bad.size} of 28160 channels, first {bad[:4].tolist()}"
        )
    assert not fails, "; ".join(fails)
