# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""COMPRESS_KV_SERVED=bfp4_rows: the served compressed-KV cache holds the 320 B bfloat4_b row records attention reads,
not a bf16 copy of their values (device; run_safe_pytest.sh, the spec's mesh).

For ratio 2 and ratio 1, a served cache S (COMPRESS_KV_SERVED=bfp4_rows) and a bf16 one U get the same chunk writes
through the device write path (aligned starts, a follow-up at 32 mod 64, a 64-aligned follow-up, the last W block).
After every write, on every chip, S's served records equal the host packer's records of U's served bf16 rows byte for
byte (ttnn.bringup.ckv_bfp4_ttnn.tests.reference.encode_rows: tt-metal's bfloat4_b rule, round to nearest even; the
records a decoder's split BFP4 cache stores, tt-blaze blaze/kv_bfp4_rows.py), ``to_host`` decodes them exactly, and
the history gather (HISTORY_FORMAT=bfp4) of S moves those records into the same buffer bytes U's per-chunk pack
produces. A host load (``load_host``, a migrated prefix) stores the same records. A reused slot: a fresh cache on S's
engine slab reads S's records.
"""

import pytest
import torch
from ttnn.bringup.ckv_bfp4_ttnn.tests.reference import encode_rows

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tt import compressor as C
from models.demos.deepseek_v41_flash_d_p.tt import history_gather
from models.demos.deepseek_v41_flash_d_p.tt.served import CacheSlab
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

WIDTH = 512
BATCH_SHARED = True  # (mesh only: runs on the resident runner's open mesh, no model of its own)


def _set(monkeypatch, **kw):
    for k, v in kw.items():
        monkeypatch.setenv(settings.env_name(k), v)
    settings.refresh()


def test_served_rule(monkeypatch, expect_error):
    _set(monkeypatch, COMPRESS_KV_SERVED="bf16", HISTORY_FORMAT="bfp4", CKV_FORMAT="bf16")
    assert not C.compress_kv_served_bfp4()
    _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
    assert C.compress_kv_served_bfp4()
    _set(monkeypatch, HISTORY_FORMAT="bf16")
    with expect_error(ValueError, "COMPRESS_KV_SERVED=bfp4_rows needs HISTORY_FORMAT=bfp4 or CKV_FORMAT=bfp4_rows"):
        C.compress_kv_served_bfp4()
    _set(monkeypatch, CKV_FORMAT="bfp4_rows")
    assert C.compress_kv_served_bfp4()


def test_decode_matches_the_reference_packer():
    g = torch.Generator().manual_seed(3)
    rows = torch.randn(256, WIDTH, generator=g) * torch.exp(2.0 * torch.randn(256, 32, generator=g)).repeat_interleave(
        16, dim=1
    )
    rows[0, :16] = torch.tensor(
        [1.0, 0.625, 0.375, 0.125, 1.9375, -1.875, 0.0625, -0.0, 0.03, 1.5, -0.875, 0.25, 0.0, 1e-39, -1.0, 0.5]
    )
    rec = encode_rows(rows.bfloat16().float()).to(torch.uint8)
    got = C.bfp4_rows_decode(rec)
    assert got.shape == rows.shape and torch.equal(
        encode_rows(got).to(torch.uint8), rec
    ), "decode is not a left inverse"


def _rows(mesh, nat: torch.Tensor) -> ttnn.Tensor:
    return C._upload(mesh, nat.reshape(1, 1, -1, WIDTH).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)


def _chips(t: ttnn.Tensor, width: int) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).reshape(-1, width) for d in ttnn.get_device_tensors(t)]


def _check_served(what, s, u):
    """S's served records == the host packer's records of U's served bf16 rows, on every chip."""
    for chip, (rec, rows) in enumerate(zip(s.slab.host_rows(), u.slab.host_rows())):
        want = encode_rows(rows.float()).to(torch.uint8)
        got = rec.to(torch.uint8)
        bad = (got != want).any(dim=-1).nonzero().flatten()
        assert (
            not bad.numel()
        ), f"{what}: chip {chip}: {bad.numel()} of {want.shape[0]} records differ, first {bad[:4].tolist()}"


@mesh_parametrize
def test_compress_kv_served(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    if settings.get("STATIC_TABLES") != "off" or settings.get("HISTORY_GATHER") != "rows":
        pytest.skip("needs STATIC_TABLES=off HISTORY_GATHER=rows (load-time)")
    from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowTables

    mesh = mesh_device
    chunk = int(spec().get("target.chunk"))
    tables = WindowTables(mesh, chunk)
    writes = [
        (0, chunk - 500),
        (0, chunk),
        (chunk, 2 * chunk),
        (chunk + 1312, 2 * chunk + 1312 - 200),  # 1312 % 64 == 32: ratio 2 -> 16 compressed rows off a tile
        (2 * chunk + 2944, 3 * chunk + 2944),
        (3 * chunk + 1312, 4 * chunk),  # the last W block
    ]
    _set(monkeypatch, HISTORY_FORMAT="bfp4", HISTORY_GATHER_HIDE="off")
    gen = torch.Generator().manual_seed(77)
    for ratio in (2, 1):
        max_seq = 6 * chunk  # the last write reaches 3 chunks + 2944 rows (a 2048-token chunk: 9088 of 12288)
        _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
        s = C.TtServedRows(mesh, tables, max_seq, WIDTH, ratio, dedup=True, attn_table=True, bfp4_served=True)
        assert s.bfp4_served and s.slab.width == C.BFP4_ROW_BYTES and s.slab.tensor.dtype == ttnn.uint8
        _set(monkeypatch, COMPRESS_KV_SERVED="bf16")
        u = C.TtServedRows(mesh, tables, max_seq, WIDTH, ratio, dedup=True, attn_table=True)
        assert not u.bfp4_served and u.slab.width == WIDTH
        s.hold_history(True)
        u.hold_history(True)
        try:
            for start, end in writes:
                n = chunk // ratio
                rows = (torch.randn(n, WIDTH, generator=gen) * 3.0).to(torch.bfloat16).float()
                rows[end // ratio - start // ratio :] = 0
                t = _rows(mesh, rows)
                s.write(t, start, end)
                u.write(t, start, end)
                ttnn.deallocate(t)
                what = f"ratio {ratio}, write [{start}, {end})"
                _check_served(what, s, u)
                # The host read: the records decoded are the rounded rows, exactly.
                length = -(-end // 32) * 32
                hs, hu = s.to_host(length), u.to_host(length).float()
                assert torch.equal(encode_rows(hs).to(torch.uint8), encode_rows(hu).to(torch.uint8)), what
                # The history gather: the served records as they are vs U's per-chunk pack, byte for byte.
                local = -(-(end) // chunk) * (s.stripe // ratio)
                history_gather.new_chunk()
                bs, _ = history_gather.gather(s, local, start)
                got = [x.clone() for x in _chips(bs, history_gather.REC)]
                history_gather.new_chunk()
                bu, _ = history_gather.gather(u, local, start)
                want = _chips(bu, history_gather.REC)
                for chip, (a, b) in enumerate(zip(got, want)):
                    assert torch.equal(
                        a, b
                    ), f"{what}: chip {chip}: the gathered history differs between served formats"
                print(f"[compress_kv_served] {what}: records exact on {len(got)} chips, history gather byte-equal")
            # A host load (a migrated prefix) stores the records of the rows.
            prefix = (torch.randn(chunk // ratio, WIDTH, generator=gen) * 2.0).to(torch.bfloat16).float()
            s.load_host(prefix, 0)
            u.load_host(prefix, 0)
            _check_served(f"ratio {ratio}, load_host", s, u)
            # A reused slot: a fresh cache on S's engine slab, never written by this process, reads S's records.
            _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
            t = C.TtServedRows(
                mesh, tables, max_seq, WIDTH, ratio, dedup=True, slab=CacheSlab(s.slab.tensor), bfp4_served=True
            )
            assert torch.equal(t.to_host(chunk), s.to_host(chunk)), f"ratio {ratio}: a reused slot reads other records"
            t.free()
        finally:
            s.free()
            u.free()
