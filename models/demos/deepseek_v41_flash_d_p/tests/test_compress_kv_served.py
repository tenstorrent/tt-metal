# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""COMPRESS_KV_SERVED=bfp4_rows (its only value): the served compressed-KV cache holds the 320 B bfloat4_b row records
attention reads, not a bf16 copy of their values (device; run_safe_pytest.sh, the spec's mesh).

For ratio 2 and ratio 1, a served cache S gets chunk writes through the device write path (aligned starts, a
follow-up at 32 mod 64, a 64-aligned follow-up, the last W block). After every write, on every chip, S's served
records equal the host packer's records of the rows written (ttnn.bringup.ds41.bfp_pack.tests.reference.encode_rows:
tt-metal's bfloat4_b rule, round to nearest even; the records a decoder's split BFP4 cache stores, tt-blaze
blaze/kv_bfp4_rows.py), ``to_host`` decodes them exactly, and the history gather (HISTORY_FORMAT=bfp4) moves the
served records as they are: owner q's slot of the buffer holds owner q's records byte for byte. A host load
(``load_host``, a migrated prefix) stores the same records. A reused slot: a fresh cache on S's engine slab reads S's
records.
"""

import pytest
import torch
from ttnn.bringup.ds41.bfp_pack.tests.reference import encode_rows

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
    _set(monkeypatch, HISTORY_FORMAT="bfp4", CKV_FORMAT="bf16")
    assert C.compress_kv_served_bfp4()
    _set(monkeypatch, HISTORY_FORMAT="bf16")
    with expect_error(ValueError, "COMPRESS_KV_SERVED=bfp4_rows needs HISTORY_FORMAT=bfp4 or CKV_FORMAT=bfp4_rows"):
        C.compress_kv_served_bfp4()
    _set(monkeypatch, CKV_FORMAT="bfp4_rows")
    assert C.compress_kv_served_bfp4()
    with expect_error(ValueError, "COMPRESS_KV_SERVED"):  # (bf16 served rows: no longer a value)
        _set(monkeypatch, COMPRESS_KV_SERVED="bf16")
        settings.get("COMPRESS_KV_SERVED")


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


def _check_host(what, s, nat: torch.Tensor, length: int) -> None:
    """``to_host`` of S == the rows written, in natural order, once both are rounded by the host packer."""
    n = -(-length // 32) * 32 // s.ratio
    got = encode_rows(s.to_host(length)).to(torch.uint8)
    want = encode_rows(nat[:n]).to(torch.uint8)
    assert got.shape == want.shape, (what, got.shape, want.shape)
    bad = (got != want).any(dim=-1).nonzero().flatten()
    assert not bad.numel(), f"{what}: {bad.numel()} of {n} natural rows differ, first {bad[:4].tolist()}"


def _check_gather(what, s, local: int, start: int) -> None:
    """The history gather of S: owner q's slot of the buffer holds owner q's served records [0, local), byte for byte,
    on every chip."""
    history_gather.new_chunk()
    buf, stride = history_gather.gather(s, local, start)
    served = [r[:local].to(torch.uint8) for r in s.slab.host_rows()]
    if s.tp_axis is None:  # (a TP-replicated cache: mesh column 0's copy of every SP row)
        served = served[:: s.geo.tp]
    assert len(served) == s.owners, (len(served), s.owners)
    want = torch.cat(served)
    for chip, got in enumerate(_chips(buf, history_gather.REC)):
        got = torch.cat([got[q * stride : q * stride + local] for q in range(s.owners)]).to(torch.uint8)
        bad = (got != want).any(dim=-1).nonzero().flatten()
        assert not bad.numel(), f"{what}: chip {chip}: {bad.numel()} gathered records differ, first {bad[:4].tolist()}"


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
        s = C.TtServedRows(mesh, tables, max_seq, WIDTH, ratio, dedup=True, attn_table=True, bfp4_served=True)
        assert s.bfp4_served and s.slab.width == C.BFP4_ROW_BYTES and s.slab.tensor.dtype == ttnn.uint8
        nat = torch.zeros(max_seq // ratio, WIDTH)  # the rows written, natural order (what the cache holds)
        s.hold_history(True)
        try:
            for start, end in writes:
                n = chunk // ratio
                rows = (torch.randn(n, WIDTH, generator=gen) * 3.0).to(torch.bfloat16).float()
                rows[end // ratio - start // ratio :] = 0
                t = _rows(mesh, rows)
                s.write(t, start, end)
                ttnn.deallocate(t)
                end32 = -(-end // 32) * 32  # (the last record whole: its rows past ``end`` are zero)
                nat[start // ratio : end32 // ratio] = rows[: (end32 - start) // ratio]
                what = f"ratio {ratio}, write [{start}, {end})"
                _check_host(what, s, nat, end)
                local = -(-end // chunk) * (s.stripe // ratio)
                _check_gather(what, s, local, start)
                print(f"[compress_kv_served] {what}: host read exact, history gather byte-equal to the served records")
            # A host load (a migrated prefix) stores the records of the rows.
            prefix = (torch.randn(chunk // ratio, WIDTH, generator=gen) * 2.0).to(torch.bfloat16).float()
            s.load_host(prefix, 0)
            nat[: chunk // ratio] = prefix
            _check_host(f"ratio {ratio}, load_host", s, nat, chunk)
            # A reused slot: a fresh cache on S's engine slab, never written by this process, reads S's records.
            t = C.TtServedRows(
                mesh, tables, max_seq, WIDTH, ratio, dedup=True, slab=CacheSlab(s.slab.tensor), bfp4_served=True
            )
            assert torch.equal(t.to_host(chunk), s.to_host(chunk)), f"ratio {ratio}: a reused slot reads other records"
            t.free()
        finally:
            s.free()
