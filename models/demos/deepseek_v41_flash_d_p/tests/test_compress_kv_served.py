# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""COMPRESS_KV_SERVED=bfp4_rows: the served compressed-KV cache holds the 320 B bfloat4_b row records attention reads,
not a bf16 copy of their values (device; run_safe_pytest.sh, the spec's mesh).

For ratio 2 and ratio 1, a served cache S (COMPRESS_KV_SERVED=bfp4_rows) and a bf16 one U get the same chunk writes
through the device write path (aligned starts, a follow-up at 32 mod 64, a 64-aligned follow-up, the last W block).
After every write, on every chip, S's served records equal the host packer's records of U's served bf16 rows byte for
byte (ttnn.bringup.ds41.bfp_pack.tests.reference.encode_rows: tt-metal's bfloat4_b rule, round to nearest even; the
records a decoder's split BFP4 cache stores, tt-blaze blaze/kv_bfp4_rows.py), ``to_host`` decodes them exactly, and
the history gather (HISTORY_FORMAT=bfp4) of S moves those records into the same buffer bytes U's per-chunk pack
produces. A host load (``load_host``, a migrated prefix) stores the same records. A reused slot: a fresh cache on S's
engine slab reads S's records.

RG.1 (OWNER 2026-12-21): the packed chunk's owned history gather (history_gather.owned_prepare + owned_range +
owned_tails_prepare + owned_tails_send, several segments at different histories, each to its own chips) and the
single chunk's gather engine (single_gather.SingleEngine: its pack into the record buffer the engine walks, then the
drain) move S's served records as they are (no pack): every chip's rows of the history buffer equal byte for byte
the ones U's packs produce, and each chip holds only its own segment's history (isolation: the owners' records of
that segment's cache, nothing of another segment's).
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
# F339 / OV-160: the owned / engine cases check that each segment's buffer rows hold only its own history
ISOLATION_TEST = ("test_owned_gather_served", "test_engine_gather_served")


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


# ---------------------------------------------------------------------------------------------- RG.1: owned / engine
RATIO = 2


def _pair(mesh, tables, max_seq, monkeypatch, layer_s: int, layer_u: int):
    """A served-records cache S and a bf16 cache U of one geometry, each holding its source's history buffer (P.75's
    key (rows, layer): S and U each their own buffer, so nothing either leaves behind can satisfy the other's check)."""
    _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
    s = C.TtServedRows(mesh, tables, max_seq, WIDTH, RATIO, dedup=True, attn_table=True, bfp4_served=True)
    _set(monkeypatch, COMPRESS_KV_SERVED="bf16")
    u = C.TtServedRows(mesh, tables, max_seq, WIDTH, RATIO, dedup=True, attn_table=True)
    assert s.bfp4_served and not u.bfp4_served
    s.hold_history(True, layer=layer_s)
    u.hold_history(True, layer=layer_u)
    assert isinstance(s.history_key, tuple) and isinstance(u.history_key, tuple), (s.history_key, u.history_key)
    return s, u


def _fill(mesh, s, u, chunk: int, end: int, gen) -> None:
    """The same chunk writes [0, end) (chunk by chunk, random rows) into S and U."""
    for a in range(0, end, chunk):
        rows = (torch.randn(chunk // RATIO, WIDTH, generator=gen) * 3.0).to(torch.bfloat16).float()
        t = _rows(mesh, rows)
        s.write(t, a, a + chunk)
        u.write(t, a, a + chunk)
        ttnn.deallocate(t)


def _common(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    if settings.get("STATIC_TABLES") != "off" or settings.get("HISTORY_GATHER") != "rows":
        pytest.skip("needs STATIC_TABLES=off HISTORY_GATHER=rows (load-time)")
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowTables

    cores.init_caps(mesh_device)
    _set(monkeypatch, HISTORY_FORMAT="bfp4", HISTORY_GATHER_HIDE="on")
    chunk = int(spec().get("target.chunk"))
    return chunk, WindowTables(mesh_device, chunk)


def _zero(buf) -> None:
    """OV-162: a record / history buffer zeroed between the S and the U side, so U's side cannot pass on S's leftovers."""
    z = torch.zeros(list(buf.tensor.shape), dtype=torch.uint8)
    host = ttnn.from_torch(
        z, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(buf.mesh)
    )
    ttnn.copy_host_to_device_tensor(host, buf.tensor)


def _check_rows(tag, buf, R, own, dest, rows_of):
    """Every chip d: rows [q S, q S + rows_of[k]) of ``buf`` (k = dest[d]) == owner q's served records of segment k's
    cache S_k (``own[k]``: S_k.slab.host_rows(), read once), for every owner q. Returns those rows a chip (to compare
    U's buffer with)."""
    St = history_gather.stride(buf, R)
    chips = _chips(buf.tensor, history_gather.REC)
    out = []
    for d, k in enumerate(dest):
        n = rows_of[k]
        got = torch.cat([chips[d][q * St : q * St + n] for q in range(len(own[k]))])
        want = torch.cat([own[k][q][:n].to(torch.uint8) for q in range(len(own[k]))])
        bad = (got != want).any(dim=-1).nonzero().flatten()
        assert not bad.numel(), (
            f"{tag}: chip {d} (segment {k}): {bad.numel()} of {want.shape[0]} history rows are not its own segment's "
            f"served records, first {bad[:4].tolist()}"
        )
        out.append(got.clone())
    return out


@mesh_parametrize
def test_owned_gather_served(mesh_device, monkeypatch):
    """The packed chunk's owned gather (PB.HG): three segments at histories 2, 0 and 3 chunks (a prefetch + tail, a
    tail only, a longer prefetch + tail), each to its own chips; S's records as they are vs U's packs."""
    chunk, tables = _common(mesh_device, monkeypatch)
    mesh = mesh_device
    n = mesh.shape[0] * mesh.shape[1]
    sizes = [n // 2, n // 4, n - n // 2 - n // 4]
    dest = []
    for k, m in enumerate(sizes):
        dest += [k] * m
    starts = [2 * chunk, 0, 3 * chunk]
    max_seq = 5 * chunk
    gen = torch.Generator().manual_seed(91)
    S, U, locs = [], [], []
    try:
        for st in starts:
            s, u = _pair(mesh, tables, max_seq, monkeypatch, 2, 8)
            S.append(s)
            U.append(u)
            _fill(mesh, s, u, chunk, st + chunk, gen)  # (the history and the chunk's own write)
        R = int(S[0].slab.rows)
        locs = [history_gather.HistoryBuffer(mesh, R, None, True) for _ in starts]
        own = [c.slab.host_rows() for c in S]  # [segment][owner q] -> [R, 320] records
        seen = {}
        for tag, caches in (("S", S), ("U", U)):
            history_gather.new_chunk()
            for b in locs + [history_gather._buffer(mesh, caches[0].history_key)]:
                _zero(b)  # (OV-162: nothing of the other side's records left)
            copies = history_gather.STATS.get("record_copies", 0)
            group = history_gather.OwnedGroup(int(caches[0].history_key[1]), caches, starts, dest)
            plan = history_gather.owned_prepare(group, chunk, locs)
            assert plan is not None
            history_gather.owned_range(plan, 0)
            history_gather.owned_mark(plan)
            tplan = history_gather.owned_tails_prepare(group, chunk, locs)
            history_gather.owned_tails_send(tplan)
            ran = history_gather.STATS.get("record_copies", 0) - copies
            assert ran == (5 if tag == "S" else 0), (tag, "record copies", ran)  # (2 prefetches + 3 tails)
            rows_of = [-(-(st + chunk) // chunk) * (c.stripe // RATIO) for st, c in zip(starts, caches)]
            buf = history_gather._buffer(mesh, caches[0].history_key)
            seen[tag] = _check_rows(f"owned {tag}", buf, R, own, dest, rows_of)
        for d, (a, b) in enumerate(zip(seen["S"], seen["U"])):
            assert torch.equal(a, b), f"owned: chip {d}: the history differs between served formats"
        print(f"[compress_kv_served] owned gather: {len(starts)} segments, {n} chips, S == U byte for byte, isolated")
    finally:
        for b in locs:
            b.free()
        for c in S + U:
            c.free()
        history_gather.new_chunk()


class _Model:
    def __init__(self, mesh, chunk):
        self.mesh, self.chunk = mesh, int(chunk)


@mesh_parametrize
def test_engine_gather_served(mesh_device, monkeypatch):
    """The single chunk's gather engine (GS.1): its pack of the history [0, h) into the record buffer it walks and the
    drain into the source's history buffer; S's records as they are vs U's pack, on every chip."""
    chunk, tables = _common(mesh_device, monkeypatch)
    from models.demos.deepseek_v41_flash_d_p.tt import single_gather
    from models.demos.deepseek_v41_flash_d_p.tt.gather_hide import Split

    mesh = mesh_device
    if Split.of(mesh) is None:
        pytest.skip("no free gather column on this mesh (the engine's single path does not run here)")
    n = mesh.shape[0] * mesh.shape[1]
    start = 3 * chunk
    gen = torch.Generator().manual_seed(93)
    s, u = _pair(mesh, tables, 5 * chunk, monkeypatch, 2, 8)
    try:
        _fill(mesh, s, u, chunk, start + chunk, gen)
        R = int(s.slab.rows)
        h = (start // chunk) * (s.stripe // RATIO)
        own = [s.slab.host_rows()]
        seen = {}
        for tag, c in (("S", s), ("U", u)):
            history_gather.new_chunk()
            single_gather.finish()
            for b in (single_gather._loc(mesh, R, 0), history_gather._buffer(mesh, c.history_key)):
                _zero(b)  # (OV-162: the record buffer S and U share starts empty on each side)
            copies = history_gather.STATS.get("record_copies", 0)
            drains = single_gather.STATS["drains"]
            e = single_gather.SingleEngine(_Model(mesh, chunk), start, [(int(c.history_key[1]), c)])
            e.close()
            assert single_gather.STATS["drains"] == drains + 1, "the engine did not drain"
            ran = history_gather.STATS.get("record_copies", 0) - copies
            assert ran == (1 if tag == "S" else 0), (tag, "record copies", ran)
            buf = history_gather._buffer(mesh, c.history_key)
            assert buf.pre == (id(c), start, c.version, h), buf.pre
            loc = single_gather._loc(mesh, R, 0)
            rec = [x[:h].clone() for x in _chips(loc.tensor, history_gather.REC)]
            seen[tag] = (_check_rows(f"engine {tag}", buf, R, own, [0] * n, [h]), rec)
        for d in range(n):
            assert torch.equal(seen["S"][0][d], seen["U"][0][d]), f"engine: chip {d}: the history differs"
            assert torch.equal(seen["S"][1][d], seen["U"][1][d]), f"engine: chip {d}: the record buffer differs"
        print(f"[compress_kv_served] gather engine: h {h}, {n} chips, S == U byte for byte (record buffer, history)")
    finally:
        single_gather.finish()
        s.free()
        u.free()
        history_gather.new_chunk()
