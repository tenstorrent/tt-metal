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

PW.1 (OWNER 2026-12-21, COMPRESS_KV_SERVED=bfp4_rows the default): the compressor encodes each chip's own rows into
records ONCE and every served write moves those records as rows (no encode inside the write). For every write path,
aligned single, unaligned follow-up (TtCompressor.write), encoder replay with a nonzero rotation
(TtCompressor._write_from) and packed lanes of 4 segments with different starts / ends / a replay
(packed_glued.GluedCall._compress: write_lanes multi / per_segment, and the per-segment writes), the served records of
every cache equal byte for byte, on every chip, the host packer's records of the server-order bf16 rows today's path
encodes (the chunk's rows of complete groups, the rest of the last record the masked rows), every other position keeps
its sentinel (a host load before the writes: isolation), the encode count of a write is 0 (the one encode a chunk is
the compressor's) and record moves > 0; packed lanes take record caches (lanes_ok). COMPRESS_KV_SERVED=bf16: the same
writes give the bf16 rows of the host's server-order model exactly (HEAD's bytes: the bf16 path is unchanged).

RG.1 (OWNER 2026-12-21): the packed chunk's owned history gather (history_gather.owned_prepare + owned_range +
owned_tails_prepare + owned_tails_send, several segments at different histories, each to its own chips) and the
single chunk's gather engine (single_gather.SingleEngine: its pack into the record buffer the engine walks, then the
drain) move S's served records as they are (no pack): every chip's rows of the history buffer equal byte for byte
the ones U's packs produce, and each chip holds only its own segment's history (isolation: the owners' records of
that segment's cache, nothing of another segment's). SR.1: the record copy runs on the data-movement grid; S's caches
sit at different slots and a nonzero layer row of one engine-style slab [slots x layers, 1, R, 320] (a wrong source
row copies another segment's records or an empty row), and the engine's record buffer equals U's pack on every chip.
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
# F339 / OV-160: the owned / engine cases check that each segment's buffer rows hold only its own history; PW.1's
# write cases that each write touches only its own positions of its own segment's cache (the rest keep a sentinel)
ISOLATION_TEST = (
    "test_owned_gather_served",
    "test_engine_gather_served",
    "test_records_single_writes",
    "test_records_replay_write",
    "test_records_packed_lanes",
    "test_fused_records",  # KC.1: the op's records land in their own chunk's served rows only
)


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


# ---------------------------------------------------------------------------------------------- KC.1: the fused op
def _ref_rope(latent: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The fused op's RoPE (FUSED_COMPRESSOR_SPEC.md D2, the op's acceptance test): the last 64 values as adjacent
    pairs, fp32 products of the bf16 latent and the bf16 pair tables (entry 2k holds angle k; exact in fp32), one
    fp32 sum, one round to nearest even to bf16."""
    d, rope = latent.shape[-1], cos.shape[-1]
    a, b = latent[:, d - rope :: 2], latent[:, d - rope + 1 :: 2]
    c, s = cos[:, 0::2].float(), sin[:, 0::2].float()
    even = (a * c - b * s).to(torch.bfloat16).float()
    odd = (a * s + b * c).to(torch.bfloat16).float()
    return torch.cat([latent[:, : d - rope], torch.stack([even, odd], -1).flatten(-2)], -1)


@mesh_parametrize
def test_fused_records(mesh_device, monkeypatch):
    """KC.1 (COMPRESSOR_FUSED=on): one chunk a source through TtCompressor (whole hidden rows, the model's path) and its
    served write, at a chunk-aligned start: a ratio-2 chunk that ends 300 tokens short (the rows of groups past end
    are dropped: the compressor zeroes their p rows before the op, the chips' keeps differ) and a whole ratio-1 chunk
    (nothing dropped, the op straight on p). On every chip the fused op's records equal byte for byte encode_rows of
    the op's latent roped the op's way with the rows at or past the chip's valid (its SP row's complete groups)
    zeroed; the rows below valid carry data (latent nonzero); the served slab holds those records at the chunk's
    rows; a second call gives byte-identical records and latent. One readback of latent / records / cos / sin a call."""
    if mesh_device is None:
        pytest.skip("device test")
    if settings.get("STATIC_TABLES") != "off":
        pytest.skip("the fused path needs STATIC_TABLES=off")
    from types import SimpleNamespace

    from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowTables
    from models.demos.deepseek_v41_flash_d_p.tt.ccl import dealloc

    mesh = mesh_device
    chunk = int(spec().get("target.chunk"))
    rows_dims = tuple(mesh.shape)
    sp, tp = rows_dims[C.SP_AXIS], rows_dims[C.TP_AXIS]
    if chunk // sp not in C.FUSED_ROWS:
        pytest.skip(f"the fused op takes {C.FUSED_ROWS} rows a chip, this mesh / chunk gives {chunk // sp}")
    _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows", HISTORY_FORMAT="bfp4", COMPRESSOR_FUSED="on")
    tables = WindowTables(mesh, chunk)
    hidden, hd, idx = 1024, WIDTH, 128
    cfg = SimpleNamespace(head_dim=hd, index_dim=idx, eps=1e-6)
    gen = torch.Generator().manual_seed(41)
    freqs = 10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    real = C.fused_compress
    cap = {}

    def spy(p, norm_w, cos, sin, valid, eps):
        """The op's call as the model makes it; its latent (freed by the caller) and, the first call, cos / sin read
        once to the host here."""
        latent, records = real(p, norm_w, cos, sin, valid, eps)
        cap.update(latent=_chips(latent, hd), valid=int(valid))
        if "cos" not in cap:
            cap.update(cos=_chips(cos, 64), sin=_chips(sin, 64))
        return latent, records

    monkeypatch.setattr(C, "fused_compress", spy)

    def bf(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).float()

    for ratio, short in ((2, 300), (1, 0)):
        start, end = chunk, 2 * chunk - short
        n = chunk // sp // ratio  # a chip's compressed rows
        valid = end // ratio - start // ratio  # the chunk's complete groups (natural rows)
        w = {"wkv": bf(hd, hidden, scale=0.03), "wk": bf(idx, hd, scale=0.05)}
        w["norm"] = (bf(hd, scale=0.1) + 1.0).to(torch.bfloat16).float()
        w["k_norm"] = (bf(idx, scale=0.1) + 1.0).to(torch.bfloat16).float()
        if ratio == 2:
            w["wgate"] = bf(hd, hidden, scale=0.03)
        rope = C.CompressRope(mesh, freqs, 4 * chunk, ratio)
        comp = C.TtCompressor(mesh, w, cfg, ratio, rope, tables, full_rows=True)
        per = chunk // (rows_dims[0] * rows_dims[1])
        xt = ttnn.from_torch(
            torch.randn(chunk, hidden, generator=gen).reshape(rows_dims[0], rows_dims[1], per, hidden),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=rows_dims, dims=(0, 1)),
        )
        caches = C.TtCompressCaches(mesh, tables, 4 * chunk, ratio, hd, idx)
        got, s0 = [], dict(C.FUSED_STATS)
        for call in range(2):
            ckv, k = comp(xt, start, end=end, write_from=start)
            assert isinstance(ckv, C.FusedRecords), f"ratio {ratio}: the fused path did not return the op's records"
            assert cap["valid"] == n, (cap["valid"], n)  # (the op runs at valid n; the dropped rows' p is zeroed)
            got.append((_chips(ckv.records, C.BFP4_ROW_BYTES), cap["latent"]))
            if call == 0:  # the served write (the model's: TtCompressor.write -> TtServedRows.write_records)
                comp.write(ckv, k, start, end, caches, write_from=start)
            ckv.free()
            dealloc(k)
        st = {kk: C.FUSED_STATS[kk] - s0[kk] for kk in s0}
        assert st == {"calls": 2, "served": 1, "masked": 2 if short else 0}, (ratio, st)
        recs, lats = got[0]
        # the served slab: the chunk's rows [start / r, start / r + S / r) in natural order = SP row q's records at its
        # block (every chip of an SP row holds the same records: p is TP-replicated)
        served = caches.ckv.served_bytes(start + chunk).to(torch.uint8)
        a = start // ratio
        for q in range(sp):
            chip = q * tp if C.SP_AXIS == 0 else q
            assert torch.equal(
                served[a + q * n : a + (q + 1) * n], recs[chip].to(torch.uint8)
            ), f"ratio {ratio}: served rows of SP row {q} differ from its chips' op records"
        caches.free()
        cos, sin = cap.pop("cos"), cap.pop("sin")
        for chip, (rec, lat) in enumerate(zip(recs, lats)):
            q = chip // tp if C.SP_AXIS == 0 else chip % sp
            v = max(0, min(n, valid - q * n))  # the chip's valid: its SP row's complete groups
            want = _ref_rope(lat.float(), cos[chip], sin[chip])
            want[v:] = 0.0
            want = encode_rows(want).to(torch.uint8)
            bad = (rec.to(torch.uint8) != want).any(dim=-1).nonzero().flatten()
            assert not bad.numel(), (
                f"ratio {ratio}, chip {chip} (valid {v}): {bad.numel()} of {want.shape[0]} records differ from "
                f"encode_rows of the roped latent, first {bad[:4].tolist()}"
            )
            assert v == 0 or bool((lat[:v].float().abs().sum(-1) > 0).all()), f"chip {chip}: a kept row is zero"
        for chip, ((r1, l1), (r2, l2)) in enumerate(zip(zip(*got[0]), zip(*got[1]))):
            assert torch.equal(r1, r2), f"ratio {ratio}, chip {chip}: records differ between two calls"
            assert torch.equal(
                l1.view(torch.int16), l2.view(torch.int16)
            ), f"ratio {ratio}, chip {chip}: latent differs"
        print(
            f"[compress_kv_served] fused ratio {ratio} (end {short} short, valid {valid} of {n * sp}): records exact "
            f"on {len(recs)} chips ({n} rows a chip), deterministic, served",
            flush=True,
        )
        ttnn.deallocate(xt)
    C.reach_flush()


# ---------------------------------------------------------------------------------------------- RG.1: owned / engine
RATIO = 2


def _pair(mesh, tables, max_seq, monkeypatch, layer_s: int, layer_u: int, slab=None):
    """A served-records cache S and a bf16 cache U of one geometry, each holding its source's history buffer (P.75's
    key (rows, layer): S and U each their own buffer, so nothing either leaves behind can satisfy the other's check).
    ``slab`` (SR.1): S's (slot, layer) of an engine-style slab (``_slab``), else its own."""
    _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
    s = C.TtServedRows(mesh, tables, max_seq, WIDTH, RATIO, dedup=True, attn_table=True, bfp4_served=True, slab=slab)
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


def _slab(mesh, tables, max_seq, monkeypatch, slots: int, layers: int):
    """SR.1: an engine-style served records tensor [slots x layers, 1, crows, 320] uint8 (tt/served.alloc_served, the
    shard of one 32-token record), zeroed: S caches bind (slot, layer row)s of it (CacheSlab)."""
    from models.demos.deepseek_v41_flash_d_p.tt.served import alloc_served

    _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
    probe = C.TtServedRows(mesh, tables, max_seq, WIDTH, RATIO, dedup=True, bfp4_served=True)
    crows = int(probe.crows)
    probe.free()
    return alloc_served(mesh, history_gather.REC, crows, 32 // RATIO, slots * layers, dedup=True, dtype=ttnn.uint8)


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
    S, U, locs_of = [], [], {}
    slots, layers, row = [2, 0, 1], 2, 1  # (SR.1: every segment its own slot of one slab, a nonzero layer row)
    big = _slab(mesh, tables, max_seq, monkeypatch, len(starts), layers)
    try:
        for st, sl in zip(starts, slots):
            s, u = _pair(mesh, tables, max_seq, monkeypatch, 2, 8, slab=CacheSlab(big, slot=sl, row=row, layers=layers))
            S.append(s)
            U.append(u)
            _fill(mesh, s, u, chunk, st + chunk, gen)  # (the history and the chunk's own write)
        # SR.2: each side's own slab rows. S binds an engine-style slab of crows rows; U's own slab is rounded up to
        # lcm(32, stripe / r) rows (compressor.TtServedRows, DS41-289): 400 vs 480 at a 5120 chunk, equal at 8192
        Rs = {"S": int(S[0].slab.rows), "U": int(U[0].slab.rows)}
        locs_of = {t: [history_gather.HistoryBuffer(mesh, r, None, True) for _ in starts] for t, r in Rs.items()}
        own = [c.slab.host_rows() for c in S]  # [segment][owner q] -> [R, 320] records
        seen = {}
        for tag, caches in (("S", S), ("U", U)):
            R, locs = Rs[tag], locs_of[tag]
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
        for b in [b for ls in locs_of.values() for b in ls]:
            b.free()
        for c in S + U:
            c.free()
        ttnn.deallocate(big)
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
    # SR.1: S at slot 1, layer row 1 of a 2 x 2 slab; the other (slot, layer)s hold other records (a wrong source row
    # copies them)
    big = _slab(mesh, tables, 5 * chunk, monkeypatch, 2, 2)
    s, u = _pair(mesh, tables, 5 * chunk, monkeypatch, 2, 8, slab=CacheSlab(big, slot=1, row=1, layers=2))
    decoys = []
    try:
        for sl, rw in ((0, 1), (1, 0), (0, 0)):
            _set(monkeypatch, COMPRESS_KV_SERVED="bfp4_rows")
            d = C.TtServedRows(
                mesh,
                tables,
                5 * chunk,
                WIDTH,
                RATIO,
                dedup=True,
                bfp4_served=True,
                slab=CacheSlab(big, slot=sl, row=rw, layers=2),
            )
            decoys.append(d)
            for a in range(0, start + chunk, chunk):
                t = _rows(mesh, (torch.randn(chunk // RATIO, WIDTH, generator=gen) * 3.0).to(torch.bfloat16).float())
                d.write(t, a, a + chunk)
                ttnn.deallocate(t)
        _fill(mesh, s, u, chunk, start + chunk, gen)
        h = (start // chunk) * (s.stripe // RATIO)
        own = [s.slab.host_rows()]
        seen = {}
        for tag, c in (("S", s), ("U", u)):
            R = int(c.slab.rows)  # (SR.2: each side's own slab rows, as the owned case: 400 vs 480 at a 5120 chunk)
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
        for d in decoys:
            d.free()
        ttnn.deallocate(big)
        history_gather.new_chunk()


@mesh_parametrize
def test_page_copy_many_grids(mesh_device, monkeypatch):
    """SR.1 (OV-175): ``page_copy_many`` against a torch copy of the same pages, for grid=None (page_copy's NCORES row:
    the attention window carry, the compressor rotation) and the record copy's grids (the whole compute grid, 12 x 10
    on the Galaxy, and a gather-hide region's dm_grid): one segment of 1 / 7 / 33 rows, the same totals split over two
    segments (fewer rows than cores: most cores copy nothing), and 3 segments of 1, 31 and 100 rows from two sources.
    Every chip holds its own source bytes; its destination must equal the torch copy byte for byte (rows outside the
    segments keep their sentinel)."""
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy_many

    mesh = mesh_device
    REC = history_gather.REC
    cores.init_caps(mesh)
    full = mesh.compute_with_storage_grid_size()
    with cores.nonmm_on_mm_grid():
        region = cores.dm_grid(mesh)
    grids = [None, full] + ([region] if region is not None and (region.x, region.y) != (full.x, full.y) else [])
    gen = torch.Generator().manual_seed(175)
    shp = tuple(mesh.shape)

    def up(rows):
        t = torch.randint(0, 256, (shp[0], shp[1], rows, REC), generator=gen, dtype=torch.uint8)
        return C._upload(mesh, t, ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, (0, 1))

    A, B = up(300), up(200)
    host = {"A": _chips(A, REC), "B": _chips(B, REC)}
    srcs = {"A": A, "B": B}
    cases = [  # (source, s0, d0, n) a segment
        [("A", 5, 9, 1)],
        [("B", 3, 0, 7)],
        [("B", 17, 50, 33)],
        [("A", 40, 100, 3), ("B", 0, 10, 4)],
        [("A", 0, 0, 1), ("B", 160, 300, 32)],
        [("A", 2, 1, 1), ("B", 50, 2, 31), ("A", 199, 33, 100)],
    ]
    try:
        for g in grids:
            for case in cases:
                D = up(400)  # (a fresh destination: its random rows are the sentinel)
                try:
                    sentinel = _chips(D, REC)
                    page_copy_many([(srcs[k], D, s0, d0, n) for k, s0, d0, n in case], grid=g)
                    got = _chips(D, REC)
                finally:
                    ttnn.deallocate(D)
                tag = f"grid {None if g is None else (g.x, g.y)}, segments {case}"
                for chip, out in enumerate(got):
                    want = sentinel[chip].clone()
                    for k, s0, d0, n in case:
                        want[d0 : d0 + n] = host[k][chip][s0 : s0 + n]
                    bad = (out != want).any(dim=-1).nonzero().flatten()
                    assert not bad.numel(), f"{tag}: chip {chip}: {bad.numel()} rows differ, first {bad[:4].tolist()}"
    finally:
        ttnn.deallocate(A)
        ttnn.deallocate(B)


# ---------------------------------------------------------------------------------------------- PW.1: record writes
def _own(mesh, nat: torch.Tensor, width: int = WIDTH) -> ttnn.Tensor:
    """Natural chunk rows [S / r, width] -> each chip its SP row's block [1, 1, W / r, width] bf16 TILE (the
    compressor's output layout: row-split over SP, TP-replicated)."""
    sp = mesh.shape[0]
    t = nat.to(torch.bfloat16).reshape(sp, 1, -1, width)
    return C._upload(mesh, t, ttnn.bfloat16, ttnn.TILE_LAYOUT, (0, None) if sp > 1 else None)


class _Sink:
    """An index-key cache stand-in for TtCompressor.write's second cache (the index keys' path is not PW.1's)."""

    table, bfp4_served, k8 = None, False, None

    def write(self, *a, **k):
        pass


class _Caches:
    def __init__(self, ckv, index_k=None):
        self.ckv, self.index_k = ckv, index_k if index_k is not None else _Sink()


def _comp(mesh, tables, ratio):
    """A TtCompressor with what its write paths read (mesh, ratio, tables, the own-row iota): no weights."""
    c = C.TtCompressor.__new__(C.TtCompressor)
    c.mesh, c.ratio, c.tables = mesh, ratio, tables
    C.own_iota(mesh, tables, ratio)
    return c


def _cache(mesh, tables, max_seq, ratio, fmt, monkeypatch, width=WIDTH, dedup=True):
    _set(monkeypatch, COMPRESS_KV_SERVED=fmt)
    bfp4 = fmt == "bfp4_rows" and width == WIDTH
    c = C.TtServedRows(mesh, tables, max_seq, width, ratio, dedup=dedup, bfp4_served=bfp4)
    assert c.bfp4_served == bfp4 and c.table is None
    return c


class _Host:
    """Host model of a served cache: natural compressed rows [max_seq / r, 512] (float, bf16 values)."""

    def __init__(self, cache, gen):
        self.c, r = cache, cache.ratio
        self.rows = (torch.randn(cache.max_seq // r, WIDTH, generator=gen) * 2.0).to(torch.bfloat16)
        cache.load_host(self.rows.float(), 0)  # (the sentinel every position keeps unless a write is its own)

    def put(self, start: int, lo: int, end: int, src: torch.Tensor) -> None:
        """Positions [lo, ...) <- src (their compressed rows in order, already masked; zero rows past it):
        update_padded_kv_cache writes the compressed rows [lo / r, ceil32(end) / r rounded up to 32 page rows (its
        valid clamp)), within the written chunk."""
        r = self.c.ratio
        a = lo // r
        b = min(-(-(-(-end // 32) * 32 // r) // 32) * 32, (lo + self.c.geo.chunk) // r)
        if src.shape[0] < b - a:
            src = torch.cat([src, torch.zeros(b - a - src.shape[0], src.shape[1], dtype=src.dtype)])
        self.rows[a:b] = src[: b - a]

    def check(self, what: str) -> None:
        """Every position's served row == the model's (records: the host packer's bytes; bf16: the bits). A row the
        mask zeroed is compared by value (the device's 0 x negative may keep the sign; the byte identity of those
        rows is the HEAD comparison's)."""
        n = self.c.max_seq
        zero = (self.rows == 0).all(dim=-1)
        if self.c.bfp4_served:
            got = self.c.served_bytes(n).to(torch.uint8)
            want = encode_rows(self.rows.float()).to(torch.uint8)
            assert got.shape == want.shape, (what, got.shape, want.shape)
            vals = (C.bfp4_rows_decode(got) != 0).any(dim=-1)
        else:
            got = self.c.to_host(n).to(torch.bfloat16)
            vals = (got != 0).any(dim=-1)
            got, want = got.view(torch.int16), self.rows.view(torch.int16)
            assert got.shape == want.shape, (what, got.shape, want.shape)
        diff = (got != want).any(dim=-1)
        bad = torch.where(zero, vals, diff).nonzero().flatten()
        r = self.c.ratio
        assert not bad.numel(), (
            f"{what}: {bad.numel()} of {want.shape[0]} served rows differ from the host model (positions "
            f"{[int(x) * r for x in bad[:6]]})"
        )


def _same_slab(what: str, cache, ref) -> None:
    """Byte identity with HEAD's path: every chip's whole slab (every slot row: nothing else touched either)."""
    for chip, (a, b) in enumerate(zip(cache.slab.host_rows(), ref.slab.host_rows())):
        bad = (a != b).any(dim=-1).nonzero().flatten()
        assert not bad.numel(), f"{what}: chip {chip}: {bad.numel()} local rows differ from HEAD's path, {bad[:6]}"


def _masked(nat: torch.Tensor, valid: int) -> torch.Tensor:
    """The device's mask (bf16 multiply by a 0 / 1 keep) of natural rows at or past ``valid``."""
    keep = (torch.arange(nat.shape[0]) < valid).to(torch.bfloat16).unsqueeze(-1)
    return nat.to(torch.bfloat16) * keep


def _delta(before: dict) -> dict:
    return {k: C.STATS[k] - before[k] for k in C.STATS}


def _pw1_common(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    if settings.get("STATIC_TABLES") != "off" or settings.get("HISTORY_GATHER") != "rows":
        pytest.skip("needs STATIC_TABLES=off HISTORY_GATHER=rows (load-time)")
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowTables

    cores.init_caps(mesh_device)
    _set(monkeypatch, HISTORY_FORMAT="bfp4", HISTORY_GATHER_HIDE="off")
    chunk = int(spec().get("target.chunk"))
    return chunk, WindowTables(mesh_device, chunk)


@mesh_parametrize
def test_records_single_writes(mesh_device, monkeypatch):
    """Aligned and unaligned single-request writes (TtCompressor.write, and write_records on the compressor's
    records), both ratios, both formats, vs the host model; every other position keeps its sentinel."""
    chunk, tables = _pw1_common(mesh_device, monkeypatch)
    mesh = mesh_device
    writes = [
        (0, chunk - 500),  # aligned, the last record partly pad
        (chunk, 2 * chunk),  # aligned, whole
        (2 * chunk + 1312, 3 * chunk + 1312 - 200),  # follow-up at 32 mod 64 (ratio 2: 16 rows off a tile)
        (3 * chunk + 2944, 4 * chunk + 2944),  # follow-up, a whole chunk across W blocks
        (5 * chunk + 1312, 6 * chunk),  # the last W block
    ]
    gen = torch.Generator().manual_seed(101)
    for ratio in (2, 1):
        comp = _comp(mesh, tables, ratio)
        for fmt in ("bfp4_rows", "bf16"):
            cache = _cache(mesh, tables, 6 * chunk, ratio, fmt, monkeypatch)
            ref = _cache(mesh, tables, 6 * chunk, ratio, fmt, monkeypatch)
            try:
                model = _Host(cache, gen)
                ref.load_host(model.rows.float(), 0)
                for w, (start, end) in enumerate(writes):
                    nat = (torch.randn(chunk // ratio, WIDTH, generator=gen) * 3.0).to(torch.bfloat16)
                    valid = end // ratio - start // ratio
                    t = _own(mesh, nat)
                    s0 = dict(C.STATS)
                    if fmt == "bfp4_rows" and w % 2:  # the compressor's records, then the write alone
                        rec = comp.records(t, valid)
                        assert _delta(s0)["encodes"] == 1
                        s1 = dict(C.STATS)
                        cache.write_records(rec, start, end)
                        d = _delta(s1)
                        assert d["encodes"] == 0 and d["row_moves"] > 0, ("the write encodes / moves", d)
                        ttnn.deallocate(rec)
                    else:
                        comp.write(t, t, start, end, _Caches(cache))
                        d = _delta(s0)
                        if fmt == "bfp4_rows":
                            assert d["encodes"] == 1 and d["row_moves"] > 0, ("one encode a chunk, then moves", d)
                        else:
                            assert d["encodes"] == 0 and d["row_moves"] == 0, ("bf16: no records", d)
                    rm = comp._gathered(t, valid)  # HEAD's write (TtCompressor.write's gathered path)
                    ref.write(rm, start, end)  # (a records cache encodes the server-order bf16 rows here: today's)
                    ttnn.deallocate(rm)
                    ttnn.deallocate(t)
                    model.put(start, start, end, _masked(nat, valid))
                    what = f"{fmt} ratio {ratio} write [{start}, {end})"
                    model.check(what)
                    _same_slab(what, cache, ref)
                    print(f"[compress_kv_served] PW.1 single {what}: == HEAD's path on every chip, the rest untouched")
            finally:
                cache.free()
                ref.free()


def _old_write_from(comp, t, start, lo, end, cache):
    """HEAD's TtCompressor._write_from for a table-less cache (test reference): the gathered bf16 rows masked,
    rotated by (lo - start) / r, masked again, written as bf16 rows at lo (a records cache encodes them in the
    write)."""
    from models.demos.deepseek_v41_flash_d_p.tt.cores import to_rm

    r = comp.ratio
    g = comp._gathered_tile(t, end // r - start // r)
    rm = to_rm(g, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rot = comp._rotate(rm, (lo - start) // r)
    tile = ttnn.to_layout(rot, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    masked = comp._mask_rows(tile, end // r - lo // r)
    shifted = to_rm(masked, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cache.write(shifted, lo, end, table=False)


@mesh_parametrize
def test_records_replay_write(mesh_device, monkeypatch):
    """DECODER_SKIP=decode's encoder replay (TtCompressor._write_from, global_write_start inside the chunk: a
    nonzero rotation): records moved and rotated as records == the host model == HEAD's bf16 path's records."""
    chunk, tables = _pw1_common(mesh_device, monkeypatch)
    mesh = mesh_device
    cases = [(chunk, chunk + 128, 2 * chunk - 300), (2 * chunk + 1312, 2 * chunk + 1312 + 640, 3 * chunk + 1312)]
    gen = torch.Generator().manual_seed(103)
    for ratio in (2, 1):
        comp = _comp(mesh, tables, ratio)
        for fmt in ("bfp4_rows", "bf16"):
            cache = _cache(mesh, tables, 4 * chunk, ratio, fmt, monkeypatch)
            ref = _cache(mesh, tables, 4 * chunk, ratio, fmt, monkeypatch)
            try:
                model = _Host(cache, gen)
                ref.load_host(model.rows.float(), 0)
                for start, lo, end in cases:
                    nat = (torch.randn(chunk // ratio, WIDTH, generator=gen) * 3.0).to(torch.bfloat16)
                    t = _own(mesh, nat)
                    s0 = dict(C.STATS)
                    comp._write_from(t, start, lo, end, cache)
                    d = _delta(s0)
                    if fmt == "bfp4_rows":
                        assert d["encodes"] == 1 and d["row_moves"] > 0, ("one encode a chunk, then moves", d)
                    _old_write_from(comp, t, start, lo, end, ref)  # (HEAD's path; a records cache encodes here)
                    ttnn.deallocate(t)
                    valid = end // ratio - start // ratio
                    model.put(start, lo, end, _masked(nat, valid)[(lo - start) // ratio :])
                    what = f"{fmt} ratio {ratio} replay [{start}, {end}) from {lo}"
                    model.check(what)
                    _same_slab(what, cache, ref)
                    print(f"[compress_kv_served] PW.1 {what}: exact, == HEAD's path on every chip, the rest untouched")
            finally:
                cache.free()
                ref.free()


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Pk:
    """The packed chunk the glued compressor reads: its segments and the current one (enter / leave)."""

    def __init__(self, segs):
        self.segs, self.cur = segs, None

    def enter(self, r):
        self.cur = r

    def leave(self, r):
        self.cur = None


class _Comp:
    """The compressor of a glued call: returns fresh copies of the chunk's rows (the call frees them)."""

    def __init__(self, mesh, tables, nat, knat):
        self.mesh, self.tables, self.nat, self.knat = mesh, tables, nat, knat

    def __call__(self, x, starts):
        return _own(self.mesh, self.nat), _own(self.mesh, self.knat, 128)


@mesh_parametrize
def test_records_packed_lanes(mesh_device, monkeypatch):
    """A packed chunk of 4 segments (lanes of S / 4 tokens; starts 0, 1 chunk + 1312, 3 chunks, 2 chunks + 64 with a
    replay from + 128; ends 17, 0, 300 and 40 rows short of their lane) through packed_glued.GluedCall._compress:
    write_lanes (PACKED_SEG_WRITES multi / per_segment) and the per-segment writes (PACKED_HOST_FAST off), both ratios,
    both formats. Each segment's cache == the host model (its lane's rows, masked by the per-segment keep, at its own
    positions; everything else its sentinel); under bfp4_rows one encode a chunk and lanes_ok on record caches."""
    chunk, tables = _pw1_common(mesh_device, monkeypatch)
    # (PW.1's encode of a compressor's bf16 rows: the fake compressor below returns them; the fused op's packed path,
    # KC.1, takes the op's unmasked records into the same move (MK.1's keep): the packed model units)
    _set(monkeypatch, COMPRESSOR_FUSED="off")
    from models.demos.deepseek_v41_flash_d_p.tt import ccl
    from models.demos.deepseek_v41_flash_d_p.tt import packed_glued as PG
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.cores import to_rm

    mesh = mesh_device
    lane = chunk // 4
    if lane % 32:
        pytest.skip(f"chunk {chunk}: 4 lanes of whole records")
    starts = [0, chunk + 1312, 3 * chunk, 2 * chunk + 64]
    used = [lane - 17, lane, lane - 300, lane - 40]
    gws = [0, 0, 0, 2 * chunk + 64 + 128]  # (segment 3: an encoder replay from global_write_start)
    off = [j * lane for j in range(4)]
    max_seq = 5 * chunk
    layer = 2
    gen = torch.Generator().manual_seed(107)
    for ratio in (2, 1):
        n = chunk // ratio
        for mode in ("multi", "per_segment", "slow"):
            for fmt in ("bfp4_rows", "bf16"):
                _set(monkeypatch, PACKED_SEG_WRITES="multi" if mode == "slow" else mode)
                caches, models, segs, refs = [], [], [], []
                try:
                    for j in range(4):
                        ckv = _cache(mesh, tables, max_seq, ratio, fmt, monkeypatch)
                        ik = _cache(mesh, tables, max_seq, ratio, fmt, monkeypatch, width=128, dedup=False)
                        caches.append(_Caches(ckv, ik))
                        models.append(_Host(ckv, gen))
                        refs.append(_cache(mesh, tables, max_seq, ratio, fmt, monkeypatch))
                        refs[-1].load_host(models[-1].rows.float(), 0)
                        seg = _NS(start=starts[j], gws=gws[j])
                        segs.append(
                            _NS(
                                start=starts[j],
                                run_end=starts[j] + used[j],
                                seg=seg,
                                lane=j,
                                state=_NS(compress={layer: caches[j]}),
                            )
                        )
                    if fmt == "bfp4_rows":
                        assert caches[0].ckv.lanes_ok(caches[1].ckv), "PW.1: lanes_ok on record caches"
                    nat = (torch.randn(n, WIDTH, generator=gen) * 3.0).to(torch.bfloat16)
                    knat = (torch.randn(n, 128, generator=gen)).to(torch.bfloat16)
                    pk = _Pk(segs)
                    key = ("pw1", ratio, mode, fmt, tuple(starts))
                    geo = _NS(
                        segs=segs,
                        off=off,
                        rows=used,
                        chunk=chunk,
                        mesh=mesh,
                        sp=mesh.shape[SP_AXIS],
                        key=lambda key=key: key,
                    )
                    call = PG.GluedCall.__new__(PG.GluedCall)
                    call.pk, call.geo, call.starts, call.dv, call.memo = pk, geo, None, None, {}
                    call.fast = mode != "slow"
                    call.model = _NS(mesh=mesh, write_from=lambda s, pk=pk: max(int(s), int(pk.cur.seg.gws)))
                    block = _NS(compressor=_Comp(mesh, tables, nat, knat), layer=layer)
                    s0 = dict(C.STATS)
                    call._compress(block, None)
                    d = _delta(s0)
                    if fmt == "bfp4_rows":
                        assert d["encodes"] == 1 and d["row_moves"] > 0, ("one encode a chunk, then moves", d)
                        lanes = d["lane_record_writes"]
                        assert lanes == (1 if call.fast else 0), ("write_lanes calls on records", lanes)
                    else:
                        assert d["encodes"] == 0 and d["row_moves"] == 0, ("bf16: no records", d)
                    # HEAD's packed write (every segment's own write of the masked gathered bf16 rows through its
                    # lane's index row; a records cache encodes them in the write: today's bfp4_rows path)
                    own = _own(mesh, nat)
                    gth = ccl.all_gather(own, 2, SP_AXIS) if mesh.shape[SP_AXIS] > 1 else own
                    mm_ = ttnn.multiply(gth, call._ckeep(n), dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    rm = to_rm(mm_, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for j in range(4):
                        refs[j].write(rm, max(starts[j], gws[j]), starts[j] + used[j], idx=call._srv(tables.geo, j))
                    for x in (own, gth, mm_, rm):
                        if x.is_allocated():
                            ttnn.deallocate(x)
                    keep = torch.zeros(n)
                    for o, k in zip(off, used):
                        keep[o * n // chunk : (o + k) * n // chunk] = 1.0
                    masked = nat * keep.to(torch.bfloat16).unsqueeze(-1)
                    what = f"{fmt} ratio {ratio} {mode}"
                    for j in range(4):
                        lo = max(starts[j], gws[j])
                        a = off[j] // ratio + (lo - starts[j]) // ratio
                        models[j].put(starts[j], lo, starts[j] + used[j], masked[a:])
                        models[j].check(f"{what} segment {j} [{lo}, {starts[j] + used[j]})")
                        _same_slab(f"{what} segment {j}", caches[j].ckv, refs[j])
                    print(f"[compress_kv_served] PW.1 packed {what}: 4 segments exact, each only its own positions")
                finally:
                    for c in caches:
                        c.ckv.free()
                        c.index_k.free()
                    for c in refs:
                        c.free()
