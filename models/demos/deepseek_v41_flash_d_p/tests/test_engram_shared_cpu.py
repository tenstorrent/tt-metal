# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device; a stub ttnn is enough): ENGRAM_TABLE=shared (pone Engram sharing, tail 12-03, relpf/pone/audit_tail.md "Engram
sharing"): P reads rel7's raw table per chunk and gives the resident packed table's bytes (bit-exact both sides); the table is read
at every gather (a table that moves into RAM is followed); refused without an installed table or with another table's shape. And
DS41DeviceState.note_tokens with a shared tail source (one history): the shared tail is used, the check mode raises on a difference."""

import types

import numpy as np
import pytest
import torch

from models.demos.deepseek_v41_flash_d_p.tt import engram as E
from models.demos.deepseek_v41_flash_d_p.tt import engram_bfp8 as EB

N, DIM, V, LAYER = 4096, 256, 1000, 1


def _table(seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (N, DIM), generator=g, dtype=torch.int64).to(torch.uint8)
    w[(w & 0x7F) == 0x7F] = 0x3C  # (no e4m3 NaN)
    s = torch.randint(118, 136, (N, DIM // 32), generator=g, dtype=torch.int64).to(torch.uint8)  # e8m0 2^-9 .. 2^8
    return types.SimpleNamespace(dim=DIM, num_rows=N, weight=w, scale=s, ckpt=None)


class _Hasher:
    """a stand-in n-gram hasher with P's interface: 3 tail ids, 8 heads x 3 n-gram sizes = 24 rows a token"""

    tail_len, n_heads = 3, 8
    token_map = torch.arange(V, dtype=torch.int64)

    def new_tail(self):
        return torch.full((self.tail_len,), -1, dtype=torch.int64)

    def hashes(self, ids, layer, tail):
        comp = torch.cat([tail.long(), self.token_map[ids.long()]])
        s = ids.shape[0]
        cols = []
        for j in range(24):
            a, b = comp[3 : 3 + s], comp[3 - 1 - j % 3 : 3 - 1 - j % 3 + s]
            cols.append(((a + 2) * (31 + j) + (b + 2) * (7 + 3 * j) + layer) % N)
        return torch.stack(cols, 1), comp[-3:].clone()


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("DS41_ENGRAM_HOST_IMPL", "numba")
    yield
    E.install_shared(None)


def _rows(table, mode="shared"):
    return E.TtEngramRows(None, _Hasher(), table, LAYER, mode=mode, threads=4, rows_format="bfp8")


def test_shared_bytes_equal_the_resident_packed_table(env):
    table = _table()
    calls = []
    clone = (table.weight.clone(), table.scale.clone())  # (rel7's copy: other memory, same bytes)

    def provider(layer):
        calls.append(layer)
        return clone

    E.install_shared(provider)
    r = _rows(table)
    assert r.packed is None  # (no table of P's own)
    g = torch.Generator().manual_seed(3)
    tokens = torch.randint(0, V, (640,), generator=g)
    tokens[-40:] = -1  # (engine pad)
    tail = torch.tensor([5, -1, 7])
    exps, mags, new_tail = r.host_bfp8(tokens, tail)
    h, ref_tail = _Hasher().hashes(tokens[:600], LAYER, tail)
    packed = EB.pack_rows_torch(table.weight, table.scale)  # (the resident table = pack_rows of the bytes)
    pk = torch.cat([packed[0].view(N, 16), packed[1].view(N, DIM)], 1)  # [N, 272]: 16 exponent bytes + 256 magnitudes
    want = pk[h]  # [600, 24, 272]
    assert torch.equal(exps[:600].view(600, 24, 16), want[..., :16])
    assert torch.equal(mags[:600].view(600, 24, DIM), want[..., 16:])
    assert int(exps[600:].abs().sum()) == 0 and int(mags[600:].abs().sum()) == 0
    assert torch.equal(new_tail, ref_tail) and calls == [LAYER, LAYER]  # (ctor check + the gather)
    # exact rows too (the bf16 path reads the same table)
    rows, _ = r.host_rows(tokens, tail)
    ref = table.weight[h].view(torch.float8_e4m3fn).float().view(600, 24, 8, 32) * table.scale[h].view(
        torch.float8_e8m0fnu
    ).float().unsqueeze(-1)
    assert torch.equal(rows[:600].float(), ref.view(600, -1))


def test_shared_follows_the_table_it_is_given(env):
    """the table is read at every gather: a table that moved into RAM (rel7's load_ram swaps its tensors) is followed"""
    table = _table()
    state = {"t": (table.weight, table.scale)}
    E.install_shared(lambda layer: state["t"])
    r = _rows(table)
    tokens = torch.randint(0, V, (64,), generator=torch.Generator().manual_seed(1))
    a = r.host_bfp8(tokens, _Hasher().new_tail())
    other = _table(seed=9)
    state["t"] = (other.weight, other.scale)
    b = r.host_bfp8(tokens, _Hasher().new_tail())
    assert not torch.equal(a[1], b[1])
    state["t"] = (table.weight.clone(), table.scale.clone())
    c = r.host_bfp8(tokens, _Hasher().new_tail())
    assert torch.equal(a[0], c[0]) and torch.equal(a[1], c[1])


def test_shared_refused_without_a_table_or_with_another_shape(env):
    table = _table()
    E.install_shared(None)
    with pytest.raises(RuntimeError, match="no shared table"):  # allow-pytest.raises: host error, G0
        _rows(table)
    E.install_shared(lambda layer: (table.weight[:-1], table.scale[:-1]))
    with pytest.raises(ValueError, match="P expects"):  # allow-pytest.raises: host error, G0
        _rows(table)
    E.install_shared(lambda layer: (table.weight.view(torch.float8_e4m3fn), table.scale))
    with pytest.raises(ValueError, match="uint8"):  # allow-pytest.raises: host error, G0
        _rows(table)


def test_engram_tail_own_and_shared():
    """DS41DeviceState.note_tokens' per-layer tail (tt/engram.engram_tail): the own tail from P's raw-id history (the image sentinel's
    map entry DEAD), the shared one when a source is given (one history), the check raising on a difference"""
    tm = torch.arange(V + 1, dtype=torch.int64) * 3
    tm[V] = -1  # (the image sentinel V: DEAD, as vision_p.enable_engram_sentinel)
    rows = types.SimpleNamespace(
        new_tail=lambda: torch.full((3,), -1, dtype=torch.int64), hasher=types.SimpleNamespace(token_map=tm)
    )
    hist = torch.zeros(4096, dtype=torch.int64)
    ids = torch.arange(100, 200)
    ids[40:50] = V  # (an image span)
    hist[:100] = ids
    assert E.engram_tail(hist, 0, rows).tolist() == [-1, -1, -1]  # (sequence start)
    assert E.engram_tail(hist, 2, rows).tolist() == [-1, 300, 303]
    assert E.engram_tail(hist, 64, rows).tolist() == tm[ids[61:64]].tolist()
    assert E.engram_tail(hist, 50, rows).tolist() == [-1, -1, -1]  # (right after the image: DEAD)
    src = lambda start, n: torch.tensor([7, 8, 9])[:n]  # noqa: E731
    assert E.engram_tail(hist, 64, rows, src).tolist() == [7, 8, 9]  # (the shared tail is used)
    with pytest.raises(RuntimeError, match="from rel7's history"):  # allow-pytest.raises: host error, G0
        E.engram_tail(hist, 64, rows, src, check=True, layer=1)
    good = lambda start, n: tm[hist[start - n : start]]  # noqa: E731
    assert E.engram_tail(hist, 64, rows, good, check=True).tolist() == tm[ids[61:64]].tolist()


class _Mesh:
    def get_num_devices(self):
        return 4


def _tp_rows(monkeypatch, table):
    """a shared-mode TtEngramRows with HOST_HIDE's TP staging faked: per slot a list of 4 chips' uint8 views; uploads recorded"""
    r = _rows(table)
    r.mesh = _Mesh()
    bufs = {}

    def staging(q, slot=0):
        if (q, slot) not in bufs:
            nbytes = q * r.width * 17 // 16
            views = [torch.zeros(nbytes, dtype=torch.uint8) for _ in range(4)]
            bufs[(q, slot)] = (("host", slot), views, tuple(v.numpy() for v in views))
        return bufs[(q, slot)]

    monkeypatch.setattr(r, "_staging_tp", staging)
    monkeypatch.setattr(
        r, "_hashes", lambda ids, tail, fast=False, threads=None: r.hasher.hashes(ids, r.layer, tail.long())
    )
    ups = []
    monkeypatch.setattr(
        E, "_COPY_TO_DEVICE", lambda host, dev: ups.append([v.clone() for v in bufs[(160, host[1])][1]])
    )
    return r, ups


def test_prepack_hit_uploads_the_same_bytes_and_a_miss_recomputes(env, monkeypatch):
    """ENGRAM_PREPACK: fill_tp of the prepacked tokens + tail only uploads (the prepack's slot-1 staging, written by the same _host_tp);
    the bytes equal a plain fill_tp's; other tokens / tail = a miss, recomputed into slot 0 (the same bytes as without any prepack)
    """
    from concurrent.futures import ThreadPoolExecutor

    table = _table()
    E.install_shared(lambda layer: (table.weight, table.scale))
    r, ups = _tp_rows(monkeypatch, table)
    pool = ThreadPoolExecutor(1)
    g = torch.Generator().manual_seed(5)
    tok = torch.randint(0, V, (640,), generator=g)
    tok[-17:] = 0xFFFFFFFF  # (pad past the chunk's end, as natural_ids writes it)
    tail = torch.tensor([3, -1, 9])
    plain = r.fill_tp("dev", tok, tail)
    want = ups[-1]
    assert "prepacked" not in plain
    r.prepack_submit(pool, tok.clone(), tail.clone())
    hit = r.fill_tp("dev", tok, tail)
    assert hit.get("prepacked") == 1.0 and "pre_total" in hit
    assert all(torch.equal(a, b) for a, b in zip(ups[-1], want))  # (bit-identical tiles)
    other = tok.clone()
    other[5] = (other[5] + 1) % V
    r.prepack_submit(pool, other, tail.clone())  # (a mispredicted next chunk)
    miss = r.fill_tp("dev", tok, tail)
    assert miss.get("prepack_miss") == 1.0 and all(torch.equal(a, b) for a, b in zip(ups[-1], want))
    r.prepack_submit(pool, tok.clone(), torch.tensor([3, -1, 8]))  # (another tail)
    assert r.fill_tp("dev", tok, tail).get("prepack_miss") == 1.0
    pool.shutdown()


# ------------------------------------------------------------------ ENGRAM_SHARED_JOB=one: the one-call raw-table job (C++)
def _raw_hasher(seed=4, sentinel=True):
    """an EngramHasher with small synthetic constants (rows < N) and, like vision_p.enable_engram_sentinel, an image sentinel id
    whose compressed id is DEAD (its positions read zero rows)"""
    from models.demos.deepseek_v41_flash_d_p.reference.ngram import DEAD, EngramHasher

    g = torch.Generator().manual_seed(seed)
    m, h = 4, 8
    tm = torch.randint(0, 50_000, (V + 1,), generator=g)
    if sentinel:
        tm[V] = DEAD
    primes = torch.randint(100, 170, (2, m - 1, h), generator=g)
    offsets = torch.cat([torch.zeros(2, 1, dtype=torch.int64), primes.view(2, -1)[:, :-1].cumsum(-1)], -1)
    assert int((offsets + primes.view(2, -1)).max()) <= N
    return EngramHasher(
        layer_ids=(1, 14),
        max_ngram_size=m,
        n_heads=h,
        token_map=tm,
        pad_id=2,
        multipliers=torch.randint(1, 2**61, (2, m), generator=g) * 2 + 1,
        primes=primes,
        offsets=offsets,
    )


def _strided_table(seed=0, wild=False):
    """the table's bytes in wider rows (any row stride: rel7's tensors are views). ``wild``: every scale byte 0..254 (tiny scales: the
    fast pack's fallback), groups of only +-0, groups of tiny subnormals next to large values"""
    t = _table(seed)
    if wild:
        g = torch.Generator().manual_seed(seed + 77)
        t.scale = torch.randint(0, 255, (N, DIM // 32), generator=g, dtype=torch.int64).to(torch.uint8)
        t.scale[::7] = torch.randint(0, 9, (len(range(0, N, 7)), DIM // 32), generator=g, dtype=torch.int64).to(
            torch.uint8
        )
        t.weight[::5, :16] = 0
        t.weight[1::5, 16:32] = 0x80  # (-0)
        t.weight[2::5, 32:48] = torch.randint(0, 8, (len(range(2, N, 5)), 16), generator=g, dtype=torch.int64).to(
            torch.uint8
        )
    wb = torch.zeros(N, DIM + 40, dtype=torch.uint8)
    sb = torch.zeros(N, DIM // 32 + 5, dtype=torch.uint8)
    wb[:, 24 : 24 + DIM], sb[:, 3 : 3 + DIM // 32] = t.weight, t.scale
    return t, wb[:, 24 : 24 + DIM], sb[:, 3 : 3 + DIM // 32]


def _packed_np(table):
    """the resident packed table as resident_bfp8 builds it: the numba pack (the C++ pack's reference; the pure-torch
    pack_rows_torch differs only where a group's largest exponent + scale is < 0, scale bytes < 9: it wraps where numba clamps at 0)
    """
    e, m = EB.pack_rows(table.weight, table.scale, threads=4)
    return torch.cat([e.view(N, 16), m.view(N, DIM)], 1).contiguous().numpy()


@pytest.mark.parametrize(
    "threads,fast,wild", [(1, True, False), (8, True, False), (8, False, False), (8, True, True), (3, False, True)]
)
def test_fill_job_raw_equals_fill_job_over_the_packed_table(threads, fast, wild):
    """fill_job_raw (rel7's raw bytes, gather + pack + tile fused) == fill_job over the packed table: every chip's bytes and the
    new tail; engine pad ends the valid prefix; image positions (DEAD) read zero rows; int32 ids; explicit valid; a fresh tail;
    strided table rows; a wrong want_tail raises"""
    from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as cpp

    hs = _raw_hasher()
    t, w, sc = _strided_table(wild=wild)
    packed = _packed_np(t)
    chips, q = 4, 160
    s = chips * q
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, V, (s,), generator=g)
    img = ids.clone()
    img[100:164] = V  # (an image span: DEAD rows)
    img[300] = V
    padded = img.clone()
    padded[s - 77 :] = 0xFFFFFFFF
    short = ids.clone()
    short[2:] = -1  # (2 real tokens: valid < tail_len)
    tail = hs.token_map[torch.tensor([7, 8, 9])].clone()
    cases = [
        (ids, tail, None),
        (img, tail, None),
        (padded, tail, None),
        (short, hs.new_tail(), None),
        (img.to(torch.int32), hs.new_tail(), None),
        (img, tail, 333),
        (ids, tail, 0),
    ]
    for c, (tok, tl, valid) in enumerate(cases):
        outs_a = tuple(np.full(q * 24 * DIM * 17 // 16, 0xA5, dtype=np.uint8) for _ in range(chips))
        outs_b = tuple(np.full(q * 24 * DIM * 17 // 16, 0x5A, dtype=np.uint8) for _ in range(chips))
        ta, _ = cpp.fill_job(hs, 1, tok, tl, packed, outs_a, q, threads, valid)
        tb, times = cpp.fill_job_raw(hs, 1, tok, tl, w, sc, outs_b, q, threads, valid, fast=fast)
        assert all(np.array_equal(a, b) for a, b in zip(outs_a, outs_b)), c
        assert np.array_equal(ta, tb), (c, ta, tb)
        assert set(times) == {"hash", "lookup_pack"}
        cpp.fill_job_raw(
            hs, 1, tok, tl, w, sc, outs_b, q, threads, valid, want_tail=torch.from_numpy(ta)
        )  # (the check passes)
    outs = tuple(np.zeros(q * 24 * DIM * 17 // 16, dtype=np.uint8) for _ in range(chips))
    with pytest.raises(AssertionError):  # allow-pytest.raises: host error, G0
        cpp.fill_job_raw(hs, 1, ids, tail, w, sc, outs, q, threads, want_tail=hs.new_tail())
    # a table too small for the hashed rows: refused before any byte is written
    small_w, small_s = w[: N // 8], sc[: N // 8]
    before = [o.copy() for o in outs]
    with pytest.raises(AssertionError, match="out of range"):  # allow-pytest.raises: host error, G0
        cpp.fill_job_raw(hs, 1, ids, tail, small_w, small_s, outs, q, threads)
    assert all(np.array_equal(a, b) for a, b in zip(before, outs))


def _cpp_rows(monkeypatch, table, hs):
    """a shared-mode TtEngramRows over a real (synthetic) EngramHasher, HOST_HIDE's TP staging faked as in _tp_rows"""
    r = E.TtEngramRows(None, hs, table, LAYER, mode="shared", threads=4, rows_format="bfp8")
    r.mesh = _Mesh()
    bufs = {}

    def staging(q, slot=0):
        if (q, slot) not in bufs:
            nbytes = q * r.width * 17 // 16
            views = [torch.zeros(nbytes, dtype=torch.uint8) for _ in range(4)]
            bufs[(q, slot)] = (("host", slot), views, tuple(v.numpy() for v in views))
        return bufs[(q, slot)]

    monkeypatch.setattr(r, "_staging_tp", staging)
    ups = []
    monkeypatch.setattr(
        E, "_COPY_TO_DEVICE", lambda host, dev: ups.append([v.clone() for v in bufs[(160, host[1])][1]])
    )
    return r, ups


def test_fill_tp_one_call_equals_split_and_prepack(env, monkeypatch):
    """TtEngramRows.fill_tp with ENGRAM_SHARED_JOB=one (one C++ call) == split (torch gather + pack_rows + tile_bytes, the es arms'
    path; its gather now gives image positions zero rows) == the resident packed table's bytes; the prepack job uses the one call
    too and a hit uploads the same bytes; the timers are the packed path's (hash, lookup_pack, upload)"""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("DS41_ENGRAM_HOST_IMPL", "cpp")
    hs = _raw_hasher()
    t, w, sc = _strided_table()
    E.install_shared(lambda layer: (w, sc))
    r, ups = _cpp_rows(monkeypatch, t, hs)
    g = torch.Generator().manual_seed(6)
    tok = torch.randint(0, V, (640,), generator=g)
    tok[200:260] = V  # (an image span)
    tok[-17:] = 0xFFFFFFFF
    tail = hs.token_map[torch.tensor([3, 4, 5])].clone()
    monkeypatch.setenv("DS41_ENGRAM_SHARED_JOB", "one")
    assert r._raw_job()
    one = r.fill_tp("dev", tok, tail)
    want = ups[-1]
    assert {"hash", "lookup_pack", "upload"} <= set(one) and "pack" not in one
    monkeypatch.setenv("DS41_ENGRAM_SHARED_JOB", "split")
    assert not r._raw_job()
    split = r.fill_tp("dev", tok, tail)
    assert "pack" in split and all(torch.equal(a, b) for a, b in zip(ups[-1], want))
    # the resident packed table's bytes (the eb arms' path)
    from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as cpp

    outs = tuple(np.zeros(160 * 24 * DIM * 17 // 16, dtype=np.uint8) for _ in range(4))
    cpp.fill_job(hs, LAYER, tok, tail, _packed_np(t), outs, 160, 4)
    assert all(np.array_equal(a.numpy(), b) for a, b in zip(want, outs))
    # prepack with the one call: a hit only uploads, same bytes
    monkeypatch.setenv("DS41_ENGRAM_SHARED_JOB", "one")
    pool = ThreadPoolExecutor(1)
    r.prepack_submit(pool, tok.clone(), tail.clone())
    hit = r.fill_tp("dev", tok, tail)
    assert hit.get("prepacked") == 1.0 and "pre_lookup_pack" in hit
    assert all(torch.equal(a, b) for a, b in zip(ups[-1], want))
    pool.shutdown()
