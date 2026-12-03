# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device; a stub ttnn is enough): ENGRAM_TABLE=shared (pone Engram sharing, tail 12-03, relpf/pone/audit_tail.md "Engram
sharing"): P reads rel7's raw table per chunk and gives the resident packed table's bytes (bit-exact both sides); the table is read
at every gather (a table that moves into RAM is followed); refused without an installed table or with another table's shape. And
DS41DeviceState.note_tokens with a shared tail source (one history): the shared tail is used, the check mode raises on a difference."""

import types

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
