# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU check of DSV41_ENGRAM_NATIVE (tt/engram_native.py): the C rows loop writes the same bits as the shipped dequant
``(w.float() * s.float()).to(bfloat16)`` and as ``hostopt.FastRows``, for one layer (the DSV41_HOST1_SPLIT_A feed) and both layers in one
buffer (the packed feed), both lookup loops, 1-3 threads, out-of-range ids clipped like ``np.take(mode="clip")``; the runner factory keeps
the stock path when the flag is off or no compiler works; the C n-gram hash gives the ids and history writes of ``hostopt.FastNgramHash``
(and falls back to it on a token mask or an out-of-range id / position)."""

import os
import random
import types

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import engram_native as EN
from models.demos.blackhole.deepseek_v41_flash.tt import hostopt


def _tables(n_rows, seed):
    g = torch.Generator().manual_seed(seed)
    tabs, mods = {}, {}
    for j, lid in enumerate((1, 14)):
        w = torch.randint(0, 256, (n_rows, 256), dtype=torch.uint8, generator=g)
        s = torch.randint(0, 256, (n_rows, 8), dtype=torch.uint8, generator=g)
        w[0] = torch.arange(256, dtype=torch.uint8)  # every fp8 byte: zeros, subnormals, NaN (0x7f / 0xff), the max
        s[0] = torch.tensor([127, 1, 0, 254, 255, 200, 60, 128], dtype=torch.uint8)
        s[1] = torch.tensor([0, 1, 127, 254, 255, 200, 60, 128], dtype=torch.uint8)  # e8m0 extremes, 255 = NaN
        w[1] = torch.arange(256, dtype=torch.uint8).flip(0)
        tabs[lid] = types.SimpleNamespace(w=w.view(torch.float8_e4m3fn), s=s.view(torch.float8_e8m0fnu), in_ram=True)
        mods[lid] = types.SimpleNamespace(layer_hash_index=j)
    return types.SimpleNamespace(tables=tabs, engram=types.SimpleNamespace(mods=mods))


def _shipped(hr, hashes, lids):
    T = hashes.shape[0] * hashes.shape[1]
    out = []
    for lid in lids:
        j = hr.engram.mods[lid].layer_hash_index
        t = hr.tables[lid]
        flat = torch.from_numpy(np.clip(np.ascontiguousarray(hashes[:, :, j, :]).reshape(-1), 0, t.w.shape[0] - 1))
        v = t.w[flat].float().unflatten(-1, (-1, 32)) * t.s[flat].float().unsqueeze(-1)
        out.append(v.flatten(-2).to(torch.bfloat16).reshape(T, -1))
    return torch.cat(out, dim=-1).view(torch.int16)


@pytest.fixture(scope="module")
def built():
    """The shipped library (an image), else one built for this test run (a dev tree)."""
    if EN.load() is None:
        os.environ["DSV41_ENGRAM_NATIVE_JIT"] = "1"
        EN._LIB.update(lib=None, hash=None, tried=False)
        try:
            if EN.load() is None:
                pytest.skip("no C compiler on this host")
        finally:
            os.environ.pop("DSV41_ENGRAM_NATIVE_JIT", None)
    return True


@pytest.mark.parametrize("lids", [(1,), (14,), (1, 14)])
def test_native_rows_bit_identical(built, monkeypatch, lids):
    hr = _tables(700, 5)
    rng = np.random.default_rng(11)
    monkeypatch.setitem(hostopt.ACTIVE, "WARM", True)
    monkeypatch.setattr(hostopt, "ROWS_NT", 1)
    for B, n in ((1, 2), (4, 4), (8, 4), (8, 6), (16, 4), (16, 6), (3, 5)):
        T = B * n
        for rep in range(3):
            hashes = rng.integers(0, 700, (B, n, 2, 24), dtype=np.int64)
            hashes[0, 0, :, :2] = [0, 1]  # the special rows
            if rep == 2:  # out of range on both sides: clipped like np.take(mode="clip")
                hashes[-1, -1, :, :3] = [-5, 700, 10**12]
            want = _shipped(hr, hashes, lids)
            if rep < 2:  # (FastRows' torch path does not clip; real ids are always in range)
                stock = hostopt.FastRows(hr, lids)(hashes).reshape(T, -1).view(torch.int16)
                assert torch.equal(stock, want), (B, n, rep)
            for simd, thr, ch in (
                (0, 1, 64),
                (1, 1, 64),
                (1, 1, 0),
                (1, 1, 5),
                (1, 1, 1000),
                (0, 2, 0),
                (1, 2, 64),
                (1, 3, 7),
            ):
                if True:
                    nr = EN.NativeRows(hr, lids, threads=thr, simd=simd, ch=ch)
                    got = nr(hashes)
                    assert got.shape == (T, 1, 1, len(lids) * 24 * 256) and got.dtype == torch.bfloat16
                    assert torch.equal(got.reshape(T, -1).view(torch.int16), want), (lids, B, n, rep, simd, thr, ch)


def test_native_rows_reuses_its_buffer(built):
    hr = _tables(64, 1)
    rng = np.random.default_rng(2)
    nr = EN.NativeRows(hr, (1,))
    a = nr(rng.integers(0, 64, (4, 4, 2, 24), dtype=np.int64))
    p = a.data_ptr()
    h2 = rng.integers(0, 64, (4, 4, 2, 24), dtype=np.int64)
    b = nr(h2)
    assert b.data_ptr() == p  # same contract as FastRows: a view of a reused buffer, valid until the next call
    assert torch.equal(b.reshape(16, -1).view(torch.int16), _shipped(hr, h2, (1,)))


def _fresh(monkeypatch, tmp_path, **env):
    monkeypatch.setattr(EN, "_LIB", {"lib": None, "hash": None, "tried": False})
    monkeypatch.setattr(EN, "LIB_NAME", "no-such-lib.so")  # (a dev tree may hold a built library next to the module)
    monkeypatch.setenv("DSV41_ENGRAM_NATIVE_DIR", str(tmp_path))
    for k in ("DSV41_ENGRAM_NATIVE_LIB", "DSV41_ENGRAM_NATIVE_JIT", "DSV41_ENGRAM_CC"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_factory_flag_and_fallback(built, monkeypatch, tmp_path):
    hr = _tables(16, 0)
    monkeypatch.delenv("DSV41_ENGRAM_NATIVE", raising=False)
    assert type(EN.rows(hr, [1])) is hostopt.FastRows
    monkeypatch.setenv("DSV41_ENGRAM_NATIVE", "1")
    # no library and no JIT (production without the shipped library): the stock classes, no compiler run
    _fresh(monkeypatch, tmp_path, DSV41_ENGRAM_CC=str(tmp_path / "must-not-run"))
    assert type(EN.rows(hr, [1])) is hostopt.FastRows and not list(tmp_path.glob("*.so"))
    # JIT with no working compiler: the stock classes
    _fresh(monkeypatch, tmp_path, DSV41_ENGRAM_NATIVE_JIT="1", DSV41_ENGRAM_CC=str(tmp_path / "no-such-cc"))
    assert type(EN.rows(hr, [1])) is hostopt.FastRows
    # JIT with a compiler: the native classes, the library in the cache directory
    _fresh(monkeypatch, tmp_path, DSV41_ENGRAM_NATIVE_JIT="1")
    r = EN.rows(hr, [1])
    assert type(r) is EN.NativeRows and r.usable()
    assert (tmp_path / f"dsv41_engram_{EN._tag()}.so").exists()


def test_build_step_and_stale_library(built, monkeypatch, tmp_path):
    """The image build step writes a library the loader takes; a library built from another source is refused."""
    import subprocess
    import sys

    out = tmp_path / "shipped.so"
    r = subprocess.run(
        [sys.executable, "-m", EN.__name__, "--build", "--out", str(out)], capture_output=True, text=True
    )
    assert r.returncode == 0 and out.exists(), r.stderr[-400:]
    _fresh(monkeypatch, tmp_path, DSV41_ENGRAM_NATIVE_LIB=str(out))
    assert EN.load() is not None and EN._LIB["hash"] is not None
    stale = tmp_path / "stale.so"
    monkeypatch.setattr(EN, "_tag", lambda: "0123456789ab")
    EN.build(str(stale))
    monkeypatch.undo()
    _fresh(monkeypatch, tmp_path, DSV41_ENGRAM_NATIVE_LIB=str(stale))
    assert EN.load() is None


class _Layout:
    def __init__(self, ng):
        self.max_ngram_size = ng


class _HState:
    """Synthetic NgramHashState: int64 wrap-around multipliers (negative ones too), DEAD entries in the token map."""

    def __init__(self, rows, cap, ng=4, layers=2, heads=8, vocab=300, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.layout = _Layout(ng)
        self.DEAD, self.pad_id = -1, 2
        self.token_map = torch.randint(0, 50, (vocab,), generator=g)
        self.token_map[::37] = self.DEAD
        self.cache = torch.full((rows, cap), self.pad_id, dtype=torch.long)
        self.multipliers = torch.randint(-(2**62), 2**62, (layers, ng), generator=g)
        self.primes = torch.randint(10007, 384000000, (layers, ng - 1, heads), generator=g)
        self.offsets = torch.randint(0, 5000, (layers, (ng - 1) * heads), generator=g)


def test_native_hash_matches_fast_hash(built):
    rnd = random.Random(3)
    for trial in range(80):
        R = rnd.choice([1, 4, 16])
        n_users = min(rnd.choice([1, 4, 8, 16]), R)
        ng = rnd.choice([2, 3, 4])
        sa, sb = _HState(R, 600, ng=ng, seed=trial), _HState(R, 600, ng=ng, seed=trial)
        old, new = hostopt.FastNgramHash(sa), EN.NativeNgramHash(sb)
        assert new.fn is not None
        g = torch.Generator().manual_seed(trial)
        pos = [0] * R
        for w in range(rnd.choice([1, 3, 6])):
            L = rnd.choice([1, 4, 6, 32])
            ids = torch.randint(-300, 300, (n_users, L), generator=g)  # negative ids index from the end, like numpy
            if rnd.random() < 0.3:
                ids[:, 1:] = ids[:, :1]
            rowsel = torch.tensor(rnd.sample(range(R), n_users))
            start = torch.tensor([pos[int(r)] for r in rowsel])
            kw = {"rows": rowsel} if rnd.random() < 0.6 else {}
            if not kw:
                start = torch.tensor([pos[i] for i in range(n_users)])
            if rnd.random() < 0.15:
                kw["token_mask"] = torch.rand(n_users, L, generator=g) > 0.3  # numpy path
            x, y = old(ids, start, **kw), new(ids, start, **kw)
            assert y.dtype == x.dtype == np.int64 and np.array_equal(x, y), (trial, w)
            assert torch.equal(sa.cache, sb.cache), (trial, w, "history")
            use = rowsel.tolist() if "rows" in kw else list(range(n_users))
            for r, s0 in zip(use, start.tolist()):
                pos[r] = s0 + L


def test_native_hash_out_of_range_like_numpy(built):
    for bad in ("id", "pos"):
        sa, sb = _HState(4, 64), _HState(4, 64)
        old, new = hostopt.FastNgramHash(sa), EN.NativeNgramHash(sb)
        ids = torch.randint(0, 300, (2, 4))
        start = torch.tensor([3, 5])
        if bad == "id":
            ids[1, 2] = 300
        else:
            start[1] = 62
        errs = []
        for h in (old, new):
            try:
                h(ids, start)
                errs.append(None)
            except IndexError as e:
                errs.append(type(e))
        assert errs[0] is IndexError and errs == [errs[0], errs[0]], (bad, errs)


def test_hash_factory(monkeypatch):
    monkeypatch.delenv("DSV41_ENGRAM_NATIVE", raising=False)
    assert type(EN.ngram_hash(_HState(2, 16))) is hostopt.FastNgramHash
    monkeypatch.setenv("DSV41_ENGRAM_NATIVE", "1")
    if EN.load() is not None:  # (the library of the ``built`` fixture, when an earlier test loaded it)
        assert type(EN.ngram_hash(_HState(2, 16))) is EN.NativeNgramHash


@pytest.mark.parametrize("B,n", [(4, 4), (8, 6), (16, 4), (16, 6)])
def test_runner_feeds_flag_on_equal_off(built, monkeypatch, B, n):
    """SpecRunner's split-A feed (ctrl, then each Engram layer's rows) and packed feed upload the same bytes, and leave the same token
    history, with DSV41_ENGRAM_NATIVE on and off (host1's fake decoder / host rows)."""
    import copy

    from models.demos.blackhole.deepseek_v41_flash.tests import test_host1_cpu as H1

    monkeypatch.setitem(hostopt.ACTIVE, "ENGRAM", True)
    monkeypatch.setitem(hostopt.ACTIVE, "PACK", True)
    monkeypatch.setitem(hostopt.ACTIVE, "PREFETCH", False)
    monkeypatch.setitem(hostopt.ACTIVE, "WARM", True)
    monkeypatch.setattr(hostopt, "ROWS_NT", 1)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        hr_off = H1._host_rows(seed=B + n)
        hr_on = copy.copy(hr_off)
        hr_on.engram = types.SimpleNamespace(hash=copy.deepcopy(hr_off.engram.hash), mods=hr_off.engram.mods)
        for split in (True, False):
            logs = {}
            for on, hr in ((False, hr_off), (True, hr_on)):
                if on:
                    monkeypatch.setenv("DSV41_ENGRAM_NATIVE", "1")
                else:
                    monkeypatch.delenv("DSV41_ENGRAM_NATIVE", raising=False)
                log = logs[on] = []
                r = H1._runner(hr, B, n, log)
                r.dec.split_a = split
                for it in range(5):
                    X, base = H1._blocks(B, n, 7 * B + n + it)
                    r._feed(X, base)
                kinds = {type(o).__name__ for o in r.__dict__.get("_frl", {}).values()} | {
                    type(o).__name__ for o in r.__dict__.get("_frs", {}).values()
                }
                assert kinds == ({"NativeRows"} if on else {"FastRows"}), (on, kinds)
                assert type(r._fast_hash()).__name__ == ("NativeNgramHash" if on else "FastNgramHash")
            a, b = logs[False], logs[True]
            assert len(a) == len(b) and [e[0] for e in a] == [e[0] for e in b]
            for x, y in zip(a, b):
                for u, v in zip(x[1:], y[1:]):
                    if isinstance(u, torch.Tensor):
                        assert u.dtype == v.dtype and torch.equal(
                            u.view(torch.int16) if u.dtype == torch.bfloat16 else u,
                            v.view(torch.int16) if v.dtype == torch.bfloat16 else v,
                        ), (split, x[0])
                    else:
                        assert u == v, (split, x[0])
        assert torch.equal(hr_off.engram.hash.cache, hr_on.engram.hash.cache)
    finally:
        torch.set_num_threads(threads)


def test_switch_file(monkeypatch, tmp_path):
    sw = tmp_path / "sw"
    monkeypatch.setenv("DSV41_ENGRAM_NATIVE_SWITCH", str(sw))
    monkeypatch.setenv("DSV41_ENGRAM_NATIVE", "1")
    monkeypatch.setattr(EN, "_SW", {"t": 0.0, "v": None})
    assert EN.on()  # no file: the env value
    sw.write_bytes(b"0")
    EN._SW["t"] = 0.0
    assert not EN.on()
    sw.write_bytes(b"1\n")
    assert not EN.on()  # (re-read at most every 0.5 s)
    EN._SW["t"] = 0.0
    assert EN.on()
