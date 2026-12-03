# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G0 (pone wire, CPU, no device): store_api.snapshot_n_carry, the wire hunk behind PONE_STORE_SNAP_AT=n (DSV41_PONE only). The final
carry of ANY n from P's served snapshot at cap = n // 64 x 64 plus the rows [cap, n) sent from their owner chips into a scratch leaves
the store's ring BIT-EQUAL to the select path (the mesh gather), for n in every class of n % 32 and n % 64 and for several owner patterns.
It allocates nothing. Without the switch, auto keeps the select path. On the store's CPU fakes (test_p_store_cpu: fake ttnn, P's window
stand-ins); the owner-only snapshot send is emulated block by block (zero / local / an owner chip's ring rows on every chip).

    PYTHONPATH=<tree> python -m pytest --noconftest -p no:cacheprovider -q tests/test_pone_wire_snapn_cpu.py
"""

import sys

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests.test_p_store_cpu import (  # noqa: F401 (fk: the store's fake ttnn fixture)
    COLS,
    _dmodel,
    _FakeWin,
    _need,
    _rep,
    _stub_p_window,
    _val,
    fk,
)


def _fake_send(fk, wc):
    """CHEAP_CCL's owner-only snapshot send (tt/snapshot_send.py): slab rows [32 b, 32 b + 32) of every chip <- zeros / the chip's own
    ring rows [rr, rr + 32) / chip o's (chip-linear) ring rows"""
    keys = fk._keys()
    calls = []

    def send(ring_t, slab, page0, blocks):
        _need(ring_t, slab)
        assert len(blocks) == 4 and page0 % 128 == 0, (blocks, page0)
        calls.append(tuple(blocks))
        for b, (kind, rr) in enumerate(blocks):
            for key in keys:
                o = page0 + 32 * b
                if kind == "zero":
                    slab.d[key][o : o + 32] = 0.0
                else:
                    src = key if kind == "local" else keys[int(kind)]
                    slab.d[key][o : o + 32] = ring_t.d[src][int(rr) : int(rr) + 32]

    wc.tables.snapshot_send = lambda: send
    return calls


def _setup(fk, monkeypatch, n, owners, snap_at):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    _stub_p_window(fk, monkeypatch)
    pc = sys.modules["models.demos.deepseek_v41_flash_d_p.tt.page_copy"]
    pc.on = lambda: True  # (POS_DYNAMIC=on)

    def page_copy(src, dst, s0, d0, n, nb=1, ss=0, ds=0, sp_stride=0):
        """pages = rows (ROW_MAJOR), whatever the fake's leading dims (the store's carry_buf is [1, 1, 128, w], the scratch [128, w])"""
        _need(src, dst)
        for k in dst.d:
            assert dst.d[k].is_contiguous() and src.d[k].is_contiguous()
            dst.d[k].view(-1, dst.d[k].shape[-1])[d0 : d0 + n] = src.d[k].view(-1, src.d[k].shape[-1])[s0 : s0 + n]

    pc.page_copy = page_copy
    monkeypatch.setenv("DS41_STORE", "paged")
    monkeypatch.delenv("PONE_STORE_CARRY_SRC", raising=False)
    if snap_at:
        monkeypatch.setenv("PONE_STORE_SNAP_AT", "n")
    else:
        monkeypatch.delenv("PONE_STORE_SNAP_AT", raising=False)
    settings.refresh()
    d = _dmodel(fk, 2, True, R=288)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    wc = _FakeWin(fk, n, owners, _val)
    calls = _fake_send(fk, wc)
    scratch = _rep(fk, torch.zeros(NB * 128, 8), [NB, 1, 128, 512])  # (one 128-row batch a layer)
    return d, st, wc, calls, scratch


def _ring(d, b, L, R=288, U=2):
    base = d.pool.ring_base(L) + (b % U) * R
    return {c: d.pool.pool.d[(b // U, c)][base : base + R].clone() for c in range(COLS)}


NB = 4
NS = [
    1,
    31,
    32,
    33,
    63,
    64,
    65,
    100,
    127,
    128,
    129,
    191,
    192,
    4128,
    4160,
    4161,
    4190,
    4192,
    4197,
    4223,
    5120 + 63,
    12800,
    12837,
    12863,
]


@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("owners", [[None], [3, 17, None, 30, 0, 9], [31, 5]])
def test_snapshot_n_carry_is_bit_equal_to_select(fk, monkeypatch, n, owners):
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    d, st, wc, calls, scratch = _setup(fk, monkeypatch, n, owners, snap_at=True)
    b, L = 5, 7
    aligned = n % 64 == 0
    # the switch's path: auto -> snapshot (aligned) or snapshot_n (any other n); the store's buffer, nothing allocated
    st.bind(b, None, 0, n)
    live0 = set(fk.live)
    rows, order, owned = store_api.final_carry(wc, n, st, scratch=scratch, batch=2)
    assert (order, owned) == ("snapshot", False) and rows is st.carry_buf
    k0 = fk._keys()[0]
    assert (
        float(scratch.d[k0][: 2 * 128].abs().sum()) == 0 and float(scratch.d[k0][3 * 128 :].abs().sum()) == 0
    )  # (only batch 2 written)
    assert len(calls) == (0 if aligned else 1)
    if not aligned:  # (the send moves only the blocks holding [cap, n): one, or two when n - cap > 32)
        cap = n // 64 * 64
        assert sum(k != "zero" for k, _ in calls[0]) == (1 if n - cap <= 32 else 2)
    st.put_carry(L, rows, n, order=order)
    assert set(fk.live) == live0
    st.finish()
    got = _ring(d, b, L)
    # the select path (the mesh gather + one select), the reference
    st.bind(b, None, 0, n)
    sel, order_s, owned_s = store_api.final_carry(wc, n, st, src="select")
    assert (order_s, owned_s) == ("natural", True)
    st.put_carry(L, sel, n, order=order_s)
    fk.deallocate(sel)
    st.finish()
    ref = _ring(d, b, L)
    for c in range(COLS):
        assert torch.equal(got[c], ref[c]), (n, owners, c)
    want = torch.zeros(288, 8)
    for p in range(max(0, n - 128), n):
        want[p % 288] = _val(p)
    assert torch.equal(ref[0], want)


@pytest.mark.parametrize("n", [4161, 4197, 100])
def test_without_the_switch_auto_keeps_the_select_path(fk, monkeypatch, n):
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    d, st, wc, calls, scratch = _setup(fk, monkeypatch, n, [31, 5], snap_at=False)
    st.bind(5, None, 0, n)
    rows, order, owned = store_api.final_carry(wc, n, st, scratch=scratch)
    assert (order, owned) == ("natural", True) and not calls
    fk.deallocate(rows)
    st.finish()
    # the switch on, no scratch (a caller that has none): the select path too
    monkeypatch.setenv("PONE_STORE_SNAP_AT", "n")
    st.bind(5, None, 0, n)
    rows, order, owned = store_api.final_carry(wc, n, st)
    assert (order, owned) == ("natural", True) and not calls
    fk.deallocate(rows)
    st.finish()


@pytest.fixture
def expect_error():
    """Local stand-in of the repo conftest fixture (this hardware-free file runs with ``--noconftest``; the repo conftest opens a device)."""
    import contextlib
    import re

    @contextlib.contextmanager
    def expect_error_(error, message=""):
        try:
            yield
        except error as e:
            assert re.search(message, str(e)), f"{e!r} does not match {message!r}"
        else:
            raise AssertionError(f"{error} not raised")

    return expect_error_


def test_snapshot_n_warm_and_refusals(fk, monkeypatch, expect_error):
    from models.demos.deepseek_v41_flash_d_p.tt import store_api

    d, st, wc, calls, scratch = _setup(fk, monkeypatch, 4161, [31, 5], snap_at=True)
    live0 = set(fk.live)
    store_api.snapshot_n_carry(
        wc, 0, st.carry_buf, scratch, warm=True
    )  # (warm: the programs, junk rows, nothing allocated)
    assert len(calls) == 1 and set(fk.live) == live0
    wc.ring.vend[(4160 // 32) % 6] = 4160  # (the block holding [4160, 4161) cut short)
    with expect_error(ValueError, "does not hold"):
        store_api.snapshot_n_carry(wc, 4161, st.carry_buf, scratch)
    wc.snap_cap = 4096  # (a stale snapshot: snapshot_n does not serve, auto falls back to select)
    assert not store_api.snapshot_n_serves(wc, 4161)
