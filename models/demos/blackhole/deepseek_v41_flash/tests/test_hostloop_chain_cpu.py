# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU proof that DSV41_HOSTLOOP_PARSE / VPRE / FILL / PREWAIT change no value the device gets or the adapter keeps: the real
``decode_forward`` -> ``_resolve_tail`` -> ``_spec_verify`` over the fake runners of hostloop_chain_harness.py, the same random plugin steps
with the flags off and on (B=16 and B=8 shapes; cut offers, padding rows, greedy rows, a k chosen from the confidences or given). Every
round's block, positions, force, sampler config, accept cap and spec2 counts, every returned id tensor and its verified drafts, and the
adapter's drafter bookkeeping at the end must be identical."""


import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests import hostloop_chain_harness as H
from models.demos.blackhole.deepseek_v41_flash.tt import hostloop as HLP
from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM

FLAGS = ("PREWAIT", "TABLE", "FILL", "PARSE", "VPRE")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(SM.ttnn, "event_synchronize", lambda ev: None, raising=False)
    monkeypatch.delenv("DSV41_HOSTLOOP_SWITCH", raising=False)
    monkeypatch.setenv("DSV41_ADMIT_PREBIND_PARK", "1")
    monkeypatch.setenv("DSV41_STRUCTURED_SPEC", "1")


def _drive(monkeypatch, on, B, seed, rounds=40):
    for k in FLAGS:
        monkeypatch.setitem(HLP._ENV, k, on)
    gen, ad = H.make_gen(B)
    rng = torch.Generator().manual_seed(seed)
    pos = torch.randint(1000, 900000, (B,), generator=rng)
    rec = []
    for i in range(rounds):
        sp = H.sampling(B, seed=i, greedy_rows=(1, 5) if i % 3 == 0 else ())
        cut = (2, 7) if i % 4 == 1 else ()
        kk = (3, 5)[i % 2] if i % 5 == 2 else None
        vo = H.one_round(gen, ad, pos, rng, kk=kk, sp=sp, cut=cut)
        rec.append((vo.argmax_ids.clone(), getattr(vo.argmax_ids, "verified_drafts", None)))
        pos.add_(torch.randint(1, 6, (B,), generator=rng))
    gen._resolve_tail()
    calls = sorted(ad.runners[3].calls + ad.runners[5].calls, key=lambda c: c["t"])
    state = dict(
        n=gen.book.n.clone(),
        drafts=gen.spec_drafts.clone(),
        conf=gen.spec_conf.clone(),
        last=gen.spec_last.clone(),
        has=gen.spec_has.clone(),
        choose=dict(gen.choose_hist),
        noted=list(ad.noted),
        khist=dict(ad.k_hist),
    )
    rng_id = id(gen.rng)
    return calls, rec, state, rng_id


def _eq(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


@pytest.mark.parametrize("B,seed", [(16, 1), (16, 2), (8, 3), (8, 4)])
def test_flags_change_no_value(monkeypatch, B, seed):
    c0, r0, s0, g0 = _drive(monkeypatch, False, B, seed)
    c1, r1, s1, g1 = _drive(monkeypatch, True, B, seed)
    assert len(c0) == len(c1) == 40
    for x, y in zip(c0, c1):
        for k in ("X", "base", "force", "cap", "nv", "gp"):
            assert _eq(x[k], y[k]) or (x[k] is None and y[k] is None), k
        t0, k0, p0, gs0 = x["cfg"]
        t1, k1, p1, gs1 = y["cfg"]
        assert (t0, k0, p0) == (t1, k1, p1)
        assert [g == g0 for g in gs0] == [g == g1 for g in gs1]  # (the server generator at the same runner rows)
    for (a0, v0), (a1, v1) in zip(r0, r1):
        assert _eq(a0, a1) and _eq(v0, v1)
    for k in s0:
        assert _eq(s0[k], s1[k]), k


def test_parse_equals_torch_unpack():
    """``hostloop.parse_tail`` vs SpecRunner.finish_tail's torch unpack, with and without the confidence half, every mesh-row layout."""
    for rows, U, conf in [(4, 4, True), (4, 2, True), (4, 1, True), (4, 4, False), (1, 8, True)]:
        g = torch.Generator().manual_seed(rows * 10 + U)
        B, n = rows * U, H.BLOCK * U
        packs = [
            torch.randint(0, 129280, (1, 2 * n if conf else n), generator=g, dtype=torch.int32) for _ in range(rows)
        ]
        if conf:
            for p in packs:
                p[:, n:] = torch.randint(0, 65536, (1, n), generator=g, dtype=torch.int32)
        hs = [H._H(p) for p in packs]
        v = torch.cat([h.to_torch().reshape(1, -1) for h in hs]).long()
        d_ref = v[:, :n].reshape(rows, H.BLOCK, U).permute(0, 2, 1).reshape(B, H.BLOCK)
        rest = v[:, n:]
        c_ref = rest.reshape(rows, H.BLOCK, U).permute(0, 2, 1).reshape(B, H.BLOCK).float() / 65535.0 if conf else None
        d, c = HLP.parse_tail(hs, rows, U, B, H.BLOCK)
        assert d.dtype == d_ref.dtype and torch.equal(d, d_ref)
        assert (c is None and c_ref is None) or (c.dtype == c_ref.dtype and torch.equal(c, c_ref))
    assert (
        HLP.parse_tail([H._H(torch.zeros(1, 10, dtype=torch.bfloat16))], 1, 1, 1, 5) is None
    )  # (not integer: torch path)


def test_vpre_raises_like_stock(monkeypatch):
    """A row whose user is not live (never prefilled) raises the same error with and without VPRE."""
    errs = []
    for on in (False, True):
        for k in FLAGS:
            monkeypatch.setitem(HLP._ENV, k, on)
        gen, ad = H.make_gen(16)
        rng = torch.Generator().manual_seed(9)
        pos = torch.full((16,), 5000)
        H.one_round(gen, ad, pos, rng, sp=H.sampling(16))
        gen.slots.live.discard(gen.slots.phys[3])
        try:
            H.one_round(gen, ad, pos, rng, sp=H.sampling(16))
        except RuntimeError as e:
            errs.append(str(e))
    assert len(errs) == 2 and errs[0] == errs[1] and "never prefilled" in errs[0]
