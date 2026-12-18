# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU proof that DSV41_HOSTLOOP_PARSE / VPRE / FILL / PREWAIT / PREFEED change no value the device gets or the adapter keeps: the real
``decode_forward`` -> ``_resolve_tail`` -> ``_spec_verify`` over the fake runners of hostloop_chain_harness.py, the same random plugin steps
with the flags off and on (B=16 and B=8 shapes; cut offers, padding rows, greedy rows, a k chosen from the confidences or given). Every
round's block, positions, force, sampler config, accept cap and spec2 counts, every returned id tensor and its verified drafts, and the
adapter's drafter bookkeeping at the end must be identical."""


import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests import hostloop_chain_harness as H
from models.demos.blackhole.deepseek_v41_flash.tt import hostloop as HLP
from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM

FLAGS = ("PREWAIT", "TABLE", "FILL", "PARSE", "VPRE", "PREFEED")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(SM.ttnn, "event_synchronize", lambda ev: None, raising=False)
    monkeypatch.setattr(HLP, "prefeed_ok", lambda *a, **k: True)  # (fake runners: no device tensors to check)
    monkeypatch.setitem(HLP._ENV, "KLAG", False)
    monkeypatch.setenv(
        "DSV41_HOSTLOOP_PREFEED_ADAPT", "0"
    )  # (the fakes' drafter is done at once: no wait to hide a feed in)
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


@pytest.mark.parametrize("B,seed", [(16, 5), (8, 6)])
def test_prefeed_reference_equals_host_fill(monkeypatch, B, seed):
    """The device-side draft copy of the prefeed (DESIGN 7), as its torch reference ``hostloop.prefeed_ref`` per mesh row, turns the block
    uploaded before the drafter ended (plugin tokens, placeholder draft columns) plus the drafter's read-back pack into exactly the block the
    host path verifies today (drafts filled by the host after the read-back), round after round, k = 3 / 5, cut offers included.
    """
    from models.demos.blackhole.deepseek_v41_flash.tt import generator_vllm as GV
    from models.demos.blackhole.deepseek_v41_flash.tt import lazy_draft as LZ

    for k in FLAGS:
        monkeypatch.setitem(HLP._ENV, k, False)
    seen = []
    real_fill = LZ.fill_block

    def fill(X, rows, spec_drafts, nv_eff, n):
        before = X.clone()
        real_fill(X, rows, spec_drafts, nv_eff, n)
        seen.append(dict(before=before, after=X.clone(), rows=list(rows), nv=list(nv_eff), n=n))

    monkeypatch.setattr(GV.LZ, "fill_block", fill)
    gen, ad = H.make_gen(B)
    rng = torch.Generator().manual_seed(seed)
    pos = torch.randint(1000, 900000, (B,), generator=rng)
    rows_mesh = 4
    prev = None  # (runner, its local row of each user) of the round whose drafter feeds the next block
    checked = 0
    for i in range(30):
        cut = (1, 6) if i % 3 == 1 else ()
        if prev is not None:
            r_prev = prev
            pk = [h.to_torch() for h in r_prev._tail[0]]  # (the pack rows the drafter of the previous round left)
        H.one_round(gen, ad, pos, rng, sp=H.sampling(B, seed=i), cut=cut)
        s = seen[-1]
        if prev is not None:
            n = s["n"]
            U = B // rows_mesh
            for r in range(rows_mesh):
                live = [(p_, rr_, int(s["nv"][i_])) for i_, p_, _pos, rr_ in s["rows"] if rr_ // U == r]
                params = HLP.prefeed_params(
                    [p_ % U for p_, _, _ in live], [rr_ % U for _, rr_, _ in live], [m for *_, m in live], U, U
                )
                ctrl_pre = torch.zeros(U * n, 32, dtype=torch.int32)
                ctrl_pre[:, 0] = s["before"][r * U : (r + 1) * U].reshape(-1).to(torch.int32)
                got = HLP.prefeed_ref(ctrl_pre, pk[r], params, n, U)
                assert torch.equal(got[:, 0], s["after"][r * U : (r + 1) * U].reshape(-1).to(torch.int32)), (i, r)
                checked += 1
        prev = [ad.runners[3], ad.runners[5]][int(s["n"] == 6)]
        pos.add_(3)
    assert checked == 29 * rows_mesh


@pytest.mark.parametrize("B,seed", [(16, 11), (8, 12)])
def test_prefeed_device_block_is_the_verified_block(monkeypatch, B, seed):
    """PREFEED on: the rounds after the first one are prefed (k chosen from the confidences, both candidates uploaded before the wait),
    part 0 is enqueued by pf_start, and the device ctrl the prefeed produced (uploaded block + the drafter-pack copy, simulated with
    prefeed_ref) is exactly the block and positions the round verifies; rounds with a given k fall back to the stock path.
    """
    calls, rec, state, _ = _drive(monkeypatch, True, B, seed)
    pf = [c for c in calls if c["prefed"]]
    assert len(pf) >= 25, len(pf)
    assert all(c["dev_match"] and c["started"] and c["p0"] for c in pf)
    assert all(not c["started"] for c in calls if not c["prefed"])


@pytest.mark.parametrize("B,seed", [(16, 13), (8, 14)])
def test_klag_prefeeds_one_k_before_the_wait(monkeypatch, B, seed):
    """KLAG on (with PREFEED): k is chosen before the drafter's read-back from the confidences already read, one block is uploaded and
    part 0 is enqueued before the wait (pf_start with allow_tail); the device block is still exactly the verified block. Tokens may differ
    from the stock k sequence: only the device-input identity of each round is checked."""
    monkeypatch.setitem(HLP._ENV, "KLAG", True)
    for k in FLAGS:
        monkeypatch.setitem(HLP._ENV, k, True)
    gen, ad = H.make_gen(B)
    rng = torch.Generator().manual_seed(seed)
    pos = torch.randint(1000, 900000, (B,), generator=rng)
    for i in range(30):
        H.one_round(gen, ad, pos, rng, sp=H.sampling(B, seed=i), cut=(1,) if i % 4 == 2 else ())
        pos.add_(3)
    calls = sorted(ad.runners[3].calls + ad.runners[5].calls, key=lambda c: c["t"])
    pf = [c for c in calls if c["prefed"]]
    assert len(pf) >= 25 and all(c["dev_match"] and c["started"] for c in pf)
    starts = [e for r in ad.runners.values() for e in r.pf if e[0] == "start"]
    assert starts and all(e[2] for e in starts)  # (every part 0 enqueued before the wait)
    uploads = sum(1 for r in ad.runners.values() for e in r.pf if e[0] == "upload")
    assert uploads == len(pf)  # (one block per round: the k is known)
    assert gen.spec_stats.get("klag", 0) >= 25


def test_prefeed_predicted_k_miss_falls_back(monkeypatch):
    """PREFEED feeds only the last chosen k (DSV41_HOSTLOOP_PREFEED_KS=last, the default). When the choice moves to the other k the round
    takes the stock path (the ctrl upload rewrites the block); every round's device inputs, outputs and the bookkeeping stay identical
    to the flags-off run, and the hits are fed blocks equal to what they verify."""
    state = {"n": 0}

    def alternating(self, conf, active, max_pos=None, bucket=None):
        state["n"] += 1
        return 5 if (state["n"] // 3) % 2 else 3

    monkeypatch.setattr(H.FakeAdapt, "choose", alternating)
    c0, r0, s0, g0 = _drive(monkeypatch, False, 16, 21)
    state["n"] = 0
    c1, r1, s1, g1 = _drive(monkeypatch, True, 16, 21)
    for x, y in zip(c0, c1):
        for k in ("X", "base", "force", "cap", "nv", "gp"):
            assert _eq(x[k], y[k]) or (x[k] is None and y[k] is None), k
    for (a0, v0), (a1, v1) in zip(r0, r1):
        assert _eq(a0, a1) and _eq(v0, v1)
    for k in s0:
        assert _eq(s0[k], s1[k]), k
    hits = [c for c in c1 if c["prefed"]]
    misses = [c for c in c1 if not c["prefed"]]
    assert hits and len(misses) >= 8
    assert all(c["dev_match"] for c in hits)


def test_prefeed_adapt_feeds_only_while_the_host_waits(monkeypatch):
    """DSV41_HOSTLOOP_PREFEED_ADAPT=1: while the drafter's event still takes a while (the host waits), rounds are fed; when the host gets
    there after the drafter ended (no wait), feeding stops after the wait EMA falls under the margin and resumes once the wait could hold
    the feed again; the device inputs stay identical to the flags-off run throughout."""
    import time as _t

    monkeypatch.setenv("DSV41_HOSTLOOP_PREFEED_ADAPT", "1")
    phase = {"wait": 0.003}
    monkeypatch.setattr(SM.ttnn, "event_synchronize", lambda ev: _t.sleep(phase["wait"]), raising=False)

    def drive(on):
        for k in FLAGS:
            monkeypatch.setitem(HLP._ENV, k, on)
        gen, ad = H.make_gen(16)
        rng = torch.Generator().manual_seed(31)
        pos = torch.randint(1000, 900000, (16,), generator=rng)
        fed = []
        for i in range(80):
            phase["wait"] = 0.0 if 20 <= i < 50 else 0.003
            n0 = gen.spec_stats.get("prefeed", 0)
            H.one_round(gen, ad, pos, rng, sp=H.sampling(16, seed=i))
            fed.append(gen.spec_stats.get("prefeed", 0) > n0)
            pos.add_(3)
        calls = sorted(ad.runners[3].calls + ad.runners[5].calls, key=lambda c: c["t"])
        return calls, fed, gen

    c0, _, _ = drive(False)
    c1, fed, gen = drive(True)
    for x, y in zip(c0, c1):
        for k in ("X", "base", "force", "cap", "nv"):
            assert _eq(x[k], y[k]) or (x[k] is None and y[k] is None), k
    assert all(fed[5:20])  # (waiting: fed)
    assert not any(fed[40:50])  # (no wait: stopped once the wait EMA fell under the margin)
    assert any(fed[55:80])  # (waiting again: resumed)
    assert gen.spec_stats.get("prefeed_skipped", 0) >= 10
    assert all(c["dev_match"] for c in c1 if c["prefed"])
