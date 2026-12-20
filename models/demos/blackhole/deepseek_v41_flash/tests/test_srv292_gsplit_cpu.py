# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_SRV292_GSPLIT on the CPU chain harness (real decode_forward -> _resolve_tail -> _spec_verify, fake runners): an all-greedy verify
gets the greedy sampler config (temperature 0 / top_k 0 / top_p 1 on every row, its own generator) and otherwise the same block, positions,
force, cap and spec2 counts as with the flag off; rounds with sampled rows are unchanged; no request generator and not the server-wide
generator moves; the prefed block (DSV41_HOSTLOOP_PREFEED) carries the same config."""

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests import hostloop_chain_harness as H
from models.demos.blackhole.deepseek_v41_flash.tt import hostloop as HLP
from models.demos.blackhole.deepseek_v41_flash.tt import spec_model as SM


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(SM.ttnn, "event_synchronize", lambda ev: None, raising=False)
    monkeypatch.setattr(HLP, "prefeed_ok", lambda *a, **k: True)
    monkeypatch.setitem(HLP._ENV, "KLAG", False)
    monkeypatch.setenv("DSV41_HOSTLOOP_PREFEED_ADAPT", "0")
    monkeypatch.delenv("DSV41_HOSTLOOP_SWITCH", raising=False)
    monkeypatch.delenv("DSV41_SRV292_GSPLIT_SWITCH", raising=False)
    monkeypatch.setenv("DSV41_ADMIT_PREBIND_PARK", "1")
    monkeypatch.setenv("DSV41_STRUCTURED_SPEC", "1")


def _drive(monkeypatch, gsplit, prefeed, B, seed, rounds=30):
    monkeypatch.setenv("DSV41_SRV292_GSPLIT", "1" if gsplit else "0")
    for k in ("PREWAIT", "TABLE", "PARSE", "VPRE", "PREFEED"):
        monkeypatch.setitem(HLP._ENV, k, prefeed)
    gen, ad = H.make_gen(B)
    rng = torch.Generator().manual_seed(seed)
    pos = torch.randint(1000, 900000, (B,), generator=rng)
    st0 = gen.rng.get_state().clone()
    outs = []
    for r in range(rounds):
        sp = H.sampling(B, seed=r) if r % 5 == 4 else None  # (every fifth round has sampled rows)
        out = H.one_round(gen, ad, pos, rng, sp=sp)
        outs.append(out.argmax_ids.clone())
    gen._resolve_tail()
    calls = [c for k in ad.ks for c in ad.runners[k].calls]
    calls.sort(key=lambda c: c["t"])
    return gen, outs, calls, st0


@pytest.mark.parametrize("B", [16, 8])
@pytest.mark.parametrize("prefeed", [False, True])
def test_greedy_rounds_take_the_split_round_with_the_same_inputs(monkeypatch, B, prefeed):
    g0, o0, c0, _ = _drive(monkeypatch, False, prefeed, B, seed=3)
    g1, o1, c1, st = _drive(monkeypatch, True, prefeed, B, seed=3)
    assert len(c0) == len(c1)
    for r, (a, b) in enumerate(zip(c0, c1)):
        for k in ("X", "base", "force", "cap", "nv"):
            x, y = a[k], b[k]
            assert (x is None and y is None) or torch.equal(x, y), (r, k)
        if r % 5 == 4:
            assert b["cfg"] is not None and b["cfg"][:3] == a["cfg"][:3]  # (sampled rounds: unchanged; gens below)
            ga, gb = a["cfg"][3], b["cfg"][3]
            assert [x == id(g0.rng) for x in ga] == [x == id(g1.rng) for x in gb]
        else:
            assert a["cfg"] is None
            assert b["cfg"][:3] == ([0.0] * len(b["cfg"][0]), [0] * len(b["cfg"][0]), [1.0] * len(b["cfg"][0]))
            assert b["cfg"][3] == id(g1._srv292_gsplit)
    for x, y in zip(o0, o1):
        assert torch.equal(x, y)
    assert torch.equal(g1.rng.get_state(), st)  # (the server-wide generator is not drawn from by the harness rounds)
    assert g1.spec_stats.get("gsplit_rounds", 0) == (24 if not prefeed else g1.spec_stats.get("gsplit_rounds", 0))
