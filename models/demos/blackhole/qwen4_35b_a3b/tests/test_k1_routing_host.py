# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-MOE smoke helpers (CPU only): routing generators keep their promises; ``check_pack`` accepts the golden and rejects every single-output corruption;
the golden agrees with the host packing of the S1U path on every routing case (incl. sentinel ids)."""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.prefill.k1_routing import (
    CASES,
    E_LOC,
    HOT_OFFSETS,
    E,
    K,
    check_pack,
    make_routing,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_pack import LocalRoutedGather as G
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import moe as pm

LO = 128


def _local(ids):
    return (ids >= LO) & (ids < LO + E_LOC)


@pytest.mark.parametrize("t", [32, 544])
def test_routing_cases_keep_their_promises(t):
    for case in CASES:
        ids, sc = make_routing(case, t, LO)
        assert (
            ids.shape == (t, K) and sc.shape == (t, K) and sc.dtype == torch.bfloat16 and bool((sc.float() > 0).all())
        )
        if case != "sentinel":
            assert bool((ids < E).all()) and all(
                len(set(r.tolist())) == K for r in ids
            ), case  # distinct experts per token
        if case == "nonlocal":
            assert not bool(_local(ids).any())
        if case == "one_expert":
            assert bool((_local(ids).sum(1) == 1).all()) and bool((ids == LO + 5).any(1).all())
        if case == "skew90" and t >= 544:
            hot = {LO + o for o in HOT_OFFSETS}
            assert sum(set(r.tolist()) == hot for r in ids) / t > 0.85
        if case == "sentinel":
            assert bool((ids >= E).any()) and bool((ids == 65535).any() or t < 544)


def _perfect_outputs(gold, t, x_host):
    rows, counts, offsets, ri, w = gold
    m = G.capacity(t, K, E_LOC)
    buf = torch.zeros(m, x_host.shape[1], dtype=torch.bfloat16)
    for row, tok in rows.items():
        buf[row] = x_host[tok]
    return dict(
        h_counts=counts.reshape(1, E).clone(),
        h_offsets=offsets.reshape(1, E).clone(),
        h_ri=ri.clone(),
        h_w=w.clone(),
        h_buf=buf,
    )


@pytest.mark.parametrize("case", CASES)
def test_check_pack_accepts_golden_and_rejects_corruption(case):
    t = 128
    ids, sc = make_routing(case, t, LO)
    gold = G.golden(ids, sc, list(range(LO, LO + E_LOC)), E)
    x_host = torch.randn(t, 64).to(torch.bfloat16)
    good = _perfect_outputs(gold, t, x_host)
    assert check_pack(**good, gold=gold, x_host=x_host)["ok"]
    if not gold[0]:  # nonlocal: nothing local, no row to corrupt
        assert gold[1].sum() == 0 and bool((gold[3] == G.SKIP_ROW).all())
        return
    for key, edit in (
        ("h_counts", lambda v: v.__setitem__((0, LO), v[0, LO] + 1)),
        ("h_offsets", lambda v: v.__setitem__((0, LO + 1), v[0, LO + 1] + 32)),
        ("h_ri", lambda v: v.__setitem__((0, 0), v[0, 0] ^ 1)),
        ("h_w", lambda v: v.__setitem__((0, 0), v[0, 0] + 1)),
        ("h_buf", lambda v: v.__setitem__(next(iter(gold[0])), v[next(iter(gold[0]))] + 1)),
    ):
        bad = {k: v.clone() for k, v in good.items()}
        edit(bad[key])
        assert not check_pack(**bad, gold=gold, x_host=x_host)["ok"], key


@pytest.mark.parametrize("case", CASES)
def test_golden_matches_host_packing_on_every_case(case):
    t = 256
    ids, sc = make_routing(case, t, LO)
    rows, counts, offsets, ri, w = G.golden(ids, sc, list(range(LO, LO + E_LOC)), E)
    p = pm.pack_unified(ids, LO)
    assert torch.equal(counts[LO : LO + E_LOC], p["counts"])
    loc = _local(ids)
    assert torch.equal(ri[loc], p["rowpos"][loc]) and bool((ri[~loc] == G.SKIP_ROW).all())
    assert bool((w[~loc] == 0).all()) and torch.equal(w[loc], sc[loc])
    assert G.capacity(t, K, E_LOC) > p["spare"]
