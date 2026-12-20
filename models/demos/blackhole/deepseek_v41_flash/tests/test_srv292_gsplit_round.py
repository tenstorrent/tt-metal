# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: greedy rounds as the single trace (stock all-greedy round) vs as the split round with temperature 0 on every row
(DSV41_SRV292_GSPLIT), same inputs, plus same-path repeats as the determinism control.

Setup as tests/test_spec2_round.py (test_fusedec_round_prof._setup, synthetic GSM8K windows at fixed positions, no prefill; every run starts
from the same restored state). Per k in the runner set, ``SpecRunner.run`` for GSR_TOK tokens per user, in this order:
Single rounds first (GSR_DRAWS row assignments per k): one _round from the restored state as mono / split greedy / mono / split greedy;
per row the accept count and committed tokens compared (the decision a served round makes). Then multi-round runs:
  n1, n2   sample_cfg None: the mono trace (A + drafter in one), as the served all-greedy round
  g1, g2   the split round A | S | B1 | B2 with the GSPLIT config (temperature 0 / top_k 0 / top_p 1 per row, own generator)
Compared per round: accepted tokens a, accept counts m (and drafts d). GSR lines in the log, json at GSR_OUT:
  n1 vs n2 and g1 vs g2: the device's run-to-run determinism on each path; n1 vs g1: GSPLIT changes no token / count.
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from models.demos.blackhole.deepseek_v41_flash.tests.test_spec2_round import _first_diff

NTOK = int(os.environ.get("GSR_TOK", "144"))
KS = [int(k) for k in os.environ.get("GSR_KS", "3,5").split(",")]
OUT = os.environ.get("GSR_OUT", os.path.join(RP.OUT, "gsplit_round.json"))


def _log(m):
    print(f"GSR {m}", flush=True)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_srv292_gsplit_round(mesh_device):
    md = mesh_device
    B = RP.B
    gen, runner0, X0, base0 = RP._setup(md, None)
    spec = gen.spec
    master = spec.seedr if hasattr(spec, "seedr") else runner0
    assert not RP.REAL, "synthetic setup (FD_REAL=0)"
    Xw = torch.cat([X0, X0[:, :1].repeat(1, 8)], dim=1)[:, :8]
    snaps = None

    def fresh(k):
        nonlocal snaps
        if master.tid is None:
            master._capture_all(lambda nn: Xw[:, :nn], base0)
            snaps = master.dec.snapshot_states()
        master.dec.restore_states(snaps)
        for r_ in spec.runners.values():
            if r_.s2 is not None:
                r_.s2.qok[:] = False
        ttnn.synchronize_device(md)
        return Xw[:, : k + 1].clone(), base0.clone()

    res = {"B": B, "runs": {}, "single": {}}
    # single rounds from the restored state (no multi-round drift): mono, split greedy, mono, split greedy, per k and draw
    GREEDY = lambda: dict(
        temperature=[0.0] * B, top_k=[0] * B, top_p=[1.0] * B, gens=torch.Generator().manual_seed(0)
    )  # noqa: E731
    for k in KS:
        r = spec.runners[k]
        agg = {"mono_vs_mono": [0, 0], "split_vs_split": [0, 0], "mono_vs_split": [0, 0]}
        for draw in range(int(os.environ.get("GSR_DRAWS", "8"))):
            out = {}
            for kind in ("n1", "g1", "n2", "g2"):
                X, base = fresh(k)
                X = torch.roll(X, shifts=draw, dims=0)  # (another row assignment of the same windows per draw)
                r.sample_cfg = None if kind[0] == "n" else GREEDY()
                try:
                    a, mm, d = r._round(X, base, None, lazy_tail=False)
                finally:
                    r.sample_cfg = None
                out[kind] = (a.clone(), mm.clone())
            for name, (x, y) in (
                ("mono_vs_mono", ("n1", "n2")),
                ("split_vs_split", ("g1", "g2")),
                ("mono_vs_split", ("n1", "g1")),
            ):
                (a1, m1), (a2, m2) = out[x], out[y]
                # a row's committed tokens: a[:m+1] (accepted drafts + the bonus token)
                for b in range(B):
                    agg[name][1] += 1
                    agg[name][0] += int(
                        int(m1[b]) == int(m2[b]) and torch.equal(a1[b, : int(m1[b]) + 1], a2[b, : int(m2[b]) + 1])
                    )
        res["single"][k] = agg
        _log(
            f"single rounds B={B} k={k}: rows equal (accept count + committed tokens) "
            + ", ".join(f"{n} {v[0]}/{v[1]}" for n, v in agg.items())
        )
        json.dump(res, open(OUT, "w"), indent=1)
    for k in KS:
        r = spec.runners[k]
        got = {}
        for kind in ("n1", "g1", "n2", "g2"):
            X, base = fresh(k)
            rounds = []
            orig = r._round

            def rec(Xr, b_, force=None, lazy_tail=False, _o=orig):
                a, mm, d = _o(Xr, b_, force, lazy_tail)
                rounds.append((a.clone(), mm.clone(), None if d is None else d.clone(), None))
                return a, mm, d

            r._round = rec
            r.sample_cfg = (
                None
                if kind[0] == "n"
                else dict(temperature=[0.0] * B, top_k=[0] * B, top_p=[1.0] * B, gens=torch.Generator().manual_seed(0))
            )
            try:
                r.run(X, base, NTOK)
            finally:
                r.sample_cfg = None
                del r._round
            got[kind] = rounds
        users = list(range(B))
        cmp = {}
        for a, b in (("n1", "n2"), ("g1", "g2"), ("n1", "g1"), ("n2", "g2")):
            fd = _first_diff(got[a], got[b], users)
            tok_same = fd is None or fd[2] in ("drafts d", "conf")
            cmp[f"{a}_vs_{b}"] = dict(
                exact=fd is None, tokens_m_same=tok_same, first_diff=None if fd is None else [str(x) for x in fd]
            )
            _log(
                f"B={B} k={k} {a} vs {b}: rounds {len(got[a])}/{len(got[b])}, tokens + accept counts identical {tok_same}, all identical {fd is None}"
                + ("" if fd is None else f", first difference round {fd[0]} user {fd[1]} {fd[2]}")
            )
        res["runs"][k] = cmp
        json.dump(res, open(OUT, "w"), indent=1)
    sg = res["single"]
    det = all(
        v["mono_vs_mono"][0] == v["mono_vs_mono"][1] and v["split_vs_split"][0] == v["split_vs_split"][1]
        for v in sg.values()
    )
    ok = all(v["mono_vs_split"][0] == v["mono_vs_split"][1] for v in sg.values())
    _log(
        f"SUMMARY B={B}: single rounds from the restored state: each path repeats exactly {det}; split greedy == mono {ok} "
        "(multi-round runs above drift: the restore covers the decoder, not every drafter / host ring)"
    )
    assert det, "the mono path is not deterministic run to run (see GSR lines)"
    assert ok, "split greedy differs from mono"
