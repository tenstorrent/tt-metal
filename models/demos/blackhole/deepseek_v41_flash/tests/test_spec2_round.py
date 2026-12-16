# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: spec2 Stage B (DSV41_SPEC2_SAMPLED) off / on over real decoding of the 40-layer model.

Setup as tests/test_fusedec_round_prof.py (``_setup``, FD_* variables; FD_REAL=1, FD_PROMPTS = a prompt json); the Stage B buffers are allocated
in every arm (DSV41_SPEC2_ALLOC=1) and the flag is switched at capture time: per arm the spec traces are released, and every run starts from a
fresh prefill + drafter seeding of the same prompts (same state in every arm). Per arm (S2R_ARMS, default off,on,off,on) and k in the runner
set (3, 5), three served-path runs of ``SpecRunner.run`` (the split round A | S | B1 | B2 with sampled rows):
  g  every row greedy (temperature 0): tokens, accept counts and drafts of every round must equal the first off arm's (greedy rows bit-exact);
  m  even users greedy, odd users sampled: the greedy users' tokens / accept counts compared with the first off arm (mixed batches);
  s  every row sampled (temperature S2R_T, top-p S2R_P, a seeded generator per user): accept counts per position, tokens per round, round ms
     (host-inclusive ``_round`` walls of the run) and the device wall of A + S + B1 + B2 replayed back to back.
Results: S2R_OUT (json) and S2R lines in the log.
Env: S2R_ARMS, S2R_TOK (tokens per user per run, default 384), S2R_T (1.0), S2R_P (0.95), S2R_KS (3,5), plus FD_* of test_fusedec_round_prof.py.
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP

ARMS = os.environ.get("S2R_ARMS", "off,on,off,on").split(",")
NTOK = int(os.environ.get("S2R_TOK", "384"))
TEMP = float(os.environ.get("S2R_T", "1.0"))
TOPP = float(os.environ.get("S2R_P", "0.95"))
KS = [int(k) for k in os.environ.get("S2R_KS", "3,5").split(",")]
OUT = os.environ.get("S2R_OUT", os.path.join(RP.OUT, "spec2_round.json"))


def _log(m):
    print(f"S2R {m}", flush=True)


def _cfg(kind, B):
    if kind == "g":
        return dict(temperature=0.0, top_k=1, top_p=1.0, gens=torch.Generator().manual_seed(7))
    gens = [torch.Generator().manual_seed(1000 + b) for b in range(B)]
    if kind == "s":
        return dict(temperature=TEMP, top_k=0, top_p=TOPP, gens=gens)
    return dict(
        temperature=[0.0 if b % 2 == 0 else TEMP for b in range(B)],
        top_k=[1 if b % 2 == 0 else 0 for b in range(B)],
        top_p=[1.0 if b % 2 == 0 else TOPP for b in range(B)],
        gens=gens,
    )


def _dev_wall(md, r, reps=20, outer=3):
    """A + S + B1 + B2 of the bound bucket replayed back to back (the last round's parameters), ms per round."""

    def once():
        ttnn.execute_trace(md, r.tid_a, cq_id=0, blocking=False)
        if r.s2_on:
            ttnn.execute_trace(md, r.tid_s2, cq_id=0, blocking=False)
        else:
            r.tid_s.replay()
        if r.split_tail:
            ttnn.execute_trace(md, r.tid_b1, cq_id=0, blocking=False)
            ttnn.execute_trace(md, r.tid_b2, cq_id=0, blocking=False)
        else:
            ttnn.execute_trace(md, r.tid_b, cq_id=0, blocking=False)

    for _ in range(3):
        once()
    ttnn.synchronize_device(md)
    ms = []
    for _ in range(outer):
        t = time.perf_counter()
        for _ in range(reps):
            once()
        ttnn.synchronize_device(md)
        ms.append((time.perf_counter() - t) / reps * 1e3)
    return statistics.median(ms)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_spec2_round(mesh_device):
    from models.common.sampling import SamplingParams
    from models.tt_transformers.tt.common import preprocess_inputs_prefill

    assert RP.REAL, "FD_REAL=1"
    os.environ["DSV41_SPEC2_ALLOC"] = "1"
    os.environ.setdefault("DSV41_SPEC2_STATS", "1")
    md = mesh_device
    B = RP.B
    gen, _, _, _ = RP._setup(md, None)
    spec = gen.spec
    assert hasattr(spec, "runners") and all(
        k in spec.runners for k in KS
    ), f"runner set {list(getattr(spec, 'runners', {}))}"
    args = gen.fd_args
    # (the prompt file read directly: simple_text_demo.load_inputs creates a context cache dir inside the read-only image tree)
    rows = json.load(open(RP.PROMPTS))
    prompts = [rows[b % len(rows)]["prompt"] for b in range(B)]
    toks, _, pos, _ = preprocess_inputs_prefill(
        prompts[:B], args.tokenizer, [args], instruct=True, max_generated_tokens=NTOK + 64, max_prefill_len=RP.MAX_CTX
    )
    toks = torch.stack(toks).view(B, -1)
    lens = torch.as_tensor(pos).long()
    kw = dict(
        prompt_lens=pos, sampling_params=SamplingParams(temperature=0, top_k=1, top_p=1.0), enable_trace=True, chunk=512
    )
    gen.prefill_forward_text(toks, **kw)  # (compile / trace capture of the prefill)
    _log(f"B={B} prompt lens {lens.tolist()} arms {ARMS} ks {KS} tokens/user {NTOK} T {TEMP} top-p {TOPP}")

    def fresh(k):
        first, _ = gen.prefill_forward_text(toks, **kw)
        first = first.view(-1)[:B]
        X, base = spec.seed(
            toks, lens, first
        )  # (after a release: compile + capture of every runner of the set with the arm's flag)
        seedr = spec.seedr
        Xk = torch.cat([X[:, :1], seedr.d_final[:, :k]], dim=1)
        ttnn.synchronize_device(md)
        return Xk, base

    res = {"B": B, "arms": [], "lens": lens.tolist()}
    ref = {}
    ok = True
    for ai, arm in enumerate(ARMS):
        on = arm == "on"
        os.environ["DSV41_SPEC2_SAMPLED"] = "1" if on else "0"
        spec.release()
        arec = {"arm": arm, "i": ai, "runs": []}
        for k in KS:
            r = spec.runners[k]
            for kind in ("g", "m", "s"):
                X, base = fresh(k)
                assert r.s2_on == on or r.tid_s2 is None, (r.s2_on, on)
                rounds = []
                orig = r._round

                def rec(Xr, b_, force=None, lazy_tail=False, _o=orig):
                    a, mm, d = _o(Xr, b_, force, lazy_tail)
                    rounds.append((a.clone(), mm.clone(), None if d is None else d.clone()))
                    return a, mm, d

                r._round = rec
                r.spec2_stats = {"rule": 0, "match": 0, "greedy": 0}
                r.sample_cfg = _cfg(kind, B)
                try:
                    out, st = r.run(X, base, NTOK)
                finally:
                    r.sample_cfg = None
                    del r._round
                mt = torch.tensor([m for h in r.m_hist for m in h])
                pge = [float((mt >= j).float().mean()) for j in range(0, k + 1)]
                alpha = [pge[j] / pge[j - 1] if pge[j - 1] > 0 else float("nan") for j in range(1, k + 1)]
                item = dict(
                    k=k,
                    kind=kind,
                    rounds=st["rounds"],
                    round_ms=st["round_ms"],
                    tok_per_round=st["tok_per_round"],
                    p_ge=pge[1:],
                    alpha=alpha,
                    stats=dict(r.spec2_stats) if r.s2 is not None else None,
                )
                if kind == "s":
                    item["dev_ms"] = _dev_wall(md, r)
                key = (k, kind)
                if kind in ("g", "m"):
                    users = range(B) if kind == "g" else range(0, B, 2)
                    sig = [(out[b], r.m_hist[b]) for b in users]
                    dr = [d[list(users)].tolist() for _, _, d in rounds if d is not None] if kind == "g" else None
                    if key not in ref:
                        ref[key] = (sig, dr)
                        item["same_as_ref"] = None
                    else:
                        same = sig == ref[key][0] and (dr is None or dr == ref[key][1])
                        item["same_as_ref"] = same
                        ok &= same
                arec["runs"].append(item)
                _log(
                    f"arm {arm}#{ai} k={k} {kind}: rounds {st['rounds']} round_ms {st['round_ms']:.2f} tok/round {st['tok_per_round']:.3f} "
                    f"alpha {[round(x, 3) for x in alpha]} dev_ms {item.get('dev_ms', float('nan')):.2f} same {item.get('same_as_ref')} stats {item['stats']}"
                )
        res["arms"].append(arec)
        json.dump(res, open(OUT, "w"), indent=1)

    # summary: per k the mean of the off / on arms
    summ = {}
    for k in KS:
        for arm in ("off", "on"):
            its = [it for a in res["arms"] if a["arm"] == arm for it in a["runs"] if it["k"] == k and it["kind"] == "s"]
            if its:
                summ[f"k{k}_{arm}"] = dict(
                    round_ms=statistics.mean(i["round_ms"] for i in its),
                    dev_ms=statistics.mean(i["dev_ms"] for i in its),
                    tok_per_round=statistics.mean(i["tok_per_round"] for i in its),
                    alpha=[statistics.mean(i["alpha"][j] for i in its) for j in range(k)],
                )
        a, b = summ.get(f"k{k}_off"), summ.get(f"k{k}_on")
        if a and b:
            tps = lambda s: s["tok_per_round"] / s["round_ms"]  # noqa: E731
            _log(
                f"SUMMARY B={B} k={k}: round ms off {a['round_ms']:.2f} on {b['round_ms']:.2f}; dev ms off {a['dev_ms']:.2f} on {b['dev_ms']:.2f}; "
                f"tok/round off {a['tok_per_round']:.3f} on {b['tok_per_round']:.3f}; tok/ms on/off {tps(b) / tps(a):.3f}"
            )
    res["summary"] = summ
    res["greedy_exact"] = ok
    json.dump(res, open(OUT, "w"), indent=1)
    _log(f"greedy rows exact across arms: {ok}")
    assert ok
