# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: spec2 Stage B (DSV41_SPEC2_SAMPLED) off / on over real decoding of the 40-layer model.

Setup as tests/test_fusedec_round_prof.py's synthetic mode (``_setup``, FD_* variables, FD_REAL=0: GSM8K token windows at fixed positions,
no prefill); the Stage B buffers are allocated in every arm (DSV41_SPEC2_ALLOC=1) and the flag is switched at capture time: per arm the spec
traces are released and recaptured, and every run starts from the same restored state. The context is synthetic, so the acceptance numbers
here are not those of real text (the served runs measure acceptance); round / device ms and the greedy exactness are what this test is for. Per arm (S2R_ARMS, default off,on,off,on) and k in the runner
set (3, 5), three served-path runs of ``SpecRunner.run`` (the split round A | S | B1 | B2 with sampled rows):
  g  every row greedy (temperature 0): tokens, accept counts and drafts of every round must equal the first off arm's (greedy rows bit-exact);
  m  even users greedy, odd users sampled: the greedy users' tokens / accept counts compared with the first off arm (mixed batches);
  s  every row sampled (temperature S2R_T, top-p S2R_P, a seeded generator per user): accept counts per position, tokens per round, round ms
     (host-inclusive ``_round`` walls of the run) and the device wall of A + S + B1 + B2 replayed back to back.
Results: S2R_OUT (json) and S2R lines in the log.
Env: S2R_ARMS, S2R_TOK (tokens per user per run, default 144, < 150), S2R_T (1.0), S2R_P (0.95), S2R_KS (3,5), plus FD_* of test_fusedec_round_prof.py.
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP

ARMS = os.environ.get("S2R_ARMS", "off,tog,on,off,on").split(
    ","
)  # tog = flag off with DSV41_DRAFT_MCHAIN=0 DSV41_DRAFT_MADD=0
KINDS = os.environ.get("S2R_KINDS", "n,g,g2,m,s").split(
    ","
)  # n = no sampling config (the mono trace: served all-greedy rounds); g2 = g repeated (control)
NTOK = int(os.environ.get("S2R_TOK", "144"))
TEMP = float(os.environ.get("S2R_T", "1.0"))
TOPP = float(os.environ.get("S2R_P", "0.95"))
KS = [int(k) for k in os.environ.get("S2R_KS", "3,5").split(",")]
OUT = os.environ.get("S2R_OUT", os.path.join(RP.OUT, "spec2_round.json"))


def _log(m):
    print(f"S2R {m}", flush=True)


def _cfg(kind, B):
    if kind == "n":
        return None
    if kind in ("g", "g2"):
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


def _trace_walls(md, r, reps=20):
    """Each trace of the split round replayed alone (synchronized), ms: A, S, B1, B2."""
    parts = [("A", lambda: ttnn.execute_trace(md, r.tid_a, cq_id=0, blocking=False))]
    parts.append(
        ("S", (lambda: ttnn.execute_trace(md, r.tid_s2, cq_id=0, blocking=False)) if r.s2_on else r.tid_s.replay)
    )
    if r.split_tail:
        parts += [
            ("B1", lambda: ttnn.execute_trace(md, r.tid_b1, cq_id=0, blocking=False)),
            ("B2", lambda: ttnn.execute_trace(md, r.tid_b2, cq_id=0, blocking=False)),
        ]
    out = {}
    for name, fn in parts:
        fn()
        ttnn.synchronize_device(md)
        ms = []
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(reps):
                fn()
            ttnn.synchronize_device(md)
            ms.append((time.perf_counter() - t) / reps * 1e3)
        out[name] = statistics.median(ms)
    return out


def _first_diff(ref, cur, users):
    """ref / cur: per round (a, m, d, conf) -> first (round, user, field, ref value, value) that differs over ``users``, or None."""
    for i, (x, y) in enumerate(zip(ref, cur)):
        for f, name in enumerate(("tokens a", "accept m", "drafts d", "conf")):
            u, v = x[f], y[f]
            if u is None and v is None:
                continue
            if (u is None) != (v is None):
                return (i, None, name, None, None)
            for b in users:
                if not torch.equal(u[b], v[b]):
                    return (i, b, name, u[b].tolist(), v[b].tolist())
    if len(ref) != len(cur):
        return (min(len(ref), len(cur)), None, "rounds", len(ref), len(cur))
    return None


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
    os.environ["DSV41_SPEC2_ALLOC"] = "1"
    os.environ.setdefault("DSV41_SPEC2_STATS", "1")
    md = mesh_device
    B = RP.B
    gen, runner0, X0, base0 = RP._setup(md, None)
    spec = gen.spec
    assert hasattr(spec, "runners") and all(
        k in spec.runners for k in KS
    ), f"runner set {list(getattr(spec, 'runners', {}))}"
    master = spec.seedr if hasattr(spec, "seedr") else runner0
    if RP.REAL:
        raise AssertionError("FD_REAL=0: the synthetic setup (no prefill) of test_fusedec_round_prof._setup")
    # synthetic context (no prefill): GSM8K token windows at fixed positions; every run starts from the same restored state and stays
    # below 150 new positions (the drafter / window rings of the positions before ``base`` are not overwritten), so arms are comparable
    Xw = torch.cat([X0, X0[:, :1].repeat(1, 8)], dim=1)[:, :8]
    lens = base0
    snaps = None
    _log(
        f"B={B} synthetic blocks at positions {base0.tolist()} arms {ARMS} ks {KS} tokens/user {NTOK} T {TEMP} top-p {TOPP}"
    )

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

    res = {"B": B, "arms": [], "lens": lens.tolist()}
    ref = {}
    ok = True
    tog0 = {k_: os.environ.get(k_) for k_ in ("DSV41_DRAFT_MCHAIN", "DSV41_DRAFT_MADD")}
    for ai, arm in enumerate(ARMS):
        on = arm in ("on", "onf")
        os.environ["DSV41_SPEC2_SAMPLED"] = "1" if on else "0"
        os.environ["DSV41_DRAFTF_CHAIN"] = (
            "1" if arm == "onf" else "0"
        )  # (draftf: the fused draft chain in the flag-on B2)
        for k_, v_ in tog0.items():  # (call-time flags, read at capture)
            if arm == "tog":
                os.environ[k_] = "0"
            elif v_ is None:
                os.environ.pop(k_, None)
            else:
                os.environ[k_] = v_
        spec.release()
        arec = {"arm": arm, "i": ai, "runs": []}
        for k in KS:
            r = spec.runners[k]
            for kind in KINDS:
                X, base = fresh(k)
                assert r.s2_on == on or r.tid_s2 is None, (r.s2_on, on)
                rounds = []
                orig = r._round

                def rec(Xr, b_, force=None, lazy_tail=False, _o=orig):
                    a, mm, d = _o(Xr, b_, force, lazy_tail)
                    rounds.append(
                        (
                            a.clone(),
                            mm.clone(),
                            None if d is None else d.clone(),
                            None if r.conf is None else r.conf.clone(),
                        )
                    )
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
                    item["trace_ms"] = _trace_walls(md, r)
                key = (k, "g" if kind == "g2" else kind)
                if kind in ("g", "g2", "m"):
                    users = list(range(B)) if kind != "m" else list(range(0, B, 2))
                    if key not in ref:
                        ref[key] = rounds
                        item["same_as_ref"] = None
                    else:
                        fd = _first_diff(ref[key], rounds, users)
                        item["same_as_ref"] = fd is None
                        item["first_diff"] = fd
                        if fd is not None:
                            _log(
                                f"DIFF arm {arm}#{ai} k={k} {kind}: first difference vs the first off arm at round {fd[0]} user {fd[1]} {fd[2]}: ref {fd[3]} got {fd[4]}"
                            )
                        tok_m_same = fd is None or fd[2] in ("drafts d", "conf")
                        item["tokens_m_same"] = tok_m_same
                        ok &= tok_m_same
                arec["runs"].append(item)
                _log(
                    f"arm {arm}#{ai} k={k} {kind}: rounds {st['rounds']} round_ms {st['round_ms']:.2f} tok/round {st['tok_per_round']:.3f} "
                    f"alpha {[round(x, 3) for x in alpha]} dev_ms {item.get('dev_ms', float('nan')):.2f} traces {item.get('trace_ms')} same {item.get('same_as_ref')} stats {item['stats']}"
                )
        res["arms"].append(arec)
        json.dump(res, open(OUT, "w"), indent=1)

    # round ms per kind, off vs on (n = mono trace of all-greedy rounds; g = split round with greedy rows; m = mixed; s = all sampled)
    for k in KS:
        parts = []
        for kind in KINDS:
            o = [
                it["round_ms"]
                for a in res["arms"]
                if a["arm"] == "off"
                for it in a["runs"]
                if it["k"] == k and it["kind"] == kind
            ]
            n_ = [
                it["round_ms"]
                for a in res["arms"]
                if a["arm"] == "on"
                for it in a["runs"]
                if it["k"] == k and it["kind"] == kind
            ]
            f_ = [
                it["round_ms"]
                for a in res["arms"]
                if a["arm"] == "onf"
                for it in a["runs"]
                if it["k"] == k and it["kind"] == kind
            ]
            if o and n_:
                parts.append(
                    f"{kind} {statistics.mean(o):.2f} / {statistics.mean(n_):.2f}"
                    + (f" / {statistics.mean(f_):.2f}" if f_ else "")
                )
        _log(f"SUMMARY B={B} k={k} round ms off / on (/ onf) per kind: " + "; ".join(parts))
    # summary: per k the mean of the off / on arms
    summ = {}
    for k in KS:
        for arm in ("off", "on", "onf"):
            its = [it for a in res["arms"] if a["arm"] == arm for it in a["runs"] if it["k"] == k and it["kind"] == "s"]
            if its:
                summ[f"k{k}_{arm}"] = dict(
                    round_ms=statistics.mean(i["round_ms"] for i in its),
                    dev_ms=statistics.mean(i["dev_ms"] for i in its),
                    tok_per_round=statistics.mean(i["tok_per_round"] for i in its),
                    alpha=[statistics.mean(i["alpha"][j] for i in its) for j in range(k)],
                )
        a, b, f = summ.get(f"k{k}_off"), summ.get(f"k{k}_on"), summ.get(f"k{k}_onf")
        if a and f:
            tps = lambda s: s["tok_per_round"] / s["round_ms"]  # noqa: E731
            _log(
                f"SUMMARY B={B} k={k} draftf: round ms off {a['round_ms']:.2f} onf {f['round_ms']:.2f}"
                + (f" on {b['round_ms']:.2f}" if b else "")
                + f"; dev ms off {a['dev_ms']:.2f} onf {f['dev_ms']:.2f}"
                + (f" on {b['dev_ms']:.2f}" if b else "")
                + f"; tok/ms onf/off {tps(f) / tps(a):.3f}"
            )
        if a and b:
            tps = lambda s: s["tok_per_round"] / s["round_ms"]  # noqa: E731
            _log(
                f"SUMMARY B={B} k={k}: round ms off {a['round_ms']:.2f} on {b['round_ms']:.2f}; dev ms off {a['dev_ms']:.2f} on {b['dev_ms']:.2f}; "
                f"tok/round off {a['tok_per_round']:.3f} on {b['tok_per_round']:.3f}; tok/ms on/off {tps(b) / tps(a):.3f}"
            )
    # drafts / confidences gate only when the same-arm repeat of the first off arm (g2 vs g) shows them deterministic in this harness
    first = res["arms"][0]["runs"] if res["arms"] else []
    ctrl = [it["same_as_ref"] for it in first if it["kind"] == "g2"]
    res["draft_determinism_control"] = ctrl
    if ctrl and all(ctrl):
        full = all(
            it.get("same_as_ref") in (None, True)
            for a in res["arms"]
            for it in a["runs"]
            if it["kind"] in ("g", "g2", "m")
        )
        _log(
            f"control g2 == g in the first off arm: drafts gate on; greedy rows fully exact (tokens, m, drafts, conf) across arms: {full}"
        )
        ok &= full
    else:
        _log(
            f"control g2 vs g in the first off arm not exact ({ctrl}): drafts / confidences are not deterministic run to run here; gate on tokens and m only"
        )
    res["summary"] = summ
    res["greedy_exact"] = ok
    json.dump(res, open(OUT, "w"), indent=1)
    gate = bool(ctrl) and all(ctrl)
    _log(
        f"greedy rows: tokens and accept counts exact across arms: {ok}; gated: {gate} (the synthetic context is near-tie everywhere: "
        "without an exact same-arm repeat this run is for timing only; greedy exactness is judged on the served greedy replay)"
    )
    if gate:
        assert ok
