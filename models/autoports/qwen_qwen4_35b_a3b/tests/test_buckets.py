# SPDX-License-Identifier: Apache-2.0
"""Decode batch buckets (QWEN4_DECODE_BUCKETS) on device without vLLM: one generator (max B, default 8) with a stack per
bucket over one DeviceState; the plugin's calls replayed as in test_generator_e2e.

  fixed    : request A (golden prompt) alone, greedy, at each bucket (nb = bucket rows): tokens per bucket; bucket b vs
             the max bucket: identical, or the first divergence a near-tie (top-1 / top-2 logit gap < --tie nat in
             both runs, A's rule); request B (another prompt) at the max bucket in slot 1 (reference)
  down     : A in row 0 and B in row 1 at the max bucket for --s steps; then A "finishes": the plugin's reload at nb 1
             with slot_remap (row 0 <- slot 1), the hysteresis keeps the max stack for --hyst steady steps, then the
             switch at a steady step (device tokens); B's tokens == B's fixed-bucket tokens (or near-tie)
  up       : A alone at bucket 1 for --s steps; B admitted into slot 1 while the bucket-1 stack is resident (its PLE
             ring rows go to the host side), reload at nb = max with A continuing and B fresh: the switch up; A == A's
             tokens, B == B's (or near-tie)
  speed    : device-sampled async-like decode per bucket, one active row: ms / step
Prints DRAM per chip after each stack, L1 per resident stack, trace bytes.

Run: QWEN4_DECODE_BUCKETS=1 SNAPSHOT=1 tools/devjob.sh buckets 2400 python -m \
     models.autoports.qwen_qwen4_35b_a3b.tests.test_buckets
"""

import argparse
import json
import os
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import (
    GROOT,
    SP,
    Alloc,
    Req,
    pcc,
    prefill,
    restore,
    specs,
)
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def run(gen, nb, rows, steps, *, remap=None, logits=True):
    """rows {row: (req, token, position)} reloaded at step 0 (remap with it), then steady steps; greedy (host-sampling
    form: the device samples greedily, logits read each step). Returns {row: [tokens]}, {row: [logits]}"""
    tok = torch.zeros(nb, 1, dtype=torch.int64)
    pos = torch.full((nb,), -1, dtype=torch.int64)
    pt = torch.zeros(nb, 64, dtype=torch.int32)
    for r, (req, t, p) in rows.items():
        tok[r, 0], pos[r], pt[r] = t, p, req.pt[0]
    toks = {r: [] for r in rows}
    lgs = {r: [] for r in rows}
    for k in range(steps):
        h = gen.decode(tok, pos, pt, None, reload_inputs=k == 0, reload_page_table=False,
                       reload_sampling_params=False, reset_sampling_state=False,
                       slot_remap=remap if k == 0 else None)  # fmt: skip
        t = gen.read_tokens(h)
        for r in rows:
            toks[r].append(int(t[r]))
            if logits:
                lgs[r].append(h["logits"][r].float().clone())
    return toks, lgs


def speed(gen, nb, req, first, P, steps=64):
    tok = torch.zeros(nb, 1, dtype=torch.int64)
    pos = torch.full((nb,), -1, dtype=torch.int64)
    pt = torch.zeros(nb, 64, dtype=torch.int32)
    tok[0, 0], pos[0], pt[0] = first, P, req.pt[0]
    sp = SP([0.0] * nb, [1] * nb, [1.0] * nb, [None] * nb)
    hs = []
    t0 = None
    for k in range(steps):
        if k == 8:
            gen.read_tokens(hs[-1])
            t0 = time.time()
        hs.append(gen.decode(tok, pos, pt, sp, reload_inputs=k == 0, reload_page_table=False,
                             reload_sampling_params=k == 0, reset_sampling_state=k == 0))  # fmt: skip
    gen.read_tokens(hs[-1])
    return (time.time() - t0) / (steps - 8)


def gap(lg):
    v = torch.topk(lg.float(), 2).values
    return float(v[0] - v[1])


def compare(name, got, got_lg, ref, ref_lg, tie, fails, res):
    """identical, or first divergence at a near-tie in both runs"""
    n = min(len(got), len(ref))
    k = next((i for i in range(n) if got[i] != ref[i]), None)
    if k is None:
        print(f"[buckets] {name}: identical ({n} tokens) PASS")
        res[name] = dict(identical=True, n=n)
        return
    g1, g2 = gap(got_lg[k]), gap(ref_lg[k])
    p_ = pcc(got_lg[k], ref_lg[k])
    ok = g1 < tie and g2 < tie
    print(f"[buckets] {name}: first divergence at step {k} of {n}: {got[k]} vs {ref[k]}, top-1/2 gap {g1:.4f} / "
          f"{g2:.4f} nat, logits pcc {p_:.6f}: {'PASS (near-tie)' if ok else 'FAIL'}")  # fmt: skip
    res[name] = dict(identical=False, step=k, n=n, gap=[g1, g2], pcc=p_, ok=ok)
    if not ok:
        fails.append(f"{name}: divergence at step {k} not a near-tie")


def logit_pcc_prefix(name, a_lg, b_lg, n, res):
    """logits pcc per step over the common prefix of identical tokens (how far the buckets' numerics are apart)"""
    ps = [pcc(a_lg[i], b_lg[i]) for i in range(n)]
    print(f"[buckets] {name}: logits pcc over {n} steps: min {min(ps):.6f} mean {sum(ps) / len(ps):.6f}; bitwise equal "
          f"steps {sum(int(torch.equal(a_lg[i], b_lg[i])) for i in range(n))}")  # fmt: skip
    res[name + "_pcc"] = dict(min=min(ps), mean=sum(ps) / len(ps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--s", type=int, default=12, help="steps before the switch")
    ap.add_argument("--hyst", type=int, default=4)
    ap.add_argument("--tie", type=float, default=0.1)
    ap.add_argument("--nvb", type=int, default=64)
    ap.add_argument("--cases", default="fixed,down,up,pup,speed,switch")
    a = ap.parse_args()
    cases = a.cases.split(",")
    idx = json.load(open(f"{GROOT}/decode_P3000_T8/index.json"))
    ids_a = idx["token_ids"][: a.prompt_len]
    ids_b = (idx["token_ids"][700:] + idx["token_ids"][:700])[: a.prompt_len - 300]
    B = a.B
    mesh = open_mesh("torus", trace_region_size=int(os.environ.get("TRACE_REGION", 256 << 20)))
    res, fails = {}, []
    gen = None
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=8192)
        gen.allocate(specs(a.nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[buckets] generator ready in {time.time() - t0:.0f} s; buckets {gen.buckets}")
        print(f"[buckets] DRAM per chip (GB) after each part: {gen.dram_gb}")
        print(f"[buckets] L1 bytes per resident stack: {gen.l1_base}; trace bytes: "
              f"{ {k: v for k, v in gen.timing.items() if k.startswith('trace_bytes')} }")  # fmt: skip
        res["dram_gb"], res["l1"] = gen.dram_gb, gen.l1_base
        bks = gen.buckets
        alloc = Alloc(a.nvb)

        def cold(ids, slot):
            r = Req(ids, alloc, B)
            P = len(ids)
            cuts = list(range(0, P, GC.VB)) + [P]
            lg = None
            for s0, e in zip(cuts[:-1], cuts[1:]):
                lg = prefill(gen, B, r, slot, s0, e, final=e == P)
            return r, int(lg.argmax())

        PA, PB = len(ids_a), len(ids_b)
        ra, fa = cold(ids_a, 0)
        rb, fb = cold(ids_b, 1)
        print(f"[buckets] prefill done: A first {fa}, B first {fb}")
        ref_t, ref_l = {}, {}
        gen.hyst = 1
        for bk in sorted(bks, reverse=True):  # the max bucket first (reference)
            restore(gen, 0, ra, PA, ids_a)
            t, l_ = run(gen, bk, {0: (ra, fa, PA)}, a.steps)
            assert gen.ds.B == bk, (gen.ds.B, bk)
            ref_t[bk], ref_l[bk] = t[0], l_[0]
            print(f"[buckets] fixed A at bucket {bk}: {t[0]}")
        top = bks[-1]
        restore(gen, 1, rb, PB, ids_b)
        t, l_ = run(gen, top, {1: (rb, fb, PB)}, a.steps)
        refb_t, refb_l = t[1], l_[1]
        print(f"[buckets] fixed B at bucket {top} (slot 1): {refb_t}")
        if "fixed" in cases:
            for bk in bks[:-1]:
                compare(f"fixed_b{bk}_vs_b{top}", ref_t[bk], ref_l[bk], ref_t[top], ref_l[top], a.tie, fails, res)
                n = next((i for i in range(a.steps) if ref_t[bk][i] != ref_t[top][i]), a.steps)
                logit_pcc_prefix(f"fixed_b{bk}", ref_l[bk], ref_l[top], max(1, n), res)
        if "down" in cases:
            for bk in bks[:-1]:
                gen.hyst = a.hyst
                restore(gen, 0, ra, PA, ids_a)
                restore(gen, 1, rb, PB, ids_b)
                t1, l1 = run(gen, top, {0: (ra, fa, PA), 1: (rb, fb, PB)}, a.s)
                ok1 = t1[0] == ref_t[top][: a.s] and t1[1] == refb_t[: a.s]
                print(f"[buckets] down to {bk}: phase 1 at {top} (A row 0, B row 1) == fixed: {ok1}")
                if not ok1:
                    fails.append(f"down b{bk}: phase 1 (two rows at the max bucket) != fixed")
                sw0 = gen.timing.get("bucket_switches", 0)
                remap = [1, 0] + list(range(2, B))
                t2, l2 = run(gen, bk, {0: (rb, t1[1][-1], PB + a.s)}, a.steps - a.s, remap=remap)
                print(
                    f"[buckets] down to {bk}: resident B={gen.ds.B} after; switches {gen.timing.get('bucket_switches', 0) - sw0}"
                )
                if gen.ds.B != bk:
                    fails.append(f"down b{bk}: no switch to bucket {bk} after the hysteresis")
                got = t1[1] + t2[0]
                compare(f"down_b{bk}_B_vs_fixed{top}", got, l1[1] + l2[0], refb_t, refb_l, a.tie, fails, res)
        if "up" in cases:
            for bk in bks[:-1]:
                gen.hyst = 1
                restore(gen, 0, ra, PA, ids_a)
                t1, l1 = run(gen, bk, {0: (ra, fa, PA)}, a.s)
                assert gen.ds.B == bk
                ok1 = t1[0] == ref_t[bk][: a.s]
                print(f"[buckets] up from {bk}: phase 1 at {bk} == fixed {bk}: {ok1}")
                if not ok1:
                    fails.append(f"up b{bk}: phase 1 != fixed bucket {bk}")
                restore(
                    gen, 1, rb, PB, ids_b
                )  # admitted while the bucket-bk stack is resident (slot 1 >= bk: host ring)
                t2, l2 = run(gen, top, {0: (ra, t1[0][-1], PA + a.s), 1: (rb, fb, PB)}, a.steps - a.s)
                assert gen.ds.B == top
                compare(f"up_b{bk}_A_vs_fixed{bk}", t1[0] + t2[0], l1[0] + l2[0], ref_t[bk], ref_l[bk], a.tie, fails,
                        res)  # fmt: skip
                compare(f"up_b{bk}_A_vs_fixed{top}", t1[0] + t2[0], l1[0] + l2[0], ref_t[top], ref_l[top], a.tie,
                        fails, res)  # fmt: skip
                compare(f"up_b{bk}_B_vs_fixed{top}", t2[1], l2[1], refb_t, refb_l, a.tie, fails, res)
        if "pup" in cases:  # as up, but B arrives by a real prefill: the up switch rides on the prefill's restore
            for bk in bks[:-1]:
                gen.hyst = 1
                restore(gen, 0, ra, PA, ids_a)
                t1, l1 = run(gen, bk, {0: (ra, fa, PA)}, a.s)
                assert gen.ds.B == bk
                sw0 = gen.timing.get("bucket_switches", 0)
                rb2, fb2 = cold(ids_b, 1)
                print(f"[buckets] pup from {bk}: after B's prefill resident B={gen.ds.B} (switches "
                      f"{gen.timing.get('bucket_switches', 0) - sw0}), first {fb2} vs {fb}")  # fmt: skip
                if gen.ds.B != top or fb2 != fb:
                    fails.append(f"pup b{bk}: prefill did not switch up / first token differs")
                t2, l2 = run(gen, top, {0: (ra, t1[0][-1], PA + a.s), 1: (rb2, fb2, PB)}, a.steps - a.s)
                compare(f"pup_b{bk}_A_vs_fixed{bk}", t1[0] + t2[0], l1[0] + l2[0], ref_t[bk], ref_l[bk], a.tie, fails,
                        res)  # fmt: skip
                compare(f"pup_b{bk}_B_vs_fixed{top}", t2[1], l2[1], refb_t, refb_l, a.tie, fails, res)
        if "speed" in cases:
            gen.hyst = 1
            for bk in bks:
                restore(gen, 0, ra, PA, ids_a)
                ms = 1e3 * speed(gen, bk, ra, fa, PA)
                print(f"[buckets] speed bucket {bk}: {ms:.2f} ms/step ({1e3 / ms:.1f} tok/s, one active row)")
                res[f"ms_b{bk}"] = ms
        if "switch" in cases:  # switch cost, zeros uploaded vs scratch only allocated (QWEN4_RESTORE_NOZERO)
            for nz in ("0", "1"):
                os.environ["QWEN4_RESTORE_NOZERO"] = nz
                ts = {}
                for _ in range(3):
                    for bk in bks[:-1] + [top]:
                        t0 = time.time()
                        gen._switch(bk, True)
                        ts.setdefault(bk, []).append(1e3 * (time.time() - t0))
                print(f"[buckets] switch NOZERO={nz}: ms to bucket " + ", ".join(
                    f"{bk}: {min(v):.0f}-{max(v):.0f}" for bk, v in ts.items()))  # fmt: skip
                res[f"switch_ms_nz{nz}"] = ts
                if nz == "1":  # tokens after switches that allocated the scratch without zeros
                    for bk in bks[:-1]:
                        restore(gen, 0, ra, PA, ids_a)
                        gen.hyst = 1
                        t, l_ = run(gen, bk, {0: (ra, fa, PA)}, a.steps)
                        ok = t[0] == ref_t[bk]
                        print(f"[buckets] NOZERO bucket {bk} == fixed: {ok}")
                        if not ok:
                            fails.append(f"NOZERO bucket {bk} tokens differ")
                        restore(gen, 0, ra, PA, ids_a)
                        t, l_ = run(gen, top, {0: (ra, fa, PA)}, a.steps)
                        ok = t[0] == ref_t[top]
                        print(f"[buckets] NOZERO bucket {top} after {bk} == fixed: {ok}")
                        if not ok:
                            fails.append(f"NOZERO bucket {top} tokens differ")
            os.environ["QWEN4_RESTORE_NOZERO"] = "0"
        print(f"[buckets] timing {gen.timing}")
        print("[buckets] RESULT " + json.dumps(res, default=str))
    finally:
        try:
            if gen is not None:
                gen.release()
        except Exception:  # noqa: BLE001
            pass
        close_mesh(mesh)
    print("[buckets] ALL PASS" if not fails else f"[buckets] FAIL: {fails}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
