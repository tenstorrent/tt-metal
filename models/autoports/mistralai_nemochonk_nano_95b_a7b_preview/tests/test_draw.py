"""Device job: the fused draw (tt/sampler_fast.CandidateStage.draw, cand.cpp draw mode) against its host emulation
(tt/sampler_draw_ref.draw_reference, itself checked against vLLM's semantics offline), then traced timings of the full
sampler step with each combination of the fast pieces.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_draw
Rows (32): greedy with maxima tied within and across chips, min_p off, min_p with 10..100 survivors, top_p < 1, small k,
several temperatures. For 50 seed steps: every row's device token == the emulation's token on the stage's own sampling
values (bit-exact integer path), on all 4 chips; then the same through TTSampling (eager and traced). Seed traps:
unseeded rows (fresh random seeds) draw independent streams (pairwise and step to step) that follow the distribution;
seeds above 2^24 (adjacent, near 2^31, 64-bit seeds as set_sampling maps them) give distinct streams, and the same seed
in two slots gives the same stream. Exit 1 on any mismatch.
"""
from __future__ import annotations

import math
import sys

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from ..tt.sampler_draw_ref import draw_reference
from ..tt.sampler_fast import CandidateStage, LocalTopK
from .test_cand import logits_and_params, timed
from .test_sampler_card import ROWS, Harness, pack

FAIL = []
STEPS = 50


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def main():
    mesh = open_mesh()
    try:
        h = Harness(mesh, cand=32)
        s = h.s
        stage = CandidateStage(mesh, s)
        dstage = CandidateStage(mesh, s, draws=True)
        x, k, p, temp, min_p, watch = logits_and_params()
        for r in range(ROWS):
            if r % 8 == 2:  # min_p-off rows: nucleus and small k
                p[r], k[r] = (0.9, 32) if r < 16 else (0.5, 7)
        h.set_logits(x)
        base = 1000
        h.set_params(k, p, temp, min_p, [base + 7919 * r for r in range(ROWS)], watch=watch)
        # the sampler's own per-chip top-k (LocalTopK by default): bf16 ties are broken per implementation, and the
        # TTSampling-level checks below compare against these candidates (prof3: stock ttnn.topk here, LocalTopK in
        # TTSampling, 40 tie-only mismatches)
        v, i = s.local_topk(h.logits, s.max_top_k) if s.local_topk else ttnn.topk(h.logits, k=s.max_top_k, dim=-1,
                                                                                 stable=False)
        axis = s._get_sampling_cluster_axis()
        vg = s._perform_all_gather(v, dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   num_links=s.num_gather_links, buffer_key="SAMPLING_VALUES")
        ig = s._perform_all_gather(i, dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   num_links=s.num_gather_links, buffer_key="SAMPLING_INDICES")
        d0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
        kk = d0(s.k_tensor).flatten().to(torch.int64).tolist()
        pb = (d0(s.p_tensor).flatten().view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
        tb = (d0(s.temp_tensor).flatten().view(torch.int16).to(torch.int64) & 0xFFFF).tolist()

        def seeds():
            return (d0(s.seeds_tt_tensor).flatten().to(torch.int64) & 0xFFFFFFFF).tolist()

        def all_chips(t):
            parts = [ttnn.to_torch(d).flatten().to(torch.int64) for d in ttnn.get_device_tensors(t)]
            return parts[0], all(torch.equal(parts[0], q) for q in parts[1:])

        # 1. the stage alone, against the emulation on the stage's own sampling values
        mism, chips_ok, seen = [], True, [set() for _ in range(ROWS)]
        for step in range(STEPS):
            sd = seeds()
            ov, oi = stage(vg, ig)
            vb = (d0(ov).reshape(ROWS, -1).view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
            gi = d0(oi).reshape(ROWS, -1).to(torch.int64).tolist()
            ttnn.deallocate(ov)
            ttnn.deallocate(oi)
            dstage.draw(vg, ig, h.tok)
            got, same = all_chips(h.tok)
            chips_ok &= same
            for r in range(ROWS):
                want = draw_reference(vb[r], gi[r], kk[r], pb[r], tb[r], sd[r])[0]
                seen[r].add(int(got[r]))
                if int(got[r]) != want:
                    mism.append((step, r, int(got[r]), want))
            ttnn.plus_one(s.seeds_tt_tensor)
        check(not mism, f"stage draw == host emulation, {STEPS} steps x {ROWS} rows (mismatches {len(mism)}: {mism[:6]})")
        check(chips_ok, "all 4 chips drew the same tokens")
        greedy = [r for r in range(ROWS) if temp[r] == 0]
        check(all(len(seen[r]) == 1 for r in greedy), f"greedy rows drew one token each over {STEPS} seeds")
        check(sum(len(seen[r]) > 1 for r in range(ROWS) if r not in greedy) >= 20,
              f"sampled rows vary with the seed ({[len(q) for q in seen]})")

        # 2. through TTSampling (local top-k + gather + stage.draw), eager and traced, vs the emulation
        s.candidate_stage = dstage
        allowed = torch.ones(ROWS, x.shape[1], dtype=torch.bool)
        s.update_grammar_bitmask(pack(allowed))
        for label in ("eager", "traced"):
            mism = []
            if label == "traced":
                s(h.logits, tt_out_tok=h.tok, apply_grammar=False)
                ttnn.synchronize_device(mesh)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                s(h.logits, tt_out_tok=h.tok, apply_grammar=False)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            for step in range(10):
                sd = seeds()
                # reference values: the non-draw stage on the gathered candidates (same logits, same stock top-k)
                ov, oi = stage(vg, ig)
                vb = (d0(ov).reshape(ROWS, -1).view(torch.int16).to(torch.int64) & 0xFFFF).tolist()
                gi = d0(oi).reshape(ROWS, -1).to(torch.int64).tolist()
                ttnn.deallocate(ov)
                ttnn.deallocate(oi)
                if label == "traced":
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                else:
                    s(h.logits, tt_out_tok=h.tok, apply_grammar=False)
                got, _ = all_chips(h.tok)
                for r in range(ROWS):
                    want = draw_reference(vb[r], gi[r], kk[r], pb[r], tb[r], sd[r])[0]
                    if int(got[r]) != want:
                        mism.append((step, r, int(got[r]), want))
                ttnn.plus_one(s.seeds_tt_tensor)
            if label == "traced":
                ttnn.release_trace(mesh, tid)
            check(not mism, f"TTSampling {label} with the draw stage == host emulation, 10 steps (mismatches "
                  f"{len(mism)}: {mism[:6]})")

        # 4. seed traps (lead): unseeded rows (the adapter gives each a fresh torch.randint(0, 2^30) seed) must not share
        # or freeze a random state; seeds above 2^24 must stay distinct and reproducible. Every row has the same flat
        # logits, T = 1, k = 32, no top_p / min_p; 200 steps through TTSampling with the draw stage + plus_one.
        # 40 tokens at distinct bf16 values 2.0 .. 3.22 above a randn * 0.3 floor (max about 1.6): no ties at rank 32
        # (the first version, plain randn * 0.3, tied dozens of tokens at the rank-32 value: which of them are in the
        # top-32 is arbitrary on the device and in torch.topk alike, the documented top-k ties limit)
        gf = torch.Generator().manual_seed(77)
        flat = (torch.randn(x.shape[1], generator=gf) * 0.3).clamp(max=1.6)
        flat[torch.randperm(x.shape[1], generator=gf)[:40]] = 2.0 + 0.03125 * torch.arange(40, dtype=torch.float32)
        h.set_logits(flat.repeat(ROWS, 1))
        modulus = (1 << 31) - 131072 - 1  # tt/generator.py set_sampling with max_seq_len 128K
        g = torch.Generator().manual_seed(1234)
        rnd = [int(torch.randint(0, 2**30, (), generator=g)) for _ in range(ROWS)]
        sd = list(rnd)
        sd[4] = sd[5] = (1 << 24) + 12345                   # same large seed: identical streams
        sd[6], sd[7] = (1 << 24) + 1, (1 << 24) + 2         # adjacent large seeds: distinct streams
        sd[8], sd[9] = (1 << 31) - 1000, (1 << 31) - 999    # near the top of the range
        sd[10], sd[11] = (2**40 + 7) % modulus, (2**40 + 8) % modulus  # 64-bit request seeds as set_sampling maps them
        sd[12] = sd[0]                                      # a seeded request in another slot: same stream
        unseeded = [r for r in range(ROWS) if r not in (4, 5, 6, 7, 8, 9, 10, 11, 12)]
        h.set_params([32] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.0] * ROWS, sd)
        s.candidate_stage = dstage
        STEPS4 = 200
        toks = torch.zeros(STEPS4, ROWS, dtype=torch.int64)
        for t in range(STEPS4):
            s(h.logits, tt_out_tok=h.tok, apply_grammar=False)
            ttnn.plus_one(s.seeds_tt_tensor)
            toks[t] = all_chips(h.tok)[0][:ROWS]
        from .test_sampler_card import host_dist

        dist = host_dist(flat.to(torch.bfloat16).float(), 1.0, 32, 1.0, 0.0, None)
        coll = sum(q * q for q in dist.values())  # P(two independent draws agree)
        check(torch.equal(toks[:, 4], toks[:, 5]), "same seed 2^24+12345 in two slots: identical streams")
        check(torch.equal(toks[:, 0], toks[:, 12]), "same seed in slots 0 and 12: identical streams (batch invariant)")
        for a, b, what in ((6, 7, "2^24+1 / 2^24+2"), (8, 9, "2^31-1000 / 2^31-999"), (10, 11, "2^40+7 / 2^40+8")):
            eq = (toks[:, a] == toks[:, b]).float().mean().item()
            check(eq < coll + 0.1, f"seeds {what}: distinct streams (agree {eq:.3f}, independent {coll:.3f})")
        pairs = [(a, b) for i, a in enumerate(unseeded) for b in unseeded[i + 1:]]
        eqs = torch.tensor([(toks[:, a] == toks[:, b]).float().mean().item() for a, b in pairs])
        check(eqs.max().item() < coll + 0.1, f"unseeded rows ({len(unseeded)}): pairwise agreement mean "
              f"{eqs.mean().item():.4f} max {eqs.max().item():.3f} (independent {coll:.4f})")
        u = toks[:, unseeded]
        n_rep = (u[1:] == u[:-1]).sum().item()
        n_pairs = (STEPS4 - 1) * len(unseeded)
        z = (n_rep - n_pairs * coll) / math.sqrt(n_pairs * coll * (1 - coll))
        check(abs(z) < 5, f"consecutive steps independent: repeats {n_rep} of {n_pairs} (expected "
              f"{n_pairs * coll:.1f}, z {z:.2f})")
        cnt = torch.bincount(u.flatten(), minlength=x.shape[1])
        out = int(sum(c for t, c in enumerate(cnt.tolist()) if c and t not in dist))
        N4 = u.numel()
        chi2 = sum((cnt[t].item() - q * N4) ** 2 / (q * N4) for t, q in dist.items())
        dof = len(dist) - 1
        zc = (chi2 - dof) / math.sqrt(2 * dof)
        check(out == 0 and zc < 5, f"unseeded draws follow the distribution: outside {out}, chi2 {chi2:.1f} on {dof} "
              f"dof (z {zc:.2f}), {N4} draws")
        h.set_logits(x)
        h.set_params(k, p, temp, min_p, [base + 7919 * r for r in range(ROWS)], watch=watch)

        # 3. timings: the full sampler step (grammar on with 2000 excluded tokens on 16 rows, and off)
        allowed[:16, torch.randperm(x.shape[1])[:2000]] = False
        s.update_grammar_bitmask(pack(allowed))
        topk = LocalTopK(mesh)
        res = {}
        for label, lt, cs in (("cand", None, stage), ("cand+draw", None, dstage), ("topk+cand", topk, stage),
                              ("topk+cand+draw", topk, dstage)):
            s.local_topk, s.candidate_stage = lt, cs
            for g in (True, False):
                res[f"{label} grammar {'on' if g else 'off'}"] = timed(
                    mesh, lambda g=g: s(h.logits, tt_out_tok=h.tok, apply_grammar=g))
        s.local_topk, s.candidate_stage = None, stage

        def draw_only():
            dstage.draw(vg, ig, h.tok)

        def stage_seed_sample():
            a, b = stage(vg, ig)
            ttnn.manual_seed(seeds=s.seeds_tt_tensor, user_ids=s.user_ids_tt_tensor,
                             sub_core_grids=s._sampling_sub_core_grids)
            ttnn.sampling(a, b, k=s.k_tensor, p=s.p_tensor, temp=s.temp_tensor,
                          sub_core_grids=s._sampling_sub_core_grids, output_tensor=h.tok)
            ttnn.deallocate(a)
            ttnn.deallocate(b)

        res["candidates+manual_seed+sampling"] = timed(mesh, stage_seed_sample)
        res["candidates+draw (one program)"] = timed(mesh, draw_only)
        for kname, us in res.items():
            print(f"TIME {kname:40s} {us:8.1f} us", flush=True)
    finally:
        close_mesh(mesh)
    print(f"RESULT {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failures)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
