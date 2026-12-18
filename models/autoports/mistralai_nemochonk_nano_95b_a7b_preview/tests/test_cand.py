"""Device job: tt/sampler_fast.CandidateStage (one program: global indices, min_p + bound watch, greedy tie-break)
against TTSampling's ttnn ops on the same gathered candidates (QB2Sampling, 32 rows, 4 x 32 candidates), then traced
timings of the stage and of the full sampler step with the fast pieces on.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_cand
Rows: random with min_p (several T / min_p), greedy with maxima tied within and across chips, min_p off, watched rows
with 10 / 31 / 32 / 40 / 100 survivors. Compared: sampling values (bit for bit, signed zeros aside), untilized global
indices (exact), bound-watch counters (exact). Exit 1 on any mismatch.
"""
from __future__ import annotations

import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from ..tt.sampler_fast import CandidateStage, GrammarMask
from .test_sampler_card import ROWS, V, Harness, pack

FAIL = []
N = 200


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def timed(mesh, fn, n=N):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / n * 1e6
    ttnn.release_trace(mesh, tid)
    return us


def logits_and_params():
    g = torch.Generator().manual_seed(21)
    x = torch.randn(ROWS, V, generator=g) * 2.0
    k, p, temp, min_p, watch = [], [], [], [], []
    S = V // 4
    for r in range(ROWS):
        kind = r % 8
        if kind in (0, 1):  # greedy, maxima tied within one chip and across chips
            x[r, :] = torch.randn(V, generator=g)
            top = 9.0 + r * 0.25
            for t in ([5, 700, 4000] if kind == 0 else [S + 3, 2 * S + 9, 9, 3 * S + 1]):
                x[r, t] = top
            k.append(1), p.append(0.0), temp.append(0.0), min_p.append(0.0), watch.append(0.0)
        elif kind == 2:  # min_p off
            k.append(32), p.append(2.0), temp.append(1.0), min_p.append(0.0), watch.append(0.0)
        else:  # min_p, n survivors 10 / 31 / 32 / 40 / 100 above a flat floor, watched
            n = [10, 31, 32, 40, 100][kind - 3]
            x[r, :] = torch.randn(V, generator=g) - 20.0
            idx = torch.randperm(V, generator=g)[:n]
            x[r, idx] = 5.0 + torch.rand(n, generator=g)
            k.append(V), p.append(2.0), temp.append([0.7, 1.0, 1.3][r % 3]), min_p.append(0.01), watch.append(1.0)
    return x, k, p, temp, min_p, watch


def main():
    mesh = open_mesh()
    try:
        h = Harness(mesh, cand=32)
        s = h.s
        stage = CandidateStage(mesh, s)
        x, k, p, temp, min_p, watch = logits_and_params()
        h.set_logits(x)
        h.set_params(k, p, temp, min_p, list(range(ROWS)), watch=watch)
        v, i = ttnn.topk(h.logits, k=s.max_top_k, dim=-1, stable=False)
        axis = s._get_sampling_cluster_axis()
        vg = s._perform_all_gather(v, dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   num_links=s.num_gather_links, buffer_key="SAMPLING_VALUES")
        ig = s._perform_all_gather(i, dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   num_links=s.num_gather_links, buffer_key="SAMPLING_INDICES")
        print(f"gathered: values {vg.dtype} {list(vg.padded_shape)}, indices {ig.dtype}", flush=True)
        d0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
        zero_cols = ttnn.from_torch(torch.zeros(1, 1, ROWS, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

        def reset_counters():
            ttnn.copy_host_to_device_tensor(zero_cols, s.min_p_watch_steps)
            ttnn.copy_host_to_device_tensor(zero_cols, s.min_p_bound_hits)

        def reference():
            i32 = ttnn.typecast(ig, dtype=ttnn.int32)
            gi = ttnn.add(s.tt_indices_device_offsets, i32, dtype=ttnn.uint32)
            gi = ttnn.to_memory_config(gi, ttnn.DRAM_MEMORY_CONFIG)
            rm = ttnn.untilize(gi, use_multicore=True)
            cv = s._apply_min_p(vg)
            sv = s._adjust_values_for_tiebreak(cv, gi)
            return sv, rm

        reset_counters()
        sv, rm = reference()
        ref_v, ref_i = d0(sv).float().reshape(ROWS, -1), d0(rm).to(torch.int64).reshape(ROWS, -1)
        ref_c = (d0(s.min_p_watch_steps).flatten()[:ROWS].clone(), d0(s.min_p_bound_hits).flatten()[:ROWS].clone())
        reset_counters()
        ov, oi = stage(vg, ig)
        got_v, got_i = d0(ov).float().reshape(ROWS, -1), d0(oi).to(torch.int64).reshape(ROWS, -1)
        got_c = (d0(s.min_p_watch_steps).flatten()[:ROWS].clone(), d0(s.min_p_bound_hits).flatten()[:ROWS].clone())
        check(torch.equal(got_i, ref_i), "global indices == typecast/add/untilize path")
        same = (got_v == ref_v) | (torch.isnan(got_v) & torch.isnan(ref_v))
        bad = (~same).nonzero().tolist()
        check(not bad, f"sampling values == min_p + tie-break path (mismatches {len(bad)}: {bad[:6]})")
        for r, c in bad[:6]:
            print(f"   row {r} col {c}: fused {got_v[r, c].item()!r} ttnn {ref_v[r, c].item()!r}")
        check(torch.equal(got_c[0], ref_c[0]) and torch.equal(got_c[1], ref_c[1]),
              f"bound watch counters equal (steps {got_c[0].sum().item()} / {ref_c[0].sum().item()}, "
              f"hits {got_c[1].sum().item()} / {ref_c[1].sum().item()})")
        for r in (0, 1, 8, 9):  # greedy rows: the boosted candidate is the lowest global index among the maxima
            j = int(got_v[r].argmax())
            want = int(torch.nonzero(x[r].to(torch.bfloat16) == x[r].to(torch.bfloat16).max()).min())
            check(int(got_i[r, j]) == want, f"greedy row {r}: argmax candidate is token {int(got_i[r, j])} (want {want})")
        # watched rows: hits exactly for >= 32 survivors
        for r in range(ROWS):
            if r % 8 >= 3:
                n = [10, 31, 32, 40, 100][r % 8 - 3]
                check(got_c[1][r].item() == float(n >= 32) and got_c[0][r].item() == 1.0,
                      f"row {r} ({n} survivors): steps {got_c[0][r].item()}, hits {got_c[1][r].item()}")

        # timings: the ttnn candidate ops vs the fused stage; full step with the fast pieces
        def ref_step():
            a, b = reference()
            ttnn.deallocate(a)
            ttnn.deallocate(b)

        def fused_step():
            a, b = stage(vg, ig)
            ttnn.deallocate(a)
            ttnn.deallocate(b)

        print(f"TIME candidates ttnn {timed(mesh, ref_step):8.1f} us  fused {timed(mesh, fused_step):8.1f} us", flush=True)
        allowed = torch.ones(ROWS, V, dtype=torch.bool)
        allowed[:16, torch.randperm(V)[:2000]] = False
        s.update_grammar_bitmask(pack(allowed))
        full = lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=True)  # noqa: E731
        t0 = timed(mesh, full)
        s._apply_grammar_bitmask = GrammarMask(mesh, s)
        t1 = timed(mesh, full)
        s.candidate_stage = stage
        t2 = timed(mesh, full)
        del s._apply_grammar_bitmask
        t3 = timed(mesh, full)
        print(f"TIME step (grammar on, 2000 excluded tokens on 16 rows): stock {t0:8.1f} us  fused mask {t1:8.1f} us  "
              f"fused mask + candidates {t2:8.1f} us  fused candidates only {t3:8.1f} us", flush=True)
    finally:
        close_mesh(mesh)
    print(f"RESULT {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failures)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
