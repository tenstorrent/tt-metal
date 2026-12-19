"""Device job: tt/sampler_fast.LocalTopK (per-chip top-32 as one program) against torch, then traced timings of it, of
the stock ttnn.topk, and of the full sampler step with each combination of the fast pieces.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_topk32
Per chip and row: the 32 values equal torch.topk's (sorted), every index points at its value, indices distinct.
Cases: randn; a few dominant tokens; the whole top-32 inside one tile row-group cluster; heavy ties (values on a coarse
grid); grammar-masked rows (-inf except 1 / 40 tokens); constant rows; all-negative rows. Exit 1 on any failure.
"""
from __future__ import annotations

import os
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from ..tt.sampler_fast import CandidateStage, LocalTopK
from .test_sampler_card import ROWS, V, Harness, pack

W, K, N = V // 4, 32, 200
FAIL = []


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


def cases():
    g = torch.Generator().manual_seed(17)
    out = {"randn": torch.randn(ROWS, V, generator=g) * 2.0}
    x = torch.randn(ROWS, V, generator=g)
    x[:, torch.randint(0, V, (200,), generator=g)] += 12.0
    out["peaked"] = x
    x = torch.randn(ROWS, V, generator=g)
    x[:, 1000:1100] += 10.0  # the top-32 within 4 tiles of chip 0
    x[:, W + 64:W + 96] += 10.0  # and within one tile of chip 1
    out["clustered"] = x
    out["ties"] = torch.randint(-4, 5, (ROWS, V), generator=g).float()  # 9 distinct values
    x = torch.full((ROWS, V), float("-inf"))
    for r in range(ROWS):
        n = 1 if r % 2 == 0 else 40
        idx = torch.randperm(V, generator=g)[:n]
        x[r, idx] = torch.randn(n, generator=g)
    out["masked"] = x
    x = torch.full((ROWS, V), 0.5)
    x[ROWS // 2:] = -3.0
    out["constant"] = x
    out["negative"] = -torch.rand(ROWS, V, generator=g) * 50 - 1
    return out


def packed_step(mesh, h):
    """One all-gather (LocalTopK packed output): the TTSampling step (eager) draws the same tokens as with two, over
    10 parameter/logit sets (grammar on); then the traced step time with one and with two."""
    s = h.s
    lt = s.local_topk
    assert isinstance(lt, LocalTopK) and s.candidate_stage is not None
    g = torch.Generator().manual_seed(41)
    allowed = torch.ones(ROWS, V, dtype=torch.bool)
    allowed[:16, torch.randperm(V, generator=g)[:2000]] = False
    s.update_grammar_bitmask(pack(allowed))
    same = True
    for it in range(10):
        x = torch.randn(ROWS, V, generator=g) * 2.0
        x[:, torch.randint(0, V, (64,), generator=g)] += 6.0
        k = torch.randint(1, 33, (ROWS,), generator=g).tolist()
        p = [0.5 + 0.5 * float(v) for v in torch.rand(ROWS, generator=g)]
        temp = [0.0 if r % 5 == 0 else 0.6 + float(v) for r, v in enumerate(torch.rand(ROWS, generator=g))]
        toks = []
        for packed in (False, True):
            lt.packed = packed
            h.set_logits(x)
            h.set_params(k, p, temp, [0.0] * ROWS, list(range(1000 + it * ROWS, 1000 + (it + 1) * ROWS)))
            s(h.logits, tt_out_tok=h.tok, apply_grammar=True)
            toks.append(ttnn.to_torch(h.tok, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(-1))
        same &= torch.equal(toks[0], toks[1])
    check(same, "TTSampling step with one all-gather draws the same tokens as with two (10 sets, all chips)")
    h.set_logits(torch.randn(ROWS, V, generator=g) * 2.0)
    h.set_params([32] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.005] * ROWS, list(range(ROWS)), watch=[1.0] * ROWS)
    res = {}
    for packed in (False, True):
        lt.packed = packed
        res["one all-gather" if packed else "two all-gathers"] = timed(
            mesh, lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=False))
    lt.packed = False
    print("TIME step without grammar: " + "  ".join(f"{k} {us:.1f} us" for k, us in res.items()), flush=True)


def fold_cases(mesh, h):
    """Grammar fold (FoldedMask -> LocalTopK with TK_MASK): LocalTopK on the raw logits with the pending packed mask ==
    torch.topk of the masked shards; the logits in DRAM stay unmasked."""
    comp = ttnn.ConcatMeshToTensor(mesh, dim=3)
    topk = LocalTopK(mesh)
    g = torch.Generator().manual_seed(29)
    masks = {}
    a = torch.ones(ROWS, V, dtype=torch.bool)
    a[:16, torch.randperm(V, generator=g)[:2000]] = False
    masks["llguidance-like (2000 excluded, 16 rows)"] = a
    masks["dense (30% excluded, every row)"] = torch.rand(ROWS, V, generator=g) >= 0.3
    a = torch.zeros(ROWS, V, dtype=torch.bool)
    for r in range(ROWS):
        a[r, torch.randperm(V, generator=g)[:1 if r % 2 == 0 else 40]] = True
    masks["1 / 40 allowed tokens"] = a
    a = torch.ones(ROWS, V, dtype=torch.bool)
    a[:, : V // 2] = False  # chips 0 and 1 fully excluded
    masks["whole shards excluded"] = a
    masks["all allowed"] = torch.ones(ROWS, V, dtype=torch.bool)
    x = torch.randn(ROWS, V, generator=g) * 2.0
    for name, allowed in masks.items():
        h.set_logits(x)
        h.s.update_grammar_bitmask(pack(allowed))
        topk.pending_mask = h.s.grammar_bitmask_tensor
        v, i = topk(h.logits)
        xb = x.to(torch.bfloat16).float()
        masked = torch.where(allowed, xb, torch.tensor(float("-inf"))).reshape(ROWS, 4, W)
        want = torch.topk(masked, K, dim=-1).values
        vv = ttnn.to_torch(v, mesh_composer=comp).reshape(ROWS, 4, K).float()
        ii = ttnn.to_torch(i, mesh_composer=comp).reshape(ROWS, 4, K).to(torch.int64) & 0xFFFF
        ttnn.deallocate(v)
        ttnn.deallocate(i)
        vals = torch.equal(vv, want)
        ptr = torch.equal(torch.gather(masked, -1, ii), vv)
        distinct = all(len(set(ii[r, c].tolist())) == K for r in range(ROWS) for c in range(4))
        raw = ttnn.to_torch(h.logits, mesh_composer=comp).reshape(ROWS, V).float()
        check(vals and ptr and distinct and torch.equal(raw, xb),
              f"fold {name}: values == torch.topk of the masked shards {vals}, indices point at them {ptr}, distinct "
              f"{distinct}, logits unmasked in DRAM {torch.equal(raw, xb)}")
        if not vals:
            bad = (vv != want).nonzero().tolist()[:4]
            print("   first mismatches (row, chip, rank):", bad,
                  [(vv[b[0], b[1], b[2]].item(), want[b[0], b[1], b[2]].item()) for b in bad])
    check(topk.pending_mask is None, "pending mask consumed by the call")

    # traced step: GrammarMask program + LocalTopK vs the fold (llguidance-like and dense masks)
    from ..tt.sampler_fast import FoldedMask, GrammarMask

    s = h.s
    h.set_params([32] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.005] * ROWS, list(range(ROWS)), watch=[1.0] * ROWS)
    saved = s.__dict__.get("_apply_grammar_bitmask")
    for name in ("llguidance-like (2000 excluded, 16 rows)", "dense (30% excluded, every row)"):
        h.set_logits(x)
        s.update_grammar_bitmask(pack(masks[name]))
        res = {}
        for label, cls in (("GrammarMask", GrammarMask), ("fold", FoldedMask)):
            s._apply_grammar_bitmask = cls(mesh, s)
            res[label] = timed(mesh, lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=True))
        print(f"TIME step with grammar, {name}: " + "  ".join(f"{k} {us:.1f} us" for k, us in res.items()), flush=True)
    if saved is not None:
        s._apply_grammar_bitmask = saved
    else:
        del s._apply_grammar_bitmask


def main():
    mesh = open_mesh()
    try:
        x = ttnn.empty((1, 1, ROWS, W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
        comp = ttnn.ConcatMeshToTensor(mesh, dim=3)
        topk = LocalTopK(mesh)
        for name, host in cases().items():
            hb = host.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(hb.reshape(1, 1, ROWS, V), dtype=ttnn.bfloat16,
                                                            layout=ttnn.TILE_LAYOUT,
                                                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3)), x)
            shards = hb.float().reshape(ROWS, 4, W)
            want = torch.topk(shards, K, dim=-1).values
            v, i = topk(x)
            vv = ttnn.to_torch(v, mesh_composer=comp).reshape(ROWS, 4, K).float()
            ii = ttnn.to_torch(i, mesh_composer=comp).reshape(ROWS, 4, K).to(torch.int64) & 0xFFFF
            ttnn.deallocate(v)
            ttnn.deallocate(i)
            vals = torch.equal(vv, want)
            ptr = torch.equal(torch.gather(shards, -1, ii), vv)
            distinct = all(len(set(ii[r, c].tolist())) == K for r in range(ROWS) for c in range(4))
            check(vals and ptr and distinct, f"{name}: values == torch.topk (sorted) {vals}, indices point at them "
                  f"{ptr}, distinct {distinct}")
            if topk.version == 3:  # packed output (NEMOCHONK_SAMPLER_AG=one): tile 0 values, tile 1 index bits
                pk, none = topk(x, packed=True)
                pp = ttnn.to_torch(pk, mesh_composer=comp).reshape(ROWS, 4, 2 * K)
                ttnn.deallocate(pk)
                pv = pp[..., :K].float()
                pi = pp[..., K:].contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
                check(none is None and torch.equal(pv, vv) and torch.equal(pi, ii),
                      f"{name}: packed output == values and indices (bit-exact)")
            if not vals:
                bad = (vv != want).nonzero().tolist()[:4]
                print("   first mismatches (row, chip, rank):", bad,
                      [(vv[b[0], b[1], b[2]].item(), want[b[0], b[1], b[2]].item()) for b in bad])
        stock = lambda: ttnn.topk(x, k=K, dim=-1, stable=False)  # noqa: E731

        def run(fn):
            def f():
                a, b = fn()
                ttnn.deallocate(a)
                ttnn.deallocate(b)
            return f

        print(f"TIME top-32 per chip: stock {timed(mesh, run(stock)):8.1f} us  fused {timed(mesh, run(lambda: topk(x))):8.1f} us",
              flush=True)

        h = Harness(mesh, cand=32)
        s = h.s
        if os.environ.get("NEMOCHONK_SAMPLER_TOPK_WRITER", "3") == "3":
            packed_step(mesh, h)
            fold_cases(mesh, h)
        g = torch.Generator().manual_seed(3)
        h.set_logits(torch.randn(ROWS, V, generator=g) * 2.0)
        allowed = torch.ones(ROWS, V, dtype=torch.bool)
        allowed[:16, torch.randperm(V, generator=g)[:2000]] = False
        s.update_grammar_bitmask(pack(allowed))
        h.set_params([32] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.005] * ROWS, list(range(ROWS)), watch=[1.0] * ROWS)
        full = lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=True)  # noqa: E731
        cand = CandidateStage(mesh, s)
        res = {}
        for label, lt, cs in (("mask", None, None), ("mask+cand", None, cand), ("mask+topk", topk, None),
                              ("mask+topk+cand", topk, cand)):
            s.local_topk, s.candidate_stage = lt, cs
            res[label] = timed(mesh, full)
        s.local_topk, s.candidate_stage = None, None
        res["no grammar, stock"] = timed(mesh, lambda: s(h.logits, tt_out_tok=h.tok, apply_grammar=False))
        print("TIME step " + "  ".join(f"{k} {v:.1f} us" for k, v in res.items()), flush=True)
    finally:
        close_mesh(mesh)
    print(f"RESULT {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failures)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
