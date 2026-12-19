"""Teacher-forced B=16 decode, rows at mixed lengths past 2048 keys: are inactive rows (position -1) independent of the
active ones, and how far apart are the decode variants on identical inputs (rc_decode3: test_decode_step's inactive
phase failed its KL max < 0.05 bound at one position for fused and sel24, free-running, so not comparable).

Rows as test_decode_step NEMO_ROW_CTX=lo:hi (row 0 short, rows 1..15 at lo..hi tokens). Every row is fed a fixed
token sequence (another prompt's tokens), the same in every variant. At each of S steps:
  (a) every row active -> logits LA[s];
  (b) the GDP state restored, odd rows at -1 -> the even rows' logits must equal LA[s] bit for bit (row independence),
      and the odd rows' GDP state must be unchanged by the step (paused rows untouched);
  (a') the GDP state restored, every row active again -> must equal LA[s] (determinism; the KV of step s is rewritten
      with the same values), and the state then carries on to step s+1.
Row NEMO_AB_ROW (default 14) at steps NEMO_AB_STEPS (default 13..18) against the prefill path (1-token prefill on the
same prefix in a reference slot): KL, top-1. LA is saved to NEMO_AB_SAVE; NEMO_AB_REF=path[,path] compares LA with
other variants' saved LA (same inputs: KL mean / max, top-1 per row and step).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.decode_inactive_ab [steps]"""
import os
import sys

import torch

import ttnn

from ..tt import ckpt
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.model import NemoChonk
from .test_decode_step import PROMPTS, tok


def kl(p_logits, q_logits):
    p, q = torch.log_softmax(p_logits.float(), -1), torch.log_softmax(q_logits.float(), -1)
    return float((p.exp() * (p - q)).sum())


def main():
    B = 16
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    lo, hi = (int(v) for v in os.environ.get("NEMO_ROW_CTX", "2800:7000").split(":"))
    arow = int(os.environ.get("NEMO_AB_ROW", "14"))
    s0, s1 = (int(v) for v in os.environ.get("NEMO_AB_STEPS", "13:18").split(":"))
    from ..tt.decode import DecodeStep

    t = tok()
    row_ctx = [0] + [lo + (hi - lo) * (r - 1) // (B - 2) for r in range(1, B)]
    seqs, forced = [], []
    for r in range(B):
        ids = t.encode(PROMPTS[r % len(PROMPTS)], bos=True, eos=False)
        if r > 0 and row_ctx[r] > len(ids):
            txt = " " + PROMPTS[(r + 3) % len(PROMPTS)]
            n = len(t.encode(txt, bos=False, eos=False))
            filler = t.encode(txt * (row_ctx[r] // max(1, n) + 2), bos=False, eos=False)
            ids = [ids[0]] + filler[: row_ctx[r] - len(ids)] + ids[1:]
        seqs.append(list(ids))
        txt = " " + PROMPTS[(r + 7) % len(PROMPTS)]
        f = t.encode(txt * (S // max(1, len(t.encode(txt, bos=False, eos=False))) + 2), bos=False, eos=False)
        forced.append(f[: S + 1])
    print(f"RES rows {[len(s) for s in seqs]}; {S} teacher-forced steps; reference row {arow} steps {s0}..{s1}",
          flush=True)
    mesh = open_mesh()
    ok = True
    try:
        ref_slot = B
        with heartbeat("weights"):
            m = NemoChonk(mesh, max_slots=B + 1)
        bs = 128
        per = (max(len(s) for s in seqs) + S + 2 * bs) // bs
        caches = m.allocate_caches(num_kv_blocks=per * (B + 1), block_size=bs)
        tables = [torch.arange(r * per, (r + 1) * per, dtype=torch.int32) for r in range(B + 1)]
        with heartbeat("prefill"):
            for r in range(B):
                ids = torch.tensor(seqs[r])
                for s in range(0, len(ids), 8192):
                    m.prefill_row(ids[: min(len(ids), s + 8192)], s, r, tables[r], want_hidden=False)
            # reference slot: row arow's prefix (decode feeds forced[arow][k] at position len + k)
            ids = torch.tensor(seqs[arow])
            for s in range(0, len(ids), 8192):
                m.prefill_row(ids[: min(len(ids), s + 8192)], s, ref_slot, tables[ref_slot], want_hidden=False)
        refseq = list(seqs[arow])
        rep = ttnn.ReplicateTensorToMesh(mesh)
        dev = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)
        tokv = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        posv = torch.full((B,), -1, dtype=torch.int32)
        tok_d, pos_d = dev(tokv, ttnn.uint32), dev(posv, ttnn.int32)
        pt_d = dev(torch.stack(tables[:B]), ttnn.int32)
        logits = ttnn.empty((1, 1, 32, ckpt.VOCAB // mesh.get_num_devices()), dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        with heartbeat("decode build"):
            step = DecodeStep(mesh, m, caches, B, page_table_width=per)
        print(f"RES decode MQA {step.mqa_choice}; NEMO_MQA_EXP={os.environ.get('NEMO_MQA_EXP', '')!r}", flush=True)
        gst = [st for st in m.caches["gdp"].values()]

        def full():
            return torch.cat([ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(logits)], -1)[0, 0]

        def run(k, active):
            for r in range(B):
                tokv[0, 0, 0, r] = forced[r][k]
            pos = torch.tensor([len(seqs[r]) + k if active[r] else -1 for r in range(B)], dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(tokv, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                            mesh_mapper=rep), tok_d)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                            mesh_mapper=rep), pos_d)
            step(tok_d, pos_d, pt_d, logits)
            ttnn.synchronize_device(mesh)
            return full()[:B].clone()

        def snap():
            return [(ttnn.clone(st.conv), ttnn.clone(st.rec)) for st in gst]

        def restore(sn):
            for st, (c, r_) in zip(gst, sn):
                ttnn.copy(c, st.conv)
                ttnn.copy(r_, st.rec)

        def host_state(rows):
            out = []
            for st in gst:  # every chip (each holds its heads' state)
                for dc, dr in zip(ttnn.get_device_tensors(st.conv), ttnn.get_device_tensors(st.rec)):
                    out.append((ttnn.to_torch(dc)[rows].view(torch.int16).clone(),
                                ttnn.to_torch(dr)[rows].view(torch.int32).clone()))
            return out

        mqc = list(m.caches["mqa"].values())
        nblk = per * (B + 1)
        owner = {}
        for r in range(B + 1):
            for blk in tables[r].tolist():
                owner[int(blk)] = r

        def raw(x):
            """device tensor -> per chip [blocks, -1] comparable bits (bf16 as int16; other dtypes as float)."""
            out = []
            for d in ttnn.get_device_tensors(x):
                h = ttnn.to_torch(d)
                h = h.view(torch.int16) if h.dtype == torch.bfloat16 else h.float()
                out.append(h.reshape(nblk, -1).clone())
            return out

        def cache_bits():
            return [(raw(c.kv), raw(c.idx)) for c in mqc]

        def cache_changed(before, after):
            """changed elements per owner class: odd rows, even rows, other blocks (reference slot, unused)."""
            cnt = {"odd": 0, "even": 0, "other": 0}
            for (kb, ib), (ka, ia) in zip(before, after):
                for xs, ys in ((kb, ka), (ib, ia)):
                    for x, y in zip(xs, ys):
                        if x.dtype.is_floating_point:
                            diff = ~((x == y) | (torch.isnan(x) & torch.isnan(y)))
                        else:
                            diff = x != y
                        per_blk = diff.sum(-1)
                        for blk in per_blk.nonzero().flatten().tolist():
                            r = owner.get(blk)
                            key = "other" if r is None or r >= B else ("odd" if r % 2 else "even")
                            cnt[key] += int(per_blk[blk])
            return cnt

        cache_steps = {0, S // 2, S - 1}
        cache_odd = 0
        allact = [True] * B
        half = [r % 2 == 0 for r in range(B)]
        odd = [r for r in range(B) if r % 2]
        LA = []
        n_b_diff, n_det_diff, n_state_diff = 0, 0, 0
        b_kl = []
        ref = []
        for k in range(S):
            sn = snap()
            la = run(k, allact)
            restore(sn)
            before = host_state(odd)
            cb = cache_bits() if k in cache_steps else None
            lb = run(k, half)
            after = host_state(odd)
            if cb is not None:
                cc = cache_changed(cb, cache_bits())
                cache_odd += cc["odd"] + cc["other"]
                print(f"RES step {k} (b): MQA KV + indexer cache changed elements (all {len(mqc)} layers, all chips): "
                      f"odd rows' blocks {cc['odd']}, other blocks {cc['other']}, even rows' blocks {cc['even']} "
                      f"(rewritten at their position)", flush=True)
            sd = sum(int((x[0] != y[0]).sum()) + int((x[1] != y[1]).sum()) for x, y in zip(before, after))
            n_state_diff += sd
            nsame = 0
            for r in range(B):
                if half[r]:
                    same = torch.equal(la[r], lb[r])
                    nsame += int(same)
                    n_b_diff += 0 if same else 1
                    b_kl.append((kl(la[r], lb[r]), k, r, int(la[r].argmax()) == int(lb[r].argmax())))
            restore(sn)
            la2 = run(k, allact)
            det = sum(0 if torch.equal(la[r], la2[r]) else 1 for r in range(B))
            n_det_diff += det
            for x in sn:
                ttnn.deallocate(x[0])
                ttnn.deallocate(x[1])
            LA.append(la.to(torch.bfloat16))
            # the prefill path at row arow: the token fed at step k sits at position len + k
            lr = m.logits_host(m.prefill_row(torch.tensor(refseq + [forced[arow][k]]), len(refseq), ref_slot,
                                             tables[ref_slot]))
            refseq.append(forced[arow][k])
            if s0 <= k <= s1:
                ref.append((k, kl(lr, la[arow]), int(lr.argmax()) == int(la[arow].argmax())))
            print(f"RES step {k}: (b) even rows bit-identical to (a): {nsame}/{sum(half)}; odd-row GDP state changed "
                  f"elements {sd}; (a') == (a) rows {B - det}/{B}", flush=True)
        worst = max(b_kl, key=lambda x: x[0])
        print(f"RES (b) vs (a): even-row logits not bit-identical in {n_b_diff}/{len(b_kl)} row-steps; KL mean "
              f"{sum(x[0] for x in b_kl) / len(b_kl):.3g} max {worst[0]:.3g} (step {worst[1]} row {worst[2]}); top1 "
              f"{sum(x[3] for x in b_kl)}/{len(b_kl)}", flush=True)
        print(f"RES paused rows: GDP state changed elements over {S} steps: {n_state_diff} "
              f"{'PASS' if n_state_diff == 0 else 'FAIL'}", flush=True)
        print(f"RES paused rows: MQA cache changed elements in odd-row / unowned blocks at steps {sorted(cache_steps)}: "
              f"{cache_odd} {'PASS' if cache_odd == 0 else 'FAIL'}", flush=True)
        print(f"RES determinism (a') vs (a): rows differing {n_det_diff}/{S * B} {'PASS' if n_det_diff == 0 else 'FAIL'}",
              flush=True)
        for k, d, t1 in ref:
            print(f"RES row {arow} step {k} vs prefill path: KL {d:.3g} top1 {'=' if t1 else 'DIFF'}", flush=True)
        ok = n_state_diff == 0 and n_det_diff == 0 and cache_odd == 0
        path = os.environ.get("NEMO_AB_SAVE")
        if path:
            torch.save(torch.stack(LA), path)
            print(f"RES saved LA {tuple(torch.stack(LA).shape)} -> {path}", flush=True)
        for other in filter(None, os.environ.get("NEMO_AB_REF", "").split(",")):
            if not os.path.exists(other):
                print(f"RES no reference {other}", flush=True)
                continue
            O = torch.load(other).float()
            mine = torch.stack(LA).float()
            ks = [(kl(O[k, r], mine[k, r]), k, r, int(O[k, r].argmax()) == int(mine[k, r].argmax()))
                  for k in range(min(len(O), len(mine))) for r in range(B)]
            w = max(ks, key=lambda x: x[0])
            print(f"RES vs {os.path.basename(other)}: KL mean {sum(x[0] for x in ks) / len(ks):.3g} max {w[0]:.3g} "
                  f"(step {w[1]} row {w[2]}); top1 {sum(x[3] for x in ks)}/{len(ks)}; row {arow} steps {s0}..{s1} KL "
                  f"{[round(x[0], 4) for x in ks if x[2] == arow and s0 <= x[1] <= s1]}", flush=True)
    finally:
        close_mesh(mesh)
    return ok


if __name__ == "__main__":
    from ..tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
