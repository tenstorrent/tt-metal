#!/usr/bin/env python3
"""Decode accuracy of the whole model (fused decode programs) vs the fp32 reference logits. Run through tools/devjob.sh.

Text: cache/qwen4_goldens/acc_text.pt (1607 tokens of chat: science, code, agentic; role/section masks; fp32 logits of
every position), routes acc_text_router_ids.pt (fp32 reference expert ids per layer and position).

A run "<routing>:<P>" (routing free | forced):
  prefill tokens [0, P) of slot 0 (tt/prefill.py; P=0: fresh state, decode only), handoff to decode (qsa_pos, page
  table, raw indexer keys of the incomplete group), then teacher-forced decode of tokens P .. T-2 at B=1. Each step's
  full logits come from the LM head (dbg_logits, both vocab halves, fp32) and are scored against the golden logits of
  the same position: KL(ref || dev) and top-1 per position bucket / role / section (tests/host_acc_study.py
  all_stats: position t is scored on the role of the token it predicts; the headline excludes tool-output targets).
  forced: every MoE layer uses the reference expert ids of the position (decoder forced=True, set_forced).
Two runs with different P are also compared with each other on the positions both decoded (KL between the device
logits): the prefill -> decode state handoff check.

    python -u tests/acc_decode.py --runs free:128,free:1024 [--steps N]      (one routing per process)
Env: ACC_NL (decoder layers, default all; debug).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, MODEL)
sys.path.insert(0, HERE)

GD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens"
OUT = os.path.join(MODEL, "logs", "acc_decode")

# REPORT.md bounds (headline = all positions except tool-output targets)
BOUNDS = {
    "free": [
        ("headline", "kl_mean", "<=", 0.10),
        ("headline", "kl_p95", "<=", 0.35),
        ("headline", "top1", ">=", 0.92),
        ("b512p", "kl_mean", "<=", 0.03),
        ("assistant", "kl_mean", "<=", 0.015),
        ("assistant", "top1", ">=", 0.96),
    ],
    "forced": [
        ("headline", "kl_mean", "<=", 0.005),
        ("headline", "kl_p95", "<=", 0.02),
        ("headline", "top1", ">=", 0.975),
    ],
}


def kl_agree(ref, lg):
    lp = torch.log_softmax(ref.double(), -1)
    lq = torch.log_softmax(lg.double(), -1)
    return float((lp.exp() * (lp - lq)).sum(-1)), bool(ref.argmax() == lg.argmax())


def check_bounds(stats, routing):
    out = []
    for sel, key, op, lim in BOUNDS[routing]:
        s = stats.get(sel)
        if s is None:
            continue
        v = s[key]
        ok = v <= lim if op == "<=" else v >= lim
        out.append(dict(sel=sel, key=key, value=v, op=op, bound=lim, ok=bool(ok)))
    return out


class Harness:
    def __init__(self, md, forced, nl=None, B=1, pt="scrambled", nb=None):
        from qwen4_ref import Qwen4Ref
        from tt.fused.decoder import Qwen4Decoder
        from tt.fused.lmhead import LmHead
        from tt.fused.ple import PleHost
        from tt.prefill import BLOCK, Qwen4Prefill, Qwen4State
        from tt.weights import Qwen4Weights, dram_used_per_chip

        import ttnn

        self.ttnn, self.md = ttnn, md
        t0 = time.time()
        self.ref = Qwen4Ref(cache_dense=False)  # host tables (embedding, PLE)
        W = Qwen4Weights(md)
        W.load_all(verbose=False)
        self.W, self.cfg = W, W.cfg
        # pages for every position a slot reaches: qsa_pos advances on device every step, also for slots past the
        # end of the text in a lockstep B > 1 run (start <= 624 + 1478 steps < 3072)
        nb = nb or (32 if B == 1 else 48)
        self.B = B
        self.st = Qwen4State(md, W.cfg, num_blocks=nb * B, max_blocks_per_user=nb)
        for s in range(B):  # slot s: blocks in a slot-specific scrambled order
            ident = s == 0 or pt == "identity"
            self.st.page_table[s] = s * nb + (np.arange(nb) if ident else np.random.default_rng(s).permutation(nb))
        self.P = Qwen4Prefill(md, W, self.st, ref=self.ref, max_chunk=4096)
        t1 = time.time()
        # one decoder per process (each owns its shared L1 receive slots); the decoder's own LM head is replaced by
        # one that also writes the full logits (dbg_logits), on the same final hyper state / params / tokens
        self.is_forced = forced
        # ACC_TRACE=1: served path, traced (decoder's own LM head + its logits variant; exec_a / PLE upload /
        # exec_b(logits=True) / read_logits). Captured here, before any prefill: capture runs 3 steps on slot 0,
        # whose state the handoff / reset_slot of each run then replaces.
        self.trace = os.environ.get("ACC_TRACE") == "1" and nl is None
        self.dec = Qwen4Decoder(
            md, W.L, self.st, B=B, n_layers=nl, lm_head=self.trace, forced=forced, logits_variant=self.trace
        )
        d = self.dec
        self.lm = None
        if self.trace:
            d.write_page_table(self.st.page_table.copy())
            d.write_positions([0 if s < B else -1 for s in range(32)])
            d.capture()
        elif nl is None:
            self.lm = LmHead(d.sh, W.L, B, d.h_final, d.params, d.tokens, dbg_logits=True)
        self.ple = PleHost(self.ref, li=self.cfg.ple_layers[0], ctx=self.st.ple_ctx)
        used, tot = dram_used_per_chip(md)
        print(
            f"[setup] weights+prefill {t1 - t0:.0f} s, decoders {time.time() - t1:.0f} s; DRAM per chip "
            f"{used / 2**30:.2f}/{tot / 2**30:.2f} GiB",
            flush=True,
        )
        self.BLOCK = BLOCK

    def handoff(self, pos):
        """pos {slot: length prefilled}: the decoder's serving interface (page table, positions with -1 for slots not
        in the step, incomplete-group raw indexer keys)."""
        d = self.dec
        if os.environ.get("ACC_HANDOFF") == "all_active":  # debug: every slot active (no mask), positions per slot
            d.write_page_table(self.st.page_table.copy())
            d.write_positions([pos.get(s, 0) for s in range(32)])
            for s, p in pos.items():
                d.load_prefill_slot(s, p)
            return
        d.write_page_table(self.st.page_table.copy())
        d.write_positions([pos.get(s, -1) for s in range(32)])
        for s, p in pos.items():
            d.load_prefill_slot(s, p)

    # -- state -------------------------------------------------------------------------------------------------------
    def reset_slot(self, slot=0):
        """Zero slot's recurrent states (GDN rec/conv, PLE conv) and PLE context (decode from position 0)."""
        ttnn, P, st = self.ttnn, self.P, self.st
        for li, t in st.gdn_conv.items():
            P.write_slot_rows(
                t, P.up(torch.zeros(1, 1, t.shape[0], t.shape[-1]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), slot
            )
        for li, t in st.ple_conv.items():
            P.write_slot_rows(
                t, P.up(torch.zeros(1, 1, t.shape[0], t.shape[-1]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), slot
            )
        for li, t in st.gdn_rec.items():
            z = ttnn.from_torch(
                torch.zeros([1] + list(t.shape)[1:]),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.md,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
            ttnn.fill_cache(t, z, slot)
        self.ple.fresh(slot)

    def logits(self):
        ttnn = self.ttnn
        if self.trace:
            lg = self.dec.read_logits()
            return lg[0].float()
        lg = ttnn.to_torch(self.lm.lg, mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0))
        return torch.cat([lg[0], lg[32]]).float()  # chip c holds vocab half c

    # -- one run -----------------------------------------------------------------------------------------------------
    def run(self, toks, routing, p0, steps=None, routes=None, noprefill=False):
        ttnn = self.ttnn
        forced = routing == "forced"
        assert forced == self.is_forced
        d, T = self.dec, len(toks)
        t0 = time.time()
        if p0 > 0 and not noprefill:
            self.pf_last = self.P.prefill(toks[:p0], 0, 0)
        else:
            self.reset_slot(0)
        self.handoff({0: p0})
        ttnn.synchronize_device(self.md)
        if os.environ.get("ACC_STATE_DUMP"):  # GDN recurrent / conv state of slot 0 after the prefill (both chips)
            sd = {}
            for li in sorted(self.st.gdn_rec)[: int(os.environ.get("ACC_STATE_NL", "6"))]:
                rec = [ttnn.to_torch(t)[0].float() for t in ttnn.get_device_tensors(self.st.gdn_rec[li])]
                conv = [ttnn.to_torch(t)[:, 0, 0].float() for t in ttnn.get_device_tensors(self.st.gdn_conv[li])]
                sd[li] = dict(rec=torch.cat(rec, 0), conv=torch.cat(conv, -1))
            torch.save(sd, os.environ["ACC_STATE_DUMP"])
            print(f"  GDN state dump ({len(sd)} layers) -> {os.environ['ACC_STATE_DUMP']}", flush=True)
        if os.environ.get("ACC_POISON") == "1":  # read-before-write check: NaN-fill the CB region of L1 on all cores
            from l1_poison import NAN2, run_poison

            sh = d.sh
            # below every L1 buffer / global semaphore: the largest free block starts at the allocator base
            mv = ttnn.get_memory_view(self.md, ttnn.BufferType.L1)
            lim = (
                ttnn.get_allocator_base_address(self.md, ttnn.BufferType.L1) + mv.largest_contiguous_bytes_free_per_bank
            )
            lim = min([lim, sh.rb.buffer_address()] + list(sh.gsem_addr))
            # ACC_POISON_PAT: nan (default) | 1.0 | -2.0 | 0x<32-bit word>. bf16 pairs (fp32 reads see ~1.004 / ~-2.00005).
            # NaN/0/inf/denormal cannot show a stale row leaking into a running max; values around +-1..2 can.
            pat = os.environ.get("ACC_POISON_PAT", "nan")
            pat = {"nan": NAN2, "1.0": 0x3F803F80, "-2.0": 0xC000C000}.get(pat) or int(pat, 16)
            run_poison(self.md, [sh.cst, sh.ts], lim, pat)
        t_pf = time.time() - t0
        last = T - 1 if steps is None else min(T - 1, p0 + steps)
        out = {}
        t0 = time.time()
        tw = 0.0
        for p in range(p0, last):
            tk = torch.zeros(32, dtype=torch.long)
            tk[0] = toks[p]
            d.write_tokens(tk)
            if forced:
                for li in d.moe:
                    d.set_forced(li, routes[li][p : p + 1])
            ldump = os.environ.get("ACC_LAYER_DUMP") if p == p0 else None
            if (os.environ.get("ACC_POISON") == "1" and p < p0 + 2) or ldump:  # program by program: NaN / dump
                cur = 1
                hs = {}
                for k, (name, f) in enumerate(d.prog_a + d.prog_b):
                    if k == len(d.prog_a):
                        self.ttnn_write_emb(d, {0: int(toks[p])})
                    f()
                    h = ttnn.to_torch(d.hx[cur], mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0)).float()
                    hs[name] = (cur, h[[0, 32]].clone())
                    cur ^= 1
                    if ldump:
                        continue
                    nan = torch.isnan(h[[0, 32]]).any(-1).tolist()
                    if any(nan):
                        print(f"    pos {p} {name}: NaN in row 0 (chip0, chip1) {nan}", flush=True)
                        break
                if ldump:  # hx row 0 (both chips) after each program, and which hx buffer it was read from
                    torch.save(dict(hs=hs, pos=p, names=[n for n, _ in d.prog_a + d.prog_b]), ldump)
                    print(f"  layer dump at pos {p}: {len(hs)} programs -> {ldump}", flush=True)
            elif self.trace:
                d.exec_a()
                self.ttnn_write_emb(d, {0: int(toks[p])})
                d.exec_b(logits=True)
            else:
                d.run_a()
                self.ttnn_write_emb(d, {0: int(toks[p])})
                d.run_b()
            if self.lm is not None or self.trace:
                if self.lm is not None:
                    self.lm.run(0)
                tr = time.time()
                out[p] = self.logits()
                tw += time.time() - tr
            if (p - p0) % 200 == 0:
                print(f"  [{routing}:{p0}] pos {p} ({time.time() - t0:.0f} s)", flush=True)
        ttnn.synchronize_device(self.md)
        n = max(1, last - p0)
        print(
            f"  [{routing}:{p0}] prefill {t_pf:.1f} s; {n} decode steps {time.time() - t0:.0f} s "
            f"({(time.time() - t0) / n * 1e3:.0f} ms/step, logits readback {tw / n * 1e3:.0f} ms)",
            flush=True,
        )
        return out

    def run_batch(self, toks, routing, p0s, gl, routes=None, steps=None):
        """B slots in lockstep, slot s prefilled to p0s[s], then teacher-forced; KL / top-1 computed per step on the
        host (all 32 logits rows of the LM head). Returns {slot: (kl [T], agree [T], scored [T])}."""
        assert not self.trace, "ACC_TRACE: B=1 runs only"
        ttnn = self.ttnn
        forced = routing == "forced"
        assert forced == self.is_forced
        d, T, B = self.dec, len(toks), self.B
        t0 = time.time()
        for s in range(B):
            self.P.prefill(toks[: p0s[s]], s, 0)
        self.handoff({s: p0s[s] for s in range(B)})
        ttnn.synchronize_device(self.md)
        t_pf = time.time() - t0
        kl = torch.full((B, T), float("nan"))
        agree = torch.zeros(B, T, dtype=torch.bool)
        scored = torch.zeros(B, T, dtype=torch.bool)
        nsteps = T - 1 - min(p0s) if steps is None else min(steps, T - 1 - min(p0s))
        t0 = time.time()
        for i in range(nsteps):
            ps = [min(p0s[s] + i, T - 1) for s in range(B)]  # finished slots keep decoding the last token (unscored)
            tk = torch.zeros(32, dtype=torch.long)
            tk[:B] = toks[torch.as_tensor(ps)]
            d.write_tokens(tk)
            if forced:
                for li in d.moe:
                    d.set_forced(li, torch.stack([routes[li][p] for p in ps]))
            d.run_a()
            self.ttnn_write_emb(d, {s: int(tk[s]) for s in range(B)})
            d.run_b()
            self.lm.run(0)
            lg = ttnn.to_torch(self.lm.lg, mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0))
            lg = torch.cat([lg[:B], lg[32 : 32 + B]], dim=1).double()
            live = [s for s in range(B) if p0s[s] + i < T - 1]
            if not live:
                continue
            ref = gl[torch.as_tensor([ps[s] for s in live])].double()
            lp, lq = torch.log_softmax(ref, -1), torch.log_softmax(lg[live], -1)
            k = (lp.exp() * (lp - lq)).sum(-1)
            a = ref.argmax(-1) == lg[live].argmax(-1)
            for j, s in enumerate(live):
                kl[s, ps[s]], agree[s, ps[s]], scored[s, ps[s]] = float(k[j]), bool(a[j]), True
            if i % 200 == 0:
                print(f"  [{routing}:B{B}] step {i} ({time.time() - t0:.0f} s)", flush=True)
        dt = time.time() - t0
        print(f"  [{routing}:B{B}] prefill {t_pf:.0f} s; {nsteps} steps {dt:.0f} s ({dt / nsteps * 1e3:.0f} ms/step)")
        return kl, agree, scored

    def diag_rows(self, toks, p0, nsteps=None):
        nsteps = nsteps or int(os.environ.get("DIAG_STEPS", "3"))
        """B slots with identical inputs (all prefilled to p0, same tokens): after every program of the step, rows
        that differ from row 0 (both chips) in the program's output hyper state. Identical inputs on identical math
        must give bit-identical rows; the first program with a differing row localizes a per-user defect."""
        ttnn, d, B = self.ttnn, self.dec, self.B
        for s in range(B):
            if p0 > 0:
                self.P.prefill(toks[:p0], s, 0)
            else:
                self.reset_slot(s)
        self.handoff({s: p0 for s in range(B)})
        # caches after the prefills: every slot's logical pages must equal slot 0's (identical inputs)
        st = self.st
        npg = (p0 + 63) // 64
        for name, caches in (("k", st.k), ("v", st.v), ("idx_raw", st.idx_raw), ("idx_comp", st.idx_comp)) * (npg > 0):
            for li in sorted(caches)[:2]:
                c = ttnn.to_torch(caches[li], mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=1)).float()
                pg = lambda s_: torch.stack([c[int(st.page_table[s_][j])] for j in range(npg)])  # noqa: E731
                ref = pg(0)
                bad = [s_ for s_ in range(B) if not torch.equal(pg(s_), ref)]
                print(f"  cache {name}[{li}] after prefill: slots != slot 0: {bad}", flush=True)
        for name, caches in (("gdn_rec", st.gdn_rec), ("gdn_conv", st.gdn_conv)):
            li = sorted(caches)[0]
            c = ttnn.to_torch(ttnn.get_device_tensors(caches[li])[0]).float()
            sl = (lambda s_: c[s_]) if name == "gdn_rec" else (lambda s_: c[:, :, s_])
            bad = [s_ for s_ in range(B) if not torch.equal(sl(s_), sl(0))]
            print(f"  {name}[{li}] after prefill: slots != slot 0: {bad}", flush=True)
        qp = ttnn.to_torch(ttnn.get_device_tensors(st.qsa_pos)[0]).reshape(-1)[:B].tolist()
        rb = ttnn.to_torch(ttnn.get_device_tensors(st.idx_rawbuf[sorted(st.idx_rawbuf)[0]])[0]).float().reshape(32, -1)
        print(f"  qsa_pos {qp}; idx_rawbuf rows != row 0: {[s_ for s_ in range(B) if not torch.equal(rb[s_], rb[0])]}")
        progs = d.prog_a + d.prog_b
        last = None
        for i in range(nsteps):
            p = p0 + i
            tk = torch.zeros(32, dtype=torch.long)
            tk[:B] = int(toks[p])
            d.write_tokens(tk)
            cur = 1  # program k writes hx[(k + 1) % 2] (the decoder alternates its two hyper buffers)
            for k, (name, f) in enumerate(progs):
                if k == len(d.prog_a):
                    self.ttnn_write_emb(d, {s: int(toks[p]) for s in range(B)})
                f()
                if name == "lmhead":
                    continue
                h = ttnn.to_torch(d.hx[cur], mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0)).float()
                cur ^= 1
                ref = h[0]
                diff = (h[:B] - ref).abs().amax(-1)
                diff1 = (h[32 : 32 + B] - ref).abs().amax(-1)
                bad = [s for s in range(B) if diff[s] > 0 or diff1[s] > 0]
                rel = float(max(diff.max(), diff1.max()) / ref.abs().max().clamp(min=1e-30))
                if bad == last and not torch.isnan(h).any():
                    continue  # print only where the set of differing rows changes
                last = bad
                print(
                    f"  step {i} pos {p} {name:10s}: rows != row0: {bad if len(bad) < 32 else 'all'} max rel {rel:.2e}"
                    + (f" (nan {bool(torch.isnan(h).any())})" if torch.isnan(h).any() else ""),
                    flush=True,
                )
            if self.lm is not None:
                self.lm.run(0)

    def ttnn_write_emb(self, d, tokens):
        from tt.fused.ple import write_emb

        write_emb(d.ple_emb, self.ple.emb_step(tokens), self.md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="free:128,free:1024")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--B", type=int, default=1, help="B > 1: one lockstep run, slot s prefilled to P + s * stride")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--pt", default="scrambled", help="page tables of slots > 0: scrambled | identity")
    ap.add_argument(
        "--long",
        default=None,
        help="token json (reference/ref_logits.py long): prefill --long-p tokens chunked as served, then --steps "
        "teacher-forced decode steps vs the fp32 decode logits <dir>/<name>_decode_logits_fp32.pt (free routing)",
    )
    ap.add_argument("--long-p", type=int, default=32768)
    ap.add_argument(
        "--long-dd", default="", help="extra decode starts for the decode-vs-prefill check, e.g. 2048,16384"
    )
    ap.add_argument("--diag", action="store_true", help="B slots, identical inputs: rows != row 0 after each program")
    a = ap.parse_args()
    from host_acc_study import all_stats
    from tt.fused.common import open_q4_mesh

    import ttnn

    g = torch.load(f"{GD}/acc_text.pt")
    toks, role, section, gl = g["tokens"], g["role"], g["section"], g["logits"]
    routes = torch.load(f"{GD}/acc_text_router_ids.pt")
    T = len(toks)
    runs = [(r.split(":")[0], int(r.split(":")[1])) for r in a.runs.split(",") if r]
    nl = int(os.environ["ACC_NL"]) if os.environ.get("ACC_NL") else None
    os.makedirs(OUT, exist_ok=True)
    if a.long:
        return long_main(a, open_q4_mesh)
    md = open_q4_mesh((512 if os.environ.get("ACC_TRACE") == "1" else 64) << 20)
    res = {}
    dev_lg = {}
    try:
        assert len({r for r, _ in runs}) == 1, "one routing per process (one decoder)"
        H = Harness(md, runs[0][0] == "forced", nl, B=a.B, pt=a.pt)
        if a.diag:
            H.diag_rows(toks, runs[0][1])
            runs = []
        elif a.B > 1:
            routing, p0 = runs[0]
            p0s = [p0 + s * a.stride for s in range(a.B)]
            kl, agree, scored = H.run_batch(toks, routing, p0s, gl, routes, a.steps)
            per = []
            for s in range(a.B):
                r = role.clone()
                r[1:][~scored[s, :-1]] = -1
                st = all_stats(torch.nan_to_num(kl[s], nan=0.0), agree[s], r, section)
                per.append(dict(p0=p0s[s], stats=st, bounds=check_bounds(st, routing)))
                h = st["headline"]
                nout = sum(not b["ok"] for b in per[-1]["bounds"])
                print(
                    f"[{routing}:B{a.B} slot {s} P={p0s[s]}] headline KL {h['kl_mean']:.4f} p95 {h['kl_p95']:.4f} "
                    f"top1 {h['top1']:.4f} n={h['n']} | assistant "
                    f"{st['assistant']['kl_mean']:.4f}/{100 * st['assistant']['top1']:.1f}% | out of bounds: {nout} | "
                    "KL per 50 steps "
                    + " ".join(f"{float(x):.3f}" for x in kl[s][scored[s]].split(50)[:12] for x in [x.mean()]),
                    flush=True,
                )
            # pooled over slots (every (slot, position) pair once)
            m = scored.flatten()
            pooled_kl, pooled_ag = kl.flatten()[m], agree.flatten()[m]
            res[f"{routing}:B{a.B}"] = dict(
                per_slot=per,
                pooled=dict(
                    n=int(m.sum()),
                    kl_mean=float(pooled_kl.mean()),
                    kl_p95=float(pooled_kl.quantile(0.95)),
                    top1=float(pooled_ag.float().mean()),
                ),
                slots_out_of_bounds=[s for s in range(a.B) if any(not b["ok"] for b in per[s]["bounds"])],
            )
            print(f"[{routing}:B{a.B}] pooled (all roles) {json.dumps(res[f'{routing}:B{a.B}']['pooled'])}")
            print(f"[{routing}:B{a.B}] slots out of bounds: {res[f'{routing}:B{a.B}']['slots_out_of_bounds']}")
            torch.save(
                dict(kl=kl, agree=agree, scored=scored, p0s=p0s), os.path.join(OUT, f"{routing}_B{a.B}{a.tag}.pt")
            )
            runs = []
        for routing, p0 in runs:
            name = f"{routing}:{p0}"
            lg = H.run(toks, routing, p0, a.steps, routes)
            if not lg:
                continue
            kl = torch.full((T,), float("nan"))
            agree = torch.zeros(T, dtype=torch.bool)
            for p, x in lg.items():
                kl[p], agree[p] = kl_agree(gl[p], x)
            scored = torch.zeros(T, dtype=torch.bool)
            scored[list(lg)] = True
            r = role.clone()
            r[1:][~scored[:-1]] = -1  # position t is scored on role[t + 1]: unscored positions get target role -1
            kl0 = torch.nan_to_num(kl, nan=0.0)
            st = all_stats(kl0, agree, r, section)
            res[name] = dict(stats=st, bounds=check_bounds(st, routing), n=len(lg))
            dev_lg[name] = {p: x.half() for p, x in lg.items()}
            torch.save(dict(kl=kl, agree=agree), os.path.join(OUT, f"{routing}_{p0}{a.tag}.pt"))
            h = st["headline"]
            print(
                f"[{name}] headline KL {h['kl_mean']:.4f} p95 {h['kl_p95']:.4f} top1 {h['top1']:.4f} n={h['n']} | "
                + " ".join(
                    f"{k} {st[k]['kl_mean']:.4f}/{100 * st[k]['top1']:.1f}%"
                    for k in ("b0_255", "b256_511", "b512p", "assistant", "prompt", "tool_output")
                    if st.get(k)
                ),
                flush=True,
            )
            for b in res[name]["bounds"]:
                print(
                    f"    {'ok ' if b['ok'] else 'OUT'} {b['sel']}.{b['key']} = {b['value']:.4f} {b['op']} {b['bound']}",
                    flush=True,
                )
        # handoff: device vs device on positions both runs decoded (same routing)
        names = list(dev_lg)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a_, b_ = names[i], names[j]
                if a_.split(":")[0] != b_.split(":")[0]:
                    continue
                common = sorted(set(dev_lg[a_]) & set(dev_lg[b_]))
                if not common:
                    continue
                kls = torch.tensor([kl_agree(dev_lg[a_][p].float(), dev_lg[b_][p].float())[0] for p in common])
                agr = torch.tensor([kl_agree(dev_lg[a_][p].float(), dev_lg[b_][p].float())[1] for p in common])
                # first 64 decoded positions of the later start: where a handoff error would show most
                p1 = max(int(a_.split(":")[1]), int(b_.split(":")[1]))
                near = torch.tensor([p < p1 + 64 for p in common])
                e = dict(
                    n=len(common),
                    kl_mean=float(kls.mean()),
                    kl_p95=float(kls.quantile(0.95)),
                    kl_max=float(kls.max()),
                    top1_agree=float(agr.float().mean()),
                    kl_mean_first64=float(kls[near].mean()) if near.any() else None,
                )
                res[f"handoff {a_} vs {b_}"] = e
                print(f"[handoff {a_} vs {b_}] {json.dumps(e)}", flush=True)
    finally:
        ttnn.close_mesh_device(md)
    with open(os.path.join(OUT, f"acc_decode{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


def long_main(a, open_q4_mesh):
    """Long position: prefill P = --long-p tokens (Qwen4Prefill, chunk 4096 as served), handoff, --steps decode steps
    teacher-forced on the file's tokens; KL / top-1 vs the fp32 reference decode logits (same positions), and the
    prefill's last-position logits vs the reference top-K at P - 1 (KL over the reference top-K support)."""
    import ttnn

    d = json.load(open(a.long))
    name, P = d["name"], a.long_p
    toks = torch.tensor(d["tokens"])
    rdir = os.path.dirname(a.long)
    ref = torch.load(os.path.join(rdir, f"{name}_decode_logits_fp32.pt"))
    rs = torch.load(os.path.join(rdir, f"{name}_long.pt"))
    assert (
        int(ref["positions"][0]) == P
        or os.environ.get("ACC_LAYER_DUMP")
        or os.environ.get("ACC_WINDOWS")
        or os.environ.get("ACC_PF_CURVE")
    )
    ref["logits"] = ref["logits"].reshape(len(ref["positions"]), -1)
    steps = min(a.steps or len(ref["positions"]), len(ref["positions"]))
    md = open_q4_mesh((512 if os.environ.get("ACC_TRACE") == "1" else 64) << 20)
    res = {}
    try:
        H = Harness(md, False, None, B=1, nb=(P + steps + 2 * 64) // 64 + 1)
        if os.environ.get("ACC_PF_CURVE"):  # prefill KL vs fp32 at every sampled position, chunk by chunk (1024)
            pp = rs["prefill_positions"].tolist()
            kls = {}
            for c0 in range(0, P, 1024):
                lg = H.P.prefill(toks[c0 : c0 + 1024], 0, c0, all_logits=True).float().reshape(-1, 248320)
                for j, pos in enumerate(pp):
                    if c0 <= pos < c0 + 1024:
                        ids, rlp = rs["prefill"]["topk_ids"][j].long(), rs["prefill"]["topk_logprobs"][j].float()
                        dlp = torch.log_softmax(lg[pos - c0], -1)
                        kls[pos] = (
                            float((rlp.exp() * (rlp - dlp[ids])).sum()),
                            int(lg[pos - c0].argmax()) == int(ids[0]),
                            int(lg[pos - c0].argmax()),
                        )
                del lg
                ks = [kls[q][0] for q in kls if c0 <= q < c0 + 1024]
                ag = [kls[q][1] for q in kls if c0 <= q < c0 + 1024]
                print(
                    f"[pf curve] [{c0},{c0 + 1024}) n={len(ks)} KL mean {sum(ks) / len(ks):.4f} median "
                    f"{sorted(ks)[len(ks) // 2]:.4f} max {max(ks):.3f} top1 {sum(ag) / len(ag):.3f}",
                    flush=True,
                )
            torch.save(kls, os.path.join(OUT, f"pf_curve{a.tag}.pt"))
            return
        if os.environ.get("ACC_WINDOWS"):  # prefill chunking check at position w - 1 for each w (w % 128 == 0)
            pp = rs["prefill_positions"].tolist()

            def topk_kl(lgt, pos):
                j = pp.index(pos)
                ids, rlp = rs["prefill"]["topk_ids"][j].long(), rs["prefill"]["topk_logprobs"][j].float()
                dlp = torch.log_softmax(lgt.float().reshape(-1), -1)
                return float((rlp.exp() * (rlp - dlp[ids])).sum()), bool(int(lgt.reshape(-1).argmax()) == int(ids[0]))

            for w in [int(x) for x in os.environ["ACC_WINDOWS"].split(",")]:
                e = dict(w=w)
                e["aligned_last"] = topk_kl(H.P.prefill(toks[:w], 0, 0), w - 1)  # chunks of 4096 from 0
                H.P.prefill(toks[: w - 64], 0, 0)
                pl = H.P.prefill(toks[w - 64 : w + 64], 0, w - 64, all_logits=True).float().reshape(128, -1)
                e["window_128"] = topk_kl(pl[63], w - 1)  # same position, last of a 128-token chunk at p0 = w - 64
                H.P.prefill(toks[: w - 1], 0, 0)
                e["single_tok"] = topk_kl(H.P.prefill(toks[w - 1 : w], 0, w - 1), w - 1)  # 1-token chunk
                print(f"[windows] {json.dumps(e)}", flush=True)
            return
        if os.environ.get("ACC_LAYER_DUMP"):  # one decode step at P, hx after every program
            H.run(toks[: P + 2], "free", P, 1)
            return
        if os.environ.get("ACC_LONG_PROBE") == "1":
            return long_probe(a, H, toks, P, steps, ref, rs)
        lg = H.run(toks[: P + steps + 1], "free", P, steps)
        kls, ags = [], []
        for i in range(steps):
            k, g = kl_agree(ref["logits"][i].float(), lg[P + i])
            kls.append(k), ags.append(g)
        kls, ags = torch.tensor(kls), torch.tensor(ags).float()
        # prefill last position (P - 1) vs reference top-K: KL over the reference's top-K support
        pp = rs["prefill_positions"].tolist()
        j = pp.index(P - 1)
        ids, rlp = rs["prefill"]["topk_ids"][j].long(), rs["prefill"]["topk_logprobs"][j].float()
        dlp = torch.log_softmax(H.pf_last.float().reshape(-1), -1)
        pf = dict(
            kl_topk=float((rlp.exp() * (rlp - dlp[ids])).sum()),
            top1=bool(int(H.pf_last.float().reshape(-1).argmax()) == int(ids[0])),
        )
        res = dict(
            name=name,
            P=P,
            steps=steps,
            trace=H.trace,
            decode=dict(
                kl_mean=float(kls.mean()),
                kl_p95=float(kls.quantile(0.95)),
                kl_max=float(kls.max()),
                top1=float(ags.mean()),
                kl_per_50=[float(x.mean()) for x in kls.split(50)],
            ),
            prefill_last=pf,
        )
        if "role" in d:  # agentic text: step i predicts token P + i + 1; tool output (role 2) is not scored
            trole = torch.tensor(d["role"])[P + 1 : P + steps + 1]
            for nm, sel in (("scored", trole != 2), ("assistant", trole == 1)):
                if int(sel.sum()):
                    res[f"decode_{nm}"] = dict(
                        n=int(sel.sum()),
                        kl_mean=float(kls[sel].mean()),
                        kl_p95=float(kls[sel].quantile(0.95)),
                        top1=float(ags[sel].mean()),
                    )
        print(f"[long {name} P={P}] {json.dumps(res)}", flush=True)
        # device vs device: the decode logits vs the prefill's own logits of the same positions (prefill [0, P) again,
        # then [P, P + steps) as one chunk with all logits), at P and at --long-dd shorter starts; and at P the
        # prefill continuation vs the fp32 reference (is prefill past P as good as at P - 1?)
        for Pd in [P] + [int(x) for x in a.long_dd.split(",") if x]:
            if Pd != P:
                lg = H.run(toks[: Pd + steps + 1], "free", Pd, steps)
            H.P.prefill(toks[:Pd], 0, 0)
            pl = H.P.prefill(toks[Pd : Pd + steps], 0, Pd, all_logits=True).float().reshape(steps, -1)
            dd = torch.tensor([kl_agree(pl[i], lg[Pd + i])[0] for i in range(steps)])
            dda = torch.tensor([kl_agree(pl[i], lg[Pd + i])[1] for i in range(steps)]).float()
            e = dict(P=Pd, dec_vs_prefill_kl=float(dd.mean()), p95=float(dd.quantile(0.95)), top1=float(dda.mean()))
            e["kl_per_50"] = [float(x.mean()) for x in dd.split(50)]
            if Pd == P:
                pr = torch.tensor([kl_agree(ref["logits"][i].float(), pl[i])[0] for i in range(steps)])
                e["prefill_cont_vs_ref_kl"] = float(pr.mean())
            res.setdefault("dd", []).append(e)
            print(f"[long dd] {json.dumps(e)}", flush=True)
        torch.save(dict(kl=kls, agree=ags), os.path.join(OUT, f"long_{name}_{P}{a.tag}.pt"))
    finally:
        ttnn.close_mesh_device(md)
    with open(os.path.join(OUT, f"acc_decode_long{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


def long_probe(a, H, toks, P, steps, ref, rs):
    """Localization (ACC_LONG_PROBE=1): (1) prefill window [P - 64, P + 64) as one chunk after prefill [0, P - 64):
    first half vs the reference prefill samples, second half vs the reference decode logits (does prefill break at
    position P?); (2) decode vs prefill logits from each --long-dd start; (3) decode from P with zero caches (no
    prefill): finite / entropy (decode path mechanically sane at large positions?)."""
    res = {}
    import ttnn

    # (0) caches written by the prefill of [0, P): compressed indexer keys (16 per page) and K rows per position
    H.P.prefill(toks[:P], 0, 0)
    st, pt = H.st, H.st.page_table[0]
    chip0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    for li in sorted(st.idx_comp):
        c = chip0(st.idx_comp[li])
        nc = P // 4
        rows = torch.stack([c[int(pt[i // 16]), 0, i % 16] for i in range(nc)])
        bad = (~torch.isfinite(rows).all(-1)) | (rows.abs().sum(-1) == 0)
        kc = chip0(st.k[li])
        krows = torch.stack([kc[int(pt[q // 64]), 0, q % 64] for q in range(0, P, 61)])
        kbad = (~torch.isfinite(krows).all(-1)) | (krows.abs().sum(-1) == 0)
        e = dict(
            li=li,
            comp_bad=int(bad.sum()),
            comp_first_bad=int(bad.nonzero()[0]) if bad.any() else None,
            comp_norm_q=[float(rows[i * nc // 4 : (i + 1) * nc // 4].norm(dim=-1).mean()) for i in range(4)],
            k_bad_sampled=int(kbad.sum()),
            k_first_bad_pos=int(kbad.nonzero()[0]) * 61 if kbad.any() else None,
        )
        res.setdefault("caches", []).append(e)
        print(f"[probe cache] {json.dumps(e)}", flush=True)
        if os.environ.get("ACC_DUMP_CACHE") and li == 3:  # logical-order cache rows of layer 3 (chip 0) for a CPU diff
            raw = chip0(st.idx_raw[li])
            torch.save(
                dict(
                    idx_comp=rows.bfloat16(),
                    k=torch.stack([kc[int(pt[q // 64]), 0, q % 64] for q in range(P)]).bfloat16(),
                    idx_raw=torch.stack([raw[int(pt[q // 64]), 0, q % 64] for q in range(P)]).bfloat16(),
                ),
                os.environ["ACC_DUMP_CACHE"],
            )
            print(f"[probe cache] layer 3 dumped to {os.environ['ACC_DUMP_CACHE']}", flush=True)
    if os.environ.get("ACC_DUMP_CACHE"):
        return
    H.P.prefill(toks[: P - 64], 0, 0)
    pl = H.P.prefill(toks[P - 64 : P + 64], 0, P - 64, all_logits=True).float().reshape(128, -1)
    pp = rs["prefill_positions"].tolist()
    k1 = []
    for i in range(64):
        j = pp.index(P - 64 + i)
        ids, rlp = rs["prefill"]["topk_ids"][j].long(), rs["prefill"]["topk_logprobs"][j].float()
        dlp = torch.log_softmax(pl[i], -1)
        k1.append(float((rlp.exp() * (rlp - dlp[ids])).sum()))
    k2 = [kl_agree(ref["logits"][i].float(), pl[64 + i])[0] for i in range(64)]
    res["window"] = dict(
        before_P_topk_kl=sum(k1) / 64,
        after_P_kl=sum(k2) / 64,
        per8_before=[sum(k1[i : i + 8]) / 8 for i in range(0, 64, 8)],
        per8_after=[sum(k2[i : i + 8]) / 8 for i in range(0, 64, 8)],
    )
    print(f"[probe window] {json.dumps(res['window'])}", flush=True)
    for Pd in [int(x) for x in a.long_dd.split(",") if x]:
        lg = H.run(toks[: Pd + steps + 1], "free", Pd, steps)
        H.P.prefill(toks[:Pd], 0, 0)
        pl = H.P.prefill(toks[Pd : Pd + steps], 0, Pd, all_logits=True).float().reshape(steps, -1)
        dd = torch.tensor([kl_agree(pl[i], lg[Pd + i])[0] for i in range(steps)])
        e = dict(P=Pd, dec_vs_prefill_kl=float(dd.mean()), first10=float(dd[:10].mean()))
        res.setdefault("dd", []).append(e)
        print(f"[probe dd] {json.dumps(e)}", flush=True)
    lg = H.run(toks[: P + steps + 1], "free", P, steps, noprefill=True)
    x = torch.stack([lg[P + i] for i in range(steps)])
    lp = torch.log_softmax(x.double(), -1)
    e = dict(
        finite=bool(torch.isfinite(x).all()),
        absmax=float(x.abs().max()),
        entropy=float(-(lp.exp() * lp).sum(-1).mean()),
        top1_vs_ref=float((x.argmax(-1) == ref["logits"][:steps].argmax(-1)).float().mean()),
    )
    res["zero_cache"] = e
    print(f"[probe zero-cache P={P}] {json.dumps(e)}", flush=True)
    with open(os.path.join(OUT, f"acc_decode_probe{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
