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
    def __init__(self, md, forced, nl=None):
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
        nb = 32  # 2048 positions for slot 0
        self.st = Qwen4State(md, W.cfg, num_blocks=nb, max_blocks_per_user=nb)
        self.st.page_table[0] = np.arange(nb)
        self.P = Qwen4Prefill(md, W, self.st, ref=self.ref, max_chunk=4096)
        t1 = time.time()
        # one decoder per process (each owns its shared L1 receive slots); the decoder's own LM head is replaced by
        # one that also writes the full logits (dbg_logits), on the same final hyper state / params / tokens
        self.is_forced = forced
        self.dec = Qwen4Decoder(md, W.L, self.st, B=1, n_layers=nl, lm_head=False, forced=forced)
        d = self.dec
        self.lm = LmHead(d.sh, W.L, 1, d.h_final, d.params, d.tokens, dbg_logits=True) if nl is None else None
        self.ple = PleHost(self.ref, li=self.cfg.ple_layers[0], ctx=self.st.ple_ctx)
        used, tot = dram_used_per_chip(md)
        print(
            f"[setup] weights+prefill {t1 - t0:.0f} s, decoders {time.time() - t1:.0f} s; DRAM per chip "
            f"{used / 2**30:.2f}/{tot / 2**30:.2f} GiB",
            flush=True,
        )
        self.BLOCK = BLOCK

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
        lg = ttnn.to_torch(self.lm.lg, mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0))
        return torch.cat([lg[0], lg[32]]).float()  # chip c holds vocab half c

    # -- one run -----------------------------------------------------------------------------------------------------
    def run(self, toks, routing, p0, steps=None, routes=None):
        ttnn = self.ttnn
        forced = routing == "forced"
        assert forced == self.is_forced
        d, T = self.dec, len(toks)
        t0 = time.time()
        if p0 > 0:
            self.P.prefill(toks[:p0], 0, 0)
        else:
            self.reset_slot(0)
        self.P.decode_handoff(0, p0)
        ttnn.synchronize_device(self.md)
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
            d.run_a()
            self.ttnn_write_emb(d, {0: int(toks[p])})
            d.run_b()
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

    def ttnn_write_emb(self, d, tokens):
        from tt.fused.ple import write_emb

        write_emb(d.ple_emb, self.ple.emb_step(tokens), self.md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="free:128,free:1024")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tag", default="")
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
    md = open_q4_mesh(64 << 20)
    res = {}
    dev_lg = {}
    try:
        assert len({r for r, _ in runs}) == 1, "one routing per process (one decoder)"
        H = Harness(md, runs[0][0] == "forced", nl)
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


if __name__ == "__main__":
    main()
