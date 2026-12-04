# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The decode head as ONE fused program per chip (tt/mk/head_stage.py): final mixer -> LM head (vocab-split, bf8) ->
per-chip top-32 -> candidate exchange (fabric) -> sampling -> next-step input (state row, r <- embed[token] x 4).
vs the fp32 goldens (decode_P200_T8 final.pt; input r = layer_39 stream_out of decode step t, user u <- step u % 8):
  logits: pcc / top-1 / top-32 overlap vs the golden logits; candidates == top-32 of the device's own logits per chip,
  bitwise equal on all chips; T = 0: token == argmax of the device logits on every chip; state update; r == embedding.
  --stat N: T = 1, top_k 20, top_p 0.95, N launches x B users with distinct seeds on one fixed input: empirical
  distribution vs the rule applied to the device logits in float64 (chi-square), determinism (same seed -> same token),
  batch invariance (B = 1 vs user 0 of the batch).
  tools/devjob.sh head 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_head.py --B 1 8 --stat 200
"""

import argparse
import gc
import math
import os
import sys
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_gr import worker_cores
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, GrWeights, Layout
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
PRODUCER = (4, 4)
AICLK = 1350.0


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def stage_times(prog):
    """per stage: end (max over cores of its marks) in µs from the earliest kernel start (words 96 / 97) of the same
    chip (chip clocks are not synchronised), max over chips"""
    ms = prog.marks()
    best = {}
    for m in ms.values():
        starts = [int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0]
        if not starts:
            continue
        t0 = min(starts)
        for s in prog.b.stages:
            ends = [int(v[o + s.index]) for v in m.values() for o in (0, 32, 64) if int(v[o + s.index]) > 0]
            if ends:
                t = ((max(ends) - t0) & 0xFFFFFFFF) / AICLK
                best[s.name] = max(best.get(s.name, 0.0), t)
    return [(s.name, best[s.name]) for s in prog.b.stages if s.name in best]


def topk_profile(prog):
    """hd_topk / hd_merge probe words (head.hpp), max over cores of chip 0 (µs; absolute ones from the chip's first
    kernel start): per RISC first slot seen, scan time (summed), list sort + send, scan end; merge inbox full, done"""
    m = list(prog.marks().values())[0]
    t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)

    def mx(w, absolute, fn=max):
        xs = [int(v[w]) for v in m.values() if int(v[w]) > 0]
        if not xs:
            return None
        return round(fn(((x - t0) & 0xFFFFFFFF) if absolute else x for x in xs) / AICLK, 1)

    out = {}
    for r, nm in ((0, "br"), (1, "nc")):
        out[f"{nm}_first_slot"] = mx(100 + 4 * r, True, min)
        out[f"{nm}_scan"] = mx(101 + 4 * r, False)
        out[f"{nm}_send"] = mx(102 + 4 * r, False)
        out[f"{nm}_scan_end"] = mx(103 + 4 * r, True)
    out["merge_inbox_full"] = mx(108, True)
    out["merge_done"] = mx(109, True)
    return out


def build(mesh, B, ck, emb_t, lm, mixer, wdtype, ring=None, nr=5, tiny=False):
    b = MkBuilder(mesh, batch=B, probe=True, tiny=tiny)
    lanes = [tuple(l) for l in DEFAULT_LANES]
    workers = worker_cores(b, [PRODUCER] + lanes)
    ng = Layout(B).NG
    stream = GrStream(mesh, B, workers[:ng])
    state = HS.DecodeState(mesh)
    hd = HS.add_head(
        b, stream, mixer, lm, PRODUCER, workers[ng:], state, emb_t, wdtype=wdtype, ring_tiles=ring, topk_riscs=nr
    )
    t = time.time()
    prog = b.build()
    print(f"B={B}: {len(workers) - ng} hd cores, {ng} glue cores, M={hd.m}, build {time.time() - t:.1f}s, ring {getattr(b, 'ring_fit', None)}",
          flush=True)  # fmt: skip
    return prog, hd, stream, state


def check_greedy(prog, hd, stream, state, B, gold, l39, embed):
    ok = True
    steps = [u % 8 for u in range(B)]
    r = torch.stack([l39[t] for t in steps])
    ids = gold["token_ids"]
    rows = HS.DecodeState.rows([ids[200 + t] for t in steps], [200 + t for t in steps],
                               [(ids[198 + t], ids[199 + t]) for t in steps], [1234 + u for u in range(B)],
                               [0.0] * B, [32] * B, [1.0] * B)  # fmt: skip
    stream.set(r)
    state.set(rows)
    prog.run()
    ttnn.synchronize_device(hd.stream.mesh)
    logits = torch.cat([HS.read_logits(hd, B, c) for c in range(HS.NCHIP)], 1)  # [B, VOCAB]
    for u in range(B):
        t = steps[u]
        g = gold["logits"][t + 1]
        d = logits[u]
        top_g = set(torch.topk(g, 32).indices.tolist())
        top_d = set(torch.topk(d, 32).indices.tolist())
        print(f"  u{u} step {t}: logits pcc {pcc(d, g):.6f} max|err| {float((d - g).abs().max()):.4f} top1 dev "
              f"{int(d.argmax())} gold {int(g.argmax())} next_token {int(gold['next_token'][t])} top32 overlap "
              f"{len(top_g & top_d)}/32", flush=True)  # fmt: skip
        if pcc(d, g) < 0.999:
            ok = False
    # candidates: per chip == the top-32 of the chip's own logits slice; identical on every chip
    keys0, ids0 = HS.read_candidates(hd, B, 0)
    for c in range(1, HS.NCHIP):
        k, i = HS.read_candidates(hd, B, c)
        if not (torch.equal(k, keys0) and torch.equal(i, ids0)):
            print(f"  FAIL candidates differ between chip 0 and chip {c}")
            ok = False
    for u in range(B):
        for c in range(HS.NCHIP):
            sl = logits[u, c * HS.VCHIP : (c + 1) * HS.VCHIP]
            ref = set((torch.topk(sl, 32).indices + c * HS.VCHIP).tolist())
            got = set(ids0[u, c].tolist())
            vals = HS.f32_of_bits(HS.bits_of(keys0[u, c]))
            vref = logits[u, ids0[u, c]]
            if got != ref or not torch.equal(vals, vref):
                print(f"  FAIL u{u} chip {c}: candidates vs own logits top-32: {len(got & ref)}/32, values equal "
                      f"{torch.equal(vals, vref)}")  # fmt: skip
                ok = False
    # sampled tokens / state / r on every chip
    for c in range(HS.NCHIP):
        st = state.get(c)
        rr = stream.get(c)
        for u in range(B):
            t = steps[u]
            tok = int(st[u, HS.S_LAST])
            am = int(logits[u].argmax())
            exp_state = [tok, 201 + t, int(ids[199 + t]), int(ids[200 + t])]
            got_state = [int(st[u, HS.S_TOK]), int(st[u, HS.S_POS]), int(st[u, HS.S_CTX0]), int(st[u, HS.S_CTX1])]
            er = embed[tok].to(torch.bfloat16).float().repeat(4)
            if tok != am or got_state != exp_state or not torch.equal(rr[u], er):
                print(f"  FAIL chip {c} u{u}: token {tok} argmax {am}; state {got_state} vs {exp_state}; r == embed "
                      f"{torch.equal(rr[u], er)}")  # fmt: skip
                ok = False
    toks = [int(v) for v in state.get(0)[:B, HS.S_LAST]]
    print(f"  T=0 tokens {toks}; golden argmax {[int(gold['logits'][t + 1].argmax()) for t in steps]}", flush=True)
    return ok, logits


def check_inactive(prog, stream, state, B, gold, l39):
    """user B - 1 inactive (POS = 0xFFFFFFFF): its state row stays bitwise unchanged, the others advance, r finite"""
    rows = stat_rows(B, gold, 0.0, 32, 1.0)
    rows[B - 1, HS.S_POS] = 0xFFFFFFFF
    stream.set(l39[0:1].expand(B, -1))
    state.set(rows)
    prog.run()
    st = state.get(0)
    kept = torch.equal(st[B - 1], rows[B - 1] & 0xFFFFFFFF)
    moved = all(int(st[u, HS.S_POS]) == int(rows[u, HS.S_POS]) + 1 for u in range(B - 1))
    finite = all(bool(torch.isfinite(stream.get(c)).all()) for c in range(HS.NCHIP))
    print(f"B={B} inactive user {B - 1}: state row kept {kept}; active users advanced {moved}; r finite {finite}",
          flush=True)  # fmt: skip
    return kept and moved and finite


def run_seeds(prog, stream, state, B, r0, base_rows, seeds, mesh):
    rows = base_rows.clone()
    for u in range(B):
        sd = int(seeds[u])
        rows[u, HS.S_SEED_LO], rows[u, HS.S_SEED_HI] = sd & 0xFFFFFFFF, sd >> 32
    stream.set(r0.expand(B, -1))
    state.set(rows)
    prog.run()
    return [int(v) for v in state.get(0)[:B, HS.S_LAST]], state


def stat_rows(B, gold, temp=1.0, top_k=20, top_p=0.95):
    ids = gold["token_ids"]
    return HS.DecodeState.rows([ids[200]] * B, [200] * B, [(ids[198], ids[199])] * B, [0] * B, [temp] * B,
                               [top_k] * B, [top_p] * B)  # fmt: skip


def stat_check(prog, hd, stream, state, B, gold, l39, n_launch, temp, top_k, top_p):
    """n_launch x B draws with distinct seeds on one fixed input vs the rule in float64 on the device's logits"""
    base = stat_rows(B, gold, temp, top_k, top_p)
    ref = HS.sample_probs(logits_fixed(prog, hd, stream, state, B, l39, base), temp, top_k, top_p)
    cnt = torch.zeros(HS.VOCAB, dtype=torch.float64)
    for n in range(n_launch):
        sd = [(n * B + u) * 2654435761 + 12345 + (1 << 33) for u in range(B)]
        tk, _ = run_seeds(prog, stream, state, B, l39[0:1], base, sd, None)
        for v in tk:
            cnt[v] += 1
    N = cnt.sum()
    support = ref > 0
    outside = float(cnt[~support].sum())
    e = ref[support] * N
    chi = float(((cnt[support] - e) ** 2 / e).sum())
    kdf = int(support.sum()) - 1
    pval = chi2_sf(chi, kdf) if kdf > 0 else 1.0
    tv = float((cnt / N - ref).abs().sum() / 2)
    print(f"B={B} T={temp} top_k {top_k} top_p {top_p}: {int(N)} samples over {int(support.sum())} tokens; outside "
          f"support {outside:.0f}; chi2 {chi:.1f} (df {kdf}) p {pval:.3f}; TV {tv:.4f}", flush=True)  # fmt: skip
    top = torch.topk(ref, int(support.sum()))
    print("   ref / emp:", " ".join(f"{int(i)}:{float(v):.3f}/{float(cnt[i] / N):.3f}"
                                   for v, i in zip(top.values, top.indices)), flush=True)  # fmt: skip
    return outside == 0 and pval > 1e-3


def chi2_sf(x, k):
    """upper tail of chi-square(k) (Wilson-Hilferty)"""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, nargs="+", default=[1, 8])
    p.add_argument("--stat", type=int, default=0, help="launches for the T=1 distribution check (at the largest B)")
    p.add_argument("--wdtype", default="bf8")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--ring", type=int, nargs="+", default=[0], help="LM-head weight ring tiles (0: builder default)")
    p.add_argument("--nr", type=int, nargs="+", default=[5], help="top-k scanning RISCs (2 or 5)")
    p.add_argument("--tiny", type=int, nargs="+", default=[0], help="MkBuilder(tiny=...) cases")
    p.add_argument("--envflag", default=None, help="an environment flag read at build (e.g. QMK_HEAD_TL_CB) ...")
    p.add_argument("--envvals", nargs="+", default=[None], help="... and its values: one case per value")
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    p.add_argument(
        "--r-in",
        default=None,
        help="a .pt residual stream [B or 1, 8192] (or a dict with key --r-key): run the "
        "head on it only, device logits vs the fp32 host head (mixer + lm_head) on the same input",
    )
    p.add_argument("--r-key", default=None)
    args = p.parse_args()
    ck = Checkpoint()
    gold = torch.load(f"{GOLD}/final.pt")
    l39 = torch.load(f"{GOLD}/layer_39.pt")["stream_out"]
    mixer = GrWeights.from_checkpoint(ck, "hyper_connection_mixer.", inject=False)
    lm = ck.get("lm_head.weight")
    embed = ck.text("embed_tokens.weight")
    # host check of the reference transcription
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import gr_reference

    _, _, x, _ = gr_reference(l39[:1], mixer)
    print("host ref: logits pcc vs golden", pcc(x @ lm.T, gold["logits"][1]), flush=True)
    mesh = open_mesh()
    ok = True
    if args.r_in:
        try:
            emb_t = HS.embedding_tensor(mesh, embed)
            ok = check_r_in(mesh, args, ck, emb_t, lm, mixer, gold)
        finally:
            close_mesh(mesh)
        print("ALL PASS" if ok else "SOME CHECKS FAILED")
        sys.exit(0 if ok else 1)
    seed_tok = {}
    try:
        emb_t = HS.embedding_tensor(mesh, embed)
        for ev, B, ring, nr, tiny in [(ev, B, rg, n, ty) for ev in args.envvals for B in args.B for rg in args.ring
                                      for n in args.nr for ty in args.tiny]:  # fmt: skip
            if args.envflag and ev is not None:
                os.environ[args.envflag] = ev
                print(f"=== {args.envflag}={ev}", flush=True)
            print(f"--- B={B} ring={ring} nr={nr} tiny={tiny}", flush=True)
            try:
                prog, hd, stream, state = build(
                    mesh, B, ck, emb_t, lm, mixer, args.wdtype, ring or None, nr, bool(tiny)
                )
            except Exception as e:  # noqa: BLE001
                print(f"B={B} BUILD FAILED: {e}", flush=True)
                ok = False
                continue
            g_ok, logits = check_greedy(prog, hd, stream, state, B, gold, l39, embed)
            print(f"B={B} greedy checks: {'PASS' if g_ok else 'FAIL'}", flush=True)
            ok &= g_ok
            if B > 1:
                ok &= check_inactive(prog, stream, state, B, gold, l39)
            # stage times (the last of a few launches)
            for _ in range(args.reps):
                prog.run()
            ttnn.synchronize_device(mesh)
            print(f"B={B} stage ends (µs):", " ".join(f"{n} {t:.1f}" for n, t in stage_times(prog)), flush=True)
            print(f"B={B} top-k profile: {topk_profile(prog)}", flush=True)
            t0 = time.time()
            for _ in range(20):
                prog.run()
            ttnn.synchronize_device(mesh)
            print(f"B={B} host loop: {(time.time() - t0) / 20 * 1e6:.0f} µs/launch", flush=True)
            # T = 1 sampling: fixed input (step 0), seeds
            base = stat_rows(B, gold)
            seeds = [(1 << 40) + 977 * u for u in range(B)]
            toks, _ = run_seeds(prog, stream, state, B, l39[0:1], base, seeds, mesh)
            toks2, _ = run_seeds(prog, stream, state, B, l39[0:1], base, seeds, mesh)
            print(f"B={B} T=1 tokens {toks}; repeat equal {toks == toks2}", flush=True)
            ok &= toks == toks2
            seed_tok.setdefault(B, toks)
            if args.stat and B == max(args.B):
                for cfg in ((1.0, 20, 0.95), (2.0, 20, 1.0)):
                    ok &= stat_check(prog, hd, stream, state, B, gold, l39, args.stat, *cfg)
            del prog, hd, stream, state
            gc.collect()
    finally:
        close_mesh(mesh)
    if len(seed_tok) > 1:
        bs = sorted(seed_tok)
        inv = all(seed_tok[b][0] == seed_tok[bs[0]][0] for b in bs)
        print(f"batch invariance (user 0, same seed, T=1) over B {bs}: {inv}")
        ok &= inv
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


def check_r_in(mesh, args, ck, emb_t, lm, mixer, gold):
    """the head alone on a recorded residual stream: device logits vs the fp32 host head on the same r"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import gr_reference

    obj = torch.load(args.r_in, map_location="cpu")
    if isinstance(obj, dict):
        obj = obj[args.r_key]
    r = obj.float().reshape(-1, obj.shape[-1])
    ok = True
    for B in args.B:
        for tiny in args.tiny:
            rb = r[:B] if r.shape[0] >= B else r[:1].expand(B, -1)
            prog, hd, stream, state = build(mesh, B, ck, emb_t, lm, mixer, args.wdtype, None, 5, bool(tiny))
            ids = gold["token_ids"]
            rows = HS.DecodeState.rows([ids[200]] * B, [200] * B, [(ids[198], ids[199])] * B, [0] * B, [0.0] * B,
                                       [32] * B, [1.0] * B)  # fmt: skip
            stream.set(rb)
            state.set(rows)
            prog.run()
            ttnn.synchronize_device(mesh)
            dev = torch.cat([HS.read_logits(hd, B, c) for c in range(HS.NCHIP)], 1)
            for u in range(min(B, r.shape[0])):
                _, _, x, _ = gr_reference(rb[u : u + 1], mixer)
                ref = (x.double() @ lm.double().T)[0]
                d = dev[u].double()
                g = float((d * ref).sum() / (ref * ref).sum())
                top = len(set(torch.topk(d, 32).indices.tolist()) & set(torch.topk(ref, 32).indices.tolist()))
                pc = pcc(d, ref)
                print(f"r_in B={B} tiny={tiny} u{u}: logits pcc {pc:.6f} gain {g:.4f} top1 dev {int(d.argmax())} "
                      f"ref {int(ref.argmax())} top32 overlap {top}/32", flush=True)  # fmt: skip
                ok &= pc > 0.999 and int(d.argmax()) == int(ref.argmax())
            del prog, hd, stream, state
            gc.collect()
    return ok


def logits_fixed(prog, hd, stream, state, B, l39, base):
    stream.set(l39[0:1].expand(B, -1))
    state.set(base)
    prog.run()
    return torch.cat([HS.read_logits(hd, B, c) for c in range(HS.NCHIP)], 1)[0]


if __name__ == "__main__":
    main()
