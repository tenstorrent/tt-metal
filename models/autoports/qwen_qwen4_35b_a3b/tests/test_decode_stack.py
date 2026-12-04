# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The decode stack (tt/decode.py) over a contiguous run of layers vs the goldens: the state is loaded from
cache_after_prefill (tt/device_state.py), per step t the stream is set to the first layer's golden stream_in[t] and the
programs of every layer run back to back (host dispatch, then as one trace); the stream after the last layer is
compared with its golden stream_out[t]. Timing: µs per step of the replayed trace (host-free) and per layer.

  tools/devjob.sh decode 2400 python models/autoports/qwen_qwen4_35b_a3b/tests/test_decode_stack.py --layers 4-6 --B 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.decode import PLE_LAYER, DecodeStack
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir

GROOT = "/home/ubuntu/bringup/ref/goldens"


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain


def parse_layers(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class _Done(Exception):
    pass


def park_test(args, mesh, st, ds, gdir, B):
    """free-running decode (head on: the head writes the next input r and the decode rows) S steps, uninterrupted vs
    parked (park_l1, an L1-filling dummy that overwrites the stack's L1, restore_l1) after S // 2 steps: the logits and
    decode rows must be bitwise identical"""
    g0 = torch.load(f"{gdir}/layer_00.pt")["stream_in"][0:1].expand(B, -1)

    def reset():
        st.load_prefilled(gdir, range(B))
        ds.reset_ple()
        ds.stream.set(g0)
        ttnn.synchronize_device(mesh)

    def junk_l1():
        n = 600 * 1024 // 4 * 110  # ~600 KB of every L1 bank: random bytes over the stack's L1
        junk = ttnn.from_torch(torch.randn(n // 1024, 1024), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(junk)

    # the generator's order: park (warmup prefill) BEFORE the stack's first run / capture
    ds.park_l1()
    junk_l1()
    ds.restore_l1()
    print("park test: parked + restored before the first run", flush=True)
    reset()
    ds.run()  # compile
    ttnn.synchronize_device(mesh)
    ds.capture()
    outs = []
    times = {}
    for parked in (False, False, True):  # the 2nd uninterrupted run is the control (replay determinism)
        reset()
        rec = []
        for t in range(args.steps):
            if parked and t == args.steps // 2:
                times["park_s"] = ds.park_l1()
                junk_l1()
                times["restore_s"] = ds.restore_l1()
            ds.replay(blocking=True)
            lg = torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1)
            rec.append((lg, st.decode.get(0)[:B].clone()))
        outs.append(rec)
    ds.release()
    for name, o in (("control", outs[1]), ("parked", outs[2])):
        for t, (a, b) in enumerate(zip(outs[0], o)):
            if not (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])):
                print(f"  {name} step {t}: logits max|diff| {float((a[0] - b[0]).abs().nan_to_num(1e30).max()):.4g}, "
                      f"rows equal {torch.equal(a[1], b[1])}", flush=True)  # fmt: skip
    det = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(outs[0], outs[1]))
    same = det and all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(outs[0], outs[2]))
    print(f"park test: {args.steps} steps, park after {args.steps // 2}: park {times['park_s'] * 1e3:.0f} ms, restore "
          f"{times['restore_s'] * 1e3:.0f} ms, {len(ds.l1_tensors())} L1 tensors; parked run "
          f"{'BITWISE IDENTICAL' if same else 'DIFFERS'} to the uninterrupted run (control rerun identical: {det})", flush=True)  # fmt: skip
    return same, times


def gaps(args, mesh, st, ds, B):
    """device timeline of one traced step (probes on; QMK_NO_POOL so every program has its own probe array): per
    program the first kernel start, the last mark, and the gap to the next program's first kernel start (chip 0)"""
    ds.run()
    ttnn.synchronize_device(mesh)
    ds.capture()
    for _ in range(3):
        ds.replay(blocking=True)
    rows = []
    for (kind, L), prog in zip(ds.keys, ds.programs):
        m = prog.marks()[0]
        st0 = [int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0]
        # the latest wall-clock mark of any slot (legacy 0-95, per-RISC 128-511; 96 / 97 = starts, 127 = NoC id)
        lo = min(st0)
        ends = [int(v[w]) for v in m.values() for w in list(range(96)) + list(range(128, 512))
                if int(v[w]) > 0 and 0 <= (int(v[w]) - lo) % (1 << 32) < 1350 * 5000]  # fmt: skip
        rows.append((f"{kind}{'' if L is None else L}", min(st0), max(ends)))
    W, f = 1 << 32, 1350.0  # 32-bit wall clock at AICLK MHz
    base = rows[0][1]
    tot_gap = 0.0
    for i, (n, s0, e) in enumerate(rows):
        dur = ((e - s0) % W) / f
        gap = ((rows[i + 1][1] - e) % W) / f if i + 1 < len(rows) else 0.0
        tot_gap += gap
        print(
            f"  {n:8s} start {((s0 - base) % W) / f:8.1f} us  dur {dur:6.1f} us  gap to next {gap:5.1f} us", flush=True
        )
    span = ((rows[-1][2] - base) % W) / f
    print(f"gaps: {len(rows)} programs, device span {span:.0f} us, sum of gaps {tot_gap:.0f} us "
          f"({tot_gap / max(1, len(rows) - 1):.1f} us per program boundary)", flush=True)  # fmt: skip
    ds.release()


TIE_BOUND = 2 * 0.0095  # = test_mk_layer.TIE_BOUND: 2 x the largest router-logit error measured in test_mk_moe


def tie_e2e(args, mesh, st, ds, gdir, P, ids, B, fin):
    """tie-aware end-to-end gate (40 layers + head, B rows, teacher-forced steps): the device runs the programs one at
    a time (host dispatch) and records every layer's top-8 experts; the fp32 reference (reference/model.py, from
    cache_after_prefill) is re-run layer-major and, where the device's experts differ from its own top-8, follows the
    device's routing iff the swapped pair is a near-tie in the reference's router logits (gap < TIE_BOUND) -- every
    other mismatch is rejected (and fails). The device logits must match that reference: pcc > min_pcc per step, KL
    mean < 0.01, top-1 equal at every step. Returns ok."""
    import torch.nn.functional as F

    from models.autoports.qwen_qwen4_35b_a3b.reference import model as RM
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import topk_result

    T = args.steps
    g0 = torch.load(f"{gdir}/layer_00.pt")
    g0 = g0.get("decode", g0)
    dev_ids, dev_logits = {}, []
    for t in range(T):
        p_ = P + t
        st.decode.set(HS.DecodeState.rows([ids[p_]] * B + [0] * (32 - B), [p_] * B + [0] * (32 - B),
                                          [(ids[p_ - 2], ids[p_ - 1])] * B + [(0, 0)] * (32 - B),
                                          list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
        ds.stream.set(g0["stream_in"][t : t + 1].expand(B, -1))
        for (kind, L), prog in zip(ds.keys, ds.programs):
            prog.run()
            ttnn.synchronize_device(mesh)
            if kind == "layer":
                dev_ids[(L, t)] = torch.as_tensor(topk_result(ds.handles[L].moe, B, 0)[0]).long()
        dev_logits.append(torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1))
    # ---- fp32 reference following the device's near-tie flips
    ck = Checkpoint()
    cfg = RM.Cfg()
    table = ck.ngram_table()
    head = RM.Head(cfg, ck)
    tid = torch.tensor(ids)
    stream = head.embed_stream(tid[P : P + T])
    flips, rejected = [], []
    orig_moe = RM.moe
    cur = {}

    def moe_follow(cfg_, x, W, rec=None):
        L, t = cur["L"], cur["t"]
        logits = F.linear(x, W["mlp.gate.weight"])
        probs = F.softmax(logits, dtype=torch.float, dim=-1)
        ref_i = torch.topk(probs, cfg_.top_k, dim=-1)[1][0]
        d = dev_ids[(L, t)]
        if any(not torch.equal(torch.sort(d[r]).values, torch.sort(d[0]).values) for r in range(B)):
            rejected.append(dict(layer=L, step=t, why="device rows differ"))
        G = set(ref_i.tolist()) - set(d[0].tolist())
        D = set(d[0].tolist()) - set(ref_i.tolist())
        if not G:
            return orig_moe(cfg_, x, W, rec)
        lg = logits[0].double()
        gap = max(float(lg[g]) for g in G) - min(float(lg[e]) for e in D)
        (flips if gap < TIE_BOUND else rejected).append(dict(layer=L, step=t, ref_only=sorted(G), dev_only=sorted(D),
                                                              gap=gap))  # fmt: skip
        # follow the device's routing (fp32 experts, the reference's router probabilities over the device's ids)
        p = "mlp."
        se = p + "shared_expert."
        shared = F.linear(F.silu(F.linear(x, W[se + "gate_proj.weight"])) * F.linear(x, W[se + "up_proj.weight"]),
                          W[se + "down_proj.weight"])  # fmt: skip
        ids_f = d[0]
        w = probs[0, ids_f]
        if cfg_.norm_topk:
            w = w / w.sum()
        gu, dn = W[p + "experts.gate_up_proj"], W[p + "experts.down_proj"]
        routed = torch.zeros_like(x)
        for e, we in zip(ids_f.tolist(), w):
            g_, u_ = F.linear(x, gu[e]).chunk(2, dim=-1)
            routed += F.linear(F.silu(g_) * u_, dn[e]) * we
        sg = torch.sigmoid(F.linear(x, W[p + "shared_expert_gate.weight"]))
        return routed + sg * shared

    RM.moe = moe_follow
    try:
        for L in range(cfg.num_layers):
            W = ck.layer(L)
            c = torch.load(f"{gdir}/cache_after_prefill/layer_{L:02d}.pt")
            s_ = {}
            if "gdn.conv_state" in c:
                s_["gdn"] = dict(conv=c["gdn.conv_state"].clone(), rec=c["gdn.rec_state"].clone())
            if "qsa.k" in c:
                s_["qsa"] = dict(k=c["qsa.k"].clone(), v=c["qsa.v"].clone(), ckeys=c["qsa.idx_ckeys"].clone(),
                                 tail=c["qsa.idx_tail_raw"].clone())  # fmt: skip
            if "ple.conv_state" in c:
                s_["ple"] = dict(ctx=c["ple.ngram_ctx"].clone(), conv=c["ple.conv_state"].clone())
            outs = []
            for t in range(T):
                cur.update(L=L, t=t)
                outs.append(RM.run_layer(cfg, L, W, stream[t : t + 1], tid[P + t : P + t + 1], P + t, s_, table,
                                         score_rows=[0]))  # fmt: skip
            stream = torch.cat(outs)
            del W
    finally:
        RM.moe = orig_moe
    ref_logits = head.logits(stream)
    ok = not rejected
    kls = []
    for t in range(T):
        out, gl = dev_logits[t], ref_logits[t]
        m = metrics(out, gl[None].expand(B, -1))
        lp = torch.log_softmax(gl.double(), -1)
        kl = max(float((lp.exp() * (lp - torch.log_softmax(out[u].double(), -1))).sum()) for u in range(B))
        kls.append(kl)
        top1 = all(int(out[u].argmax()) == int(gl.argmax()) for u in range(B))
        gtop = int(fin["logits"][t + 1].argmax())
        ok &= m[1] > args.min_pcc and top1
        print(f"t={t} tie-aware: logits pcc {m[1]:.6f} gain {m[2]:.5f} KL {kl:.4g} top1 {'=' if top1 else '!='} "
              f"ref {int(gl.argmax())} (unfollowed golden {gtop})", flush=True)  # fmt: skip
    ok &= sum(kls) / T < 0.01
    for f in flips:
        print(f"  accepted near-tie flip: layer {f['layer']} step {f['step']} ref-only {f['ref_only']} device-only "
              f"{f['dev_only']} gap {f['gap']:.4g} < {TIE_BOUND:.4g}", flush=True)  # fmt: skip
    for f in rejected:
        print(f"  REJECTED: {f}", flush=True)
    print(f"tie-aware e2e: {len(flips)} accepted flips, {len(rejected)} rejected; KL mean {sum(kls) / T:.4g}; "
          f"{'PASS' if ok else 'FAIL'}", flush=True)  # fmt: skip
    return ok, dict(flips=flips, rejected=rejected, kl=kls)


def per_layer(args, mesh, st, ds, gdir, layers, P, ids, B):
    """diagnostic: every step runs the programs one at a time (host dispatch) and reads the stream after each layer:
    chained (the stack's own stream) vs the layer's golden stream_out; --forced: each layer's input is the golden
    stream_in (the in-situ layer error with the stack's state / weights / L1)"""
    gold = {L: torch.load(f"{gdir}/layer_{L:02d}.pt") for L in layers}
    gold = {L: g.get("decode", g) for L, g in gold.items()}
    for t in range(args.steps):
        p_ = P + t
        st.decode.set(HS.DecodeState.rows([ids[p_]] * B + [0] * (32 - B), [p_] * B + [0] * (32 - B),
                                          [(ids[p_ - 2], ids[p_ - 1])] * B + [(0, 0)] * (32 - B),
                                          list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
        ds.stream.set(gold[layers[0]]["stream_in"][t : t + 1].expand(B, -1))
        line = []
        for (kind, L), prog in zip(ds.keys, ds.programs):
            if args.forced and kind in ("ple", "layer") and not (kind == "layer" and L == PLE_LAYER):
                ds.stream.set(gold[L]["stream_in"][t : t + 1].expand(B, -1))
            prog.run()
            ttnn.synchronize_device(mesh)
            if kind == "layer":
                m = metrics(ds.stream.get(0), gold[L]["stream_out"][t : t + 1].expand(B, -1))
                line.append(f"{L}:{m[1]:.6f}")
        print(f"t={t} per-layer stream pcc ({'forced' if args.forced else 'chained'}): " + " ".join(line), flush=True)


def run(args):
    layers = parse_layers(args.layers)
    gdir = f"{GROOT}/decode_{args.gold}_T8"
    g_in = torch.load(f"{gdir}/layer_{layers[0]:02d}.pt")
    g_out = torch.load(f"{gdir}/layer_{layers[-1]:02d}.pt") if layers[-1] != layers[0] else g_in
    idx = json.load(open(f"{gdir}/index.json"))
    P, ids = idx["P"], idx["token_ids"]
    fin = torch.load(f"{gdir}/final.pt") if args.head else None
    cache_dir = args.cache or default_dir("v1")
    mesh = open_mesh("torus", trace_region_size=args.trace_mb << 20)
    B = args.B
    res = dict(layers=layers, B=B, gold=args.gold)
    ok = True
    try:
        t0 = time.time()
        st = DeviceState(mesh, B=B, max_ctx=args.max_ctx, layers=layers, cache_dir=cache_dir)
        st.load_prefilled(gdir, range(B))
        res["state_s"] = time.time() - t0
        ds = DecodeStack(mesh, B, st, cache_dir=cache_dir, layers=layers, tiny=args.tiny, probe=args.gaps,
                         head=args.head)  # fmt: skip
        res["weights_s"], res["build_s"] = ds.load_s, ds.build_s
        if args.park:
            same, tm = park_test(args, mesh, st, ds, gdir, B)
            res.update(park_same=same, **tm)
            ok = same
            raise _Done
        if args.tie_e2e:
            ok, r_ = tie_e2e(args, mesh, st, ds, gdir, P, ids, B, fin)
            res.update(tie_e2e=r_)
            raise _Done
        if args.gaps:
            gaps(args, mesh, st, ds, B)
            raise _Done
        if args.per_layer:
            per_layer(args, mesh, st, ds, gdir, layers, P, ids, B)
            raise _Done
        worst = [0.0, 1.0, 0.0]
        kls = []
        traced = False
        for t in range(args.steps):
            # QSA positions: the stack's first program copies them from the decode rows (no host write per step)
            # teacher forcing: every step's decode rows = the golden token / position / n-gram ctx (PLE, head)
            p_ = P + t
            st.decode.set(HS.DecodeState.rows([ids[p_]] * B + [0] * (32 - B), [p_] * B + [0] * (32 - B),
                                              [(ids[p_ - 2], ids[p_ - 1])] * B + [(0, 0)] * (32 - B),
                                              list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
            ds.stream.set(g_in["stream_in"][t : t + 1].expand(B, -1))
            if args.trace and t >= 1:
                if not traced:
                    ds.capture()
                    traced = True
                ds.replay(blocking=True)
            else:
                ds.run()
            ttnn.synchronize_device(mesh)
            if args.head:  # the head overwrote the stream (next embedding): its logits vs the golden's
                out = torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1)
                gl = fin["logits"][t + 1]
                m = metrics(out, gl[None].expand(B, -1))
                top1 = [int(out[u].argmax()) for u in range(B)]
                lp_g = torch.log_softmax(gl.double(), -1)
                kl = [float((lp_g.exp() * (lp_g - torch.log_softmax(out[u].double(), -1))).sum()) for u in range(B)]
                kls.append(max(kl))
                print(f"   head: top1 {top1[:4]} golden {int(gl.argmax())} next_token {int(fin['next_token'][t])}; "
                      f"KL(fp32 || dev) max over rows {max(kl):.4g}", flush=True)  # fmt: skip
                ok &= all(v == int(gl.argmax()) for v in top1)
                dm = 0.0  # each chip holds its own vocabulary slice: no cross-chip equality to check
            else:
                out = ds.stream.get(0)
                m = metrics(out, g_out["stream_out"][t : t + 1].expand(B, -1))
                dm = max((ds.stream.get(c) - out).abs().max().item() for c in range(1, 4))
            worst = [max(worst[0], m[0]), min(worst[1], m[1]), max(worst[2], abs(m[2] - 1))]
            if any(v != v for v in m):  # NaN fails
                worst = [float("inf"), float("-inf"), float("inf")]
            print(f"t={t} {'trace' if traced else 'host '}: {'logits' if args.head else 'stream'} after layer {layers[-1]}: err {m[0]:.4g} pcc "
                  f"{m[1]:.6f} gain {m[2]:.5f} | chips differ {dm:.3g}", flush=True)  # fmt: skip
            ok &= dm == 0  # NaN compares unequal: fails
        ok &= worst[1] > args.min_pcc
        res.update(worst_err=worst[0], worst_pcc=worst[1], worst_gain_dev=worst[2])
        if kls:
            res.update(kl=kls)
            print(f"KL(fp32 || dev) per step: {' '.join(f'{v:.4g}' for v in kls)}; mean {sum(kls) / len(kls):.4g}",
                  flush=True)  # fmt: skip
        if args.time_pos is not None:  # timing at another context length: every slot's decode row at that position
            tp = args.time_pos
            st.decode.set(HS.DecodeState.rows([ids[P]] * B + [0] * (32 - B), [tp] * B + [0] * (32 - B),
                                              [(ids[P - 2], ids[P - 1])] * B + [(0, 0)] * (32 - B),
                                              list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
            res["time_pos"] = tp
        # ---- timing (state keeps advancing: numbers only)
        n = args.time_iters
        ds.run()
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(n):
            ds.run()
        ttnn.synchronize_device(mesh)
        host_us = (time.perf_counter() - t0) / n * 1e6
        if not traced:
            ds.capture()
        ds.replay(blocking=True)
        t0 = time.perf_counter()
        for _ in range(n):
            ds.replay()
        ttnn.synchronize_device(mesh)
        trace_us = (time.perf_counter() - t0) / n * 1e6
        ds.release()
        res.update(host_dispatch_us=host_us, trace_us=trace_us, trace_us_per_layer=trace_us / len(layers))
        print(f"{len(layers)} layers B={B}: host dispatch {host_us:.0f} us/step, traced {trace_us:.0f} us/step "
              f"({trace_us / len(layers):.1f} us/layer); state {res['state_s']:.1f} s, weights {ds.load_s:.1f} s, "
              f"build {ds.build_s:.1f} s", flush=True)  # fmt: skip
    except _Done:
        pass
    finally:
        close_mesh(mesh)
    res["ok"] = bool(ok)
    print("PASS" if ok else "FAIL", f"worst pcc {res.get('worst_pcc', 0):.6f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", default="4-6", help="contiguous layers, e.g. 0-39")
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--gold", default="P200")
    p.add_argument("--max-ctx", type=int, default=4096)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--head", action="store_true", help="the head program last; checks logits vs final.pt (+ top-1)")
    p.add_argument(
        "--park", action="store_true", help="park_l1 / restore_l1 test (needs --head): bitwise vs uninterrupted"
    )
    p.add_argument("--trace", action="store_true", help="steps >= 1 run as the replayed trace")
    p.add_argument("--trace-mb", type=int, default=256)
    p.add_argument("--time-iters", type=int, default=20)
    p.add_argument("--min-pcc", type=float, default=0.999)
    p.add_argument("--cache", default=None)
    p.add_argument("--json", default=None)
    p.add_argument(
        "--tie-e2e",
        action="store_true",
        help="40 layers + head vs the fp32 reference that follows the device's near-tie router flips",
    )
    p.add_argument("--gaps", action="store_true", help="device timeline per program (run with QMK_NO_POOL=1)")
    p.add_argument("--time-pos", type=int, default=None, help="timing with the decode rows at this position")
    p.add_argument("--per-layer", action="store_true", help="diagnostic: stream pcc after every layer (host dispatch)")
    p.add_argument("--forced", action="store_true", help="--per-layer: each layer's input = its golden stream_in")
    ok = run(p.parse_args())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
