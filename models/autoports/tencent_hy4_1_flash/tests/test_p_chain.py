"""Prefill, a run of layers with their attentions: from the golden residual (or the token ids, from layer 0 on) to the residual behind each layer.
  python -m ...tests.test_p_chain first last T text [tokens]      (tools/djob.sh)
tokens: how many of the chunk's T are there, the rest is padding; compared are only these
ab=N: last, a second chain whose half layers travel as bf16 (as P_OUT16=1), and both as traces in turns on this opening, N rounds of bf16, bfp8, bfp8, bf16. A round's
difference is the mean of its two bf16 runs less that of its two bfp8 runs; the result is the median over the rounds, times 82 / (2 x layers): the model has 82 half layers.
mix=N: the same with a second chain whose experts take the largest tasks first (as P_MIX=0) in place of the bf16 one; times 40 / (layers with experts). Its error may
not be a tenth below the new order's, and the task list in L1 must have the order that each chain claims."""
import os, sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_layer import rel
from models.autoports.tencent_hy4_1_flash.tests.test_p_mlp import wide_out
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles, untile
from models.autoports.tencent_hy4_1_flash.tt.engram.engram import Tables
from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

SIZE = 0x15A000


def residual(x, f, R):
    """[4 chips, 110, bytes] -> [T, 4, 3072]"""
    gr, n = S.groups(R)
    s = np.zeros((4, R, 96, 1024), np.float32)
    for r in range(R):
        for j, core in enumerate(gr[r % (R // 4)]):
            s[:, r, j * n : j * n + n] = np.ascontiguousarray(x[r // (R // 4), core, f.res : f.res + 4 * n * 4096]).view(np.float32).reshape(4, n, 1024)
    return np.stack([untile(a) for a in s], 1)


def main(first, last, T, text, used_tokens=None, rounds=0, mix=False):
    if os.environ.get("P_BAD_SUM"):  # the stage stops: what does the host get, and when? (read when ttnn is loaded)
        os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "30")
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill import chain as C
    from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F
    from models.autoports.tencent_hy4_1_flash.tt.prefill.device import GRID, Stage, dram
    from models.autoports.tencent_hy4_1_flash.tt.prefill.swa import Swa
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    g, ck, ls, R = Golden(text), Checkpoint(), list(range(first, last + 1)), T // 32
    N = used_tokens or T
    ids = np.asarray(g.tokens[:T]).astype(np.int32)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        st = Stage(m, SIZE)
        st.write(np.zeros((4, 110, SIZE // 4), np.uint32))
        W = Weights(m, ck).layers(ls)
        page = dram(m, np.zeros((4, 16384), np.uint8), 16384)
        swa, dsa = [l for l in ls if l not in L.DSA], [l for l in ls if l in L.DSA]
        att = {}
        if swa:
            rings = dram(m, np.zeros((4, len(swa) * 32 * 40960), np.uint8), 40960)
            att["swa"] = Swa(m, ck, T, st.l1, 0x1000, swa, (rings, 1, swa), page)
        if dsa:
            from types import SimpleNamespace
            from models.autoports.tencent_hy4_1_flash.tt.prefill import dsa as X

            z, blocks = (lambda n, p: dram(m, np.zeros((4, n * p), np.uint8), p)), 16
            table = np.zeros((16, X.PTPAGE // 2), np.uint16)
            table[:, : blocks - 1] = np.arange(1, blocks)
            pool = SimpleNamespace(pool=[z(len(dsa) * blocks * 16, X.GROUP), z(len(dsa) * blocks, X.KEYPAGE), z(len(dsa) * 16, X.PARTPAGE), X.same(m, table, X.PTPAGE)],
                                   pool_stride=(blocks * 2 * X.GROUP, blocks // 8 * X.KEYPAGE), dsa=dsa)  # fmt: skip
            att["dsa"] = X.Dsa(m, ck, T, st.l1, 0x1000, dsa, pool, page, fixed=X.Fixed(m, ck, dsa, stop=None))
        c_fixed = C.Fixed(m, ck, W, ls)
        c = C.Chain(m, c_fixed, W, T, st.l1, SIZE, att, page)
        f = c.start.f
        mem = np.zeros((4, 110, SIZE // 4), np.uint32)
        gr, n = S.groups(R)
        if first:
            s0 = g.resid_in(first)[:T].numpy()
            if first in L.ENGRAM:
                s0 = s0 + g.stage(first, "engram_add")[:T].float().numpy()
            s4, by = np.stack([tiles(s0[:, i]) for i in range(4)]), mem.view(np.uint8)
            for r in range(R):
                for j, core in enumerate(gr[r % (R // 4)]):
                    by[r // (R // 4), core, f.res : f.res + 4 * n * 4096] = np.ascontiguousarray(s4[:, r, j * n : j * n + n]).reshape(-1).view(np.uint8)
        c.inputs(np.r_[[120002, 120002], ids[:N]].astype(np.int32), 0, N, 0, Tables(ram=False))
        bad, seen, passed = [], {}, {}

        def tile(x, chip, core, off, wide):
            """a tile at (core, off) of a chip, fp32 [32, 32]"""
            v = np.ascontiguousarray(x[chip, core, off : off + (4096 if wide else 2048)])
            return untile((v.view(np.float32) if wide else (v.view(np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(1, 1, 1024))

        def report(what, l, got, want):
            got, want = got[:N], want[:N]
            e = rel(got, want)
            print(f"RES layer {l:2d} {what}: {e.mean():.3e} mean, {np.median(e):.3e} median, {e.max():.3e} max, {int((~np.isfinite(got)).sum())} not finite", flush=True)
            if not np.isfinite(got).all():
                bad.append((l, what))

        stages = {l for l in ls if os.path.exists(f"{g.dir}/stage_{l:02d}.safetensors")}

        def bf16_rows(y, at, n, chips):
            """[T, 32 n (times chips)]: bf16 tiles k < n of every tile row, side by side over the chips"""
            return np.concatenate([np.concatenate([tile(y, h, *at(r, j), False) for h in chips for j in range(n)], 1) for r in range(R)])

        def post(y):
            """[T, 4]: weights of the next update, from the first core of every tile row"""
            out = []
            for r in range(R):
                v = np.ascontiguousarray(y[r // (R // 4), gr[r % (R // 4)][0], f.pp + 4096 : f.pp + 8192]).view(np.float32).reshape(4, 16, 16)
                out.append(np.stack([v[:, q // 2 * 4 : q // 2 * 4 + 4, q % 2] for q in range(8)], 1).reshape(4, 32).T)
            return np.concatenate(out)

        tasks, lists = [], []

        def count(name, turns=T in F.MIX):
            """the experts' tasks: done once each? (the kernels check it too, and stop if not); and is their list in this chain's order?"""
            if name == "experts":
                x = st.read()[:, GRID.index(c.mlp.readers[0]), 0x1000 // 4 :].astype(np.int64)  # C_SUM, C_SQ, C_ENDS, LIST of reader 0
                for v in x:
                    n = int(v[0x200 // 4])
                    ok = (v[0], v[0x40 // 4], v[0x50 // 4]) == (sum(range(n)) % 2**32, sum(t * t for t in range(n)) % 2**32, len(c.mlp.workers))
                    tasks.append(n if ok else -n)
                    size = (v[0x210 // 4 :][:n] >> 18 & 0x1FF) - (v[0x210 // 4 :][:n] >> 9 & 0x1FF)
                    lists.append((np.diff(size) > 0).any() == turns)

        def each(l, name):
            """behind every program: what it left, against the golden's stage where there is one"""
            if name == "edge":  # both exchanges and the boundary in one (frame.py FUSE)
                each(l, "boundary")
                name = "shuffle in"
            count(name)
            k = c.kind(l)
            x = lambda: st.read().view(np.uint8).reshape(4, 110, -1)
            gold = lambda n: g.stage(l, n)[:T].float().numpy()
            if name == "boundary":
                seen[l] = seen.get(l, 0) + 1
            last = 3 if l == first else 2  # boundaries of a layer: behind attention and MLP (the first layer has the start's too)
            if name == "boundary" and seen[l] == last:
                report("residual behind the MLP", l, residual(x(), f, R), g.resid_in(l + 1)[:T].numpy())
            to = l if l == first and seen.get(l) == 1 else l + 1  # whose attention input a shuffle brings
            if name == "shuffle in" and to in stages and (to == l or seen[l] >= last) and to <= ls[-1]:
                y, at, want = x(), S.mm_home(R, 6, c.A[c.kind(to)].home), g.stage(to, "attn_in")[:T].float().numpy()
                got = [bf16_rows(y, at, 96, [h]) for h in range(4)]
                report("attention input", to, got[0], want)
                off = [np.sqrt((((v - want) ** 2).reshape(R, 32, 96, 32).sum((1, 3)) / (want**2).reshape(R, 32, 96, 32).sum((1, 3)))) for v in got]
                for h in range(4):  # tiles that are wrong, by tile row; a packet carries two
                    for r in range(R):
                        w = np.flatnonzero(off[h][r] > 0.05) if r * 32 + 32 <= N else []
                        if len(w):
                            print(f"RES   chip {h} tile row {r}: {len(w)} wrong tiles {w.tolist()}", flush=True)
            if l not in stages:
                return
            A, O = c.A[k].m, c.O[k]
            if name == "attention matmul":
                y = x()
                report("post weights before the attention", l, post(y), gold("attn_hc_post_w"))
                at = S.mm_out(R, A.P, A.cols, "q_a", A.out, 4096)
                report("q_a", l, np.concatenate([np.concatenate([tile(y, 0, *at(r, j), True) for j in range(32)], 1) for r in range(R)]), gold("q_a"))
            elif name == {"swa": "swa", "dsa": "sum of parts"}[k]:
                passed[l] = passed.get(l, 0) + 1
                if passed[l] < len(getattr(c.att[k], "passes", [0])):
                    return  # the output is whole behind the last pass
                y = x()
                report("gate x values", l, bf16_rows(y, S.mm_home(R, 8, c.att[k].home), 128 if k == "swa" else 64, range(4)), (gold("attn_gate") * gold("attn_heads")).reshape(T, -1))
                report("post weights behind the attention", l, post(y), gold("attn_hc_post_w"))
            elif name == "o_proj to bf16":
                y = x()
                out = np.stack([np.stack([wide_out(y[:, o[0], o[1] : o[1] + F.OUTB]).sum(0) for o in (O.out_at(r, j) for j in range(96))]) for r in range(R)])
                report("o_proj", l, untile(out), gold("o_proj"))
            elif name == "boundary" and seen[l] == last - 1:
                report("residual behind the attention", l, residual(x(), f, R), gold("resid_mid"))

        beat = None
        if os.environ.get("P_BAD_SUM"):  # a stop on purpose, to try tests/p_dump.py: the job has to be ended by its watchdog
            from models.autoports.tencent_hy4_1_flash.tests import p_dump

            beat = os.environ["P_BEAT"]
            open(beat, "w").write("start, a wrong sum is coming")
            dump = p_dump.start(c, st.l1, beat, 30)
        st.fill(mem)

        def before(l, name):  # the last line of a run that hangs
            print(f"layer {l} {name}", flush=True)
            if beat:
                open(beat, "w").write(f"layer {l} {name}")

        if beat:
            t0 = time.time()
            try:
                c.run(None, before)
                ttnn.synchronize_device(m)
                print("RES FAIL a wrong sum went through")
            except Exception as e:
                print(f"RES PASS the host got {type(e).__name__} {time.time() - t0:.1f} s after the first program: {str(e)[:600]}", flush=True)
            dump.wait(90)
            os._exit(130)  # the devices cannot be closed; djob resets them
        c.run(each, before)
        used = lambda: ttnn.get_memory_view(m, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank * 8
        t0, was = time.perf_counter(), used()
        c.trace()
        size = used() - was
        t1, us = time.perf_counter(), []
        for _ in range(4):
            mem[:, :, : 0x1000 // 4] = st.read()[:, :, : 0x1000 // 4]
            st.fill(mem)
            ttnn.synchronize_device(m)
            t = time.perf_counter()
            c.go()
            ttnn.synchronize_device(m)
            us.append((time.perf_counter() - t) * 1e3)
        e = rel(residual(st.read().view(np.uint8).reshape(4, 110, -1), f, R)[:N], g.resid_in(last + 1)[:N].numpy())
        print(f"RES SUMMARY layers {first}-{last} {text} T {T}, {N} tokens: residual at the end {e.mean():.3e} mean, {np.median(e):.3e} median; as a trace {min(us):.2f} ms (all {[round(u, 2) for u in us]}), {len(c.progs)} programs, capture {t1 - t0:.1f} s, trace {size} bytes per chip", flush=True)
        if not np.isfinite(e).all() or e.mean() > 0.1:
            bad.append("end")
        if first == 0:  # as after another chunk size or decode: nothing but the counters' page has a known content
            clean = st.read()
            for kind, junk in (("ones", np.full((4, 110, SIZE // 4), 0xFFFFFFFF, np.uint32)), ("random", np.random.default_rng(0).integers(0, 1 << 32, (4, 110, SIZE // 4), np.uint32))):
                junk[:, :, : 0x1000 // 4] = st.read()[:, :, : 0x1000 // 4]
                st.fill(junk)
                ttnn.synchronize_device(m)
                c.run(lambda l, name: count(name), lambda l, name: print(f"{kind}: layer {l} {name}", flush=True))
                same = np.array_equal(residual(st.read().view(np.uint8).reshape(4, 110, -1), f, R), residual(clean.view(np.uint8).reshape(4, 110, -1), f, R))
                print(f"RES on used memory ({kind}): residual {'equal' if same else 'DIFFERENT'}", flush=True)
                bad += [] if same else [kind]
        if rounds:
            new, old = ("in turns", "largest first") if mix else ("bfp8", "bf16")
            was_ = F.OUT, F.OUTB, F.MIX
            if mix:
                assert T in F.MIX, "this chain is the one in turns: P_MIX must have this size"
                F.MIX = ()
            else:
                assert F.OUTB == S.T8, "this chain is the bfp8 one: P_OUT16 must not be set"
                F.OUT, F.OUTB = F.B16, S.T16
            c2 = C.Chain(m, c_fixed, W, T, st.l1, SIZE, att, page)
            F.OUT, F.OUTB, F.MIX = was_
            c2.inputs(np.r_[[120002, 120002], ids[:N]].astype(np.int32), 0, N, 0, Tables(ram=False))
            c2.run(lambda l, name: count(name, not mix and T in F.MIX), lambda l, name: print(f"{old}: layer {l} {name}", flush=True))
            ttnn.synchronize_device(m)
            c2.trace()

            def timed(x):
                ttnn.synchronize_device(m)
                t = time.perf_counter()
                x.go()
                ttnn.synchronize_device(m)
                return (time.perf_counter() - t) * 1e3

            timed(c), timed(c2)
            t4 = np.array([[timed(x) for x in (c2, c, c, c2)] for _ in range(rounds)])
            d, k = (t4[:, 0] + t4[:, 3] - t4[:, 1] - t4[:, 2]) / 2, 40 / sum(l > 0 for l in ls) if mix else 82 / (2 * len(ls))
            draw = np.median(d[np.random.default_rng(0).integers(0, rounds, (10000, rounds))], 1)
            print(f"RES SUMMARY {old} against {new}, {rounds} rounds, layers {first}-{last}, T {T}: medians {np.median(t4[:, [0, 3]]):.3f} and {np.median(t4[:, [1, 2]]):.3f} ms; difference median {np.median(d):.3f} ms, mean "
                  f"{d.mean():.3f} +- {d.std(ddof=1) / rounds ** 0.5:.3f}, rounds {d.round(3).tolist()}; times {k:.3f} = {np.median(d) * k:.2f} ms a chunk (95 % of the median {np.quantile(draw, 0.025) * k:.2f} to {np.quantile(draw, 0.975) * k:.2f}); the two runs in the middle of a round "
                  f"differ by {np.median(t4[:, 1] - t4[:, 2]):+.3f} (median)", flush=True)
            for name, x in ((new, c), (old, c2)):
                timed(x)
                v = rel(residual(st.read().view(np.uint8).reshape(4, 110, -1), x.start.f, R)[:N], g.resid_in(last + 1)[:N].numpy())
                print(f"RES {name}: residual at the end {v.mean():.4e} mean (first run of the chain with {new} {e.mean():.4e})", flush=True)
                bad += [] if np.isfinite(v).all() and (v.mean() == e.mean() if x is c else e.mean() <= 1.1 * v.mean() if mix else v.mean() <= 0.1) else [f"{name} at the end"]
        print(f"RES experts: {len(tasks)} stages, {sum(map(abs, tasks))} tasks, sums wrong in {sum(n <= 0 for n in tasks)}")
        print(f"RES   their lists in the order asked for: {sum(map(bool, lists))} of {len(lists)}")
        bad += ["tasks"] * any(n <= 0 for n in tasks) + ["order of the lists"] * (not all(lists))
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith(("ab=", "mix="))]
    main(int(a[0]), int(a[1]), int(a[2]), a[3], int(a[4]) if len(a) > 4 else None, next((int(x.split("=")[1]) for x in sys.argv if x.startswith(("ab=", "mix="))), 0), any(x.startswith("mix=") for x in sys.argv))
