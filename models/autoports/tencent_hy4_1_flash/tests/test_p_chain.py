"""Prefill, a run of layers with their attentions: from the golden residual (or the token ids, from layer 0 on) to the residual behind each layer.
  python -m ...tests.test_p_chain first last T text      (tools/djob.sh)"""
import sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_layer import rel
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


def main(first, last, T, text):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill import chain as C
    from models.autoports.tencent_hy4_1_flash.tt.prefill.device import Stage, dram
    from models.autoports.tencent_hy4_1_flash.tt.prefill.swa import Swa
    from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

    g, ck, ls, R = Golden(text), Checkpoint(), list(range(first, last + 1)), T // 32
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
        c = C.Chain(m, C.Fixed(m, ck, W, ls), W, T, st.l1, SIZE, att, page)
        f = c.start.f
        mem = np.zeros((4, 110, SIZE // 4), np.uint32)
        if first:
            s0 = g.resid_in(first)[:T].numpy()
            if first in L.ENGRAM:
                s0 = s0 + g.stage(first, "engram_add")[:T].float().numpy()
            gr, n = S.groups(R)
            s4, by = np.stack([tiles(s0[:, i]) for i in range(4)]), mem.view(np.uint8)
            for r in range(R):
                for j, core in enumerate(gr[r % (R // 4)]):
                    by[r // (R // 4), core, f.res : f.res + 4 * n * 4096] = np.ascontiguousarray(s4[:, r, j * n : j * n + n]).reshape(-1).view(np.uint8)
        c.inputs(np.r_[[120002, 120002], ids].astype(np.int32), 0, T, 0, Tables(ram=False))
        bad, seen = [], {}

        def tile(x, chip, core, off, wide):
            """a tile at (core, off) of a chip, fp32 [32, 32]"""
            v = np.ascontiguousarray(x[chip, core, off : off + (4096 if wide else 2048)])
            return untile((v.view(np.float32) if wide else (v.view(np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(1, 1, 1024))

        def report(what, l, got, want):
            e = rel(got, want)
            print(f"RES layer {l:2d} {what}: {e.mean():.3e} mean, {np.median(e):.3e} median, {e.max():.3e} max, {int((~np.isfinite(got)).sum())} not finite", flush=True)
            if not np.isfinite(got).all():
                bad.append((l, what))

        def each(l, name):
            k = c.kind(l)
            x = lambda: st.read().view(np.uint8).reshape(4, 110, -1)
            gold = lambda n: g.stage(l, n)[:T].float().numpy()
            if name == "attention matmul":
                A = c.A[k].m
                at, y = S.mm_out(R, A.P, A.cols, "q_a", A.out), x()
                report("q_a", l, np.concatenate([np.concatenate([tile(y, 0, *at(r, j), True) for j in range(32)], 1) for r in range(R)]), gold("q_a"))
            elif name == {"swa": "swa", "dsa": "sum of parts"}[k]:
                at, y, n = S.mm_home(R, 8, c.att[k].home), x(), 128 if k == "swa" else 64
                got = np.concatenate([np.concatenate([tile(y, h, *at(r, j), False) for h in range(4) for j in range(n)], 1) for r in range(R)])
                report("gate x values", l, got, (gold("attn_gate") * gold("attn_heads")).reshape(T, -1))
            elif name == "boundary":
                seen[l] = seen.get(l, 0) + 1
                last = 3 if l == first else 2  # behind the MLP (the first layer has the start's boundary too)
                if seen[l] == last - 1:
                    report("residual behind the attention", l, residual(x(), f, R), g.stage(l, "resid_mid")[:T].float().numpy())
                elif seen[l] == last:
                    report("residual behind the MLP", l, residual(x(), f, R), g.resid_in(l + 1)[:T].numpy())

        st.fill(mem)
        c.run(each)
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
        e = rel(residual(st.read().view(np.uint8).reshape(4, 110, -1), f, R), g.resid_in(last + 1)[:T].numpy())
        print(f"RES SUMMARY layers {first}-{last} {text} T {T}: residual at the end {e.mean():.3e} mean, {np.median(e):.3e} median; as a trace {min(us):.2f} ms (all {[round(u, 2) for u in us]}), {len(c.progs)} programs, capture {t1 - t0:.1f} s, trace {size} bytes per chip", flush=True)
        if not np.isfinite(e).all() or e.mean() > 0.1:
            bad.append("end")
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), int(a[2]), a[3])
