"""Prefill, a whole layer but for its attention: golden gate x values in, new residual and the next layer's normed input out.
  python -m ...tests.test_p_layer layer T text [repeats [parts]]      (tools/djob.sh)
parts: times of the single programs too, from traces of the first k programs, k = 1 ..; a trace's program starts when the one before is done"""
import sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_mlp import wide
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles, untile
from models.autoports.tencent_hy4_1_flash.tt.decode.program import Hc, bf16
from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.prefill.constants import planes
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L


def rel(a, r):
    a, r = a.reshape(len(a), -1), r.reshape(len(r), -1)
    return np.linalg.norm(a - r, axis=-1) / np.linalg.norm(r, axis=-1)


def main(layer, T, text, repeats, parts=False):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F

    g, ck = Golden(text), Checkpoint()
    w = lambda n: ck.raw(n).float().numpy()
    img, off = I.load(layer)
    st = lambda n: g.stage(layer, n)[:T].float().numpy()
    v = (st("attn_heads").reshape(T, -1) * st("attn_gate").reshape(T, -1)).reshape(T, 4, -1)
    s0, post, want = g.resid_in(layer)[:T].numpy(), st("attn_hc_post_w"), g.resid_in(layer + 1)[:T].numpy()
    if layer in L.ENGRAM:  # resid_in is in front of the engram layer
        s0 = s0 + st("engram_add")
    R, bad = T // 32, []
    gr, n = S.groups(R)
    with mesh("FABRIC_1D_RING", trace=40_000_000) as m:
        wt = F.dram(m, np.array(img).reshape(4, -1), 16384)
        down = F.dram(m, F.shared_down(layer) if layer else F.dense_down(), 16384)
        hc = Hc(ck)
        two = np.stack([F.boundary_constants(*hc.after(layer, a)) for a in (True, False)])
        consts = F.dram(m, np.repeat(two[None], 4, 0), 16384)
        f = F.Frame(m, T)
        f.st.write(np.zeros((4, 110, f.st.size // 4), np.uint32))
        fm = F.Frame(m, T, l1=f.st.l1, parked=True)
        M = F.Mlp(fm, layer, off) if layer else F.Dense(fm, off, 1)
        O = F.Oproj(f, layer, off, 21)
        images = M.images(F.dram(m, F.bias_image(M.P1, layer, w), 16384)) if layer else M.images()
        e1 = F.Edge(f, O.out_at, O.end, M.m1.home, 23, [(i[2], F.image_bytes(i[1])) for i in images])
        e2 = F.Edge(f, M.out_at, M.end, F.IMG + F.MIMG, 11)
        mem = np.zeros((4, 110, f.st.size // 4), np.uint32)
        by = mem.view(np.uint8)
        by[:, :, F.IMG : F.IMG + F.MIMG] = O.m.image
        at = S.mm_home(R, 8, O.m.home)
        for c in range(4):
            h = bf16(tiles(v[:, c]))
            for r in range(R):
                for k in range(h.shape[1]):
                    i, o = at(r, k)
                    by[c, i, o : o + 2048] = h[r, k].view(np.uint8)
        s4 = np.stack([tiles(s0[:, i]) for i in range(4)])
        for r in range(R):
            for j, core in enumerate(gr[r % (R // 4)]):
                b = by[r // (R // 4), core]
                b[f.res : f.res + 4 * n * 4096] = np.ascontiguousarray(s4[:, r, j * n : j * n + n]).reshape(-1).view(np.uint8)
                b[f.pp + 4096 : f.pp + 8192] = planes(post[r * 32 : r * 32 + 32].T).view(np.uint8)
        def look():
            """the residual [T, 4, 3072] and the next normed input as each chip has it, in tiles"""
            x = f.st.read().view(np.uint8).reshape(4, 110, -1)
            s1, h1 = np.zeros((4, R, 96, 1024), np.float32), np.zeros((4, R, 96, 1024), np.float32)
            at1 = S.mm_home(R, 6, F.IMG + F.MIMG)
            for r in range(R):
                for j, core in enumerate(gr[r % (R // 4)]):
                    s1[:, r, j * n : j * n + n] = np.ascontiguousarray(x[r // (R // 4), core, f.res : f.res + 4 * n * 4096]).view(np.float32).reshape(4, n, 1024)
                for k in range(96):
                    i, o = at1(r, k)
                    h1[:, r, k] = wide(x[:, i, o : o + 2048])
            return np.stack([untile(a) for a in s1], 1), h1

        t0 = time.perf_counter()
        park = F.Park(f) if fm.parked else None
        progs = [*O.programs(wt), *e1.programs(consts, 0, images, park=None if layer else park), *(M.programs(wt, down, off["expert_base"], park=park) if layer else M.programs(wt, down)), *e2.programs(consts, 1, unpark=None if layer else park)]
        print(f"RES {len(progs)} programs described in {(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
        for rep in range(repeats):
            if rep:  # the counters only ever count up
                mem[:, :, : F.IMG // 4] = f.st.read()[:, :, : F.IMG // 4]
            f.st.fill(mem)
            ttnn.synchronize_device(m)
            t0 = time.perf_counter()
            for name, p, io in progs:
                if rep == 0:
                    print("at", name, flush=True)  # the last line names a program that hangs
                ttnn.generic_op(io, p)
                if rep == 0:
                    ttnn.synchronize_device(m)
            ttnn.synchronize_device(m)
            print(f"RES run {rep}: {(time.perf_counter() - t0) * 1e3:.2f} ms on the host's clock", flush=True)
            got, h1 = look()
            if rep and not (got == before).all():
                print(f"RES run {rep} differs from the one before in {(got != before).mean():.2e} of the residual's values", flush=True)
                bad.append("repeat")
            before = got
            e, same = rel(got, want), bool((h1 == h1[:1]).all())
            line = f"RES SUMMARY layer {layer} {text} T {T}, attention from the golden: residual {e.mean():.3e} mean, {e.max():.3e} max; the layer's update alone {np.linalg.norm(got - want) / np.linalg.norm(want - s0):.3e}; chips' next inputs equal {same}"
            if layer + 1 in (2, 5):
                line += f"; next normed input {rel(untile(h1[0]), g.stage(layer + 1, 'attn_in')[:T].float().numpy()).mean():.3e} mean"
            print(line, flush=True)
            if not (np.isfinite(e).all() and e.mean() < 0.05 and same):
                bad.append(rep)
        if layer == 0:  # the start of the model: token ids to streams and the first normed input
            fs = F.Frame(m, T, l1=f.st.l1)
            c0 = F.dram(m, np.repeat(F.boundary_constants(np.zeros(3072, np.float32), *hc.start(0, True))[None], 4, 0), 16384)
            emb = ck.raw("model.embed_tokens.weight")
            import torch
            et = ttnn.from_torch(torch.from_numpy(emb.view(torch.int16).numpy().reshape(1, 1, -1, 3072).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
            es = F.Edge(fs, None, F.IMG + 2 * F.MIMG + 65536, F.IMG + F.MIMG, 2)
            st0 = F.Start(fs, es, et, 1)
            st0.tokens(np.asarray(g.tokens[:T]).astype(np.int32))
            for name, p, io in [*st0.programs(), *es.programs(c0, 0)]:
                ttnn.generic_op(io, p)
                ttnn.synchronize_device(m)
            got, h1 = look()
            e, n0 = rel(got, s0), rel(untile(h1[0]), st("attn_in"))
            print(f"RES SUMMARY start, {text} T {T}: streams {e.max():.3e} max; first attention input {n0.mean():.3e} mean, {n0.max():.3e} max; chips equal {(h1 == h1[:1]).all()}", flush=True)
            if not (e.max() < 1e-6 and n0.max() < 1e-2):
                bad.append("start")
        # the same as a trace: no host between the programs. Its results are not looked at, only its time
        used = lambda: 8 * ttnn.get_memory_view(m, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank

        def traced(ps):
            """us of the best of four runs, bytes of the trace"""
            print("at trace", flush=True)
            was, tid, us = used(), ttnn.begin_trace_capture(m, cq_id=0), []
            for _, p, io in ps:
                ttnn.generic_op(io, p)
            ttnn.end_trace_capture(m, tid, cq_id=0)
            size = used() - was
            for _ in range(4):
                mem[:, :, : F.IMG // 4] = f.st.read()[:, :, : F.IMG // 4]
                f.st.fill(mem)
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                ttnn.execute_trace(m, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(m)
                us.append((time.perf_counter() - t0) * 1e6)
            ttnn.release_trace(m, tid)
            return min(us), size

        t, size = traced(progs)
        print(f"RES SUMMARY traced layer {layer} T {T} without attention: {t:.0f} us on the host's clock ({len(progs)} programs), trace {size} bytes per chip", flush=True)
        if parts:
            ts = [traced(progs[: k + 1])[0] for k in range(len(progs))]
            print("RES parts, us: " + ", ".join(f"{p[0]} {b - a:.0f}" for p, a, b in zip(progs, [0, *ts], ts)), flush=True)
        f.st.free()  # a caller may go on with another case under the same mesh
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), a[2], int(a[3]) if len(a) > 3 else 3, len(a) > 4)
