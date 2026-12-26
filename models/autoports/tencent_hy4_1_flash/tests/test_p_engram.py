"""Prefill, the engram layer: golden residual and the host's rows in, new residual and the attention's normed input out.
  python -m ...tests.test_p_engram layer T text      (tools/djob.sh)"""
import sys
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_layer import rel
from models.autoports.tencent_hy4_1_flash.tests.test_p_mlp import wide
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles, untile
from models.autoports.tencent_hy4_1_flash.tt.decode.program import Hc
from models.autoports.tencent_hy4_1_flash.tt.engram.engram import Tables
from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L


def main(layer, T, text):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F

    g, ck = Golden(text), Checkpoint()
    w = lambda n: ck.raw(n).float().numpy()
    img, off = I.load(layer)
    ids = np.asarray(g.tokens[:T]).astype(np.int32)
    tab = Tables(ram=False)
    rows = tab.tiles(np.r_[[120002, 120002], ids].astype(np.int32))[L.ENGRAM.index(layer)]
    s0, R, bad = g.resid_in(layer)[:T].numpy(), T // 32, []
    add = g.stage(layer, "engram_add")[:T].float().numpy()
    gr, n = S.groups(R)
    with mesh("FABRIC_1D_RING") as m:
        wt = F.dram(m, np.array(img).reshape(4, -1), 16384)
        consts = F.dram(m, np.repeat(F.boundary_constants(np.zeros(3072, np.float32), *Hc(ck).start(layer, True))[None], 4, 0), 16384)
        ec = F.dram(m, np.repeat(F.engram_constants(w, [layer])[None], 4, 0), 16384)
        f = F.Frame(m, T)
        v = F.dram(m, F.engram_input(rows, F.engram_masks(ids)), 16384)
        f.st.write(np.zeros((4, 110, f.st.size // 4), np.uint32))
        E = F.Engram(f, layer, off, 11)
        e = F.Edge(f, None, E.end, F.IMG + F.MIMG, 16)
        mem = np.zeros((4, 110, f.st.size // 4), np.uint32)
        by = mem.view(np.uint8)
        s4 = np.stack([tiles(s0[:, i]) for i in range(4)])
        for r in range(R):
            for j, core in enumerate(gr[r % (R // 4)]):
                by[r // (R // 4), core, f.res : f.res + 4 * n * 4096] = np.ascontiguousarray(s4[:, r, j * n : j * n + n]).reshape(-1).view(np.uint8)
        f.st.fill(mem)
        for name, p, io in [*E.programs(wt, v, ec, 0, e.d["B_PART"]), *e.programs(consts, 0)]:
            ttnn.generic_op(io, p)
            ttnn.synchronize_device(m)
        x = f.st.read().view(np.uint8).reshape(4, 110, -1)
        s1, h1 = np.zeros((4, R, 96, 1024), np.float32), np.zeros((4, R, 96, 1024), np.float32)
        at1 = S.mm_home(R, 6, F.IMG + F.MIMG)
        for r in range(R):
            for j, core in enumerate(gr[r % (R // 4)]):
                s1[:, r, j * n : j * n + n] = np.ascontiguousarray(x[r // (R // 4), core, f.res : f.res + 4 * n * 4096]).view(np.float32).reshape(4, n, 1024)
            for k in range(96):
                i, o = at1(r, k)
                h1[:, r, k] = wide(x[:, i, o : o + 2048])
        got = np.stack([untile(a) for a in s1], 1)
        d, same = rel(got - s0, add), bool((h1 == h1[:1]).all())
        nxt = rel(untile(h1[0]), g.stage(layer, "attn_in")[:T].float().numpy())
        print(f"RES SUMMARY engram layer {layer} {text} T {T}: added vectors {d.mean():.3e} mean, {d.max():.3e} max; attention input {nxt.mean():.3e} mean, {nxt.max():.3e} max; chips equal {same}", flush=True)
        if not (np.isfinite(d).all() and d.mean() < 0.03 and nxt.mean() < 0.02 and same):
            bad.append("engram")
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), a[2])
