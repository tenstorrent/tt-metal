"""Prefill, first half of the MLP half of a layer up to the choice of experts: ids and weights bit for bit as the definition gives them on
the scores and keys that lie in L1: largest key first, equal keys in the order of the experts, weights = scores / their sum * 3.998 in fp32.
  python -m ...tests.test_p_top layer T text [layer T text ...]      (tools/djob.sh)"""
import gc, sys
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles, untile
from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16
from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I


def case(m, wt, ck, layer, T, text):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F

    g, R = Golden(text), T // 32
    if layer not in wt:
        img, off = I.load(layer)
        wt[layer] = F.dram(m, np.array(img).reshape(4, -1), 16384), off
    w, off = wt[layer]
    f = F.Frame(m, T, parked=True)
    f.st.write(np.zeros((4, 110, f.st.size // 4), np.uint32))
    M = F.Mlp(f, layer, off)
    mem = np.zeros((4, 110, f.st.size // 4), np.uint32)
    by = mem.view(np.uint8)
    by[:, :, F.IMG : F.IMG + F.MIMG] = M.m1.image
    by[:, :, M.bias : M.bias + 16384] = np.repeat(F.bias_image(M.P1, layer, lambda n: ck.raw(n).float().numpy()), 11, 1)
    at, h = S.mm_home(R, 6, M.m1.home), bf16(tiles(g.stage(layer, "ffn_in")[:T].numpy()))
    for r in range(R):
        for k in range(96):
            c, o = at(r, k)
            by[:, c, o : o + 2048] = h[r, k].view(np.uint8)
    f.st.fill(mem)
    for k, (name, p, io) in enumerate(M.programs(w, w, off["expert_base"])[:4]):
        if k == 3:  # the keys as the choice finds them: it may clear or overwrite them
            x0 = f.st.read().view(np.uint8).reshape(4, 110, -1)
        ttnn.generic_op(io, p)
        ttnn.synchronize_device(m)
    x = f.st.read().view(np.uint8).reshape(4, 110, -1)
    tr = M.X + M.xdefs["PINB"] + 32 * 3072
    zero = not any(x[:, F.GRID.index(c), tr : tr + 512].any() for c in M.readers)
    f.st.free()
    word = lambda a, t: np.ascontiguousarray(a).view(t)
    pick = lambda c, o: untile(np.stack([word(x0[c, r, o : o + 65536], np.float32).reshape(16, 1024) for r in range(R)]))
    n, cores, bad = T // 32, [y * 11 + a for a, y in M.workers[:32]], []
    for c in range(4):
        ids = np.concatenate([word(x[c, i, M.X + 0xC000 :][: n * 32], np.uint16).reshape(n, 16) for i in cores])
        got = np.concatenate([word(x[c, i, M.X + 0xE000 :][: n * 64], np.float32).reshape(n, 16) for i in cores])
        key, score = pick(c, M.u + 48 * 2048), pick(c, M.u + 48 * 2048 + 65536)
        want = np.argsort(-key, axis=1, kind="stable")[:, :16]
        s, total = np.take_along_axis(score, want, 1), np.zeros(T, np.float32)
        for j in range(16):
            total = total + s[:, j]
        weights = s * (np.float32(3.998) / total)[:, None]
        d, e = (ids != want).any(1), (got.view(np.uint32) != weights.view(np.uint32)).any(1)
        if d.any() or e.any():
            bad.append((c, int(d.sum()), int(e.sum())))
    top, gold = ids, g.stage(layer, "top_ids")[:T].numpy()
    same = np.mean([set(a) == set(b) for a, b in zip(top.tolist(), gold.tolist())])
    print(f"RES SUMMARY top 16, layer {layer} T {T} {text}: tokens with other ids or weights than the definition (chip, ids, weights): {bad or 'none'}; the experts' inbox trailers are zero {zero}; with the golden set {same:.3f}", flush=True)
    return bool(bad) or not zero or not same > 0.8


def main(cases):
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

    ck, wt = Checkpoint(), {}
    with mesh("FABRIC_1D_RING") as m:
        bad = []
        for c in cases:
            bad += [c] * case(m, wt, ck, *c)
            gc.collect()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main([(int(a[i]), int(a[i + 1]), a[i + 2]) for i in range(0, len(a), 3)])
