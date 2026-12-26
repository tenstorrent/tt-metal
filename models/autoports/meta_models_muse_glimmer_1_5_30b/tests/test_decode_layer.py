"""The fused decode layer against the fp32 goldens: users at different positions, each with its own shuffled KV blocks that hold
the goldens' K, V up to its position and garbage after. args: rows halves(1 attention, 3 whole layer) short|long layers..."""
import sys, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.decode import Decode
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_decode_ffn import ROOT, golden, check

if __name__ == "__main__":
    rows, halves, which = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    layers = [int(a) for a in sys.argv[4:]] or [0, 3]
    ck = L.Checkpoint(); mesh = open_mesh(); ok = True
    P = {"short": [0, 1, 31, 32, 63, 100, 127, 128, 129, 160, 191, 200, 222, 240, 254, 255],
         "long": [5, 1000, 2046, 2047, 2048, 2049, 2100, 2174, 2175, 2176, 2303, 2500, 2700, 2815, 2944, 3007]}[which][-rows:]
    try:
        for l in layers:
            t = {n: L.upload(mesh, lambda: L.layer_tensors(ck, l)[n], "bfp8", f"{ROOT}tt_cache/l{l:02d}.{n}") for n in ("AM" if halves == 3 else "A")}
            x, y, k, v = golden(l, "input", "output" if halves == 3 else "resid_mid", "k", "v", which=which)
            nb = -(-k.shape[1] // 128); n = nb * rows + 7 & ~7
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))[: nb * rows].reshape(rows, nb)
            data = torch.full((2, n, 32, 32, 32), 3.0)
            for u, p in enumerate(P):
                a, b = (torch.full((2, nb * 128, 128), 5.0) for _ in "kv")
                a[:, :p], b[:, :p] = k[:, :p], v[:, :p]
                for h in range(2):
                    data[h, perm[u]] = KV.pack(a[h].reshape(nb, 128, 128), b[h].reshape(nb, 128, 128))
            kv = KV.allocate(mesh, n, data)
            pw = [ck.layer(l, "post_attention_layernorm")] + ([ck.layer(l, "post_feedforward_layernorm")] if halves == 3 else [])
            dec = Decode(mesh, [t], torch.stack(pw), kv=[kv], ids=[l], rows=rows, valid=rows, max_blocks=1024)
            dec.set_table(perm)
            for rep in range(2):
                dec.set_pos(P); dec.set_x(x[P]); dec.run(); ttnn.synchronize_device(mesh)
                g = dec.get_x()
                bad = dec.words()[:, :, 46].unique().tolist()
                same = all(torch.equal(g[0], g[c]) for c in range(1, 4))
                ok &= check(f"rows {rows} halves {halves} layer {l} run {rep} replicas equal {same} bad addresses {bad}", g[0], y[P], x[P]) < 0.02 and same and bad == [0]
            u = ((g[0] - y[P]).norm(dim=1) / (y[P] - x[P]).norm(dim=1)).tolist()
            print("FFN per user update err " + " ".join(f"{p}:{e:.1e}" for p, e in zip(P, u)), flush=True)
            got = KV.read(kv)
            for nm, w, i in (("k", k, 0), ("v", v, 1)):
                r = torch.stack([torch.stack([KV.unpack(got[c, perm[u, p // 128]][None])[i][0, p % 128] for u, p in enumerate(P)]) for c in range(4)])
                want = torch.stack([w[c // 2, P] for c in range(4)])
                ok &= check(f"appended {nm} rows", r, want) < 0.03
            m = dec.marks()[0].double() / 1350; t0 = m[:, 0, 0].min()
            for r, nm, idx in ((0, "brisc", (0, 1)), (1, "ncrisc", (11, 12, 13, 14, 15, 16, 17, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)), (2, "trisc", (0, 11, 12, 13, 14, 1, 2, 3, 4, 5, 6))):
                print(f"FFN marks {nm} max us " + " ".join(f"{i}:{(m[:, r, i].max() - t0).item():.1f}" for i in idx), flush=True)
            # prep and SDPA cores, NCRISC marks: per core kind the earliest and latest
            raw = D.read_sharded(dec.sync, dec.cores).to(torch.int64)[0, :, 0, 1024 : 1024 + 192] & 0xFFFFFFFF
            st0 = raw[[dec.cores.index(c) for c in dec.st]][:, 0].min()
            for nm, cs, names in (("prep n", D.PREP[:rows], {64: "pos", 65: "qkvg in", 69: "Q ready", 66: "Q sent", 67: "sums in", 68: "row out"}),
                                  ("sdpa n", dec.sd, {64: "first Q", 65: "last Q", 66: "last sum out", 67: "leader in", 68: "leader out"})):
                q = (raw[[dec.cores.index(c) for c in cs]] - st0).double() / 1350
                print(f"FFN {nm}: " + ", ".join(f"{t} {q[:, i].min():.1f}-{q[:, i].max():.1f}" for i, t in names.items()), flush=True)
    finally:
        close_mesh(mesh)
    print("FFN", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
