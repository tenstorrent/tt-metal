"""Whole layers chained in one program against the fp32 goldens: python tests/test_layers.py [token] [layers...]
Consecutive layers without an engram part or global attention (2-4, 6-8, 14-16 ...). `reason` text, one user, all four chips."""
import sys, time
import numpy as np
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests import test_dec as T
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M


def main(tok, layers):
    g, ck = Golden("reason"), Checkpoint()
    l, end = layers[0], layers[-1] + 1
    s, st = g.resid_in(l)[tok].numpy(), lambda k, n: g.stage(k, n)[tok].numpy()
    with mesh("FABRIC_1D_RING") as m:
        t0 = time.time()
        d = D.Decode(m, ck, D.half_layers(layers), bail=30_000_000)
        r = d.r
        for k, c in enumerate(r.own):
            for j in range(2):
                d.put([c], M.V + j * 4096, D.tile(s[:, 64 * k + 32 * j : 64 * k + 32 * j + 32]))
        d.put(D.GRID, M.X, D.bf16(st(l, "attn_in")))
        d.put(D.GRID, M.S_X, np.array([1], np.uint32))
        for i in range(4):
            d.put([r.root], M.T + 4 * D.word_of(96 + i), st(l, "attn_hc_post_w")[i : i + 1])
        a = max(0, tok - 1023)
        for k in layers:
            lat, kr = (g.stage(k, n)[a:tok].numpy() for n in ("latent", "k_rot"))
            d.fill_ring(k, 0, a, lat, kr)
        d.put(D.GRID, M.HDR, np.array([tok], np.uint32))
        inv = 1e4 ** (-np.arange(0, 64, 2) / 64) * tok
        d.put(D.GRID, M.ROPE, np.concatenate([np.cos(inv).repeat(2), np.sin(inv).repeat(2)]).astype(np.float32))
        d.upload()
        print(f"RES set up in {time.time() - t0:.1f} s", flush=True)
        got = {}
        for n in range(2, 2 * len(layers) + 1, 2):  # after each layer
            d.upload()
            d.run(n)
            got[n] = d.read()
            T.stuck(d, got[n])
        d.upload()
        d.run(8 * len(layers))
        tm = d.read()
        T.stuck(d, tm)
    for n, mem in got.items():
        v = np.zeros((4, 4, 3072), np.float32)
        for k, c in enumerate(r.own):
            for j in range(2):
                a = mem[:, d.ix[c]].copy().view(np.float32)[:, (M.V + j * 4096) // 4 :][:, :1024]
                v[:, :, 64 * k + 32 * j :][:, :, :32] = a.reshape(4, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(4, 32, 32)[:, :4]
        k = l + n // 2 - 1
        T.rep(f"streams after layer {k}", v, g.resid_in(k + 1)[tok].numpy(), 0.1)
        T.rep(f"  what layers {l}-{k} added", v - s, g.resid_in(k + 1)[tok].numpy() - s, 0.15)
        xs = mem[:, :, M.X // 4 : M.X // 4 + 1536]
        T.ok &= bool((xs == xs[:1, :1]).all())
        print("RES   next input identical on all cores and chips:", bool((xs == xs[:1, :1]).all()))
    z = [tm[:, [d.ix[c] for c in r.W], (M.STAMPS + 512 + i * 64) // 4].astype(np.int64).min(1) for i in range(4)]  # the last four items
    print(f"RES us: attention item {np.round((z[3] - z[2]) / 1350, 2)}, MoE item {np.round((z[2] - z[1]) / 1350, 2)}, layer {np.round((z[3] - z[1]) / 1350, 2)}")
    print("RES", "PASS" if T.ok else "FAIL")
    sys.exit(not T.ok)


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(a[0] if a else 1000, a[1:] or [2, 3, 4])
