"""Reads the image back as a reader core would (bank, offset) and decodes it with a decoder written apart from the packer.
Checks that each tile holds the weights the layout names, within the block-float error. Host only."""
import sys
import numpy as np
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I, layout as L


def decode(b, fmt, th):
    """[n, tile bytes] -> [n, th, 32]: per face row a shared exponent, then sign-magnitude mantissas."""
    if fmt == "bf16":
        v = (b.reshape(len(b), -1).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, th // 16, 2, 16, 16)
        return v.transpose(0, 1, 3, 2, 4).reshape(-1, th, 32), np.zeros((len(b), 2 * th))
    n, rows, m = len(b), 2 * th, {"bfp8": 7, "bfp4": 3}[fmt]
    e = b[:, :rows].astype(np.int32)
    x = b[:, rows:]
    if m == 3:
        x = np.stack([x & 15, x >> 4], -1)
    x = x.reshape(n, rows, 16).astype(np.int32)
    v = (x & ((1 << m) - 1)) * np.where(x >> m, -1.0, 1.0) * np.exp2(e[..., None] - 127.0 - (m - 1))
    v = v.reshape(n, th // 16, 2, 16, 16)
    return v.transpose(0, 1, 3, 2, 4).reshape(n, th, 32), np.exp2(e - 127.0 - (m - 1))


def check(seg, raw, w, exact=False):
    nr, nc = seg.shape
    t, ulp = decode(raw[: nr * nc * L.TILE[seg.fmt, seg.th]].reshape(nr * nc, -1), seg.fmt, seg.th)
    k = 0
    for c0 in range(0, nc, seg.ct):
        for r in range(nr):
            for c in range(c0, min(c0 + seg.ct, nc)):
                i, o = seg.ins[r * seg.th : (r + 1) * seg.th], seg.outs[c * 32 : (c + 1) * 32]
                a, b = (o, i) if not seg.transpose else (i, o)
                sub = w[np.ix_(np.maximum(a, 0), np.maximum(b, 0))].astype(np.uint32) << 16
                sub = sub.view(np.float32) * ((a >= 0)[:, None] & (b >= 0)[None])
                want = sub.T if not seg.transpose else sub
                bound = ulp[k].reshape(seg.th // 16, 2, 16).transpose(0, 2, 1).reshape(seg.th, 2).repeat(16, 1)
                # half a step; a full step where the largest magnitude saturates
                assert not exact or (t[k] == want).all(), (seg.name, r, c, "not the recipe's values")
                assert (np.abs(t[k] - want) <= bound * 1.0001).all(), (seg.name, r, c)
                assert np.abs(t[k] - want).mean() <= 0.3 * bound.mean() + 1e-30, (seg.name, r, c, "mean")
                k += 1
    return k


if __name__ == "__main__":
    rng, src = np.random.default_rng(0), I.Source()
    for layer in map(int, sys.argv[1:]):
        img, off = I.load(layer)
        cache, n = {}, 0
        ex = I.experts_of(src, layer) if 0 < layer < 42 else []
        for c, b, r in [(0, 0, 0), (3, 7, 3)] + [tuple(rng.integers(0, (4, 8, 4))) for _ in range(4)]:
            bank = img[c, :, b].reshape(-1)
            at = off["streams"][r][0]
            for s in L.static(layer, c, b, r):
                n += check(s, bank[at : at + s.bytes], I.matrix(src, s, cache))
                at += s.bytes
            for e in rng.integers(0, 512, 4) if ex else ():
                at = off["expert_base"] + int(e) * off["expert_bytes"]
                for s, w in zip(L.expert(layer, c, b), ex):
                    n += check(s, bank[at : at + s.bytes], w[e], exact=bool(I.RECIPE))
                    at += s.bytes
        print(f"PASS layer {layer}: {n} tiles decoded and compared")
