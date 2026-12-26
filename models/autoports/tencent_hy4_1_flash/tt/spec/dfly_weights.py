"""The drafter's weights (DFly2.1, model.dfly_layers.*) as W-core streams, in the format of tt/weights: per chip, bank and reader the segments in the
order the core multiplies them. One image for all of the drafter; the LM head and the embedding are the target's.

  python -m models.autoports.tencent_hy4_1_flash.tt.spec.dfly_weights     builds the image (host only) and compares it with the checkpoint"""
import dataclasses
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

P, LAYERS, FFN, LOW, TARGETS = "model.dfly_layers.", 5, 9216, 128, (25, 29, 33, 37, 41)
R, Seg, split = L.R, L.Seg, L.split


def fusion(chip, w):
    """[rows of the anchor's embedding, of the last hidden state] -> 3072. Inputs split over all 128 cores, 48 each, half tiles"""
    return [Seg("eh", (P + "mtp_fusion.eh_proj.weight",), R(L.H), split(R(2 * L.H), chip * 32 + w, 128), 4, th=16)]


def attention(j, chip, w):
    """a sparse layer of the target (layout.attention) without its index"""
    p, r = f"{P}{j}.self_attn.", w % 4
    h, mine = chip * 8 + w // 4, split(R(L.HD), r, 4)
    o = h * L.HD + mine
    return [Seg("q_a", (p + "q_a_proj.weight",), split(R(L.QA), w, 32), R(L.H), 1),
            Seg("kv_a", (p + "kv_a_proj_with_mqa.weight",), R(L.LAT + L.KROT), split(R(L.H), w, 32), 4),
            Seg("q_b", (p + "q_b_proj.weight",), o, R(L.QA), 4),
            Seg("k_t", (p + "kv_b_proj.weight",), split(R(L.LAT), r, 4), h * L.KVH + R(L.KNOPE), 4, transpose=True),
            Seg("gate", (p + "linear_gate.weight",), o, R(L.H), 4),
            Seg("v", (p + "kv_b_proj.weight",), h * L.KVH + L.KNOPE + mine, R(L.LAT), 4),
            Seg("o_proj", (p + "o_proj.weight",), R(L.H), o, 4)]  # fmt: skip


def mlp(j, chip, w):
    p, k = f"{P}{j}.mlp.", L.pad16(split(R(FFN), chip * 32 + w, 128))  # 72 of a core, padded to 80
    return [Seg("gu", (p + "gate_proj.weight", p + "up_proj.weight"), L.glu(k, FFN), R(L.H), 4), Seg("down", (p + "down_proj.weight",), R(L.H), k, 4, th=16)]


def chain(chip, w):
    """logit correction: the products with the hidden state (once for all rows), then what every step of the chain needs: they stay in L1"""
    p, k = P + "logit_correction.", split(R(L.H), chip * 32 + w, 128)
    k = np.r_[k, np.full(8, -1)]  # 24 of a core, padded to 32
    gu = (p + "gate_proj.weight", p + "up_proj.weight")
    vocab = split(np.r_[split(R(L.VOCAB), chip, 4), np.full(30720 - L.VOCAB // 4, -1)], w, 32)
    return [Seg("lc_h", gu, L.glu(k, L.H), R(L.H), 2), Seg("lc_e", gu, L.glu(k, L.H), L.H + R(L.H), 2),
            Seg("lc_down", (p + "down_proj.weight",), R(LOW), k, 4), Seg("lc_out", (p + "out_proj.weight",), vocab, R(LOW), 3)]  # fmt: skip


def parts():
    """the extents of a stream: name -> f(chip, w)"""
    return [("fusion", fusion)] + [(f"{n}{j}", lambda c, w, f=f, j=j: f(j, c, w)) for j in range(LAYERS) for n, f in (("att", attention), ("mlp", mlp))] + [("chain", chain)]


def offsets():
    """name -> (bytes from the stream's start, bytes); per reader the stream's start in its bank; pages per bank"""
    at, off = 0, {}
    for name, f in parts():
        n = {sum(s.bytes for s in f(c, w)) for c in range(4) for w in range(32)}
        assert len(n) == 1, (name, n)
        off[name] = (at, n.pop())
        at += -(-off[name][1] // 64) * 64
    size = -(-at // I.PAGE) * I.PAGE  # a reader's stream begins at a page
    return dict(parts=off, streams=[r * size for r in range(4)], pages=4 * size // I.PAGE)


def path():
    d = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256(b"".join(open(f, "rb").read() for f in (os.path.join(d, "dfly_weights.py"), os.path.join(d, "../weights/layout.py"), os.path.join(d, "../weights/wpack.cpp"))))
    return f"{I.CACHE}/dfly_{h.hexdigest()[:10]}.bin"


def matrix(src, s, cache):
    """a segment's weights, bf16 bits. The embedding of the chain goes into the product as raw values times 1 / rms, so its norm's weight is part of the matrix"""
    if s.name != "lc_e":
        return I.matrix(src, s, cache)
    if "lc_e" not in cache:
        w = (I.matrix(src, s, cache).astype(np.uint32) << 16).view(np.float32).copy()
        w[:, L.H :] *= (np.asarray(src(P + "logit_correction.embed_norm.weight")).astype(np.uint32).reshape(-1) << 16).view(np.float32)
        b = w.view(np.uint32)
        cache["lc_e"] = ((b + 0x7FFF + (b >> 16 & 1)) >> 16).astype(np.uint16)
    return cache["lc_e"]


def build(threads=4):
    p, off = path(), offsets()
    if os.path.exists(p):
        return p
    src, cache, tmp = I.Source(), {}, f"{p}.{os.getpid()}.tmp"
    out = np.memmap(tmp, np.uint8, "w+", shape=(4, off["pages"], 8, I.PAGE))
    for name, f in parts():
        for s in f(0, 0):
            matrix(src, s, cache)

        def bank(cb):
            c, b = cb
            for r in range(4):
                d = np.frombuffer(b"".join(I.seg_bytes(s, matrix(src, s, cache)) for s in f(c, 4 * b + r)), np.uint8)
                a = off["streams"][r] + off["parts"][name][0]
                for pg in range(a // I.PAGE, (a + len(d) - 1) // I.PAGE + 1):
                    lo, hi = max(a, pg * I.PAGE), min(a + len(d), (pg + 1) * I.PAGE)
                    out[c, pg, b, lo - pg * I.PAGE : hi - pg * I.PAGE] = d[lo - a : hi - a]

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(bank, [(c, b) for c in range(4) for b in range(8)]))
        cache.clear()
    out.flush()
    del out
    os.replace(tmp, p)
    return p


def load():
    off = offsets()
    return np.memmap(build(), np.uint8, "r", shape=(4, off["pages"], 8, I.PAGE)), off


def unpack(t, rows):
    """bfp8 tiles [n, bytes] of 32 or 16 rows -> [n, rows, 32]"""
    f = rows // 8  # faces of 16 x 16, or two of 16 x 16 in a half tile
    ex, m = t[:, : 16 * f].astype(np.int32), t[:, 16 * f :].reshape(len(t), 16 * f, 16)
    v = np.where(m & 128, -1.0, 1.0) * (m & 127) * np.exp2(ex[..., None] - 133.0)
    v = v.reshape(len(t), f // 2, 2, 16, 16)
    return np.moveaxis(v, 2, 3).reshape(len(t), rows, 32)


def check():
    """every weight of the checkpoint at its place, within half a step of its block of 16: once, but q_a and kv_a on each of the four chips, which
    all make the whole query and latent, as for the target"""
    img, off = load()
    src, bad = I.Source(), 0
    for name, f in parts():
        seen = {}
        for c in range(4):
            for w in range(32):
                at = off["streams"][w % 4] + off["parts"][name][0]
                a = img[c, at // I.PAGE : (at + off["parts"][name][1] - 1) // I.PAGE + 1, w // 4].reshape(-1)[at % I.PAGE :]
                for s in f(c, w):
                    if s.tensor not in seen:
                        m = np.concatenate([np.asarray(src(t)) for t in s.tensor]).astype(np.uint32)
                        if name == "chain" and "logit_correction.gate_proj" in s.tensor[0]:  # half of it carries the embedding's norm
                            m = matrix(src, dataclasses.replace(s, name="lc_e"), {}).astype(np.uint32)
                        seen[s.tensor] = [(m << 16).view(np.float32), np.zeros(m.shape, np.uint8), 0.0]
                    m, count, worst = seen[s.tensor]
                    nr, nc = s.shape
                    T = L.TILE[s.fmt, s.th]
                    x = np.empty((nr * s.th, nc * 32))
                    k = 0
                    for c0 in range(0, nc, s.ct):
                        n = min(s.ct, nc - c0)
                        t = unpack(np.asarray(a[k : k + nr * n * T]).reshape(-1, T), s.th).reshape(nr, n, s.th, 32)
                        x[:, 32 * c0 : 32 * (c0 + n)] = t.transpose(0, 2, 1, 3).reshape(nr * s.th, n * 32)
                        k += nr * n * T
                    a = a[s.bytes :]
                    o, i = np.flatnonzero(s.outs >= 0), np.flatnonzero(s.ins >= 0)
                    ref = (m[np.ix_(s.ins[i], s.outs[o])] if s.transpose else m[np.ix_(s.outs[o], s.ins[i])].T).astype(np.float64)
                    got = x[np.ix_(i, o)]
                    full = np.zeros_like(x)
                    full[np.ix_(i, o)] = ref
                    step = np.exp2(np.floor(np.log2(np.maximum(np.abs(full).reshape(len(full), -1, 16).max(-1), 1e-30))) - 6)
                    err = np.abs(got - ref) / np.repeat(step, 16, 1)[np.ix_(i, o)]
                    seen[s.tensor][2] = max(worst, float(err.max()))
                    rest = np.ones(x.shape, bool)
                    rest[np.ix_(i, o)] = False
                    bad += int(np.count_nonzero(x[rest]))
                    if s.transpose:
                        count[np.ix_(s.ins[i], s.outs[o])] += 1
                    else:
                        count[np.ix_(s.outs[o], s.ins[i])] += 1
        for t, (m, count, worst) in seen.items():
            copies = 4 if "q_a_proj" in t[0] or "kv_a_proj" in t[0] else 1
            ok = (count == copies).all() and worst <= 0.501
            bad += not ok
            print(f"{name:8s} {t[0][len(P):]:42s} {str(m.shape):16s} each weight {copies} times: {bool((count == copies).all())}, largest error {worst:.2f} steps {'' if ok else 'WRONG'}", flush=True)
    print(f"{off['pages'] * 8 * I.PAGE / 1e6:.0f} MB per chip;", "PASS" if not bad else f"FAIL ({bad})")
    return bad


if __name__ == "__main__":
    os.nice(10)
    sys.exit(bool(check()))
