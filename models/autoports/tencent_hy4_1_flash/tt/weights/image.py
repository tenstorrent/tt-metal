"""Builds and caches the per-layer DRAM image: file [chip, page, bank, 16 KB], uploaded as one interleaved buffer per layer.

Page p of bank b of an interleaved buffer is at buffer address + p * 16 KB in that bank, so [chip, :, b] is the bytes of
bank b in order. Per bank: the static streams of readers 0-3, then (page aligned) the 512 experts, 124416 B each.

  python -m models.autoports.tencent_hy4_1_flash.tt.weights.image 2 5 0     build these layers (host only)
"""
import glob, hashlib, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import layout as L
from .wpack import pack, pack_many

PAGE = 16384
SNAP = glob.glob("/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/*/")[0]
CACHE = "/home/ttuser/bringup-hy41-opus56/work/weights"
THREADS = 6


class Source:
    def __init__(self):
        self.where = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
        self.hdr = {}

    def __call__(self, name):
        f = self.where[name]
        if f not in self.hdr:
            with open(SNAP + f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                self.hdr[f] = 8 + n, json.loads(h.read(n))
        base, hdr = self.hdr[f]
        m = hdr[name]
        if m["dtype"] != "BF16":
            raise TypeError(f"{name} is {m['dtype']}")
        return np.memmap(SNAP + f, np.uint16, "r", base + m["data_offsets"][0], tuple(m["shape"]))


def seg_bytes(seg, w):
    """The tiles of a segment in stream order (blocks of ct columns), padded to the DRAM alignment."""
    o, i = seg.outs, seg.ins
    if seg.transpose:
        w, o, i = np.ascontiguousarray(w.T), o, i
    t = pack(w, o, i, seg.fmt, seg.th)
    b = b"".join(t[:, c : c + seg.ct].tobytes() for c in range(0, t.shape[1], seg.ct))
    return b + bytes(seg.bytes - len(b))


def matrix(src, seg, cache):
    if seg.tensor not in cache:
        m = [src(t) for t in seg.tensor]
        cache[seg.tensor] = np.array(m[0]) if len(m) == 1 else np.concatenate(m)
    return cache[seg.tensor]


def offsets(layer, dense="bfp8", experts="bfp4"):
    """Byte offsets inside a bank: per reader the static stream start, the expert base, the size (pages)."""
    streams, at = [], 0
    for r in range(L.READERS):
        n = {sum(s.bytes for s in L.static(layer, c, b, r, dense)) for c in range(L.CHIPS) for b in range(L.BANKS)}
        assert len(n) == 1, n  # the same table serves every chip and bank
        streams.append((at, n.copy().pop()))
        at += n.pop()
    base = -(-at // PAGE) * PAGE
    size = sum(s.bytes for s in L.expert(layer, 0, 0, experts)) if 0 < layer < L.HEAD else 0
    return dict(streams=streams, expert_base=base, expert_bytes=size, pages=-(-(base + (L.NE * size if size else 0)) // PAGE))


def path(layer, dense="bfp8", experts="bfp4"):
    h = hashlib.sha256(b"".join(open(os.path.join(os.path.dirname(__file__), f), "rb").read() for f in ("layout.py", "wpack.cpp")))
    return f"{CACHE}/{h.hexdigest()[:10]}_{dense}_{experts}/layer_{layer:02d}.bin"


def build(layer, dense="bfp8", experts="bfp4"):
    p = path(layer, dense, experts)
    if os.path.exists(p):
        return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    src, cache, off, tmp = Source(), {}, offsets(layer, dense, experts), f"{p}.{os.getpid()}.tmp"
    for s in L.static(layer, 0, 0, 0, dense):
        matrix(src, s, cache)
    out = np.memmap(tmp, np.uint8, "w+", shape=(L.CHIPS, off["pages"], L.BANKS, PAGE))
    ex = [src(s.tensor[0]) for s in L.expert(layer, 0, 0, experts)] if 0 < layer < L.HEAD else []

    def bank(cb):
        c, b = cb
        buf = np.zeros(off["pages"] * PAGE, np.uint8)
        for r, (at, n) in enumerate(off["streams"]):
            d = b"".join(seg_bytes(s, matrix(src, s, cache)) for s in L.static(layer, c, b, r, dense))
            assert len(d) == n
            buf[at : at + n] = np.frombuffer(d, np.uint8)
        if ex:
            segs, at = L.expert(layer, c, b, experts), off["expert_base"]
            for s, w in zip(segs, ex):
                pack_many(w, s.outs, s.ins, s.fmt, s.th, s.ct, buf[at:], off["expert_bytes"])
                at += s.bytes
        out[c, :, b] = buf.reshape(-1, PAGE)

    with ThreadPoolExecutor(THREADS) as ex_:
        list(ex_.map(bank, [(c, b) for c in range(L.CHIPS) for b in range(L.BANKS)]))
    out.flush()
    del out
    os.replace(tmp, p)
    return p


def load(layer, dense="bfp8", experts="bfp4"):
    off = offsets(layer, dense, experts)
    return np.memmap(build(layer, dense, experts), np.uint8, "r", shape=(L.CHIPS, off["pages"], L.BANKS, PAGE)), off


if __name__ == "__main__":
    os.nice(10)
    for l in map(int, sys.argv[1:]):
        t = time.time()
        p = build(l)
        print(f"layer {l}: {os.path.getsize(p) / 1e9:.2f} GB in {time.time() - t:.1f} s {p}", flush=True)
