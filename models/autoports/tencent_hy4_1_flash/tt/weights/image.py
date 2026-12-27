"""Builds and caches the per-layer DRAM image: file [chip, page, bank, 16 KB], uploaded as one interleaved buffer per layer.

Page p of bank b of an interleaved buffer is at buffer address + p * 16 KB in that bank, so [chip, :, b] is the bytes of
bank b in order. Per bank: the static streams of readers 0-3, then (page aligned) the 512 experts, 124416 B each.

  python -m models.autoports.tencent_hy4_1_flash.tt.weights.image 2 5 0     build these layers (host only)

The experts' stored values come from <work>/gptq/<recipe> (ref/gptq.py: same format and size, better rounding). HY41_EXPERTS=<recipe>; unset: gptq2, the
default since 2026-12-27 (REPORT.md section 4); HY41_EXPERTS=plain: the checkpoint rounded. Each has an image directory of its own; missing images are built,
missing fitted values are an error that names the commands (README.md), never replaced by plain ones.
"""
import glob, hashlib, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import layout as L
from .wpack import pack, pack_many

PAGE = 16384
SNAP = glob.glob("/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/*/")[0]
WORK = os.environ.get("HY41_WORK", "/home/ttuser/bringup-hy41-opus56/work")  # images, fitted experts and engram tables; set it to serve on another host
CACHE = f"{WORK}/weights"
CODES = f"{WORK}/gptq"
ASKED = os.environ.get("HY41_EXPERTS", "")
RECIPE = {"": "gptq2", "plain": ""}.get(ASKED, ASKED)  # "": plain rounding, here and in every `recipe` below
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


def codes(layer, recipe):
    return f"{CODES}/{recipe}/layer_{layer:02d}.codes"


def ready(layers, recipe=None):
    """before anything is loaded: -> the layers whose image has to be built first; an error if their fitted values are not there"""
    recipe = RECIPE if recipe is None else recipe
    todo = [l for l in layers if not os.path.exists(path(l, recipe=recipe))]
    lost = [l for l in todo if recipe and 0 < l < L.HEAD and not os.path.exists(codes(l, recipe))]
    if lost:
        raise FileNotFoundError(f"the fitted experts '{recipe}' of layers {lost} are neither in {os.path.dirname(path(0, recipe=recipe))} nor in {CODES}/{recipe}. Copy them there, or fit them "
                                f"(HY_RECIPE={recipe} python ref/gptq.py run {' '.join(map(str, lost))}, after the calibration; README.md, \"Weights\"), or run with HY41_EXPERTS=plain")
    return todo


def rounded(layer, recipe):
    """The routed experts of a recipe, [gate_up, down], each uint16 (bf16 bits) [512, out, in]: bfp4 packs them without any error.
    File: [512, in, out / 16, 9] for gate_up, then for down; 9 bytes = the block's exponent, then 16 nibbles (sign, magnitude)."""
    shapes = [(L.NE, L.INT, 2 * L.INT // 16, 9), (L.NE, L.INT, L.INT // 16, 9)]
    m, n = np.memmap(codes(layer, recipe), np.uint8, "r"), int(np.prod(shapes[0]))
    assert len(m) == n + int(np.prod(shapes[1])), (layer, recipe, len(m))
    table = code_table()
    out = [np.empty((s[0], 16 * s[2], s[1]), np.uint16) for s in shapes]

    def one(e):
        for c, o in zip((m[:n].reshape(shapes[0]), m[n:].reshape(shapes[1])), out):
            b = np.array(c[e]).transpose(1, 0, 2)  # [block, in, 9]
            for k in range(16):
                o[e, k::16] = table[(b[..., 0].astype(np.int32) << 4) | (b[..., 1 + k // 2] >> 4 * (k & 1) & 15)]

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(one, range(L.NE)))
    return out


def code_table():
    """[exponent byte * 16 + nibble] -> bf16 bits: the nibble is sign << 3 | magnitude, the step is 2^(exponent - 129).
    gptq.cpp writes the exponent byte as 0 (the whole block is zero) or at least 3, so only those rows are ever read
    (`gptq.py table` compares them against it); the rows 1, 2 and 255 are what this formula gives, not what it decodes."""
    with np.errstate(over="ignore"):
        mag = np.arange(8, dtype=np.float32) * np.exp2(np.arange(256, dtype=np.float32) - 129)[:, None]
    mag[0] = 0  # exponent 0 means the whole block is zero
    return (np.concatenate([mag, -mag], 1).view(np.uint32) >> 16).astype(np.uint16).reshape(-1)


def experts_of(src, layer, fmt="bfp4", recipe=None):
    """What the image's experts are packed from: per segment of L.expert the matrices [512, out, in]"""
    recipe = RECIPE if recipe is None else recipe
    if recipe:
        assert fmt == "bfp4", fmt
        return rounded(layer, recipe)
    return [src(s.tensor[0]) for s in L.expert(layer, 0, 0, fmt)]


def path(layer, dense="bfp8", experts="bfp4", recipe=None):
    recipe = RECIPE if recipe is None else recipe
    h = hashlib.sha256(b"".join(open(os.path.join(os.path.dirname(__file__), f), "rb").read() for f in ("layout.py", "wpack.cpp")))
    return f"{CACHE}/{h.hexdigest()[:10]}_{dense}_{experts}{recipe and "_" + recipe}/layer_{layer:02d}.bin"


def build(layer, dense="bfp8", experts="bfp4", recipe=None):
    p = path(layer, dense, experts, recipe)
    if os.path.exists(p):
        return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    src, cache, off, tmp = Source(), {}, offsets(layer, dense, experts), f"{p}.{os.getpid()}.tmp"
    for s in L.static(layer, 0, 0, 0, dense):
        matrix(src, s, cache)
    out = np.memmap(tmp, np.uint8, "w+", shape=(L.CHIPS, off["pages"], L.BANKS, PAGE))
    ex = experts_of(src, layer, experts, recipe) if 0 < layer < L.HEAD else []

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


def load(layer, dense="bfp8", experts="bfp4", recipe=None):
    off = offsets(layer, dense, experts)
    return np.memmap(build(layer, dense, experts, recipe), np.uint8, "r", shape=(L.CHIPS, off["pages"], L.BANKS, PAGE)), off


if __name__ == "__main__":
    os.nice(10)
    for l in map(int, sys.argv[1:]):
        t = time.time()
        p = build(l)
        print(f"layer {l}: {os.path.getsize(p) / 1e9:.2f} GB in {time.time() - t:.1f} s {p}", flush=True)
