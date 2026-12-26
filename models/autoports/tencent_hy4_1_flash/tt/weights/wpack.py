"""ctypes wrapper of wpack.cpp, built on first use into the work cache (keyed by source hash)."""
import ctypes, hashlib, os, subprocess, threading
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wpack.cpp")
CACHE = os.path.join(ROOT, "..", "work", "build")
BITS = {"bfp8": 7, "bfp4": 3, "bf16": 15}
_lib = None
_lock = threading.Lock()


def lib():
    if _lib is None:
        with _lock:
            _load()
    return _lib


def _load():
    global _lib
    if _lib is None:
        simd = os.path.join(ROOT, "tt_metal/impl/data_format/bfp_simd.hpp")
        h = hashlib.sha256(open(SRC, "rb").read() + open(simd, "rb").read()).hexdigest()[:12]
        so = os.path.join(CACHE, f"wpack_{h}.so")
        if not os.path.exists(so):
            os.makedirs(CACHE, exist_ok=True)
            tmp = f"{so}.{os.getpid()}"
            inc = [f"-I{ROOT}", f"-I{ROOT}/tt_metal/api", f"-I{ROOT}/tt_stl", f"-I{ROOT}/tt_metal/hostdevcommon/api"]
            subprocess.run(["g++", "-std=c++20", "-O3", "-shared", "-fPIC", *inc, SRC, "-o", tmp], check=True)
            os.replace(tmp, so)
        l = ctypes.CDLL(so)
        l.wpack.restype = ctypes.c_int64
        P = ctypes.c_void_p
        l.wpack.argtypes = [P, ctypes.c_int64, P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
        l.wpack_many.restype = ctypes.c_int64
        I = ctypes.c_int
        l.wpack_many.argtypes = [P, ctypes.c_int64, I, ctypes.c_int64, P, I, P, I, I, I, I, P, ctypes.c_int64]
        _lib = l  # published only when complete


def _tile(fmt, th):
    return 64 * th if fmt == "bf16" else 2 * th * (1 + 2 * (BITS[fmt] + 1))


def pack(w, outs, ins, fmt, th=32):
    """w: uint16 (bf16 bits) [out, in]; outs/ins: indices, -1 pads. Returns uint8 tiles [len(ins)/th, len(outs)/32, bytes]."""
    bits = BITS[fmt]
    outs, ins = np.ascontiguousarray(outs, np.int32), np.ascontiguousarray(ins, np.int32)
    if w.dtype != np.uint16 or w.ndim != 2 or w.strides[1] != 2 or len(outs) % 32 or len(ins) % th:
        raise ValueError(f"wpack: w {w.dtype} {w.shape} {w.strides}, outs {len(outs)}, ins {len(ins)}, th {th}")
    if outs.max() >= w.shape[0] or ins.max() >= w.shape[1]:
        raise IndexError("wpack: index outside the matrix")
    nr, nc = len(ins) // th, len(outs) // 32
    dst = np.empty((nr, nc, _tile(fmt, th)), np.uint8)
    n = lib().wpack(w.ctypes.data, w.strides[0] // 2, outs.ctypes.data, nc, ins.ctypes.data, nr, th, bits, dst.ctypes.data)
    assert n == dst.nbytes, (n, dst.nbytes)
    return dst


def pack_many(w, outs, ins, fmt, th, ct, dst, step):
    """w: uint16 [n, out, in]; matrix m goes to dst[m * step:], blocks of ct tile columns. Releases the GIL."""
    bits = BITS[fmt]
    outs, ins = np.ascontiguousarray(outs, np.int32), np.ascontiguousarray(ins, np.int32)
    size = len(outs) // 32 * (len(ins) // th) * _tile(fmt, th)
    if w.dtype != np.uint16 or w.ndim != 3 or not w.flags.c_contiguous or len(outs) % 32 or len(ins) % th or not dst.flags.c_contiguous:
        raise ValueError(f"pack_many: w {w.dtype} {w.shape}, outs {len(outs)}, ins {len(ins)}, th {th}")
    if outs.max() >= w.shape[1] or ins.max() >= w.shape[2] or (len(w) - 1) * step + size > dst.nbytes or step < size:
        raise IndexError("pack_many: index or destination out of range")
    n = lib().wpack_many(w.ctypes.data, w.shape[1] * w.shape[2], len(w), w.shape[2], outs.ctypes.data, len(outs) // 32, ins.ctypes.data,
                         len(ins) // th, th, bits, ct, dst.ctypes.data, step)  # fmt: skip
    assert n == size, (n, size)
