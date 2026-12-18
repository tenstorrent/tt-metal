"""Host emulation of the fused draw in sampler_kernels/cand.cpp (sampler_fast.CandidateStage.draw), bit for bit.
No ttnn import: usable off-device (tests, offline checks of the draw distribution against vLLM's semantics)."""
from __future__ import annotations

import numpy as np

_EXP2 = [round(2**31 * 2 ** (-j / 256)) for j in range(257)]


def _q20(b):
    e = (b >> 7) & 0xFF
    if e < 106:
        return 0
    m = (b & 0x7F) | 0x80
    f = (1 << 48) if e - 114 > 40 else (m << (e - 114) if e >= 114 else m >> (114 - e))
    return -f if b & 0x8000 else f


def _mix32(x):
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def _key(b):
    if b & 0x7FFF == 0:
        return 0x8000
    return 0xFFFF - b if b & 0x8000 else b | 0x8000


def draw_uniform(seed):
    """The kernel's 24-bit uniform for a row seed (uint32)."""
    return _mix32((_mix32(seed ^ 0x9E3779B9) + 0x6A09E667) & 0xFFFFFFFF) >> 8


def draw_reference(vbits, gidx, k, p_bits, t_bits, seed):
    """Host emulation of cand.cpp's draw, bit for bit: vbits = the row's C candidate values as bf16 bit patterns (after
    min_p and the tie-break, i.e. CandidateStage's sampling values), gidx = their global indices, k (uint32), p and
    1/T as bf16 bits, seed (uint32). Returns (token, kept ranks, weights)."""
    C = len(vbits)
    kk = max(1, min(int(k), min(C, 64)))
    order = sorted(range(C), key=lambda c: (-_key(vbits[c]), c))[:kk]
    f32 = lambda b: np.frombuffer(np.uint32(b << 16).tobytes(), np.float32)[0]  # noqa: E731
    ctf = np.float32(f32(t_bits)) * np.float32(np.float32(1.4426950408889634) * np.float32(1048576.0))
    ctq = 0x7FFFFFFF if ctf >= np.float32(2147483647.0) else int(np.float32(ctf + np.float32(0.5)))
    f0 = _q20(vbits[order[0]])
    w = []
    for c in order:
        b = vbits[c]
        wj = 0
        if b != 0xFF80:
            D = f0 - _q20(b)
            if D <= (1 << 33):
                Y = (D * ctq) >> 16
                n = Y >> 24
                if n < 31:
                    ti, fr = (Y >> 16) & 0xFF, Y & 0xFFFF
                    t0, t1 = _EXP2[ti], _EXP2[ti + 1]
                    wj = (t0 - (((t0 - t1) * fr) >> 16)) >> n
        w.append(wj)
    S = sum(w)
    p16 = int(np.float32(f32(p_bits)) * np.float32(65536.0))
    n, cum = 1, w[0]
    while n < kk and (cum << 16) < p16 * S:
        cum += w[n]
        n += 1
    U = draw_uniform(seed)
    pick, acc = n - 1, 0
    for j in range(n):
        acc += w[j]
        if (acc << 24) > U * cum:
            pick = j
            break
    return int(gidx[order[pick]]), [int(gidx[c]) for c in order[:n]], w[:n]
