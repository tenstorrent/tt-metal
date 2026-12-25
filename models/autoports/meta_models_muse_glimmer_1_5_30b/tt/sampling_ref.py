# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The sampling rule of the device sampler, on the host, bit for bit (no ttnn here).

One row: the K best candidates (value descending, ties: the lower id), then temperature, top-k, top-p, one draw.
Everything after the candidates is integer arithmetic, so the four chips, the kernel (tt/kernels/sampler) and this file
agree exactly. The draw is a hash of (request seed, index of the token drawn): it does not depend on the slot, the
batch, chunking, preemption or what was sampled before, so a seeded request repeats as far as its logits do.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

MAX_TOP_K = 64
VOCAB = 202048
SOFTCAP = (0.19611613513818404, 20.0)  # final logits = cap * tanh(raw * scale / cap)
M32 = 0xFFFFFFFF
DOMAIN = 0x4D555345  # "MUSE": word 3 of the counter
EXP_TABLE = [round(2.0 ** (31 - j / 64)) for j in range(64)]  # 2^-(j / 64), Q31
LN2_Q32 = round(math.log(2) * 2**32)


def philox(counter, key):
    """Philox4x32-10 (Salmon et al., Random123)."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for _ in range(10):
        p0, p1 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & M32, p1 & M32, ((p0 >> 32) ^ c3 ^ k1) & M32, p0 & M32
        k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
    return c0, c1, c2, c3


def uniform(seed: int, position: int) -> int:
    """The 32-bit draw for the token at index `position` of a request with this (signed or unsigned) 64-bit seed."""
    return philox((position & M32, 0, 0, DOMAIN), (seed & M32, (seed >> 32) & M32))[0]


def exp2neg(y: int) -> int:
    """2^-y: y Q26 >= 0 -> Q31."""
    n = y >> 26
    if n > 31:
        return 0
    f = y & ((1 << 26) - 1)
    r = ((f & ((1 << 20) - 1)) * LN2_Q32) >> 26  # the part below 1/64, times ln 2: Q32
    r2 = (r * r) >> 32
    r3 = (r2 * r) >> 32
    m = M32 - r + (r2 >> 1) - ((r3 * 0x2AAAAAAB) >> 32)  # e^-r, Q32
    return ((EXP_TABLE[f >> 20] * m) >> 32) >> n


def tanh_q30(x: int) -> int:
    """tanh: x Q28 -> Q30."""
    a = min(abs(x), (1 << 31) - 1)
    e = exp2neg((a * 0xB8AA3B29) >> 32)  # 2 x log2(e): Q28 * Q30 >> 32 = Q26
    t = (((1 << 31) - e) << 30) // ((1 << 31) + e)
    return -t if x < 0 else t


def fixed_q20(value: float) -> int:
    """fp32 -> Q20, truncated toward zero, saturated below 2^31."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    ex, man = (bits >> 23) & 0xFF, (bits & 0x7FFFFF) | 0x800000
    if ex == 0:
        return 0
    shift = ex - 130  # man * 2^(ex - 150) * 2^20
    mag = M32 >> 1 if ex >= 138 else (man << shift if shift >= 0 else (man >> -shift if shift > -32 else 0))
    return -mag if bits >> 31 else mag


@dataclass(frozen=True)
class RowParams:
    """One row's parameter words as the kernel reads them."""

    k: int  # candidates kept by top-k; 1 = greedy
    p: int  # top-p, Q32; M32 = off
    gain: int  # base-2 exponent per unit of logit difference, Q18
    seed: int

    @classmethod
    def make(cls, temperature=0.0, top_k=1, top_p=1.0, seed=0, softcap=SOFTCAP, max_top_k=MAX_TOP_K):
        if temperature <= 0 or top_k == 1:
            return cls(1, M32, 0, 0)
        if not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k {top_k} is outside the device sampler's 1..{max_top_k}")
        gain = math.log2(math.e) / max(float(temperature), 1e-2) * (softcap[1] if softcap else 1.0)
        return cls(
            int(top_k),
            M32 if top_p >= 1 else max(0, min(M32, round(float(top_p) * 2**32))),
            min(M32, round(gain * 2**18)),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
        )


    def words(self, softcap=SOFTCAP) -> list[int]:
        """`Params` of tt/kernels/sampler/core.hpp."""
        return [self.k, self.p, self.gain, self.seed & M32, self.seed >> 32, softcap_word(softcap), 0, 0]


def softcap_word(softcap=SOFTCAP) -> int:
    return round(softcap[0] / softcap[1] * 2**32) if softcap else 0


def weights(values, params: RowParams, softcap=SOFTCAP) -> list[int]:
    """Q31 weights of the candidates top-k and top-p keep, best first."""
    k = min(params.k, len(values))
    q = [fixed_q20(float(v)) for v in values[:k]]
    if softcap:
        kx = softcap_word(softcap)
        lim = (1 << 31) - 1
        q = [tanh_q30(max(-lim, min(lim, (abs(v) * kx >> 24) * (1 if v >= 0 else -1)))) for v in q]
    shift = 22 if softcap else 12
    w = [exp2neg(min(((q[0] - v) * params.gain) >> shift, M32)) for v in q]
    if params.p != M32:
        thr = ((sum(w) >> 6) * params.p) >> 26
        acc = 0
        for i, x in enumerate(w):
            if i and acc >= thr:
                return w[:i]
            acc += x
    return w


def draw(w: list[int], u: int) -> int:
    target = ((sum(w) >> 6) * u) >> 26
    acc = 0
    for i, x in enumerate(w):
        acc += x
        if target < acc:
            return i
    return 0


def candidates(logits: np.ndarray, k=MAX_TOP_K) -> np.ndarray:
    """Ids of the K best values, best first, ties to the lower id."""
    n = min(k, logits.shape[0])
    kth = np.partition(logits, -n)[-n]
    ids = np.nonzero(logits >= kth)[0]
    return ids[np.lexsort((ids, -logits[ids]))][:n]


def sample(logits: np.ndarray, params: RowParams, position: int, softcap=SOFTCAP) -> int:
    """logits [V] (raw, before the softcap, if `softcap`) -> the token at index `position`."""
    ids = candidates(logits)
    if params.k == 1:
        return int(ids[0])
    return int(ids[draw(weights(logits[ids], params, softcap), uniform(params.seed, position))])
