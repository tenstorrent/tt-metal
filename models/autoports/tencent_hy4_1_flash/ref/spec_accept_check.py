# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does speculation with our acceptance rule leave the distribution of the text unchanged? On the host, with the kernel's noise (sampler.cpp).

  python spec_accept_check.py [--seeds 2000000]

A small model whose distribution of texts is known exactly: 12 tokens, logits by the last two tokens; the drafter has other logits. Per request seed:
an ordinary run, and passes of 1 + k rows as on the device (rows after a wrong draft read the wrong token; k by the drafter's own certainty, so it depends on
the noise). Prints per rule: texts that differ from the ordinary run, and chi-square of three neighbouring tokens against their exact joint
distribution, early and late in the text. The last rule is wrong on purpose (new noise after a rejection): the test must see it.
"""
import argparse
import ctypes
import os
import subprocess

import numpy as np

from sampler_check import HERE, chi2, ptr

V, L, K, T = 12, 12, 7, 0.9
SRC = '''#include "sampler.cpp"
extern "C" void noise_of(const uint64_t* seed, int64_t s, int64_t len, int64_t n, float* out, int threads) {
#pragma omp parallel for num_threads(threads)
    for (int64_t r = 0; r < s; ++r)
        for (uint32_t p = 0; p < len; ++p) {
            const uint32_t s0 = fmix((uint32_t)seed[r] ^ fmix(p)), s1 = fmix((uint32_t)(seed[r] >> 32) ^ (s0 * 0x9E3779B9u + p));
            for (uint32_t i = 0; i < n; ++i) out[(r * len + p) * n + i] = noise(hash32(hash32(i + s0) ^ s1));
        }
}'''


def lib():
    d = "/home/ttuser/bringup-hy41-opus56/work/own"
    os.makedirs(d, exist_ok=True)
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", "-fopenmp", "-ffp-contract=off", "-fno-math-errno", "-shared", "-fPIC", f"-I{HERE}", "-x", "c++", "-", "-o", f"{d}/spec_noise.so"], input=SRC.encode(), check=True)
    f = ctypes.CDLL(f"{d}/spec_noise.so").noise_of
    f.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int]
    return f


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def speculate(A, B, G, rule, G2):
    """texts [S, L], passes and accepted drafts. A, B: logits / T of target and drafter [V, V, V]"""
    S, r = len(G), np.arange(len(G))
    text = np.zeros((S, L + K + 3), np.int64)  # two start tokens, then positions 0..; behind the end: overrun of the last pass
    n, passes, taken = np.zeros(S, np.int64), 0, 0
    pB = softmax(B)
    G = np.concatenate([G, np.zeros((S, K + 1, V), np.float32)], 1)
    G2 = np.concatenate([G2, np.zeros((S, K + 1, V), np.float32)], 1)
    while (go := n < L).any():
        a, b = text[r, n], text[r, n + 1]  # the tokens at n - 2 and n - 1; n: the position to sample next
        d, sure, k = np.zeros((S, K), np.int64), np.ones(S), np.zeros(S, np.int64)
        x, y = a, b
        for i in range(K):
            z = B[x, y] + (0 if rule == "drafter without noise" else G[r, np.minimum(n + i, L + K)])
            d[:, i] = z.argmax(-1)
            sure = sure * pB[x, y, d[:, i]]
            k += (sure > 0.2) & (k == i)
            x, y = y, d[:, i]
        x, y, alive, m = a, b, go.copy(), np.zeros(S, np.int64)
        for i in range(K + 1):  # row i has read drafts 0 .. i - 1
            at = np.minimum(n + i, L + K)
            t = (A[x, y] + G[r, at]).argmax(-1)
            draft = np.where(i < k, d[:, min(i, K - 1)], -1)
            if rule == "new noise after a rejection (wrong)":
                t = np.where((draft >= 0) & (t != draft), (A[x, y] + G2[r, at]).argmax(-1), t)
            text[r[alive], n[alive] + 2 + i] = t[alive]
            m += alive
            alive = alive & (t == draft)
            taken += int(alive.sum())
            x, y = y, np.where(draft >= 0, draft, 0)
        n = n + m
        passes += int(go.sum())
    return text[:, 2 : L + 2], passes, taken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2_000_000)
    ap.add_argument("--rng", type=int, default=7, help="number that the model and the request seeds are drawn from")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    rng, f = np.random.default_rng(a.rng), lib()
    A = rng.normal(0, 1.8, (V, V, V)).astype(np.float32) / np.float32(T)
    B = A + rng.normal(0, 0.8, A.shape).astype(np.float32)
    P = softmax(A.astype(np.float64))
    at = (1, L - 3)
    exact, now = {}, np.zeros((V, V))
    now[0, 0] = 1  # both start tokens are 0
    for p in range(L):
        three = now[..., None] * P  # the joint distribution of positions p - 2, p - 1, p
        if p - 2 in at:
            exact[p - 2] = three
        now = three.sum(0)
    rules = ["same noise", "drafter without noise", "new noise after a rejection (wrong)"]
    count = {(r, s): np.zeros(V**3) for r in ["ordinary"] + rules for s in at}
    differ, work = dict.fromkeys(rules, 0), {r: np.zeros(2) for r in rules}
    S, done = 100_000, 0
    while done < a.seeds:
        G, G2 = (np.zeros((S, L, V), np.float32) for _ in range(2))
        f(ptr(rng.integers(0, 2**64, S, np.uint64)), S, L, V, ptr(G), a.threads)
        f(ptr(rng.integers(0, 2**64, S, np.uint64)), S, L, V, ptr(G2), a.threads)
        text = np.zeros((S, L + 2), np.int64)
        for p in range(L):
            text[:, p + 2] = (A[text[:, p], text[:, p + 1]] + G[:, p]).argmax(-1)
        got = {"ordinary": text[:, 2:]}
        for r in rules:
            got[r], n, t = speculate(A, B, G, r, G2)
            differ[r] += int((got[r] != got["ordinary"]).any(1).sum())
            work[r] += [n, t]
        for (r, s), c in count.items():
            x = got[r]
            c += np.bincount(x[:, s] * V * V + x[:, s + 1] * V + x[:, s + 2], minlength=V**3)
        done += S
    for r in ["ordinary"] + rules:
        line = []
        for s in at:
            o = np.argsort(-exact[s].ravel())
            x, k, z = chi2(count[r, s][o], done * exact[s].ravel()[o])
            line.append(f"positions {s}-{s + 2}: chi-square {x:.0f} for {k}, z {z:+.2f}")
        more = "" if r == "ordinary" else f"; {differ[r]} of {done} texts differ from the ordinary run; {work[r][1] / work[r][0]:.2f} drafts accepted per pass"
        print(f"{r:36s} {'; '.join(line)}{more}")


if __name__ == "__main__":
    main()
