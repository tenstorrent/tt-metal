# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/kernels/sampler/core.hpp, compiled for the host, against tt/sampling_ref.py: same candidates, same token."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_sampler_ref import ref

ROOT = Path(__file__).parents[1]
SHIM = """
#include "core.hpp"
#include <vector>
using namespace sampler;
extern "C" {
uint32_t c_uniform(uint32_t a, uint32_t b, uint32_t p) { return uniform(a, b, p); }
uint32_t c_exp(uint32_t y) { return exp2neg(y); }
int32_t c_tanh(int32_t x) { return tanh_q30(x); }
// The device's path: tile maxima -> K tiles -> their values -> K per chip -> merge -> draw.
uint32_t c_sample(const int32_t* v, uint32_t vocab, uint32_t chips, const uint32_t* par, uint32_t pos, uint32_t* ids,
                  uint32_t cap) {
    static Cand lists[8][K];
    const uint32_t tiles = vocab / 32, per = (tiles + chips - 1) / chips;
    for (uint32_t c = 0; c < chips; c++) {
        Best t(cap), b(cap);
        static int32_t maxima[64][64];
        uint32_t held[64], n = 0;
        bool negative = false;
        for (uint32_t i = c * per; i < (c + 1) * per && i < tiles; i++, n++)
            maxima[n / 64][n % 64] = tile_row_max(v + 32 * i, v + 32 * i + 16, negative);
        const uint32_t sources = (n + 63) / 64;
        for (uint32_t s = 0; s < sources; s++) held[s] = s + 1 < sources ? 64 : n - 64 * s;
        uint32_t count[256];
        int32_t floor = threshold([&](uint32_t s) { return maxima[s]; }, [&](uint32_t s) { return held[s]; }, sources, cap, count);
        for (uint32_t i = 0; i < n; i++)
            if (maxima[i / 64][i % 64] >= floor && (t.n < cap || maxima[i / 64][i % 64] > t.h[0].key))
                t.add({maxima[i / 64][i % 64], c * per + i});
        floor = t.floor();
        for (uint32_t j = 0; j < t.n; j++)
            for (uint32_t i = 0; i < 32; i++) {
                const int32_t k = key_of(v[32 * t.h[j].id + i]);
                if (k >= floor) b.add({k, 32 * t.h[j].id + i});
            }
        b.sort();
        for (uint32_t i = 0; i < K; i++) lists[c][i] = i < b.n ? b.h[i] : Cand{LOWEST, 0};
    }
    const Cand* l[8];
    for (uint32_t c = 0; c < chips; c++) l[c] = lists[c];
    Cand out[K];
    const uint32_t n = merge(l, chips, cap, out);
    for (uint32_t i = 0; i < n; i++) ids[i] = out[i].id;
    const Params& p = *reinterpret_cast<const Params*>(par);
    uint32_t w[K];
    for (uint32_t i = 0; i < 5; i++) weights(out, n < p.k ? n : p.k, p, w, i, 5);
    return p.k == 1 ? out[0].id : out[draw(w, n < p.k ? n : p.k, p, pos)].id;
}
}
"""


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("core")
    (d / "shim.cpp").write_text(SHIM)
    subprocess.run(
        ["g++", "-O2", "-std=c++17", "-Wall", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-shared", "-fPIC",
         "-static-libubsan", f"-I{ROOT / 'tt/kernels/sampler'}", "-o", str(d / "core.so"), str(d / "shim.cpp")],
        check=True,
    )  # fmt: skip
    x = ctypes.CDLL(str(d / "core.so"))
    for f in (x.c_uniform, x.c_exp, x.c_sample):
        f.restype = ctypes.c_uint32
    return x


def test_functions(lib):
    rng = np.random.default_rng(0)
    for a, b, p in rng.integers(0, 2**32, (300, 3)).tolist():
        assert lib.c_uniform(ctypes.c_uint32(a), ctypes.c_uint32(b), ctypes.c_uint32(p)) == ref.uniform(a | b << 32, p)
    ys = np.concatenate([rng.integers(0, 2**32, 3000), rng.integers(0, 2**27, 3000), [0, 2**32 - 1]]).tolist()
    assert all(lib.c_exp(ctypes.c_uint32(y)) == ref.exp2neg(y) for y in ys)
    xs = np.concatenate([rng.integers(-(2**31) + 1, 2**31, 3000), rng.integers(-(2**24), 2**24, 3000), [0, 1, -1]])
    assert all(lib.c_tanh(ctypes.c_int32(x)) == ref.tanh_q30(x) for x in xs.tolist())


def logits(kind, rng):
    v = ref.VOCAB
    x = rng.normal(0, 3, v)
    if kind == "sharp":
        x[rng.integers(0, v, 3)] += 30
    if kind == "negative":
        x = -np.abs(x) - 5
    if kind == "ties":
        x = np.round(x * 2) / 2
    if kind == "flat":
        x[:] = 1.25
    if kind == "clustered":  # the best are neighbours: many candidates in few tiles
        x[70000:70100] += 25
    if kind == "wide":
        x *= 40
    return x.astype(np.float32)


@pytest.mark.parametrize("kind", ["normal", "sharp", "negative", "ties", "flat", "clustered", "wide"])
@pytest.mark.parametrize("softcap", [None, ref.SOFTCAP])
def test_whole_path(lib, kind, softcap):
    rng = np.random.default_rng(3)
    for i in range(12):
        x = logits(kind, rng)
        t, k, p = [(1.0, 64, 0.95), (0.0, 1, 1.0), (0.7, 20, 0.8), (1.5, 64, 1.0), (0.05, 64, 0.95), (1.0, 5, 0.01)][i % 6]
        seed, pos = int(rng.integers(0, 2**63)), int(rng.integers(0, 2**20))
        par = ref.RowParams.make(t, k, p, seed, softcap)
        words = np.array(par.words(softcap), np.uint32)
        for cap in (64, k):  # the device keeps only the row's top_k
            ids = np.zeros(64, np.uint32)
            got = lib.c_sample(x.ctypes.data_as(ctypes.c_void_p), ref.VOCAB, 4, words.ctypes.data_as(ctypes.c_void_p),
                               pos, ids.ctypes.data_as(ctypes.c_void_p), cap)  # fmt: skip
            assert ids[:cap].tolist() == ref.candidates(x)[:cap].tolist()
            assert got == ref.sample(x, par, pos, softcap)
