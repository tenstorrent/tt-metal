# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The choice of 16 experts in prefill (tt/kernels/p_g_top_c.cpp), its own source compiled for the host: planted keys that no text gives.
Right is: largest first, equal ones in the order of the experts. Every path is counted, and a path that its case does not take fails.

  pytest --noconftest -p no:cacheprovider tests/test_p_scan.py      no boards"""
import ctypes, os, subprocess
import numpy as np
import pytest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tt/kernels/p_g_top_c.cpp")
CHOICE = "if (scan(a, low, v, id) < TOPK && (low == 0 || scan(a, 0, v, id) < TOPK)) scan_all(a, v, id);"
NEXT = "low = v[TOPK - 1] - (1 << 22);\n        if (low < 0) low = 0;"


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    s = open(SRC).read()
    assert s.count(CHOICE) == 1 and s.count(NEXT) == 1, "the kernel's choice has changed: this test copies it"
    code = s[s.index("// keys above `low`") : s.index("void kernel_main()")]
    d = tmp_path_factory.mktemp("scan")
    counted = CHOICE.replace("scan(a, 0, v, id)", "(++n[1], scan(a, 0, v, id))").replace("scan_all(a", "++n[2], scan_all(a")
    (d / "a.cpp").write_text(f"""#include <cstdint>
constexpr uint32_t TOPK = 16, NE = 512;
{code}
extern "C" void choose(const int32_t* keys, uint32_t tokens, uint32_t* out, uint32_t* n) {{
    int32_t v[TOPK], low = 0;
    uint32_t id[TOPK];
    for (uint32_t t = 0; t < tokens; ++t) {{
        const volatile int32_t* a = keys + t * NE;
        ++n[0];
        {counted}
        {NEXT}
        for (uint32_t i = 0; i < TOPK; ++i) out[t * TOPK + i] = id[i];
    }}
}}""")
    subprocess.run(["g++", "-O2", "-std=c++17", "-fwrapv", "-shared", "-fPIC", "-o", d / "a.so", d / "a.cpp"], check=True)
    return ctypes.CDLL(str(d / "a.so"))


def choose(lib, keys):
    keys = np.ascontiguousarray(keys, np.float32)
    out, n = np.zeros((len(keys), 16), np.uint32), np.zeros(3, np.uint32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.choose(p(keys), len(keys), p(out), p(n))
    return out, n


def right(keys):
    return np.argsort(-np.asarray(keys, np.float64), axis=1, kind="stable")[:, :16]


rng = np.random.default_rng(0)


def negative():
    return -rng.random((64, 512)) - 1e-3


def few(k):
    a = negative()
    for r in a:
        r[rng.permutation(512)[:k]] = rng.random(k) + 1e-3
    return a


def ties(k):
    """t % 16 clear winners, then k equal keys, at every offset within the scan's steps of four"""
    a = rng.random((64, 512)) * 0.1
    for t, r in enumerate(a):
        r[(np.arange(k) * 3 + t) % 512] = 0.5
        rest = np.flatnonzero(r < 0.5)
        r[rng.permutation(rest)[: t % 16]] = rng.random(t % 16) + 1
    return a


CASES = {  # keys, path that has to be taken: 1 a second scan, 2 the scan of any keys
    "all negative": (negative, 2),
    "15 above 0": (lambda: few(15), 2),
    "16 above 0": (lambda: few(16), None),
    "none, then many above 0": (lambda: np.concatenate([x for _ in range(8) for x in (negative()[:4], rng.random((4, 512)))]), 2),
    "falling keys: the guess is too high": (lambda: rng.random((64, 512)) * 0.25 ** np.arange(64)[:, None], 1),
    "2 equal": (lambda: ties(2), None),
    "40 equal": (lambda: ties(40), None),
    "all equal": (lambda: np.full((8, 512), 0.25), None),
    "all equal, negative": (lambda: np.full((8, 512), -0.25), 2),
    "all zero": (lambda: np.zeros((8, 512)), 2),
}


@pytest.mark.parametrize("name", CASES)
def test_choice(lib, name):
    make, path = CASES[name]
    keys = make().astype(np.float32)
    out, n = choose(lib, keys)
    print(name, "tokens, second scans, scans of any keys:", n)
    assert n[0] == len(keys) and (path is None or n[path] > 0), f"path not taken: {n}"
    assert np.array_equal(out, right(keys)), name


@pytest.mark.parametrize("k", (2, 40))
def test_equal_keys_lie_at_the_cut(lib, k):
    keys = ties(k).astype(np.float32)
    s = -np.sort(-keys, axis=1)
    assert (s[:, 15] == s[:, 16]).sum() >= (4 if k == 2 else 60)
    assert np.array_equal(choose(lib, keys)[0], right(keys))
