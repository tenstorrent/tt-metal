# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The choice of the 511 best earlier groups in prefill, on the host: the plain code of p_d2.hpp, compiled with the host's compiler, against
an exact sort (equal scores: the lower group). No boards.

  python tests/test_p_choose.py [fast]

Every chip keeps its best 511 (keep_best, in portions as the program has them), notes a bound (below), and all four cut the four lists
(choose). Checked for every token: each chip's list is its part of the exact choice; the lowest of the four bounds is never above the
511th best score. Scores: all real ones behind position 2047 in the goldens (fast: every 16th token), the same rounded so that many are
equal, the same moved below and above the range of the intervals, all equal; and long contexts of real scores drawn at random."""
import ctypes, os, subprocess, sys, tempfile
import numpy as np
from models.autoports.tencent_hy4_1_flash.ref.goldens import ROOT, Golden

HERE = os.path.dirname(os.path.abspath(__file__))
K, PORTION = 511, 2496
WRAP = """
#include <cstdint>
#include <cstring>
constexpr uint32_t PRIOR = 511;
struct Clock { void operator()(uint32_t) {} void count(uint32_t, uint32_t) {} };
%s
// y[own]: scores of the groups 0 .. own - 1; portion: scores per round -> per chip its count and local groups; low: the bound; left: entries >= it
extern "C" void run(const uint32_t* y, uint32_t own, uint32_t portion, uint32_t* n, uint16_t* l, uint32_t* low, uint32_t* left, uint32_t* entries) {
    static uint32_t s[4][1 << 18], xy[4][512], a[8192], ty[8192];
    static uint16_t xg[4][512], tg[8192];
    List all[4];
    const uint16_t* g[4];
    Clock clock;
    *low = ~0u, *left = 0, *entries = 0;
    for (uint32_t c = 0; c < 4; ++c) {
        uint32_t m = 0, count = 0, floor = 0;
        for (uint32_t i = c; i < own; i += 4) s[c][m++] = y[i];
        for (uint32_t i = 0; i < m; i += portion) count = keep_best(clock, s[c] + i, i, m - i < portion ? m - i : portion, xy[c], xg[c], count, floor, a, ty, tg);
        const uint32_t b = below(xy[c], count, PER_CHIP);
        if (b < *low) *low = b;
        all[c] = {xy[c], count}, g[c] = xg[c];
        *entries += count;
    }
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t i = 0; i < all[c].n; ++i) *left += xy[c][i] >= *low;
    for (uint32_t c = 0; c < 4; ++c) n[c] = choose(all, g, *low, c, a, l + c * 511);
}
"""


def library():
    t = open(f"{HERE}/../tt/kernels/p_d2.hpp").read()
    code = t.split("// ---- begin: plain code")[1].split("\n", 1)[1].split("// ---- end: plain code")[0]
    d = tempfile.mkdtemp()
    open(d + "/c.cpp", "w").write(WRAP % code)
    subprocess.run(["g++", "-O2", "-Wall", "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover", "-std=c++17", "-shared", "-fPIC", "-o", d + "/c.so", d + "/c.cpp"], check=True)
    return ctypes.CDLL(d + "/c.so")


def bits(s):
    """as the program compares them: the bits of score + 96"""
    return np.ascontiguousarray((s.astype(np.float32) + np.float32(96)).view(np.uint32))


def main(fast):
    lib, bad = library(), []
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    n, l, o = np.zeros(4, np.uint32), np.zeros((4, 511), np.uint16), np.zeros(3, np.uint32)

    def one(s, stat):
        y, own = bits(s), len(s)
        lib.run(p(y), own, PORTION, p(n), p(l), p(o[0:]), p(o[1:]), p(o[2:]))
        order = np.lexsort((np.arange(own), -y.astype(np.int64)))[:K]
        cut, right = y[order[-1]], np.sort(order)
        same = all(np.array_equal(l[c, : n[c]].astype(np.int64) * 4 + c, right[right % 4 == c]) for c in range(4))
        stat.append((not same, o[0] > cut, o[1], o[2], int((y == cut).sum()) > 1))

    def report(name, stat):
        a = np.array(stat, np.int64)
        wrong, above = a[:, 0].sum(), a[:, 1].sum()
        print(f"RES {name}: {len(a)} tokens, {wrong} wrong choices, {above} bounds above the cut; entries looked at once {a[:, 3].mean():.0f}, left behind the bound {a[:, 2].mean():.0f} mean, {a[:, 2].max()} max; {a[:, 4].sum()} with equal scores at the cut")
        if wrong or above:
            bad.append(name)

    pool = []
    for text in sorted(os.listdir(ROOT)):
        try:
            g = Golden(text)
        except Exception:
            continue
        for f in sorted(os.listdir(g.dir)):
            layer = int(f[6:8]) if f.startswith("stage_") else None
            if layer is None or "index_scores" not in g.stage_names(layer) or len(g.tokens) <= 4 * K + 4:
                continue
            S = g.stage(layer, "index_scores").float().numpy()
            first = 4 * (K + 1)
            kinds = {"real scores": lambda s: s, "rounded to 1/16": lambda s: np.round(s * 16) / 16, "rounded to 1": np.round, "moved below the intervals": lambda s: s * 4 - 60, "moved above them": lambda s: s * 4 + 40}
            for kind, f_ in kinds.items():
                stat = []
                for q in range(first, len(S), 1 if kind == "real scores" and not fast else 16):
                    one(f_(S[q, : q // 4]), stat)
                report(f"{text} layer {layer}, {kind}", stat)
            pool.append(S[-512:, : len(S) // 4 - 128].ravel())
    rng = np.random.default_rng(0)
    pool = np.concatenate(pool)
    for groups in (512, 513, 8192, 32768, 262140):
        stat = []
        for i in range(8 if fast else 40):
            s = pool[rng.integers(len(pool), size=groups)]
            one(np.round(s * 64) / 64 if i % 2 else s, stat)
        report(f"{groups} groups, real scores at random, every second time rounded to 1/64", stat)
    for groups in (512, 3000, 20000):
        stat = []
        for v in (0.0, 1.3, -40.0, 40.0):
            one(np.full(groups, v, np.float32), stat)
        one(np.where(np.arange(groups) % 4 == 1, 5.0, 0.0).astype(np.float32), stat)  # all of the best on one chip
        report(f"{groups} groups, all equal, or all of the best on one chip", stat)
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main("fast" in sys.argv)
