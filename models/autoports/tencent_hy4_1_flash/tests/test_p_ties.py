# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Can the lists of prefill's choice of 511 groups overflow, and are equal scores taken by the lower group? On the host: the plain code of
p_d2.hpp, compiled with address and undefined-behaviour checks, in buffers of the program's own sizes between guard words. No boards.

  python tests/test_p_ties.py

1876 cases: 512 to 262,143 groups in front of the token (1M tokens), portions as with 16 and with 4 tile rows, and scores of 14 kinds: one
for all, runs of one, 2 to 7 values, rising, falling, all above or below the choice's intervals. Every chip's list and the four chips'
choice have to be the definition's: exactly 511, equal ones by the lower group; places from 511 on, page ends and guards untouched; and
there have to be cuts with more than 511 equal scores, on a chip and over the chips. Then the same with two planted faults, which must be
found: all of the equal scores at a chip's cut taken; of equal scores over the chips the last ones not left out."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
constexpr uint32_t PRIOR = 511, XY = 16, XG = 2064, XS = 3136, LISTPAGE = 1088, KEEP = 2048;
struct Clock { void operator()(uint32_t) {} void count(uint32_t, uint32_t) {} };
@PLAIN@
#define PICK @PICK@
using V = std::vector<uint32_t>;
constexpr uint32_t GUARD = 0xDEADBEEF;
struct Buf {
    V v;
    Buf(uint32_t bytes) : v(bytes / 4 + 64, GUARD) {}
    uint8_t* p() { return (uint8_t*)(v.data() + 32); }
    bool ok() { for (uint32_t i = 0; i < 32; ++i) if (v[i] != GUARD || v[v.size() - 1 - i] != GUARD) return false; return true; }
};
long chip_cuts = 0, chip_long = 0, all_cuts = 0, all_long = 0, cases = 0;
template <class S>
V best(uint32_t n, S s, long& cuts, long& more) {  // by the definition, ascending
    V o(n);
    for (uint32_t i = 0; i < n; ++i) o[i] = i;
    if (n > PRIOR) {
        std::nth_element(o.begin(), o.begin() + PRIOR - 1, o.end(), [&](uint32_t p, uint32_t q) { return s(p) != s(q) ? s(p) > s(q) : p < q; });
        const uint32_t th = s(o[PRIOR - 1]);
        uint32_t equal = 0, above = 0;
        for (uint32_t i = 0; i < n; ++i) equal += s(i) == th, above += s(i) > th;
        cuts += above + equal > PRIOR, more += equal > PRIOR;
        o.resize(PRIOR);
    }
    std::sort(o.begin(), o.end());
    return o;
}
const char* run(const V& s, uint32_t PORT) {
    const uint32_t own = s.size();
    Buf ex(4 * XS), sort(PICK ? KEEP * 4 : (10 * (PRIOR + PORT * 32) + 63) / 64 * 64), store(KEEP * 6);
    Clock clock;
    uint32_t* a = (uint32_t*)sort.p();
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t mine = (own + 3 - c) >> 2;
        uint32_t *x = (uint32_t*)(ex.p() + c * XS), *y = x + XY / 4, m = 0;
        uint16_t* g = (uint16_t*)(ex.p() + c * XS + XG);
#if PICK
        Pick pick;
        uint32_t* cy = (uint32_t*)store.p();
        uint16_t* cg = (uint16_t*)(cy + KEEP);
#else
        uint32_t floor = 0, *ty = a + PRIOR + PORT * 32;
        uint16_t* tg = (uint16_t*)(ty + PRIOR + PORT * 32);
#endif
        for (uint32_t g0 = 0; g0 < mine; g0 += PORT * 32) {
            V in(std::min(mine - g0, PORT * 32));
            for (uint32_t i = 0; i < in.size(); ++i) in[i] = s[(g0 + i) * 4 + c];
#if PICK
            pick.add(clock, in.data(), g0, in.size(), cy, cg, a);
#else
            m = keep_best(clock, in.data(), g0, in.size(), y, g, m, floor, a, ty, tg);
#endif
            if (!sort.ok() || !ex.ok() || !store.ok()) return "written past a buffer";
        }
#if PICK
        m = pick.finish(clock, cy, cg, y, g, a);
#endif
        if (m != std::min(mine, PRIOR)) return "a chip holds another number";
        if (!sort.ok() || !ex.ok() || !store.ok() || y[511] != GUARD || g[511] != (GUARD >> 16)) return "written past a chip's list";
        for (uint32_t i = 3088 / 4; i < XS / 4; ++i) if (x[i] != GUARD) return "written at the end of a chip's page";
        const V o = best(mine, [&](uint32_t i) { return s[i * 4 + c]; }, chip_cuts, chip_long);
        for (uint32_t i = 0; i < m; ++i) if (g[i] != o[i] || y[i] != s[o[i] * 4 + c]) return "a chip's list is not the definition's";
        x[0] = m;
#if @BOUND@
        x[1] = below(y, m, PER_CHIP);
#endif
    }
#if @BOUND@
    List all[4];
    const uint16_t* g[4];
    uint32_t low = ~0u;
    for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t* x = (uint32_t*)(ex.p() + c * XS);
        all[c] = {x + XY / 4, x[0]}, g[c] = (const uint16_t*)x + XG / 2, low = std::min(low, x[1]);
    }
    V got;
    for (uint32_t me = 0; me < 4; ++me) {
        Buf page(LISTPAGE);
        uint16_t* l = (uint16_t*)(page.p() + 4);
        const uint32_t n = choose(all, g, low, me, a, l);
        if (n > PRIOR || !page.ok() || !sort.ok() || !ex.ok()) return "written past a list of the choice";
        for (uint32_t i = 511; i < 542; ++i) if (l[i] != (i & 1 ? GUARD >> 16 : GUARD & 0xFFFF) && l[i] != (i & 1 ? GUARD & 0xFFFF : GUARD >> 16)) return "written behind 511 chosen groups";
        for (uint32_t i = 0; i < n; ++i) got.push_back(l[i] * 4u + me);
    }
    if (got.size() != PRIOR) return "not 511 over the chips";
    std::sort(got.begin(), got.end());
    if (got != best(own, [&](uint32_t i) { return s[i]; }, all_cuts, all_long)) return "not the definition's groups over the chips";
#endif
    ++cases;
    return nullptr;
}
int main(int argc, char** argv) {
    const uint32_t PORT = atoi(argv[1]);
    std::mt19937 r(1);
    uint32_t bad = 0;
    for (uint32_t own : {512, 513, 514, 515, 1023, 1024, 2043, 2044, 2045, 2046, 2048, 2049, 4097, 6912, 6913, 6915, 9984, 9985, 9988, 13824, 20000, 65535, 163840, 262136, 262143})
        for (int kind = 0; kind < 14; ++kind)
            for (int rep = 0; rep < (own > 20000 ? 1 : 3); ++rep) {
                V s(own);
                std::normal_distribution<float> nd(-3, 2);
                const uint32_t a = r() % own, b = a + 1 + r() % (own - a);
                const float v = nd(r);
                for (uint32_t i = 0; i < own; ++i) {
                    float f = nd(r);
                    switch (kind) {
                        case 0: f = 0; break;
                        case 1: f = v; break;
                        case 2: if (i >= a && i < b) f = 1; break;
                        case 3: if (i >= a && i < b) f = 20; break;
                        case 4: f = r() % 2; break;
                        case 5: f = r() % 7; break;
                        case 6: f = std::floor(f); break;
                        case 7: f = i * 1e-4f; break;
                        case 8: f = i * -1e-4f; break;
                        case 9: f = i % 4 < 2 ? 5 : -5; break;
                        case 10: f = 40 + i % 3; break;
                        case 11: f = -50 + (float)(i % 3); break;
                        case 12: f = i < 200 ? 30 : 1; break;
                        case 13: f = i % 1024 == 77 ? 3 : 0; break;
                    }
                    f += 96;
                    memcpy(&s[i], &f, 4);
                }
                if (const char* e = run(s, PORT)) {
                    if (!bad++) printf("first wrong: %u groups, kind %d: %s; ", own, kind, e);
                    if (argc > 2) return 1;
                }
            }
    printf("portions of %u: %ld cases right, %u wrong; cuts through equal scores, of these with more than 511 equal: chips %ld, %ld; over the chips %ld, %ld\n", PORT * 32, cases, bad, chip_cuts, chip_long, all_cuts, all_long);
    return bad || !chip_long || (@BOUND@ && !all_long);
}
"""


def main():
    text = open(os.path.join(HERE, "../tt/kernels/p_d2.hpp")).read()
    plain = text[text.index("// ---- begin: plain code") : text.index("// ---- end: plain code")]
    pick, bound = "struct Pick" in plain, "inline uint32_t choose(" in plain
    ties = "if (!ties) continue;"
    assert plain.count(ties) == 1 and (not bound or plain.count("x * 4 + me <= last") == 1)
    faults = {"": plain, "all equal scores at a chip's cut taken": plain.replace(ties, "")}
    if bound:
        faults["all equal scores over the chips taken"] = plain.replace("x * 4 + me <= last", "true")
    fails = []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:

        def build(i):
            code = CODE.replace("@PLAIN@", list(faults.values())[i]).replace("@PICK@", str(int(pick))).replace("@BOUND@", str(int(bound)))
            open(f"{tmp}/{i}.cpp", "w").write(code)
            subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-o", f"{tmp}/{i}", f"{tmp}/{i}.cpp"], check=True)

        list(pool.map(build, range(len(faults))))
        ports = [int(p) for p in (24, 27)] if pick else [78, 54]  # dsa2.l1_map: 16 and 4 tile rows
        jobs = [(i, p) for i in range(len(faults)) for p in ports]
        out = list(pool.map(lambda j: subprocess.run([f"{tmp}/{j[0]}", str(j[1]), *["once"] * bool(j[0])], capture_output=True, text=True), jobs))
    for (i, p), o in zip(jobs, out):
        name = list(faults)[i]
        said = o.stdout.strip() or next((l for l in o.stderr.splitlines() if "ERROR" in l or "runtime error" in l), f"ended with {o.returncode}")
        print("RES", f"planted, {name}: {'found' if o.returncode else 'NOT FOUND'}: " if i else "", said[:300])
        fails += [name or "lists"] * (bool(o.returncode) == (i == 0))
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
