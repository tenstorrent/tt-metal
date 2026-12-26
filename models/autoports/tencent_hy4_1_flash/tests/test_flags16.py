# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Can data that lies in a flag's word be taken for the flag? The sparse layers of the 16-user program (v_map.h, u_dsa.hpp), on the host from
the kernels' own headers, no boards. The table: tt/kernels/flags.md; the verify pass: test_flags.py.

 places  every part of L1 that something writes, per kind of core, and every flag. No two parts overlap but those named here, and a flag lies in
         its own part, behind the data of its packet
 lists   the one place with two uses, HIN and SEL: the end of a list against all pairs of counts and all ends of histograms, for more items than
         an image can live (262,144 steps of 12 sparse layers); the ends of histograms, where a list's words can have any value, are cleared
         before the query goes out
Controls, which must be reported: the build before the fix; a block of the selection moved into the window's units.

The list of parts was made by reading the kernels: a new use of L1 has to be added here. It cannot see orders of arrival.
  python tests/test_flags16.py [commit]      without one: the files as they are"""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
M = "models/autoports/tencent_hy4_1_flash"
ROOT, KERNELS = HERE[: -len(f"/{M}/tests")], f"{M}/tt/kernels"
BEFORE = "6ccbcdf5d03"
MAIN = r"""
#include <cstdio>
#include <vector>
#include "u_dsa.hpp"
#include "v_map.h"
using namespace d16;
struct Part { const char* name; uint32_t a, b; };
struct Flag { const char *name, *part; uint32_t at, data, end; };  // [data, end): what else its packet or stage writes
int bad = 0;
bool is(const char* a, const char* b) { return !__builtin_strcmp(a, b); }
void check(const char* core, const std::vector<Part>& p, const std::vector<Flag>& f, const std::vector<std::pair<const char*, const char*>>& may) {
    for (size_t i = 0; i < p.size(); ++i)
        for (size_t j = i + 1; j < p.size(); ++j) {
            if (p[i].a >= p[j].b || p[j].a >= p[i].b) continue;
            bool ok = false;
            for (auto& m : may) ok |= is(m.first, p[i].name) && is(m.second, p[j].name);
            if (!ok) printf("%s: %s (%#x-%#x) and %s (%#x-%#x) overlap\n", core, p[i].name, p[i].a, p[i].b, p[j].name, p[j].a, p[j].b), ++bad;
        }
    for (auto& x : f) {
        uint32_t own = 0, others = 0;
        for (auto& q : p) if (x.at + 4 > q.a && x.at < q.b) (is(q.name, x.part) ? own : others)++;
        if (own != 1 || others || (x.at + 4 > x.data && x.at < x.end)) printf("%s: flag %s at %#x: own part %u, others %u, own data %#x-%#x\n", core, x.name, x.at, own, others, x.data, x.end), ++bad;
    }
    printf("%s: %zu parts, %zu flags\n", core, p.size(), f.size());
}
int main() {
    // every core: counters, header, tables, multicasts below PRIV; the experts' weights and the engram rows at EVB
    const Part common{"common", 0, PRIV}, evb{"EVB", EVB, EVB + EVS};
    {
        std::vector<Part> p{common, evb, {"other items", PRIV, UW + 256}, {"UIQ", UIQ, UIT}, {"UIT", UIT, UIP}, {"UIP", UIP, UIP + 4 * IPK}, {"UQST", UQST, UQST + 12 * QPK}, {"UQT", UQT, UPT}, {"UPT", UPT, UOS},
            {"UOS", UOS, UOB}, {"UOB", UOB, UCH}, {"UCH", UCH, UCH + 8 * OPK}, {"UDT..USINK", UDT, USINK + 12 * 64}, {"UBD", UBD, UBD + 32}, {"URDY", URDY, URDY + 16}, {"UCL", UCL, UCL + 32}, {"UUN", UUN, UUN_END}};
        const uint32_t V = VUK;
        for (Part q : std::vector<Part>{{"V_IN", vs::V_IN, 16}, {"C_L1", vs::C_L1, vs::C_L1 + 16}, {"C_L2", vs::C_L2, vs::C_L2 + 16}, {"PTB", vs::PTB, vs::PTB + 128}, {"UCUT", vs::UCUT, vs::UCUT + 32}, {"CMD", vs::CMD, vs::CMD + 32},
                 {"UST", vs::UST, vs::UST + 256}, {"HDR2", vs::HDR2, vs::HDR2 + 16}, {"HDR1", vs::HDR1, vs::HDR1 + 16}, {"LST", vs::LST, vs::LST + 4 * (vs::PRIOR + 1)}, {"UQ", vs::UQ, vs::UQ + vs::QTAG + 4}, {"UW", vs::UW, vs::UW + 64},
                 {"HIN", vs::HIN, vs::HIN + vs::K * 1024}, {"SEL", vs::SEL, vs::SEL + vs::SELN * vs::SELS}, {"HX", vs::HX, vs::HX + 8192}, {"HTOT", vs::HTOT, vs::HTOT + 1024}, {"AX", vs::AX, vs::AX + 4 * vs::AXS}})
            p.push_back({q.name, V + q.a, V + q.b});
        std::vector<Flag> f{{"V_IN", "V_IN", V + vs::V_IN}, {"C_L1", "C_L1", V + vs::C_L1}, {"C_L2", "C_L2", V + vs::C_L2}, {"URDY", "URDY", URDY}};
        for (uint32_t i = 0; i < 2; ++i) f.push_back({"CMD", "CMD", V + vs::CMD + i * 16 + 12, V + vs::CMD + i * 16, V + vs::CMD + i * 16 + 12}), f.push_back({"UBD", "UBD", UBD + i * 16 + 12, UBD + i * 16, UBD + i * 16 + 12});
        for (uint32_t w = 0; w < 2; ++w) for (uint32_t b = 0; b < 2; ++b) f.push_back({"UCL", "UCL", UCL + w * 16 + b * 4});
        for (uint32_t c = 0; c < 4; ++c) {
            f.push_back({"UIP", "UIP", UIP + c * IPK + H16 + 12, UIP + c * IPK, UIP + c * IPK + H16});
            f.push_back({"AX", "AX", V + vs::AX + (c + 1) * vs::AXS - 4, V + vs::AX + c * vs::AXS, V + vs::AX + c * vs::AXS + 4 * (1 + vs::CAP)});
            for (uint32_t r = 0; r < 2; ++r) { const uint32_t s = V + vs::HX + r * 4096 + c * 1024; f.push_back({"HX", "HX", s + 1020, s, s + vs::BINS * 2}); }
            for (uint32_t k = 0; k < 3; ++k) { const uint32_t s = UQST + (c * 3 + k) * QPK; f.push_back({"UQST", "UQST", s + QPK - 4, s, s + 12 * 256}); }
            for (uint32_t k = 0; k < 2; ++k) { const uint32_t s = UCH + (c * 2 + k) * OPK; f.push_back({"UCH", "UCH", s + OPK - 4, s, s + 4096}); }  // among the divisors: an odd column, not used
        }
        check("user core", p, f, {{"HIN", "SEL"}, {"EVB", "UUN"}});
    }
    for (uint32_t key = 0; key < 2; ++key) {  // K cores 0-15 have a window, 16-23 the new keys
        std::vector<Part> p{common, evb};
        std::vector<Flag> f;
        const uint32_t V = VBK;
        if (key) {
            p.push_back({"constants of keys", VKK, VKK + vs::KIN}), p.push_back({"KIN", VKK + vs::KIN, VKK + vs::KIN + 16 * vs::KINS}), p.push_back({"KW", VKK + vs::KW_OUT, VKK + vs::VK_SIZE});
            for (uint32_t u = 0; u < U; ++u) { const uint32_t s = VKK + vs::KIN + u * vs::KINS; f.push_back({"KIN", "KIN", s + 1024, s, s + 1024}); }
        } else {
            for (Part q : std::vector<Part>{{"KTOK", KTOK, KQ}, {"KQ", KQ, KP}, {"KP..KT", KP, KT + T32}, {"KROPE", KROPE, KROPE + 512}, {"KO", KO, KEND}}) p.push_back(q);
            for (uint32_t i = 0; i < 16; ++i) p.push_back({"window", kl(i), kl(i) + KUNIT});
            for (uint32_t t = 0; t < KNQ; ++t) f.push_back({"KQ", "KQ", KQ + t * KSLOT + 1024, KQ + t * KSLOT, KQ + t * KSLOT + 1024});
        }
        for (Part q : std::vector<Part>{{"CUT", vs::CUT, vs::CUT + U * 32}, {"SEGH", vs::SEGH, vs::SEGH + 16}, {"SEG", vs::SEG, vs::SEG + U * 32}, {"BUSY", vs::BUSY, vs::BUSY + 16}, {"STAMPS", vs::STAMPS, vs::STAMPS + 1024}, {"PT", vs::PT, vs::HS},
                 {"HS", vs::HS, vs::HS + 1024}, {"LO", vs::LO, vs::LO + 16 + vs::PRIOR * 4 + vs::CAP * 8}, {"ADR", vs::ADR, vs::ADR + vs::ADRP * 256}, {"KRING", vs::KRING, vs::KRING + vs::RINGP * vs::KEYPAGE}, {"Q", vs::Q, vs::Q + U * vs::QS},
                 {"SCORES", vs::SCORES, vs::SCORES + vs::CHUNK * 256}, {"behind SCORES", vs::SHORT, vs::VB_SIZE}})
            p.push_back({q.name, V + q.a, V + q.b});
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t c = V + vs::CUT + u * 32, q = V + vs::Q + u * vs::QS;
            f.push_back({"CUT", "CUT", c + 28, c, c + 24}), f.push_back({"Q", "Q", q + vs::QTAG, q, q + vs::WQ + 1024});
        }
        f.push_back({"SEGH 8", "SEGH", V + vs::SEGH + 8, V + vs::SEGH, V + vs::SEGH + 8}), f.push_back({"SEGH 12", "SEGH", V + vs::SEGH + 12, V + vs::SEGH, V + vs::SEGH + 12}), f.push_back({"BUSY", "BUSY", V + vs::BUSY});
        check(key ? "K core 16-23" : "K core 0-15", p, f, {});
    }
    {
        const uint32_t V = LVK;
        std::vector<Part> p{common, evb, {"slots of other items", PRIV, LCNT}, {"LCNT", LCNT, LCNT + 1024}, {"LDESC", V + vs::LDESC, V + vs::LDESC + 512}, {"LSLOT", V + vs::LSLOT, V + vs::LSLOT + 16 * 1024}, {"LCAND", V + vs::LCAND, V + vs::LCAND + 8 * vs::AXS},
                            {"LIQ", LIQ, LIQ + 8 * IPK}, {"LQV", LQV, LQV + 24 * QPK}, {"LOC", LOC, LOC + 48 * OPK}};
        std::vector<Flag> f;
        for (uint32_t i = 0; i < 8; ++i) {
            for (uint32_t k = 0; k < 3; ++k) { const uint32_t s = V + vs::LDESC + i * 64 + k * 16; f.push_back({"LDESC", "LDESC", s + 12, s, s + 12}); }
            f.push_back({"LIQ", "LIQ", LIQ + i * IPK + IPK - 4, LIQ + i * IPK, LIQ + i * IPK + H16});
        }
        for (uint32_t i = 0; i < 24; ++i) f.push_back({"LQV", "LQV", LQV + i * QPK + QPK - 4, LQV + i * QPK, LQV + i * QPK + 12 * 256});
        for (uint32_t i = 0; i < 48; ++i) f.push_back({"LOC", "LOC", LOC + i * OPK + OPK - 4, LOC + i * OPK, LOC + i * OPK + 4096});
        check("lane", p, f, {});
    }
    // HIN and SEL
    uint32_t shared = 0, hits = 0, first = 0, differ = 0;
    for (uint32_t r = 0; r < vs::SELN; ++r) shared += vs::SEL + (r + 1) * vs::SELS - 4 < vs::HIN + vs::K * 1024;
    struct { uint32_t seq; } J;
    struct { uint32_t rel; } m;
    const uint32_t ITEMS = 262144 * 12, most = vs::CHUNK * 64;
    for (J.seq = 1; J.seq <= ITEMS; ++J.seq)
        for (m.rel = 0; m.rel < vs::K; ++m.rel) {
            const uint32_t v = @SENT@;
            if ((v >> 16 <= most && (v & 0xFFFF) <= most) || v >> 6 <= ITEMS) {  // two counts, or the end of some histogram
                if (v >> 16 <= most && (v & 0xFFFF) <= most && J.seq >= 1024) first = first ? first : J.seq;
                ++hits;
            }
            differ += v != @WAITED@;
        }
    printf("lists: %u of %u ends lie in histograms; ends that counts or a histogram's end can equal: %u (with a count in the upper half: from item %u); sent and awaited differ: %u\n", shared, vs::SELN, hits, first, differ);
    return bad || hits || differ;
}
"""


def sources(d, name, commit=None, change=None):
    k = f"{d}/{name}/{KERNELS}"
    os.makedirs(k)
    names = subprocess.check_output(["git", "ls-tree", "--name-only", commit, f"{KERNELS}/"], cwd=ROOT, text=True).split() if commit else [f"{KERNELS}/{f}" for f in os.listdir(f"{ROOT}/{KERNELS}")]
    for f in names:
        if not f.endswith((".h", ".hpp")):
            continue
        text = subprocess.check_output(["git", "show", f"{commit}:{f}"], cwd=ROOT, text=True) if commit else open(f"{ROOT}/{f}").read()
        if change and f.endswith("/" + change[0]):
            assert text.count(change[1]) == 1, change
            text = text.replace(change[1], change[2])
        open(f"{d}/{name}/{f}", "w").write(text)
    return k


def run(k):
    """-> (reported, what it printed)"""
    u, b = open(f"{k}/v_u.hpp").read(), open(f"{k}/v_b.hpp").read()
    sent = re.search(r"\blists\(m, c, B, (.*), q\[s\]\);", b).group(1)
    waited = re.search(r"wait_eq\(\(uint32_t\)\(s \+ 3\), (.*)\);", u).group(1)
    ns = lambda e: re.sub(r"\b(LISTED|tag)\b", r"vs::\1", e)
    open(f"{k}/t.cpp", "w").write(MAIN.replace("@SENT@", f"({ns(sent)})").replace("@WAITED@", f"({re.sub(r', r[)]', ', m.rel)', ns(waited))})"))
    subprocess.check_call(["g++", "-std=c++20", "-O2", "-w", f"-I{k}", f"-I{k[: -len(KERNELS) - 1]}", f"{k}/t.cpp", "-o", f"{k}/t"])
    p = subprocess.run([f"{k}/t"], text=True, capture_output=True, timeout=120)
    assert p.returncode in (0, 1), p
    # the ends of the histograms are cleared, and that before the first query is sent
    clear = u.find("for (uint32_t r = 0; r < u.cores; ++r) W(B + HIN + r * 1024 + 1020)[0] = 0;")
    cleared = 0 <= clear < u.index("noc_async_write_one_packet(B + UQ, at(u.xy[r]")
    return p.returncode != 0 or not cleared, p.stdout + f"ends of the histograms cleared before the query: {'yes' if cleared else 'NO'}\n"


def main(commit=None):
    ok = True
    with tempfile.TemporaryDirectory() as d:
        for i, (name, expected, c, change) in enumerate(((commit or "these files", False, commit, None), (f"{BEFORE}, before the fix", True, BEFORE, None),
                                                         ("selection moved into the window", True, commit, ("u_dsa.hpp", "VBK = 0xBC000", "VBK = 0xB0000")))):  # fmt: skip
            found, out = run(sources(d, str(i), c, change))
            ok &= found == expected
            print(f"=== {name}{' (must be reported)' if expected else ''}: {'as expected' if found == expected else 'WRONG'}\n{out}", flush=True)
    print("RES", "PASS" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
