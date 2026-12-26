# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Can data that lies in a flag's word be taken for the flag? The verify pass's tiles of the sparse attention (s_d_map.h lin, pin), on the host
with the kernels' own wait_tile, sign_tile and maps, no boards. The table of all waits of this kind: tt/kernels/flags.md.

Between two batches the window layers' units and the new latents lie over the words behind those tiles. Here every such word gets pairs of
finite bf16, among them for every tag the pair that equals it, and the wait must not end; behind a signed tile it must end. The control run
compares the tag alone, as the kernels did before, and must be reported.

It cannot see: a flag that is signed but whose tile is late (order on the NoC: test_noc_order.py), or words of other programs.
  python tests/test_flags.py"""
import os, re, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
M = "models/autoports/tencent_hy4_1_flash"
ROOT, KERNELS = HERE[: -len(f"/{M}/tests")], f"{HERE[: -len('/tests')]}/tt/kernels"
MAIN = r"""
#include <cstdio>
#include <cstring>
#include <vector>
#include "s.hpp"
#include "s_d_map.h"
#define tt_l1_ptr
namespace ckernel { inline void invalidate_data_cache() {} }
namespace dsa {
uint8_t* l1;
bool late;  // the wait did not end with its first look
inline volatile uint32_t* W(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(l1 + a); }
inline uint32_t now() { return 0; }
inline bool gave_up(uint32_t, uint32_t, uint32_t) { return late = true; }
@FUNCTIONS@
}
using namespace dsa;
bool ends(uint32_t a, uint32_t tag) { late = false; wait_tile(a, tag); return !late; }
bool finite(uint32_t h) { return (h & 0x7F80) != 0x7F80; }
int main() {
    std::vector<uint8_t> mem(1 << 21);
    l1 = mem.data();
    std::vector<uint32_t> covered;  // tiles whose flag other data can lie on
    uint32_t units = 0;
    for (uint32_t n = 0; n < NU; ++n)
        for (uint32_t a : {pin(n), lin(n)}) {
            const uint32_t w = a + 2048 + sv::DBLK;
            bool unit = false;
            for (uint32_t u = 0; u < 16; ++u) unit |= w + 8 > sv::kl(u) && w < sv::kl(u) + sv::KUNIT;
            units += unit;
            if (unit || (w + 8 > sv::KO && w < sv::KEND) || (w + 8 > sv::KSUM2 && w < sv::KSUM2 + sv::T32)) covered.push_back(a);
        }
    printf("flags of %u tiles, %zu under other data, %u of them under window units\n", 2 * NU, covered.size(), units);
    if (covered.empty()) return printf("nothing lies over them any more: the map has changed, look at this test again\n"), 2;
    // batches up to 2^20: four times the longest row's steps
    uint32_t wrong = 0, first = 0, last = 0, tried = 0, missed = 0;
    const uint32_t seconds[] = {0, 0x3F80, 0x80008000, 0xFF7FFF7F, 0x7F7F7F7F, 0x7F7F0000, 0xFF7F, 0xBF803F80};
    for (uint32_t tag = tag_of(1, 0); tag < tag_of(1u << 20, 0); ++tag) {
        const uint32_t a = covered[tag % covered.size()];
        if (finite(tag & 0xFFFF) && finite(tag >> 16)) {
            bool hit = false;
            uint32_t x = tag * 2654435761u;
            for (uint32_t k = 0; k < 16; ++k) {
                uint32_t w1 = k < 8 ? seconds[k] : (x = x * 1664525u + 1013904223u);
                if (!finite(w1 & 0xFFFF)) w1 ^= 0x0080;
                if (!finite(w1 >> 16)) w1 ^= 0x00800000;
                W(a + 2048)[0] = tag, W(a + 2048)[1] = w1;
                hit |= ends(a, tag);
                ++tried;
            }
            if (hit) wrong++, first = first ? first : tag, last = tag;
        }
        sign_tile(a, tag);
        missed += !ends(a, tag) || ends(a, tag + 1) || ends(a, tag + 4);
    }
    // the second word alone: every pair of finite values, behind the smallest tag that data can be
    uint32_t pairs = 0;
    const uint32_t a = covered[0];
    W(a + 2048)[0] = 128;
    for (uint32_t hi = 0; hi < 65536; ++hi)
        for (uint32_t lo = 0; finite(hi) && lo < 65536; lo += 1 + (hi & 63)) {
            if (!finite(lo)) continue;
            W(a + 2048)[1] = hi << 16 | lo;
            pairs += ends(a, 128);
        }
    printf("%u looks at data: %u tags taken for a tile that is not there (%u .. %u), %u second words; signed tiles not seen, or seen as another's: %u\n", tried, wrong, first, last, pairs, missed);
    return wrong || pairs || missed;
}
"""


def function(text, name):
    """the source of `inline void name(..) {..}`"""
    i = re.search(rf"inline void {name}\(", text).start()
    return text[i : text.index("\n}\n", i) + 3]


def run(d, only_tag):
    read = lambda f: open(f"{KERNELS}/{f}").read()
    c, dm, m = read("s_d_c.hpp"), read("s_d_dm.h"), read("s_d_map.h")
    # all waits for, and all signatures of, such tiles go through the two functions
    assert not re.search(r"wait_\w+\([^;]*\+ 2048", c.replace(function(c, "wait_tile"), "")) and len(re.findall(r"wait_tile\([pl], tag\)", c)) == 2
    assert not re.search(r"\+ 2048\) = ", dm) and len(re.findall(r"[^d] sign_tile\(", dm)) == 2
    if only_tag:
        old = "return w0 == tag && w1 == MARK;"
        assert m.count(old) == 1
        m = m.replace(old, "return w0 == tag;")
    k = f"{d}/{'tag' if only_tag else 'both'}"
    os.makedirs(k)
    open(f"{k}/s_d_map.h", "w").write(m)
    open(f"{k}/t.cpp", "w").write(MAIN.replace("@FUNCTIONS@", function(c, "wait_tile") + function(dm, "sign_tile")))
    subprocess.check_call(["g++", "-std=c++20", "-O2", "-w", f"-I{k}", f"-I{KERNELS}", f"-I{ROOT}", f"{k}/t.cpp", "-o", f"{k}/t"])
    p = subprocess.run([f"{k}/t"], text=True, capture_output=True, timeout=120)
    return p.returncode, p.stdout.strip()


def main():
    ok = True
    with tempfile.TemporaryDirectory() as d:
        for only_tag in (False, True):
            code, out = run(d, only_tag)
            good = code == only_tag  # 1: reported
            ok &= good
            print(f"=== {'control, the tag alone (must be reported)' if only_tag else 'tag and mark'}: {'as expected' if good else 'WRONG'}\n{out}", flush=True)
    print("RES", "PASS" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    raise SystemExit(main())
