// Where the drafter's SDPA cores hold the context blocks (tt/kernels/draft/common.hpp), over every context a group can have: a core never
// has more blocks of a layer than its buffers hold, and what is written for a block goes to the core that reads it. The bound is for all
// combinations of the groups' contexts at once: a group counts for a core if any of its contexts puts a block there.
#include <cstdint>
#include <cstdio>
#include <initializer_list>
static int32_t words[8192];
#define SYNC reinterpret_cast<uintptr_t>(words)
#define PT_W 128
#define LAYERS 5
#define HALVES 3
#define STAGE_A 1
#define STAGE_B 1
#define HEAD 1
#define CHIP 0
#define MARKED 0
#define COMPILE_FOR_TRISC 0
#include "../../tt/kernels/draft/common.hpp"
int main() {
    int bad = 0;
    int32_t* in = words + d::INPUTS / 4;
    for (uint32_t size = d::T; size >= d::T / d::GROUPS; size /= 2) {
        for (uint32_t r = 0; r < ROWS; ++r) {
            in[3 * d::PLACES + r] = r / size * size;
            in[d::PLACES + r] = -1;
        }
        d::look();
        const uint32_t cap = d::crowded[0] ? d::MAXB : 4, all = cap * d::PIECES;
        uint32_t on[d::PIECES][d::NS] = {}, most = 0;  // groups of a piece that can have a block on the core
        for (uint32_t g = 0; g < ROWS; g += size) {
            uint64_t can = 0;
            for (uint32_t from0 : {0u, 100u, 1000u, 2500u, 5000u}) {  // the first position with context (starts)
                in[4 * d::PLACES + g] = from0;
                for (int32_t a = 1; a < static_cast<int32_t>(d::NS * d::BLOCK * 2 + 2500); ++a) {
                    in[d::PLACES + g] = a;
                    const d::Ctx c = d::context(g);
                    uint32_t found = 0;
                    for (uint32_t i = 0; i < d::NS; ++i) {
                        const int32_t j = d::block_on(c, g, i);
                        if (j >= 0) {
                            can |= 1ull << i;
                            ++found;
                            bad += d::sdpa_of(c, g, j) != i || static_cast<uint32_t>(j) < c.lo || static_cast<uint32_t>(j) >= c.lo + c.n;
                        }
                    }
                    bad += found != c.n || (c.n && (c.from / d::BLOCK != c.lo || (c.to - 1) / d::BLOCK != c.lo + c.n - 1));
                }
            }
            in[d::PLACES + g] = -1;
            for (uint32_t i = 0; i < d::NS; ++i) {
                on[g / d::T][i] += can >> i & 1;
            }
        }
        for (uint32_t i = 0; i < d::PIECES * d::NS; ++i) {
            most = on[0][i] > most ? on[0][i] : most;
        }
        bad += most > cap;
        const uint32_t deep = d::TWO || d::crowded[0] ? d::DEEP : 5;
        for (uint32_t l = 0; l < 5; ++l) {  // no two blocks of layers held together share a place
            for (uint32_t b = 0; b < all; ++b) {
                bad += d::slot(l, b) >= d::KV_SLOTS;
                for (uint32_t k = l + 1; k < 5 && k < l + deep; ++k) {
                    for (uint32_t e = 0; e < all; ++e) {
                        bad += d::slot(l, b) == d::slot(k, e);
                    }
                }
            }
        }
        printf("%u rows, groups of %u: at most %u blocks of a layer and piece on a core, room for %u\n", ROWS, size, most, cap);
    }
    printf("%d faults\n", bad);
    return bad != 0;
}
