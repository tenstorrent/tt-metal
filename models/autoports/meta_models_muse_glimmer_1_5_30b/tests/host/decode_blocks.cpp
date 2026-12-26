// The KV blocks of the decode program's SDPA cores (tt/kernels/decode/common.hpp) with groups, over random positions: every block a row
// attends to is on one core, its unit reads it, no two page-table entries share a place, and with 32 rows no core reads more blocks than
// its share.
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
static int32_t pos_[96], words[8192];
#define SYNC reinterpret_cast<uintptr_t>(words)
#define POS reinterpret_cast<uintptr_t>(pos_)
#define NV ROWS
#define GROUPS 1
#define TAPS 0
#define HA 0
#define HB 0
#define PT_W 128
#define GLOBAL_LO 8
#define GLOBAL_HI 0
#define COMPILE_FOR_TRISC 0
#include "../../tt/kernels/decode/common.hpp"
int main() {
    std::mt19937 rng(0);
    int bad = 0;
    for (uint32_t trial = 0; trial < 4000; ++trial) {
        const uint32_t size = 1u << rng() % 5, most = trial % 4 == 0 ? 3000 : trial % 4 == 1 ? 9000 : trial % 4 == 2 ? 40000 : 1048000;
        for (uint32_t g = 0; g < NV; g += size) {
            const uint32_t live = rng() % 8 ? 1 + rng() % size : 0, at = rng() % most;
            for (uint32_t i = 0; i < size; ++i) {
                pos_[g + i] = i < live ? static_cast<int32_t>(at + i) : -1;
                pos_[2 * d::PLACES + g + i] = g;
            }
        }
        d::place();
        std::set<uint32_t> entries[64];
        for (uint32_t k = 0; k < 2; ++k) {
            uint32_t on[64] = {}, sum = 0, top = 0;
            for (uint32_t u = 0, e; u < NV; u = e) {
                e = d::unit_end(k, u);
                const d::Range s = d::span(k, u, e);
                for (uint32_t P = 0; P < 64; ++P) {
                    const uint32_t C = d::logical(P, k, u), n = d::n_blocks(s, C), j = d::first_block(s, C);
                    on[P] += n;
                    sum += n;
                    for (uint32_t i = 0; i < n && d::TWO; ++i) {
                        const uint32_t at = d::entry(k, u, j + 64 * i);
                        bad += at >= NV * (PT_W + 16) || !entries[P].insert(at).second;
                    }
                }
                for (uint32_t i = u; i < e; ++i) {
                    const d::Range r = d::range(k ? 3 : 0, d::position(i));
                    bad += r.lo < s.lo || r.hi > s.hi || d::position(i) / d::BLOCK != r.hi;
                    uint32_t found = 0;
                    for (uint32_t P = 0; P < 64; ++P) {
                        const uint32_t C = d::logical(P, k, i);
                        bad += C != d::logical(P, k, u);
                        found += d::n_blocks(r, C);
                        bad += k == 0 && d::n_blocks(s, C) > 1;
                    }
                    bad += found != r.hi - r.lo + 1;
                }
            }
            for (uint32_t c : on) {
                top = c > top ? c : top;
            }
            bad += d::TWO && top > (sum + 63) / 64;
        }
    }
    printf("%d rows: %d bad\n", ROWS, bad);
    return bad != 0;
}
