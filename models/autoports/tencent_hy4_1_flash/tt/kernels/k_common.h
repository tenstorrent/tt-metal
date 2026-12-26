// K cores (sliding-window attention on the latent KV): constants and the L1 map shared by k_a, k_b, k_compute and the test.
//
// 16 K cores. Bucket 1: every core serves the one user, core c holds window unit c (32 positions) for the scores and latent
// columns 32c..32c+31 of the whole window for the output. Bucket 16: core c serves user c alone and holds its whole window.
// A window unit is 32 positions x 640 values as 20 bf16 tiles: 16 latent, 2 krot high, 2 krot low (krot = high + low).
// The user's DRAM ring is 32 such units (1024 positions), one 40960 B page each; position p is at window slot p % 512, so
// the window in L1 is always 16 full units and only the unit of p is merged from two ring pages.
#pragma once
#include <cstdint>
#include "k_map.h"
using namespace kmap;

constexpr uint32_t B = get_compile_time_arg_val(0);       // users in the bucket: 1 or 16
constexpr uint32_t ROT_LO = get_compile_time_arg_val(1);  // 1: use the low halves of krot and q_rot
constexpr uint32_t NSEQ = get_compile_time_arg_val(2);    // layers to run
constexpr uint32_t CB_IN0 = get_compile_time_arg_val(3), CB_IN1 = get_compile_time_arg_val(4), CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t SIG_A = get_compile_time_arg_val(6), SIG_B = get_compile_time_arg_val(7);
constexpr bool SPREAD = B == 1;
constexpr uint32_t UNITS = SPREAD ? 1 : 16;         // window units per core
constexpr uint32_t OUT_TILES = SPREAD ? 1 : 16;     // output tile columns per core
constexpr uint32_t CT = SPREAD ? 1 : 4;             // of them per DEST block
constexpr uint32_t UNIT = 40960, LT = 2048;

// offsets in the K block of L1 (64 B aligned base, the same on all K cores)
constexpr uint32_t OFF_P = OFF_Q + NQ * SLOT, OFF_SUM = OFF_P + K * SLOT, OFF_T = OFF_SUM + K * 1024;
constexpr uint32_t OFF_O = OFF_T + 2048, OFF_D = OFF_O + 16 * 1024, OFF_L = OFF_D + (SPREAD ? 16 * LT : 0);
static_assert(OFF_L % 64 == 0 && OFF_D % 64 == 0);

// common runtime args
constexpr uint32_t A_BASE = 0, A_TABLE = 1, A_RING = 2, A_CNT_O = 3, A_RES = 4, A_KXY = 5, A_WXY = A_KXY + K;
// layer table entry (words): first ring page of the layer, L1 address of the token rows, W-side address of o, L1 address of the
// heads' exp(sink) (16 bf16 high, 16 bf16 low), then
// (slot, position) per row
constexpr uint32_t ENTRY = 4 + 2 * B;

// One layer's work. Standalone (test_k_attention): from the test's table. In the resident decode program (DEC_K, one user):
// every SWA item, with the position and the ring slot of the step header.
struct Layer {
    uint32_t seq;    // number of the layer, from 1, never reset: what the counters and trailers are compared with
    uint32_t first;  // first page of the row's ring
    uint32_t kv, dst, sink;
    int32_t pos;
    volatile uint32_t* st;
};
constexpr uint32_t WHO_B = 0, WHO_A = 1, WHO_C = 2;  // the RISC, as dec::Who
inline volatile uint32_t* word(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
#ifdef DEC_K
#include "dec.hpp"
constexpr uint32_t A_DEC = A_WXY + 2 * H;  // base of the decode program's L1 block, items to run, items in its table, ring slots
#endif
// in every wait: true once it has lasted DEC_BAIL cycles (tests); notes counter address, wanted value and what is there
struct Patience {
#ifdef DEC_BAIL
    uint32_t t0 = *word(RISCV_DEBUG_REG_WALL_CLOCK_L);
    inline bool over(uint32_t who, uint32_t a, uint32_t want) {
        volatile uint32_t* k = word(get_common_arg_val<uint32_t>(A_DEC) + dec::STUCK + 16 * who);
        if (*word(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0 <= DEC_BAIL && !k[0]) return false;
        if (k[0] == 0) {
            k[1] = want;
            k[2] = *word(a);
            k[0] = a;
        }
        return true;
    }
#else
    inline bool over(uint32_t, uint32_t, uint32_t) { return false; }
#endif
};
template <class Inv, class F>
inline void for_layers(uint32_t who, uint32_t user, Inv invalidate, F f) {
#ifdef DEC_K
    static_assert(B == 1);
    const uint32_t D = get_common_arg_val<uint32_t>(A_DEC), items = get_common_arg_val<uint32_t>(A_DEC + 1), ntab = get_common_arg_val<uint32_t>(A_DEC + 2);
    const uint32_t rings = get_common_arg_val<uint32_t>(A_DEC + 3);
    invalidate();
    volatile uint32_t *state = word(D + dec::STATE + 32 * who), *h = word(D + dec::HDR);
    auto tab = [&](uint32_t i) { return word(D + dec::TABLE + i * 32); };
    const uint32_t item0 = state[7];
    uint32_t seq = state[0], i = item0 % ntab, swa = 0;
    for (uint32_t j = 0; j < i; ++j) swa += tab(j)[dec::T_KIND] == dec::SWA;
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (i == 0 || it == item0) {  // the header of this step comes with, or before, the input of the step's first item
            const uint32_t a = D + dec::S_X, v = it - i + 1;
            Patience p;
            do {
                invalidate();
            } while ((int32_t)(*word(a) - v) < 0 && !p.over(who, a, v));
            invalidate();
        }
        if (tab(i)[dec::T_KIND] == dec::SWA) {
            f(Layer{++seq, (swa * rings + h[dec::H_SLOT]) * 32, D + dec::KTOK, D + dec::OL, D + dec::KSINK + tab(i)[dec::T_SUB] * 64, (int32_t)h[dec::H_POS],
                    word(D + dec::STAMPS + (it & 3) * 64)});
            ++swa;
        }
        if (++i == ntab) i = swa = 0;
    }
#if !defined(TRISC_UNPACK) && !defined(TRISC_MATH)  // of the three compute threads, the last one
    state[0] = seq;
    state[7] = item0 + items;
#endif
#else
    for (uint32_t s = 0; s < NSEQ; ++s) {
        volatile uint32_t* e = word(get_common_arg_val<uint32_t>(A_TABLE) + s * ENTRY * 4);
        f(Layer{s + 1, e[0] + e[4 + 2 * user] * 32, e[1], e[2], e[3], (int32_t)e[5 + 2 * user], word(get_common_arg_val<uint32_t>(A_RES) + s * 64)});
    }
#endif
}
