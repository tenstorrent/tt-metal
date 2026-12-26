// Prefill, sparse attention, stage 3. Two programs with a shuffle between them:
//  a: 96 head cores = 3 sets of 32 heads, set k takes the tile rows r % 3 == k. A set has 4 senders, which join the lists of a row's
//     32 tokens. Senders 1 to 3 put the chosen groups' latents into tiles of 32 tokens (8 groups) with a mask, in turns, and hand them to
//     sender 0, which multicasts them.
//     Per head: q = q_a W_q, qv = q[0:192] W_k; scores [qv | q rotated] [latent | k_rot]^T; exp(s / 16) times mask; sums over
//     the latents and of the exponentials; values = sums W_v. The exponentials are not normalised, so chips' sums just add up.
//     The senders share the joining: sender i % 4 joins row i and gives the result to the makers, into place i % 2 once row i - 2 is used.
//  b (p_d3_o*): the owner of a head adds the 4 chips' parts: sum / (exp(sink) + exponentials) times the gate -> o_proj's input
// A program serves the R tile rows of the chunk from row A_ROW0 on; PER: rows of the whole chunk per owner's column.
// A block: 16 latent tiles, 2 rotary, 1 mask, bf16. Blocks travel in halves of up to HALF (2 to 4); a set's ring holds two halves. The halves are
// counted over all rows of the set: half N lies in place N % 2, on the heads and on sender 0 before them, and may come when half N - 2 is used. A chip that
// has no group for a row sends one block of zeros, so that all counts stay the same.
#pragma once
#include <cstdint>
constexpr uint32_t R = PD_R, PER = PD_PER, SETS = 3, SENDERS = 4, MAKERS = 3, HALF = PD_HALF, BT = 19;
constexpr uint32_t T8 = 1088, T16 = 2048, T32 = 4096, BLOCK = BT * T16, QPAGE = 32 * T16, KRPAGE = 2 * T32, WPAGE = 16 * T8, WP = 30, LISTPAGE = 1088, PTPAGE = 8192, GROUP = 4608;
constexpr uint32_t PART = 9 * T16;  // 8 value tiles, 1 of row sums
enum : uint32_t { CHUNK = 0x80, CHUNK2 = 0xC0, C_W = 0x50C, C_CR = 0x510, F_ROW = 0x520 /* and 0x530 */, F_HALF = 0x540 /* and 0x550 */, F_SRC = 0x560 /* to 0x5A0 */, F_JOIN = 0x5A0 /* and 0x5B0 */, C_JOIN = 0x5C0, F_JSRC = 0x5D0,
                  STAMP_A = 0x140, STAMP_B = 0x180, STAMP_C = 0x1C0, XYS = 0x200, SINK = 0x500, CTL = 0x1000 };
enum : uint32_t { A_B, A_CHUNK, A_QA, A_ROPE, A_W, A_LAT, A_PT, A_SEL, A_GATE, A_SINK, A_OUT, A_ROW0 };
enum : uint32_t { F8 = 0, F16 = 1, F32S = 2, F32D = 3, O16 = 4, O32 = 5, O8 = 6, H_W = 7, H_Q = 8, H_HALF = 9, H_L1 = 10, H_G = 11, H_LIST = 13 };
enum : uint32_t { JOIN = S_JOINB, JM = 64, JG = 64 + S_JOINN * 4 };  // joined lists of a row: count, masks, groups
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
constexpr uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
struct Role {
    uint32_t x, y;
    explicit Role(uint32_t core) : x(core % 11), y(core / 11) {}
    // head cores: sets 0 and 1 are 8 x 4 boxes; set 2 is 8 x 2 below them (heads 0-15) and 2 x 8 at their right (16-31)
    bool head() const { return (x < 8) || (x < 10 && y < 8); }
    uint32_t set() const { return x < 8 && y < 8 ? y / 4 : 2; }
    uint32_t h() const { return x >= 8 ? 16 + y * 2 + x - 8 : (y & (y < 8 ? 3 : 1)) * 8 + x; }
    // senders: column 10 and the box (8, 8) - (9, 9); 12 of the 14 work
    uint32_t s() const { return x == 10 ? y : 10 + (y - 8) * 2 + x - 8; }
    bool sends() const { return !head() && s() < SETS * SENDERS; }
};
inline uint32_t sender_core(uint32_t set, uint32_t i) {
    const uint32_t s = set * SENDERS + i;
    return s < 10 ? s * 11 + 10 : (8 + (s - 10) / 2) * 11 + 8 + (s - 10) % 2;
}
inline uint32_t maker_core(uint32_t set, uint32_t N) { return sender_core(set, 1 + N % MAKERS); }  // of half N
inline uint32_t head_core(uint32_t set, uint32_t h) {
    if (set < 2) return (set * 4 + h / 8) * 11 + h % 8;
    return h < 16 ? (8 + h / 8) * 11 + h % 8 : (h - 16) / 2 * 11 + 8 + h % 2;
}
constexpr uint32_t rows_of(uint32_t set) { return R > set ? (R - set + SETS - 1) / SETS : 0; }
// the rows of the pass that a column of owners holds
struct Rows {
    uint32_t c0, lo, hi;
    Rows(uint32_t x, uint32_t row0) : c0(x * PER), lo(c0 > row0 ? c0 : row0), hi(umin(c0 + PER, row0 + R)) {}
};
// where the time goes, if P_CNT (4 KB, only the tests give it) is defined: every processor adds the cycles since its last call to one of
// its 30 words, so that the words of a processor add up to its time from word 30 (start) to word 31 (end)
#ifdef P_CNT
struct Clock {
    volatile uint32_t* to;
    uint32_t last;
    static uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
    Clock(uint32_t base, uint32_t risc) : to(W32(base + P_CNT + risc * 128)), last(now()) {
        for (uint32_t i = 0; i < 30; ++i) to[i] = 0;
        to[30] = last;
    }
    void operator()(uint32_t i) {
        const uint32_t t = now();
        to[i] += t - last;
        last = t;
    }
    void end(uint32_t i) { (*this)(i), to[31] = last; }
};
#else
struct Clock {
    Clock(uint32_t, uint32_t) {}
    void operator()(uint32_t) {}
    void end(uint32_t) {}
};
#endif
#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline void wait_ge(uint32_t a, uint32_t v) {
    do {
        invalidate_l1_cache();  // also when the count is there at once: what is read next must not come from old lines
    } while ((int32_t)(*W32(a) - v) < 0);
}
inline uint64_t page(uint32_t addr, uint32_t size, uint32_t i, uint32_t off = 0) { return get_noc_addr_from_bank_id<true>(i & 7, addr + (i >> 3) * size + off); }
inline uint64_t at(uint32_t core, uint32_t a) { const uint32_t c = W32(carg(A_B) + XYS)[core]; return get_noc_addr(c & 0xffff, c >> 16, a); }
inline void push(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void pop(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
#endif
