// Prefill, sparse attention, stage 2: for every token the 511 best earlier groups over all chips. Two programs with a shuffle between:
//  a (p_d2_*): index queries, scores of this chip's groups, the best 511 of them per token with their scores
//  b (p_d2_m): the cut over all chips; per token the chip's chosen groups (local numbers g / 4, ascending) to DRAM
// TEAM cores serve a tile row of 32 tokens: member j makes the queries of heads h % TEAM == j and the scores of tiles of 32 groups
// s % TEAM == j; then every member selects for PERQ whole tokens. Scores are compared as decode does: the bits of score + 96, equal
// ones by the lower group. Only groups in front of a token's own one take part; up to 511 of them all are taken.
// Scores arrive in portions of PORT tiles; a selecting core keeps the best 511 so far and then lets the team send the next portion,
// so L1 does not grow with the context. A program serves the R tile rows of the chunk from row A_ROW0 on.
#pragma once
#include <cstdint>
constexpr uint32_t R = PD_R, TEAM = 110 / R, PERQ = (32 + TEAM - 1) / TEAM, PRIOR = 511;
constexpr uint32_t T8 = 1088, T16 = 2048, T32 = 4096, KEYPAGE = 2176, PTPAGE = 8192, QPAGE = 32 * T16, KRPAGE = 2 * T32, WPAGE = 16 * T8, HEADW = 8;
constexpr uint32_t PI = PD_PI, PORT = PI * TEAM, SCR = PD_SCR;  // a member's tiles in a portion, a portion's, the score tiles kept until sent
constexpr uint32_t XS = 3136, XY = 16, XG = 16 + 2048, LISTPAGE = 1088, KSLOTS = 6;  // exchange: count, 512 scores, 512 local groups
enum : uint32_t { CHUNK = 0x80, C_IQ = 0x100, C_SC = 0x110, C_CHUNK = 0x120, C_CR = 0x130, STAMP_A = 0x140, STAMP_B = 0x180, STAMP_C = 0x1C0, XYS = 0x200, CTL = 0x1000 };
enum : uint32_t { A_B, A_QA, A_HW, A_WQ, A_ROPE, A_ONES, A_KEY, A_PT, A_SEL, A_CHUNK, A_ROW0 };
enum : uint32_t { F8 = 0, F16 = 1, F32S = 2, F32D = 3, O16 = 4, O32 = 5, O8 = 6, H_IN = 7, H_W = 8, H_IQ = 9, H_GO = 10, H_L1 = 11, H_KEY = 12, H_SC = 13 };
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
// the chunk page (start, end, slot, -) is read by NCRISC; the others wait for it
inline uint32_t chunk(uint32_t b, uint32_t i) { return W32(b + CHUNK)[i]; }
constexpr uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
struct Me {
    uint32_t r, j, start, end, chip;
    Me(uint32_t core, uint32_t c, uint32_t s, uint32_t e, uint32_t row0) : r(core / TEAM), j(core % TEAM), start(s + row0 * 32), end(e), chip(c) {}
    bool on() const { return r < R && start + r * 32 < end; }
    uint32_t own(uint32_t q) const { return (start + r * 32 + q) / 4; }                         // group of token q of the row
    uint32_t mine(uint32_t own) const { return (own + 3 - chip) >> 2; }                         // this chip's groups in front of it
    bool scored() const { return own(31) > PRIOR; }
    uint32_t tiles() const { return scored() ? (mine(own(31)) + 31) >> 5 : 0; }                 // score tiles of the row
    uint32_t my_tiles() const { const uint32_t t = tiles(); return t > j ? (t - j + TEAM - 1) / TEAM : 0; }
    uint32_t heads() const { return !scored() || j >= 16 ? 0 : (16 - j + TEAM - 1) / TEAM; }
    uint32_t q0() const { return umin(j * PERQ, 32); }
    uint32_t q1() const { return umin(j * PERQ + PERQ, 32); }
};
#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
inline uint64_t page(uint32_t addr, uint32_t size, uint32_t i, uint32_t off = 0) { return get_noc_addr_from_bank_id<true>(i & 7, addr + (i >> 3) * size + off); }
inline uint64_t at(uint32_t core, uint32_t a) { const uint32_t c = W32(carg(A_B) + XYS)[core]; return get_noc_addr(c & 0xffff, c >> 16, a); }
inline void push(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void pop(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
// ---- begin: plain code, also compiled on the host
// the k-th largest of a[0..n), a is reordered
inline uint32_t kth(uint32_t* a, uint32_t n, uint32_t k) {
    uint32_t lo = 0, hi = n - 1;
    --k;
    while (lo < hi) {
        const uint32_t x = a[(lo + hi) >> 1];
        uint32_t i = lo, j = hi;
        while (true) {
            while (a[i] > x) ++i;
            while (a[j] < x) --j;
            if (i >= j) break;
            const uint32_t t = a[i];
            a[i++] = a[j];
            a[j--] = t;
        }
        if (i == j && a[i] == x) {
            if (k == i) return x;
            if (k < i) hi = i - 1; else lo = i + 1;
        } else if (k <= j) {
            hi = j;
        } else {
            lo = j + 1;
        }
    }
    return a[lo];
}
// the best PRIOR of (xy, xg)[0..m), in ascending groups, and of n further scores y of the groups g0, g0 + 1, ..; equal ones by the lower
// group. Returns the new m; floor: a score that newcomers must exceed. a, ty, tg: room for PRIOR + n
inline uint32_t keep_best(const uint32_t* y, uint32_t g0, uint32_t n, uint32_t* xy, uint16_t* xg, uint32_t m, uint32_t& floor, uint32_t* a, uint32_t* ty, uint16_t* tg) {
    const bool full = m == PRIOR;  // those that are in have lower groups, so only a higher score gets in
    uint32_t t = m;
    for (uint32_t g = 0; g < n; ++g) {
        const uint32_t v = y[g];
        if (full && v <= floor) continue;
        ty[t] = v, tg[t++] = g0 + g;
    }
    if (t <= PRIOR) {
        for (; m < t; ++m) xy[m] = ty[m], xg[m] = tg[m];
        return m;
    }
    if (t == m) return m;
    for (uint32_t c = 0; c < m; ++c) ty[c] = xy[c], tg[c] = xg[c];
    uint32_t above = 0;
    for (uint32_t c = 0; c < t; ++c) a[c] = ty[c];
    const uint32_t th = kth(a, t, PRIOR);
    for (uint32_t c = 0; c < t; ++c) above += ty[c] > th;
    m = 0;
    for (uint32_t c = 0, ties = PRIOR - above; c < t; ++c) {
        if (ty[c] < th) continue;
        if (ty[c] == th) {
            if (!ties) continue;
            --ties;
        }
        xy[m] = ty[c], xg[m++] = tg[c];
    }
    floor = th;
    return m;
}
// ---- end: plain code
#endif
