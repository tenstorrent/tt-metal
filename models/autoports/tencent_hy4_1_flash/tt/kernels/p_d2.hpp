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
constexpr uint32_t XS = 3136, XY = 16, XG = 16 + 2048, LISTPAGE = 1088, KSLOTS = 6, SORT = PD_SORT;  // exchange: count, bound (below()), 512 scores, 512 local groups
enum : uint32_t { CHUNK = 0x80, C_IQ = 0x100, C_SC = 0x110, C_CHUNK = 0x120, C_CR = 0x130, STAMP_A = 0x140, STAMP_B = 0x180, STAMP_C = 0x1C0, XYS = 0x200, CTL = 0x1000 };
enum : uint32_t { A_B, A_QA, A_HW, A_WQ, A_ROPE, A_KEY, A_PT, A_SEL, A_CHUNK, A_ROW0 };
enum : uint32_t { F8 = 0, F16 = 1, F32S = 2, F32D = 3, O16 = 4, O32 = 5, O8 = 6, H_IN = 7, H_W = 8, H_IQ = 9, H_GO = 10, H_L1 = 11, H_KEY = 12, H_SC = 13 };
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
// where the time goes, if P_CNT (4 KB, only the tests give it) is defined: every processor adds the cycles since its last call to one of
// its words 0 .. 19 and counts in words 20 .. 29; word 30: start, 31: end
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
    void count(uint32_t i, uint32_t n) { to[i] += n; }
    void end(uint32_t i) { (*this)(i), to[31] = last; }
};
#else
struct Clock {
    Clock(uint32_t, uint32_t) {}
    void operator()(uint32_t) {}
    void count(uint32_t, uint32_t) {}
    void end(uint32_t) {}
};
#endif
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
    do {
        invalidate_l1_cache();  // also when the count is there at once: what is read next must not come from old lines
    } while ((int32_t)(*W32(a) - v) < 0);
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
// the k-th largest of the scores in several lists: counts per interval of the bits first (scores + 96 lie in 64 .. 128; what does not
// falls into the first or last interval), then a choice within the one interval that holds it. above: how many are larger, equal: how many
// are the same. a: room for all, may be the only list itself
struct List {
    const uint32_t* y;
    uint32_t n;
};
constexpr uint32_t LO = 0x42800000, BINS = 512, SH = 14;
inline uint32_t bin(uint32_t v) { return v < LO ? 0 : v - LO < (BINS << SH) ? (v - LO) >> SH : BINS - 1; }
inline uint32_t cut(const List* l, uint32_t lists, uint32_t k, uint32_t* a, uint32_t& above, uint32_t& equal) {
    uint16_t h[BINS] = {};
    for (uint32_t c = 0; c < lists; ++c)
        for (const uint32_t *p = l[c].y, *e = p + l[c].n; p < e; ++p) ++h[bin(*p)];
    uint32_t b = BINS - 1, over = 0, m = 0;
    while (over + h[b] < k) over += h[b--];
    for (uint32_t c = 0; c < lists; ++c)
        for (const uint32_t *p = l[c].y, *e = p + l[c].n; p < e; ++p)
            if (bin(*p) == b) a[m++] = *p;
    const uint32_t th = kth(a, m, k - over);
    uint32_t same = 0;
    for (uint32_t i = 0; i < m; ++i) over += a[i] > th, same += a[i] == th;
    above = over, equal = same;
    return th;
}
// not more than the k-th largest of y[0..n): the lower edge of its interval; 0 if there are fewer, or if it lies in the first one
inline uint32_t below(const uint32_t* y, uint32_t n, uint32_t k) {
    if (n < k) return 0;
    uint16_t h[BINS] = {};
    for (const uint32_t *p = y, *e = p + n; p < e; ++p) ++h[bin(*p)];
    uint32_t b = BINS - 1;
    for (uint32_t over = h[b]; over < k;) over += h[--b];
    return b ? LO + (b << SH) : 0;
}
// chip `me`'s part of the PRIOR best of four chips' lists (scores all[c], local groups g[c], ascending; together at least PRIOR), equal
// scores by the lower group 4 * local + chip -> l, ascending; returns how many. low: a score that the last one of the best reaches; what is
// smaller is only looked at once. If every chip has PER_CHIP scores >= low, there are 4 * PER_CHIP > PRIOR of them. a: room for all
constexpr uint32_t PER_CHIP = 128;
template <class G, class O>
inline uint32_t choose(const List* all, const G* g, uint32_t low, uint32_t me, uint32_t* a, O l) {
    uint32_t t = 0, above = 0, equal = 0, last = ~0u, n = 0;
    for (uint32_t c = 0; c < 4; ++c)
        for (const uint32_t *p = all[c].y, *e = p + all[c].n; p < e; ++p) {
            const uint32_t v = *p;
            if (v >= low) a[t++] = v;
        }
    const List best = {a, t};
    const uint32_t th = cut(&best, 1, PRIOR, a, above, equal);
    if (above + equal > PRIOR) {  // not all of the equal ones: the lowest groups. The lists ascend, so a merge finds the last one taken
        uint32_t pos[4] = {0, 0, 0, 0};
        for (uint32_t left = PRIOR - above; left; --left) {
            uint32_t lowest = ~0u, bc = 0;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t *y = all[c].y, m = all[c].n;
                while (pos[c] < m && y[pos[c]] != th) ++pos[c];
                if (pos[c] == m) continue;
                const uint32_t x = g[c][pos[c]] * 4 + c;
                if (x < lowest) lowest = x, bc = c;
            }
            ++pos[bc];
            last = lowest;
        }
    }
    const uint32_t m = all[me].n, *y = all[me].y;
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t v = y[i];
        if (v < th) continue;
        const uint32_t x = g[me][i];
        if (v > th || x * 4 + me <= last) l[n++] = x;
    }
    return n;
}
// the best PRIOR of (xy, xg)[0..m), in ascending groups, and of n further scores y of the groups g0, g0 + 1, ..; equal ones by the lower
// group. Returns the new m; floor: a score that newcomers must exceed. a, ty, tg: room for PRIOR + n
template <class C>
inline uint32_t keep_best(C& clock, const uint32_t* y, uint32_t g0, uint32_t n, uint32_t* xy, uint16_t* xg, uint32_t m, uint32_t& floor, uint32_t* a, uint32_t* ty, uint16_t* tg) {
    const bool full = m == PRIOR;  // those that are in have lower groups, so only a higher score gets in
    uint32_t t = m, g = 0;
    if (full) {
        auto mx = [](uint32_t u, uint32_t v) { return u > v ? u : v; };
        const uint32_t fl = floor;
        for (; g + 8 <= n; g += 8) {
            const uint32_t* p = y + g;
            if (mx(mx(mx(p[0], p[1]), mx(p[2], p[3])), mx(mx(p[4], p[5]), mx(p[6], p[7]))) <= fl) continue;
            for (uint32_t i = 0; i < 8; ++i)
                if (p[i] > fl) ty[t] = p[i], tg[t++] = g0 + g + i;
        }
    }
    for (; g < n; ++g) {
        if (full && y[g] <= floor) continue;
        ty[t] = y[g], tg[t++] = g0 + g;
    }
    clock(6), clock.count(20, n), clock.count(23, t - m);
    if (t <= PRIOR) {
        for (; m < t; ++m) xy[m] = ty[m], xg[m] = tg[m];
        clock(7);
        return m;
    }
    if (t == m) return m;
    for (uint32_t c = 0; c < m; ++c) ty[c] = xy[c], tg[c] = xg[c];
    uint32_t above = 0, equal = 0;
    const List all = {ty, t};
    const uint32_t th = cut(&all, 1, PRIOR, a, above, equal);
    m = 0;
    for (uint32_t c = 0, ties = PRIOR - above; c < t; ++c) {
        if (ty[c] < th) continue;
        if (ty[c] == th) {
            if (!ties) continue;
            --ties;
        }
        xy[m] = ty[c], xg[m++] = tg[c];
    }
    clock(7), clock.count(21, t), clock.count(22, 1);
    floor = th;
    return m;
}
// ---- end: plain code
// A selecting core's queries, shared by its two data movement processors: BRISC (0) takes the first half
struct Half {
    uint32_t k0, k1, scratch;
    Half(const Me& me, uint32_t which) {
        // tokens behind the end of the chunk are left out: nobody reads their lists, and their equal scores would take longest
        const uint32_t q1 = umin(me.q1(), me.end - (me.start + me.r * 32)), n = me.q0() < q1 ? q1 - me.q0() : 0, h = (n + 1) / 2;
        k0 = which ? h : 0, k1 = which ? n : h, scratch = P_SORT + which * SORT;
    }
};
// the best 511 so far of this processor's queries
struct Best {
    const Me& me;
    const uint32_t B, mine;
    const Half h;
    Clock& clock;
    uint32_t count[PERQ] = {}, floor[PERQ] = {};
    Best(const Me& m, uint32_t b, uint32_t which, Clock& t) : me(m), B(b), mine(b + P_EX + m.chip * PERQ * XS), h(m, which), clock(t) {}
    // portion p is here (scores of the tiles up to stop); the team hears of it when it is taken
    void take(uint32_t p, uint32_t stop) {
        wait_ge(B + C_SC, stop);
        clock(5);  // waiting for the portion's scores
        invalidate_l1_cache();
        uint32_t* a = reinterpret_cast<uint32_t*>(B + h.scratch);  // scores, reordered
        uint32_t* ty = a + PRIOR + PORT * 32;                      // scores and groups of the candidates, ascending groups
        uint16_t* tg = reinterpret_cast<uint16_t*>(ty + PRIOR + PORT * 32);
        const uint32_t g0 = p * PORT * 32;
        for (uint32_t k = h.k0; k < h.k1; ++k) {
            const uint32_t x = mine + k * XS, lim = umin(me.mine(me.own(me.q0() + k)), stop * 32);
            if (lim > g0) count[k] = keep_best(clock, reinterpret_cast<const uint32_t*>(B + P_SCIN + k * PORT * 128), g0, lim - g0, reinterpret_cast<uint32_t*>(x + XY), reinterpret_cast<uint16_t*>(x + XG), count[k], floor[k], a, ty, tg);
        }
        for (uint32_t j = 0; j < TEAM; ++j) noc_semaphore_inc(at(me.r * TEAM + j, B + C_CR), 1);
        clock(8);
    }
    void finish() {
        for (uint32_t k = h.k0; k < h.k1; ++k) {
            W32(mine + k * XS)[1] = below(reinterpret_cast<const uint32_t*>(mine + k * XS + XY), count[k], PER_CHIP);
            W32(mine + k * XS)[0] = count[k];
            (void)W32(mine + k * XS)[0];
        }
    }
};
#endif
