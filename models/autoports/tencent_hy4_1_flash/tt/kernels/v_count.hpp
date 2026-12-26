// K core, for both data-movement RISCs: histograms and notes of the scores, lists of what is above the cut. A user on few enough cores is
// shared: its even batches (counted from its first one) to B, the odd ones to A. A user's list has first the groups of its even batches,
// then those of the odd ones, so it does not depend on this
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
// in the RISC's own memory
alignas(4) static uint16_t hist[512];
static uint32_t pick[NPICK + 64];  // notes, user after user: 2 x bucket << 16 | batch * 64 + word
struct Cut { uint32_t lo, hi, sh, fin, tie, v; };
// one user's batches on this core. Word w of a batch: block 2 (w & 1) + (w >> 5), key (w & 14) + (w >> 4 & 1)
struct Mine {
    uint32_t u, b0, nb, pt, n, rel, two, scores, to;  // n: groups of the user on this chip; two: shared; to: its core
    inline uint32_t odd(uint32_t i) const { return (b0 + i) & 1; }
    inline uint32_t local(uint32_t w) const { return ((b0 * 4 + (w >> 6) * 4 + ((w & 1) << 1) + (w >> 5 & 1)) << 4) + (w & 14) + (w >> 4 & 1); }  // w: batch * 64 + word
};
inline Mine mine(uint32_t B, uint32_t s, uint32_t before) {
    volatile tt_l1_ptr uint32_t* g = W(B + SEG + s * 32);
    return Mine{g[S_U], g[S_B0], g[S_NB], g[S_PT], g[S_N], g[S_REL], g[S_TWO], B + SCORES + before * 256, arg(A_UXY + g[S_U])};
}
// a batch's scores from lim on as entries (score, batch * 64 + word << 19 | group in the pool) at `to`: their number
V_ONCE uint32_t entries(const Mine& m, uint32_t i, uint32_t lim, uint32_t to) {
    volatile tt_l1_ptr uint32_t *const y = W(m.scores + i * 256), *const o0 = W(to), *o = o0;
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt) + i * 4;
    for (uint32_t w = 0; w < 64; ++w) {
        const uint32_t v = y[w];
        if (v < lim || m.local(i * 64 + w) >= m.n) continue;
        o[0] = v, o[1] = (i * 64 + w) << 19 | (pt[((w & 1) << 1) + (w >> 5)] * 16 + (w & 14) + (w >> 4 & 1));
        o += 2;
    }
    return (o - o0) >> 1;
}
// While a user's scores come in, those from a rising threshold on are noted: the lowest bucket with at least
// `want` scores from there on (a chip's share of the 511 best is 128 or so). After the cut only the noted ones are looked at, and if it lies
// lower, or there was no room, all scores
constexpr uint32_t WANT = 170, WANT2 = 100;  // WANT2: of half the batches
struct Short {
    uint32_t from, n, late, want;       // pick[from .. from + n - 1]; late: there are notes
    uint32_t lim = 0, above = 0;        // that bucket; scores from there on
    inline void raise() {
        uint32_t b = lim, a = above;
        for (; b < BINS - 1; ++b) {
            const uint32_t h = hist[b];
            if (a < want + h) break;
            a -= h;
        }
        lim = b, above = a;
    }
    V_ONCE void compact() {
        uint32_t *o = pick + from, *const e = o + n;
        for (uint32_t *p = o, l = lim << 17; p < e; ++p) {
            const uint32_t x = *p;
            if (x >= l) *o++ = x;
        }
        n = o - pick - from;
    }
};
V_ONCE uint32_t* count_batch(uint32_t i, uint32_t a, uint32_t lim, uint32_t* o) {  // bucket tile at a; lim: OFFB + 2 x threshold, or above all for no notes
    volatile tt_l1_ptr uint32_t *p = W(a), *const e = p + 64;
    const uint32_t base = reinterpret_cast<uint32_t>(hist) - OFFB;
    auto up = [&](uint32_t x, uint32_t w) __attribute__((always_inline)) {
        ++*reinterpret_cast<uint16_t*>(base + x);
        if (x >= lim) *o++ = x << 16 | w;
    };
    for (uint32_t w = i * 64; p < e; p += 8, w += 8) {  // a load's result takes long
        const uint32_t x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3], x4 = p[4], x5 = p[5], x6 = p[6], x7 = p[7];
        up(x0, w), up(x1, w + 1), up(x2, w + 2), up(x3, w + 3), up(x4, w + 4), up(x5, w + 5), up(x6, w + 6), up(x7, w + 7);
    }
    return o;
}
inline void count(const Mine& m, uint32_t i, uint32_t a, Short& q) {
    if (q.late && q.from + q.n + 64 > NPICK) {
        q.compact();
        if (q.from + q.n + 64 > NPICK) q.late = q.n = 0;
    }
    uint32_t *const o0 = pick + q.from + q.n, *o = o0;
    if (((m.b0 + i) << 6) + 64 > m.n) {  // the user's last batch, not full
        volatile tt_l1_ptr uint32_t* p = W(a);
        for (uint32_t w = i * 64; w < i * 64 + 64; ++w) {
            if (m.local(w) >= m.n) continue;
            const uint32_t x = p[w & 63] - OFFB;
            ++hist[x >> 1];
            if (q.late && x >= q.lim * 2) *o++ = x << 16 | w;
        }
    } else {
        o = count_batch(i, a, q.late ? OFFB + q.lim * 2 : ~0u, o);
    }
    if (!q.late) return;
    q.n += o - o0;
    q.above += o - o0;
    q.raise();
}
V_ONCE inline void send_hist(const Mine& m, uint32_t from, uint32_t place, uint32_t t) {
    volatile tt_l1_ptr uint32_t* o = W(from);
    uint32_t* h = reinterpret_cast<uint32_t*>(hist);
    if (m.n >= 16384) {  // counts are added in 16 bits: 96 cores x 680 fit, and more than 511 is all the user core must know
        for (uint32_t i = 0; i < BINS; ++i) if (hist[i] > 680) hist[i] = 680;
    }
    noc_async_writes_flushed();
    for (uint32_t i = 0; i < 256; i += 8) {
        const uint32_t a = h[i], b = h[i + 1], c = h[i + 2], d = h[i + 3], e = h[i + 4], f = h[i + 5], g = h[i + 6], j = h[i + 7];
        o[i] = a, o[i + 1] = b, o[i + 2] = c, o[i + 3] = d, o[i + 4] = e, o[i + 5] = f, o[i + 6] = g, o[i + 7] = j;
    }
    o[255] = t;
    (void)o[255];
    noc_async_write_one_packet(from, at(m.to, arg(A_VU) + HIN + place * 1024), 1024);
    for (uint32_t i = 0; i < 256; i += 8) h[i] = 0, h[i + 1] = 0, h[i + 2] = 0, h[i + 3] = 0, h[i + 4] = 0, h[i + 5] = 0, h[i + 6] = 0, h[i + 7] = 0;
}
// from hi on: the group to o (with other bits above it, the user core takes them off); from lim on: score and the same word to k
struct Out { volatile tt_l1_ptr uint32_t* o; uint32_t* k; };
// From notes: lim and hi are borders of buckets, so only what is between them is looked up. mask: only words with these bits equal to val
V_ONCE Out split_notes(const Mine& m, const Short& q, uint32_t lim, uint32_t hi, uint32_t mask, uint32_t val, Out x) {
    volatile tt_l1_ptr uint32_t *o = x.o, *y = W(m.scores);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    uint32_t* k = x.k;
    auto edge = [](uint32_t y) { return (y - YLO) >> YSH << 17; };
    const uint32_t l = edge(lim), h = edge(hi);
    auto page = [&](uint32_t w) __attribute__((always_inline)) -> uint32_t { return pt[(w >> 4 & 0xFFC) + ((w & 1) << 1) + (w >> 5 & 1)]; };
    auto take = [&](uint32_t e, uint32_t p) __attribute__((always_inline)) {
        if (e < l || (e & mask) != val) return;
        const uint32_t w = e & 0xFFFF, G = w << 19 | (p * 16 + (w & 14) + (w >> 4 & 1));
        if (e >= h) *o++ = G; else k[0] = y[w], k[1] = G, k += 2;
    };
    for (const uint32_t *p = pick + q.from, *const e = p + q.n; p < e; p += 4) {
        const uint32_t e0 = p[0], e1 = p + 1 < e ? p[1] : 0, e2 = p + 2 < e ? p[2] : 0, e3 = p + 3 < e ? p[3] : 0;
        const uint32_t p0 = page(e0), p1 = page(e1), p2 = page(e2), p3 = page(e3);
        take(e0, p0);
        if (p + 1 < e) take(e1, p1);
        if (p + 2 < e) take(e2, p2);
        if (p + 3 < e) take(e3, p3);
    }
    return {o, k};
}
// a list as one packet to the end of its place: certain groups of even batches (ns & 0xFFFF), of odd ones (ns >> 16), candidates, header
V_ONCE inline void send_list(const Mine& m, uint32_t from, uint32_t place, uint32_t ns, const uint32_t* cand, Out x, uint32_t t) {
    const uint32_t na = (x.k - cand) / 2, len = (((ns & 0xFFFF) + (ns >> 16)) * 4 + na * 8 + 15) & ~15u;
    for (const uint32_t* p = cand; p < x.k; ++p) *x.o++ = *p;
    volatile tt_l1_ptr uint32_t* o = W(from + len);
    o[0] = ns, o[1] = na, o[2] = len, o[3] = t;
    (void)o[3];
    noc_async_write_one_packet(from, at(m.to, arg(A_VU) + SEL + (place + 1) * SELS - len - 16), len + 16);
}
// the list for a cut between different scores: of one half of a shared user (half 0, 1), or of all batches (half 2). notes: they can be used; else tmp: 512 B
V_ONCE inline void lists(const Mine& m, const Cut& c, const Short& q, bool notes, uint32_t half, uint32_t from, uint32_t tmp, uint32_t place, uint32_t t) {
    uint32_t cand[2 * CAP], ns = 0;
    const uint32_t chip = arg(A_CHIP), lim = c.lo;
    noc_async_writes_flushed();
    volatile tt_l1_ptr uint32_t* const o0 = W(from);
    Out x{o0, cand};
    for (uint32_t h = half & 1; h < (half ? 2 : 1); ++h) {
        if (notes) {
            x = split_notes(m, q, lim, c.hi, half == 2 ? 64 : 0, half == 2 ? m.odd(h) * 64 : 0, x);
        } else {
            for (uint32_t i = m.odd(h); i < m.nb; i += 2) {
                uint32_t a = tmp;
                for (uint32_t n = entries(m, i, lim, tmp); n; --n, a += 8) {
                    const uint32_t y = W(a)[0], G = W(a)[1];
                    if (y >= c.hi) *x.o++ = G; else x.k[0] = y, x.k[1] = G, x.k += 2;
                }
            }
        }
        ns = h ? ns | (uint32_t)(x.o - o0 - ns) << 16 : x.o - o0;
    }
    for (uint32_t* p = cand; p < x.k; p += 2) p[0] = (p[0] - lim) << 18 | (0x3FFFF - (m.local(p[1] >> 19) * 4 + chip));
    send_list(m, from, place, ns, cand, x, t);
}
// the first cut can be made with the notes
inline bool reaches(const Short& q, const Cut& c) { return q.late && c.lo >= YLO + (q.lim << YSH); }
inline bool cut_here(uint32_t B, uint32_t u, uint32_t t, Cut& c, [[maybe_unused]] uint32_t t0) {
    volatile tt_l1_ptr uint32_t* p = W(B + CUT + u * 32);
    invalidate_l1_cache();
    if (p[7] != t && !(V_GIVE_UP(t0, B + CUT + u * 32 + 28, t))) return false;
    c = Cut{p[0], p[1], p[2], p[3] & 1, p[3] >> 1, p[4]};
    return true;
}
}  // namespace vs
