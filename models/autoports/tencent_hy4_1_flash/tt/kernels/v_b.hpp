// K core, data movement B (NoC 1): a histogram per user of its scores, and after the cut the lists of what is above it
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
static uint16_t hist[512];  // in the RISC's own memory
struct Cut { uint32_t lo, hi, sh, fin, tie, v; };
// one user's batches on this core. Word w of a batch: block 2 (w & 1) + (w >> 5), key (w & 14) + (w >> 4 & 1)
struct Mine {
    uint32_t u, b0, nb, pt, n, rel, scores, to;  // n: groups of the user on this chip; to: its core
    inline uint32_t local(uint32_t i, uint32_t w) const { return (((b0 + i) * 4 + ((w & 1) << 1) + (w >> 5)) << 4) + (w & 14) + (w >> 4 & 1); }
};
inline Mine mine(uint32_t B, uint32_t s, uint32_t before) {
    volatile tt_l1_ptr uint32_t* g = W(B + SEG + s * 32);
    return Mine{g[S_U], g[S_B0], g[S_NB], g[S_PT], g[S_N], g[S_REL], B + SCORES + before * 256, arg(A_UXY + g[S_U])};
}
// the value a score is compared by: itself, or among equal scores (tie) the group's number, lower first
V_ONCE inline bool value(const Cut& c, uint32_t y, uint32_t g, uint32_t& x) {
    x = y;
    if (c.tie) {
        if (y < c.v) return false;
        x = y > c.v ? 0xFFFFFFFF : 0xFFFFF - g;
    }
    return x >= c.lo;
}
V_ONCE inline void send_hist(const Mine& m, uint32_t B, uint32_t t) {
    volatile tt_l1_ptr uint32_t* o = W(B + HS);
    uint32_t* h = reinterpret_cast<uint32_t*>(hist);
    if (m.n >= 16384) {  // counts are added in 16 bits: 96 cores x 680 fit, and more than 511 is all the user core must know
        for (uint32_t i = 0; i < BINS; ++i) if (hist[i] > 680) hist[i] = 680;
    }
    noc_async_writes_flushed();
    for (uint32_t i = 0; i < BINS / 2; i += 4) {
        const uint32_t a = h[i], b = h[i + 1], c = h[i + 2], d = h[i + 3];
        o[i] = a, o[i + 1] = b, o[i + 2] = c, o[i + 3] = d;
        h[i] = 0, h[i + 1] = 0, h[i + 2] = 0, h[i + 3] = 0;
    }
    o[255] = t;
    (void)o[255];
    noc_async_write_one_packet(B + HS, at(m.to, arg(A_VU) + HIN + m.rel * 1024), 1024);
}
inline void count(const Mine& m, uint32_t i, uint32_t a) {  // bucket tile at a
    volatile tt_l1_ptr uint32_t* p = W(a);
    const uint32_t base = reinterpret_cast<uint32_t>(hist) - OFFB;
    auto up = [&](uint32_t x) { ++*reinterpret_cast<uint16_t*>(base + x); };
    if (((m.b0 + i) << 6) + 64 <= m.n) {
        for (uint32_t w = 0; w < 64; w += 8) {  // a load's result takes several cycles
            const uint32_t x0 = p[w], x1 = p[w + 1], x2 = p[w + 2], x3 = p[w + 3], x4 = p[w + 4], x5 = p[w + 5], x6 = p[w + 6], x7 = p[w + 7];
            up(x0); up(x1); up(x2); up(x3); up(x4); up(x5); up(x6); up(x7);
        }
    } else {
        for (uint32_t w = 0; w < 64; ++w) if (m.local(i, w) < m.n) up(p[w]);
    }
}
V_ONCE inline void count_again(const Mine& m, const Cut& c) {
    for (uint32_t i = 0; i < m.nb; ++i) {
        volatile tt_l1_ptr uint32_t* p = W(m.scores + i * 256);
        for (uint32_t w = 0; w < 64; ++w) {
            const uint32_t g = m.local(i, w);
            uint32_t x;
            if (g < m.n && value(c, p[w], g * 4 + arg(A_CHIP), x) && x < c.hi) ++hist[(x - c.lo) >> c.sh];
        }
    }
}
// certainly chosen: groups in the pool; candidates: (order value, group in the pool)
V_ONCE inline void lists(const Mine& m, const Cut& c, uint32_t B, uint32_t t) {
    uint32_t cand[2 * CAP], ns = 0, na = 0;
    volatile tt_l1_ptr uint32_t* o = W(B + LO);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    const uint32_t chip = arg(A_CHIP), lim = c.tie ? c.v : c.lo;
    noc_async_writes_flushed();
    auto one = [&](uint32_t i, uint32_t w, uint32_t y) {
        const uint32_t g = m.local(i, w);
        uint32_t x;
        if (g >= m.n || !value(c, y, g * 4 + chip, x)) return;
        const uint32_t G = pt[(g >> 4) - m.b0 * 4] * 16 + (g & 15);
        if (x >= c.hi) {
            o[4 + ns++] = G;
        } else {
            cand[2 * na] = c.tie ? x : (x - c.lo) << 18 | (0x3FFFF - (g * 4 + chip));
            cand[2 * na++ + 1] = G;
        }
    };
    for (uint32_t i = 0; i < m.nb; ++i) {
        volatile tt_l1_ptr uint32_t* p = W(m.scores + i * 256);
        for (uint32_t w = 0; w < 64; w += 4) {
            const uint32_t a = p[w], b = p[w + 1], d = p[w + 2], e = p[w + 3];
            if (a >= lim) one(i, w, a);
            if (b >= lim) one(i, w + 1, b);
            if (d >= lim) one(i, w + 2, d);
            if (e >= lim) one(i, w + 3, e);
        }
    }
    for (uint32_t i = 0; i < 2 * na; ++i) o[4 + ns + i] = cand[i];
    o[0] = ns, o[1] = na, o[3] = t;
    (void)o[3];
    const uint32_t d = arg(A_VU) + SEL + m.rel % SELN * SELS;
    if (ns + na) noc_async_write(B + LO + 16, at(m.to, d + 16), ns * 4 + na * 8);
    noc_async_writes_flushed();
    noc_async_write_one_packet(B + LO, at(m.to, d), 16);
}
void item(const Job& J) {
    static uint32_t ring = 0;
    const uint32_t B = arg(A_VB);
    volatile tt_l1_ptr uint32_t *st = W(B + STAMPS + (J.seq & 7) * 128 + 32), *h = W(B + SEGH);
    st[0] = clock();
    for (uint32_t pass = 0; ; ++pass) {
        wait_eq(B + SEGH + 12, tag(J.seq, pass));
        const uint32_t ns = h[0], last = h[1];
        uint32_t before[U], round[U], n = 0;
        for (uint32_t s = 0; s < ns; ++s) {
            const Mine m = mine(B, s, n);
            before[s] = n;
            round[s] = 0;
            for (uint32_t i = 0; i < m.nb; ++i) {
                cb_wait_front(VSB, 1);
                invalidate_l1_cache();
                count(m, i, B + ADR + ring * 256);
                ring = (ring + 1) % ADRP;
                cb_pop_front(VSB, 1);
            }
            n += m.nb;
            if (s + 1 == ns) st[1] = clock();
            send_hist(m, B, tag(J.seq, 0));
        }
        st[2] = clock();
        for (uint32_t todo = (1u << ns) - 1, s = 0; todo; s = s + 1 == ns ? 0 : s + 1) {
            if (!(todo >> s & 1)) continue;
            const Mine m = mine(B, s, before[s]);
            volatile tt_l1_ptr uint32_t* p = W(B + CUT + m.u * 32);
            [[maybe_unused]] const uint32_t t0 = st[2];
            invalidate_l1_cache();
            if (p[7] != tag(J.seq, round[s] + 1) && !(V_GIVE_UP(t0, B + CUT + m.u * 32 + 28, tag(J.seq, round[s] + 1)))) continue;
            const Cut c{p[0], p[1], p[2], p[3] & 1, p[3] >> 1, p[4]};
            if (!(todo & (todo - 1))) st[3] = clock();
            ++round[s];
            if (c.fin) {
                lists(m, c, B, tag(J.seq, m.rel));
                todo &= ~(1u << s);
            } else {
                count_again(m, c);
                send_hist(m, B, tag(J.seq, round[s]));
            }
        }
        st[4] = clock();
        noc_async_writes_flushed();
        W(B + BUSY)[0] = 0;
        if (last) break;
    }
}
}  // namespace vs
