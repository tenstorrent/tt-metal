// K core, data movement B (NoC 1): a histogram per user of its scores, and after the cut the lists of what is above it
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
static uint16_t hist[512];   // in the RISC's own memory
static uint16_t pick[NSHORT];  // scores that may be above the cut: batch * 64 + word, user after user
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
// While a user's scores come in, those that are probably above the cut are noted: at least about twice its fair share of the 511 best,
// by the histogram so far. When the cut comes, only they are looked at; if it lies lower than expected, all scores are
struct Short {
    uint32_t from, n, lim, above, share;  // pick[from .. from + n - 1]; lim: OFFB + 2 x lowest bucket noted; above: scores seen there
    inline void raise(uint32_t batches) {
        const uint32_t want = (batches * share >> 8) + 24;
        for (uint32_t b = (lim - OFFB) >> 1; b < BINS - 1; ++b) {
            const uint32_t h = hist[b];
            if (above - h < want) break;
            above -= h;
            lim += 2;
        }
    }
};
inline void count(const Mine& m, uint32_t i, uint32_t a, Short& q) {  // bucket tile at a
    volatile tt_l1_ptr uint32_t* p = W(a);
    const uint32_t base = reinterpret_cast<uint32_t>(hist) - OFFB, lim = q.lim, n0 = q.n;
    uint16_t *o = pick + q.from + q.n, *const o0 = o;
    if (q.from + q.n + 64 > NSHORT) q.lim = 0xFFFFFFFF;  // no room: this user's scores are all looked at again
    const bool room = q.lim != 0xFFFFFFFF;
    uint32_t w = i << 6;
    auto up = [&](uint32_t x) {
        ++*reinterpret_cast<uint16_t*>(base + x);
        if (x >= lim && room) *o++ = w;
        ++w;
    };
    if (((m.b0 + i) << 6) + 64 <= m.n) {
        for (uint32_t k = 0; k < 64; k += 8) {  // a load's result takes several cycles
            const uint32_t x0 = p[k], x1 = p[k + 1], x2 = p[k + 2], x3 = p[k + 3], x4 = p[k + 4], x5 = p[k + 5], x6 = p[k + 6], x7 = p[k + 7];
            up(x0); up(x1); up(x2); up(x3); up(x4); up(x5); up(x6); up(x7);
        }
    } else {
        for (uint32_t k = 0; k < 64; ++k) {
            if (m.local(i, k) < m.n) up(p[k]); else ++w;
        }
    }
    q.n += o - o0;
    q.above += o - o0;
    if (room) q.raise(i + 1);
}
// the noted scores that are still in question, with their groups in the pool: (score, batch * 64 + word << 19 | group). Returns their end
V_ONCE inline uint32_t prepare(const Mine& m, const Short& q, uint32_t to) {
    volatile tt_l1_ptr uint32_t *o = W(to), *y = W(m.scores);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    const uint32_t lim = q.lim == OFFB ? 0 : YLO + ((q.lim - OFFB) << (YSH - 1));
    for (uint32_t i = q.from; i < q.from + q.n; ++i) {
        const uint32_t w = pick[i], v = y[w];
        if (v < lim) continue;
        const uint32_t b = (w >> 6) * 4 + ((w & 1) << 1) + (w >> 5 & 1), G = pt[b] * 16 + (w & 14) + (w >> 4 & 1);
        o[0] = v, o[1] = w << 19 | G;
        o += 2;
    }
    return (uint32_t)o;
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
// certainly chosen: groups in the pool; candidates: (order value, group in the pool). From the short list a .. e, or if that does not
// reach down to the cut (a == 0) from all scores
V_ONCE inline void lists(const Mine& m, const Cut& c, uint32_t B, uint32_t t, uint32_t a, uint32_t e) {
    uint32_t cand[2 * CAP], ns = 0, na = 0;
    volatile tt_l1_ptr uint32_t* o = W(B + LO);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    const uint32_t chip = arg(A_CHIP), lim = c.tie ? c.v : c.lo;
    noc_async_writes_flushed();
    if (a) {
        for (; a < e; a += 8) {
            const uint32_t y = W(a)[0], w = W(a)[1], G = w & 0x7FFFF;
            if (y >= c.hi) {
                o[4 + ns++] = G;
            } else if (y >= lim) {
                cand[2 * na] = (y - lim) << 18 | (0x3FFFF - (m.local(w >> 25, w >> 19 & 63) * 4 + chip));
                cand[2 * na++ + 1] = G;
            }
        }
    } else {
        for (uint32_t i = 0; i < m.nb; ++i) {
            volatile tt_l1_ptr uint32_t* p = W(m.scores + i * 256);
            for (uint32_t w = 0; w < 64; ++w) {
                const uint32_t y = p[w], g = m.local(i, w);
                uint32_t x;
                if (y < lim || g >= m.n || !value(c, y, g * 4 + chip, x)) continue;
                const uint32_t G = pt[(g >> 4) - m.b0 * 4] * 16 + (g & 15);
                if (x >= c.hi) {
                    o[4 + ns++] = G;
                } else {
                    cand[2 * na] = c.tie ? x : (x - c.lo) << 18 | (0x3FFFF - (g * 4 + chip));
                    cand[2 * na++ + 1] = G;
                }
            }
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
        uint32_t before[U], round[U], end[U], n = 0, used = 0;
        Short q[U];
        for (uint32_t s = 0; s < ns; ++s) {
            const Mine m = mine(B, s, n);
            before[s] = n;
            round[s] = 0;
            const uint32_t all = J.pos[m.u] >> 2;
            q[s] = Short{used, 0, OFFB, 0, 2 * PRIOR * 64 * 256 / all};
            for (uint32_t i = 0; i < m.nb; ++i) {
                cb_wait_front(VSB, 1);
                invalidate_l1_cache();
                count(m, i, B + ADR + ring * 256, q[s]);
                ring = (ring + 1) % ADRP;
                cb_pop_front(VSB, 1);
            }
            n += m.nb;
            used += q[s].n;
            if (s + 1 == ns) st[1] = clock();
            send_hist(m, B, tag(J.seq, 0));
        }
        st[2] = clock();
        for (uint32_t s = 0, a = B + SHORT; s < ns; ++s) a = end[s] = prepare(mine(B, s, before[s]), q[s], a);
        st[5] = clock();
        st[6] = (end[ns ? ns - 1 : 0] - B - SHORT) >> 3, st[7] = 0;  // noted scores, users looked at in full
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
                const uint32_t low = q[s].lim, a = s ? end[s - 1] : B + SHORT;
                const bool enough = low != 0xFFFFFFFF && !c.tie && (low == OFFB || c.lo >= YLO + ((low - OFFB) << (YSH - 1)));
                st[7] += !enough;
                lists(m, c, B, tag(J.seq, m.rel), enough ? a : 0, end[s]);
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
