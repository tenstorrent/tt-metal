// K core, data movement B (NoC 1): a histogram per user of its scores, and after the cut the lists of what is above it
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
alignas(4) static uint16_t hist[512];  // in the RISC's own memory
static uint32_t pick[NSHORT + 64];     // noted scores, user after user: 2 x bucket << 16 | batch * 64 + word
struct Cut { uint32_t lo, hi, sh, fin, tie, again, v; };
// one user's batches on this core. Word w of a batch: block 2 (w & 1) + (w >> 5), key (w & 14) + (w >> 4 & 1)
struct Mine {
    uint32_t u, b0, nb, pt, n, rel, scores, to;  // n: groups of the user on this chip; to: its core
    inline uint32_t local(uint32_t w) const { return ((b0 * 4 + (w >> 6) * 4 + ((w & 1) << 1) + (w >> 5 & 1)) << 4) + (w & 14) + (w >> 4 & 1); }  // w: batch * 64 + word
};
inline Mine mine(uint32_t B, uint32_t s, uint32_t before) {
    volatile tt_l1_ptr uint32_t* g = W(B + SEG + s * 32);
    return Mine{g[S_U], g[S_B0], g[S_NB], g[S_PT], g[S_N], g[S_REL], B + SCORES + before * 256, arg(A_UXY + g[S_U])};
}
// While a user's scores come in, a threshold rises: the lowest bucket with at least WANT scores from there on (a chip's share of the 511
// best is 128 or so). Only scores from there on are counted and noted; the histogram says from which bucket on it is complete, and if the
// cut turns out to be lower, all chips count again without a threshold
constexpr uint32_t WANT = 200;
struct Short {
    uint32_t from, n, lim, above, valid;  // pick[from .. from + n - 1]; lim: that bucket; above: scores counted from there on
    inline void raise() {
        uint32_t b = lim, a = above;
        for (; b < BINS - 1; ++b) {
            const uint32_t h = hist[b];
            if (a - h < WANT || a < h) break;
            a -= h;
        }
        lim = b, above = a;
    }
    V_ONCE void compact() {
        uint32_t *o = pick + from, *const e = o + n;
        for (uint32_t* p = o; p < e; ++p) {
            const uint32_t x = *p;
            if (x >= lim << 17) *o++ = x;
        }
        n = o - pick - from;
    }
};
template <bool ALL>
V_ONCE void count_batch(const Mine& m, uint32_t i, uint32_t a, Short& q) {  // bucket tile at a
    volatile tt_l1_ptr uint32_t* p = W(a);
    volatile tt_l1_ptr uint16_t* l = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a);
    const uint32_t base = reinterpret_cast<uint32_t>(hist), lim = q.lim * 2, col = OFFB + (q.lim << 11);
    uint32_t *o = q.valid ? pick + q.from + q.n : pick + NSHORT, *const o0 = o;
    uint32_t w = i << 6;
    auto up = [&](uint32_t x, uint32_t w) {
        if (x < lim || (!ALL && m.local(w) >= m.n)) return;
        ++*reinterpret_cast<uint16_t*>(base + x);
        *o++ = x << 16 | w;
    };
    auto column = [&](uint32_t c, uint32_t x) {  // x: the column's maximum << 11 with the first row's bucket
        if (x < col) return;
        const uint32_t x1 = l[32 + 2 * c], x2 = l[64 + 2 * c], x3 = l[96 + 2 * c];
        up(x & 0x7FF, w + c), up(x1, w + c + 16), up(x2, w + c + 32), up(x3, w + c + 48);
    };
    for (uint32_t c = 0; c < 16; c += 8) {  // a load's result takes several cycles
        const uint32_t x0 = p[c], x1 = p[c + 1], x2 = p[c + 2], x3 = p[c + 3], x4 = p[c + 4], x5 = p[c + 5], x6 = p[c + 6], x7 = p[c + 7];
        column(c, x0), column(c + 1, x1), column(c + 2, x2), column(c + 3, x3), column(c + 4, x4), column(c + 5, x5), column(c + 6, x6), column(c + 7, x7);
    }
    const uint32_t k = o - o0;
    q.above += k;
    if (q.valid) q.n += k;
}
inline void count(const Mine& m, uint32_t i, uint32_t a, Short& q) {
    if (q.valid && q.from + q.n + 64 > NSHORT) {
        q.compact();
        if (q.from + q.n + 64 > NSHORT) q.valid = 0, q.n = 0;  // no room: if this user's list is wanted all its scores are looked at again
    }
    if (((m.b0 + i) << 6) + 64 <= m.n) count_batch<true>(m, i, a, q); else count_batch<false>(m, i, a, q);
    q.raise();
}
V_ONCE inline void send_hist(const Mine& m, uint32_t B, uint32_t lim, uint32_t t) {
    volatile tt_l1_ptr uint32_t* o = W(B + HS);
    uint32_t* h = reinterpret_cast<uint32_t*>(hist);
    if (m.n >= 16384) {  // counts are added in 16 bits: 96 cores x 680 fit, and more than 511 is all the user core must know
        for (uint32_t i = lim; i < BINS; ++i) if (hist[i] > 680) hist[i] = 680;
    }
    noc_async_writes_flushed();
    for (uint32_t i = 0; i < 256; i += 8) {
        const uint32_t a = h[i], b = h[i + 1], c = h[i + 2], d = h[i + 3], e = h[i + 4], f = h[i + 5], g = h[i + 6], j = h[i + 7];
        o[i] = a, o[i + 1] = b, o[i + 2] = c, o[i + 3] = d, o[i + 4] = e, o[i + 5] = f, o[i + 6] = g, o[i + 7] = j;
    }
    o[252] = lim;
    o[255] = t;
    (void)o[255];
    noc_async_write_one_packet(B + HS, at(m.to, arg(A_VU) + HIN + m.rel * 1024), 1024);
    for (uint32_t i = 0; i < 256; i += 8) h[i] = 0, h[i + 1] = 0, h[i + 2] = 0, h[i + 3] = 0, h[i + 4] = 0, h[i + 5] = 0, h[i + 6] = 0, h[i + 7] = 0;
}
// the noted scores from the threshold on, with their groups in the pool: (score, batch * 64 + word << 19 | group). Returns their end
V_ONCE inline uint32_t prepare(const Mine& m, Short& q, uint32_t to) {
    volatile tt_l1_ptr uint32_t *o = W(to), *y = W(m.scores);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    q.compact();
    const uint32_t *p = pick + q.from, *const e = p + q.n;
    auto page = [&](uint32_t w) -> uint32_t { return pt[(w >> 6) * 4 + ((w & 1) << 1) + (w >> 5 & 1)]; };
    auto group = [](uint32_t w, uint32_t g) { return w << 19 | (g * 16 + (w & 14) + (w >> 4 & 1)); };
    for (; p + 4 <= e; p += 4, o += 8) {
        const uint32_t a = p[0] & 0xFFFF, b = p[1] & 0xFFFF, c = p[2] & 0xFFFF, d = p[3] & 0xFFFF;
        const uint32_t ya = y[a], yb = y[b], yc = y[c], yd = y[d], ga = page(a), gb = page(b), gc = page(c), gd = page(d);
        o[0] = ya, o[1] = group(a, ga), o[2] = yb, o[3] = group(b, gb), o[4] = yc, o[5] = group(c, gc), o[6] = yd, o[7] = group(d, gd);
    }
    for (; p < e; ++p, o += 2) {
        const uint32_t a = *p & 0xFFFF;
        o[0] = y[a], o[1] = group(a, page(a));
    }
    return (uint32_t)o;
}
// f(score, batch * 64 + word, group in the pool) for the noted scores a .. e, or if they do not reach down far enough (a == 0) for all from
// lim on, in the same order
template <class F>
inline void each(const Mine& m, uint32_t a, uint32_t e, uint32_t lim, F&& f) {
    if (a) {
        for (; a + 32 <= e; a += 32) {
            volatile tt_l1_ptr uint32_t* p = W(a);
            const uint32_t y0 = p[0], w0 = p[1], y1 = p[2], w1 = p[3], y2 = p[4], w2 = p[5], y3 = p[6], w3 = p[7];
            f(y0, w0 >> 19, w0 & 0x7FFFF), f(y1, w1 >> 19, w1 & 0x7FFFF), f(y2, w2 >> 19, w2 & 0x7FFFF), f(y3, w3 >> 19, w3 & 0x7FFFF);
        }
        for (; a < e; a += 8) {
            const uint32_t y = W(a)[0], w = W(a)[1];
            f(y, w >> 19, w & 0x7FFFF);
        }
    } else {
        volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
        for (uint32_t i = 0; i < m.nb; ++i) {
            volatile tt_l1_ptr uint32_t* p = W(m.scores + i * 256);
            for (uint32_t c = 0; c < 16; ++c) {
                const uint32_t y[4] = {p[c], p[c + 16], p[c + 32], p[c + 48]};
                for (uint32_t r = 0; r < 4; ++r) {
                    const uint32_t w = i * 64 + r * 16 + c, g = m.local(w);
                    if (y[r] >= lim && g < m.n) f(y[r], w, pt[(g >> 4) - m.b0 * 4] * 16 + (g & 15));
                }
            }
        }
    }
}
V_ONCE inline void count_again(const Mine& m, const Cut& c, uint32_t a, uint32_t e) {
    const uint32_t chip = arg(A_CHIP);
    if (c.again) {  // the first histogram, without a threshold
        each(m, 0, 0, 0, [&](uint32_t y, uint32_t, uint32_t) {
            const uint32_t b = y < YLO ? 0 : (y - YLO) >> YSH;
            ++hist[b < BINS ? b : BINS - 1];
        });
    } else if (c.tie) {
        each(m, a, e, c.v, [&](uint32_t y, uint32_t w, uint32_t) {
            const uint32_t x = 0xFFFFF - (m.local(w) * 4 + chip);
            if (y == c.v && x >= c.lo && x < c.hi) ++hist[(x - c.lo) >> c.sh];
        });
    } else {
        each(m, a, e, c.lo, [&](uint32_t y, uint32_t, uint32_t) { if (y >= c.lo && y < c.hi) ++hist[(y - c.lo) >> c.sh]; });
    }
}
// certainly chosen: groups in the pool; candidates: (order value, group in the pool). One packet, to the end of its place: header last
V_ONCE inline void lists(const Mine& m, const Cut& c, uint32_t B, uint32_t t, uint32_t a, uint32_t e) {
    uint32_t cand[2 * CAP];
    const uint32_t chip = arg(A_CHIP), lim = c.tie ? c.v : c.lo;
    noc_async_writes_flushed();
    volatile tt_l1_ptr uint32_t *const o0 = W(B + LO), *o = o0;
    uint32_t* k = cand;
    each(m, a, e, lim, [&](uint32_t y, uint32_t w, uint32_t G) {
        if (y < lim) return;
        if (c.tie) {  // among equal scores the lower group number first
            const uint32_t x = y > lim ? 0xFFFFFFFF : 0xFFFFF - (m.local(w) * 4 + chip);
            if (x >= c.hi) *o++ = G;
            else if (x >= c.lo) k[0] = x, k[1] = G, k += 2;
        } else if (y >= c.hi) {
            *o++ = G;
        } else {
            k[0] = (y - lim) << 18 | (0x3FFFF - (m.local(w) * 4 + chip)), k[1] = G, k += 2;
        }
    });
    const uint32_t ns = o - o0, na = (k - cand) / 2, len = (ns * 4 + na * 8 + 15) & ~15u;
    for (uint32_t* p = cand; p < k; ++p) *o++ = *p;
    o = o0 + len / 4;
    o[0] = ns, o[1] = na, o[2] = len, o[3] = t;
    (void)o[3];
    noc_async_write_one_packet(B + LO, at(m.to, arg(A_VU) + SEL + (m.rel % SELN + 1) * SELS - len - 16), len + 16);
}
void item(const Job& J) {
    static uint32_t ring = 0;
    const uint32_t B = arg(A_VB);
    volatile tt_l1_ptr uint32_t *st = W(B + STAMPS + (J.seq & 7) * 128 + 32), *h = W(B + SEGH);
    st[0] = clock();
    for (uint32_t pass = 0; ; ++pass) {
        wait_eq(B + SEGH + 12, tag(J.seq, pass));
        const uint32_t ns = h[0], last = h[1];
        uint32_t before[U], round[U], at[U], end[U], n = 0, used = 0;
        Short q[U];
        for (uint32_t s = 0; s < ns; ++s) {
            const Mine m = mine(B, s, n);
            before[s] = n;
            round[s] = 0;
            q[s] = Short{used, 0, 0, 0, 1};
            for (uint32_t i = 0; i < m.nb; ++i) {
                cb_wait_front(VSB, 1);
                invalidate_l1_cache();
                count(m, i, B + ADR + ring * 256, q[s]);
                ring = (ring + 1) % ADRP;
                cb_pop_front(VSB, 1);
            }
            n += m.nb;
            if (s + 1 == ns) st[1] = clock();
            send_hist(m, B, q[s].lim, tag(J.seq, 0));
            if (s + 1 < ns) q[s].compact();  // room for the next
            used += q[s].n;
        }
        st[2] = clock();
        for (uint32_t s = 0, a = B + SHORT; s < ns; ++s) {
            at[s] = a;
            a = end[s] = prepare(mine(B, s, before[s]), q[s], a);
        }
        st[5] = clock();
        st[6] = (end[ns ? ns - 1 : 0] - B - SHORT) >> 3, st[7] = 0;  // noted scores; looks at all scores of a user: no room for its list + (cut below the threshold << 8) + (first histogram again << 16)
        for (uint32_t todo = (1u << ns) - 1, s = 0; todo; s = s + 1 == ns ? 0 : s + 1) {
            if (!(todo >> s & 1)) continue;
            const Mine m = mine(B, s, before[s]);
            volatile tt_l1_ptr uint32_t* p = W(B + CUT + m.u * 32);
            [[maybe_unused]] const uint32_t t0 = st[2];
            invalidate_l1_cache();
            if (p[7] != tag(J.seq, round[s] + 1) && !(V_GIVE_UP(t0, B + CUT + m.u * 32 + 28, tag(J.seq, round[s] + 1)))) continue;
            const Cut c{p[0], p[1], p[2], p[3] & 1, p[3] >> 1 & 1, p[3] >> 2 & 1, p[4]};
            if (!(todo & (todo - 1))) st[3] = clock();
            ++round[s];
            const uint32_t low = q[s].lim;
            const bool enough = q[s].valid && !c.again && (low == 0 || (c.tie ? c.v : c.lo) >= YLO + (low << YSH));
            const uint32_t a = enough ? at[s] : 0;
            st[7] += enough ? 0 : c.again ? 0x10000 : q[s].valid ? 0x100 : 1;
            if (c.fin) {
                lists(m, c, B, tag(J.seq, m.rel), a, end[s]);
                todo &= ~(1u << s);
            } else {
                count_again(m, c, a, end[s]);
                send_hist(m, B, 0, tag(J.seq, round[s]));
            }
        }
        st[4] = clock();
        noc_async_writes_flushed();
        W(B + BUSY)[0] = 0;
        if (last) break;
    }
}
}  // namespace vs
