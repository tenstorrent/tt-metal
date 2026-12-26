// K core, data movement B (NoC 1): a histogram per user of its scores, and after the cut the lists of what is above it
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
alignas(4) static uint16_t hist[512];  // in the RISC's own memory
struct Cut { uint32_t lo, hi, sh, fin, tie, v; };
// one user's batches on this core. Word w of a batch: block 2 (w & 1) + (w >> 5), key (w & 14) + (w >> 4 & 1)
struct Mine {
    uint32_t u, b0, nb, pt, n, rel, scores, to;  // n: groups of the user on this chip; to: its core
    inline uint32_t local(uint32_t w) const { return ((b0 * 4 + (w >> 6) * 4 + ((w & 1) << 1) + (w >> 5 & 1)) << 4) + (w & 14) + (w >> 4 & 1); }  // w: batch * 64 + word
};
inline Mine mine(uint32_t B, uint32_t s, uint32_t before) {
    volatile tt_l1_ptr uint32_t* g = W(B + SEG + s * 32);
    return Mine{g[S_U], g[S_B0], g[S_NB], g[S_PT], g[S_N], g[S_REL], B + SCORES + before * 256, arg(A_UXY + g[S_U])};
}
// f(score, batch * 64 + word, group in the pool) for a batch's scores from lim on. Reads come in lines of 16 B, so everything here goes in order
template <class F>
inline void scan_batch(const Mine& m, uint32_t i, uint32_t lim, F&& f) {
    volatile tt_l1_ptr uint32_t* y = W(m.scores + i * 256);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt) + i * 4;
    const bool all = ((m.b0 + i) << 6) + 64 <= m.n;  // else the user's last batch, not full
    const uint32_t g[4] = {pt[0] * 16u, pt[1] * 16u, pt[2] * 16u, pt[3] * 16u};
    for (uint32_t r = 0, w = i * 64; r < 4; ++r) {
        const uint32_t ga = g[r >> 1] + (r & 1), gb = g[2 + (r >> 1)] + (r & 1);
        for (uint32_t c = 0; c < 16; c += 4, w += 4, y += 4) {
            const uint32_t y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3];
            if (y0 >= lim && (all || m.local(w) < m.n)) f(y0, w, ga + c);
            if (y1 >= lim && (all || m.local(w + 1) < m.n)) f(y1, w + 1, gb + c);
            if (y2 >= lim && (all || m.local(w + 2) < m.n)) f(y2, w + 2, ga + c + 2);
            if (y3 >= lim && (all || m.local(w + 3) < m.n)) f(y3, w + 3, gb + c + 2);
        }
    }
}
// the same as entries (score, batch * 64 + word << 19 | group) at o: their number
V_ONCE uint32_t entries(const Mine& m, uint32_t i, uint32_t lim, uint32_t to) {
    volatile tt_l1_ptr uint32_t *const o0 = W(to), *o = o0;
    scan_batch(m, i, lim, [&](uint32_t y, uint32_t w, uint32_t G) { o[0] = y, o[1] = w << 19 | G, o += 2; });
    return (o - o0) >> 1;
}
// While a user's scores come in, from its fifth batch on (LATE), those from a rising threshold on are noted with their groups: the lowest
// bucket with at least WANT scores from there on (a chip's share of the 511 best is 128 or so). After the cut only the noted ones are looked
// at, and if it lies lower, or there was no room, all scores
constexpr uint32_t WANT = 180, LATE = 4;
struct Short {
    uint32_t from, n, room, lim, above, late, clean;  // notes [n] at from: (score, batch * 64 + word << 19 | group); lim: that bucket; above: scores from there on
    inline uint32_t low() const { return lim ? YLO + (lim << YSH) : 0; }
    inline void raise() {
        uint32_t b = lim, a = above;
        for (; b < BINS - 1; ++b) {
            const uint32_t h = hist[b];
            if (a < WANT + h) break;
            a -= h;
        }
        lim = b, above = a;
    }
    V_ONCE void compact() {
        volatile tt_l1_ptr uint32_t *p = W(from), *o = p, *const e = p + 2 * n;
        const uint32_t y = low();
        for (; p < e; p += 4) {  // an odd one more does no harm
            const uint32_t y0 = p[0], w0 = p[1], y1 = p[2], w1 = p[3];
            if (y0 >= y) o[0] = y0, o[1] = w0, o += 2;
            if (y1 >= y && p + 2 < e) o[0] = y1, o[1] = w1, o += 2;
        }
        n = clean = ((uint32_t)o - from) >> 3;
    }
};
template <bool NOTE>
V_ONCE void count_batch(const Mine& m, uint32_t i, uint32_t a, Short& q) {  // bucket tile at a
    volatile tt_l1_ptr uint32_t *p = W(a), *y = W(m.scores + i * 256), *o = W(q.from + q.n * 8);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt) + i * 4;
    const uint32_t base = reinterpret_cast<uint32_t>(hist) - OFFB, lim = OFFB + q.lim * 2;
    uint32_t w = i << 25, k = 0, g[4];  // batch * 64 + word << 19
    if (NOTE) for (uint32_t j = 0; j < 4; ++j) g[j] = pt[j] * 16;
    for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t ga = NOTE ? g[r >> 1] + (r & 1) : 0, gb = NOTE ? g[2 + (r >> 1)] + (r & 1) : 0;
        for (uint32_t c = 0; c < 16; c += 4, p += 4, y += 4, w += 4 << 19) {
            const uint32_t x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3];
            ++*reinterpret_cast<uint16_t*>(base + x0);
            ++*reinterpret_cast<uint16_t*>(base + x1);
            ++*reinterpret_cast<uint16_t*>(base + x2);
            ++*reinterpret_cast<uint16_t*>(base + x3);
            if (NOTE) {
                k += (x0 >= lim) + (x1 >= lim) + (x2 >= lim) + (x3 >= lim);
                if (x0 >= lim) o[0] = y[0], o[1] = w | (ga + c), o += 2;
                if (x1 >= lim) o[0] = y[1], o[1] = (w + (1 << 19)) | (gb + c), o += 2;
                if (x2 >= lim) o[0] = y[2], o[1] = (w + (2 << 19)) | (ga + c + 2), o += 2;
                if (x3 >= lim) o[0] = y[3], o[1] = (w + (3 << 19)) | (gb + c + 2), o += 2;
            }
        }
    }
    if (NOTE) q.n = ((uint32_t)o - q.from) >> 3, q.above += k;
}
inline void count(const Mine& m, uint32_t i, uint32_t a, Short& q) {
    if (((m.b0 + i) << 6) + 64 > m.n) {  // the user's last batch, not full
        const bool note = q.late && i >= LATE;
        volatile tt_l1_ptr uint32_t *p = W(arg(A_VB) + NTMP), *o = W(q.from + q.n * 8);
        for (uint32_t k = entries(m, i, 0, (uint32_t)p); k; --k, p += 2) {
            const uint32_t w = p[1], x = (W(a)[w >> 19 & 63] - OFFB) >> 1;
            ++hist[x];
            if (note && x >= q.lim) o[0] = p[0], o[1] = w, o += 2, ++q.above;
        }
        if (note) q.n = ((uint32_t)o - q.from) >> 3;
        return;
    }
    if (!q.late || i < LATE) return count_batch<false>(m, i, a, q);
    if (i == LATE) q.above = LATE * 64, q.raise();
    if (q.n + 64 > q.room || (q.n > q.clean + 120 && !cb_pages_available_at_front(VSB, 2))) {
        q.compact();
        if (q.n + 64 > q.room) {
            q.late = q.n = 0;
            return count_batch<false>(m, i, a, q);
        }
    }
    count_batch<true>(m, i, a, q);
    q.raise();
}
V_ONCE inline void send_hist(const Mine& m, uint32_t B, uint32_t t) {
    volatile tt_l1_ptr uint32_t* o = W(B + HS);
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
    noc_async_write_one_packet(B + HS, at(m.to, arg(A_VU) + HIN + m.rel * 1024), 1024);
    for (uint32_t i = 0; i < 256; i += 8) h[i] = 0, h[i + 1] = 0, h[i + 2] = 0, h[i + 3] = 0, h[i + 4] = 0, h[i + 5] = 0, h[i + 6] = 0, h[i + 7] = 0;
}
// the first batches' scores from the threshold on, behind the notes: their number
inline uint32_t note_first(const Mine& m, const Short& q) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < LATE; ++i) n += entries(m, i, q.low(), q.from + (q.n + n) * 8);
    return n;
}
template <class F>
inline void entries_do(uint32_t a, uint32_t n, uint32_t lim, F&& f) {
    volatile tt_l1_ptr uint32_t *p = W(a), *const e = p + 2 * n;
    for (; p < e; p += 4) {
        const uint32_t y0 = p[0], w0 = p[1], y1 = p[2], w1 = p[3];
        if (y0 >= lim) f(y0, w0 >> 19, w0 & 0x7FFFF);
        if (y1 >= lim && p + 2 < e) f(y1, w1 >> 19, w1 & 0x7FFFF);
    }
}
// what has to be looked at for the scores from lim on, in their order: f(address, number) for places with entries, batch by batch where
// there are no notes that reach down far enough
template <class F, class G>
inline void each(const Mine& m, const Short& q, uint32_t first, uint32_t lim, F&& batch, G&& notes) {
    const bool all = !q.late || lim < q.low();
    const uint32_t end = all ? m.nb : first == ~0u ? LATE : 0;
    for (uint32_t i = 0; i < end; ++i) batch(i);
    if (all) return;
    if (!end) notes(q.from + q.n * 8, first);
    notes(q.from, q.n);
}
template <class F>
V_ONCE void each_entry(const Mine& m, const Short& q, uint32_t first, uint32_t lim, F f) {
    const uint32_t tmp = arg(A_VB) + NTMP;
    const bool all = !q.late || lim < q.low();
    const uint32_t end = all ? m.nb : first == ~0u ? LATE : 0;  // batches read directly, then first's notes and the others
    for (uint32_t i = 0, k = all ? end : end ? end + 1 : 2; i < k; ++i) {
        uint32_t a = q.from, n = q.n;
        if (i < end) n = entries(m, i, lim, a = tmp); else if (i + 1 < k) a += n * 8, n = first;
        for (; n; --n, a += 8) {
            const uint32_t y = W(a)[0], w = W(a)[1];
            if (y >= lim) f(y, w >> 19, w & GID);
        }
    }
}
V_ONCE inline void count_again(const Mine& m, const Cut& c, const Short& q, uint32_t first) {
    const uint32_t chip = arg(A_CHIP);
    if (c.tie) {  // among equal scores (v) by the group's number, lower first
        each_entry(m, q, first, c.v, [&](uint32_t y, uint32_t w, uint32_t) {
            const uint32_t x = 0xFFFFF - (m.local(w) * 4 + chip);
            if (y == c.v && x >= c.lo && x < c.hi) ++hist[(x - c.lo) >> c.sh];
        });
    } else {
        each_entry(m, q, first, c.lo, [&](uint32_t y, uint32_t, uint32_t) { if (y < c.hi) ++hist[(y - c.lo) >> c.sh]; });
    }
}
// from hi on: the group to o; from lim on: the entry to k
struct Out { volatile tt_l1_ptr uint32_t* o; uint32_t* k; };
V_ONCE Out split_batch(const Mine& m, uint32_t i, uint32_t lim, uint32_t hi, volatile tt_l1_ptr uint32_t* o, uint32_t* k) {
    volatile tt_l1_ptr uint32_t *y = W(m.scores + i * 256), *const e = y + 64;
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt) + i * 4;
    const uint32_t g[4] = {pt[0] * 16u, pt[1] * 16u, pt[2] * 16u, pt[3] * 16u};
    uint32_t w = i << 25, r = 0;
    auto take = [&](uint32_t y, uint32_t G) {
        if (y >= hi) *o++ = G; else if (y >= lim) k[0] = y, k[1] = G, k += 2;
    };
    // the group of an entry in o has the bits of w above it: the user core takes them off
    for (; y < e; ++r) {
        uint32_t a = w | (g[r >> 1] + (r & 1)), b = (w + (1 << 19)) | (g[2 + (r >> 1)] + (r & 1));
        for (volatile tt_l1_ptr uint32_t* const f = y + 16; y < f; y += 4, a += (4 << 19) + 4, b += (4 << 19) + 4) {
            const uint32_t y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3];
            take(y0, a), take(y1, b), take(y2, a + (2 << 19) + 2), take(y3, b + (2 << 19) + 2);
        }
        w += 16 << 19;
    }
    return {o, k};
}
V_ONCE Out split_notes(uint32_t a, uint32_t n, uint32_t lim, uint32_t hi, volatile tt_l1_ptr uint32_t* o, uint32_t* k) {
    volatile tt_l1_ptr uint32_t *p = W(a), *const e = p + 2 * n;
    for (; p < e; p += 2) {
        const uint32_t y = p[0], G = p[1];
        if (y >= hi) *o++ = G; else if (y >= lim) k[0] = y, k[1] = G, k += 2;
    }
    return {o, k};
}
// certainly chosen: groups in the pool (with other bits above them); candidates: (order value, group in the pool). One packet, to the end
// of its place: header last
V_ONCE inline void lists(const Mine& m, const Cut& c, uint32_t B, uint32_t t, const Short& q, uint32_t first) {
    uint32_t cand[2 * CAP];
    const uint32_t chip = arg(A_CHIP), lim = c.tie ? c.v : c.lo;
    noc_async_writes_flushed();
    volatile tt_l1_ptr uint32_t* const o0 = W(B + LO);
    Out x{o0, cand};
    auto order = [&](uint32_t w) { return m.local(w) * 4 + chip; };
    if (c.tie) {  // among equal scores the lower group number first
        each_entry(m, q, first, lim, [&](uint32_t y, uint32_t w, uint32_t G) {
            const uint32_t v = y > lim ? 0xFFFFFFFF : 0xFFFFF - order(w);
            if (v >= c.hi) *x.o++ = G;
            else if (v >= c.lo) x.k[0] = v, x.k[1] = G, x.k += 2;
        });
    } else {
        each(m, q, first, lim, [&](uint32_t i) {
            if (((m.b0 + i) << 6) + 64 <= m.n) {
                x = split_batch(m, i, lim, c.hi, x.o, x.k);
            } else {  // the user's last batch, not full
                x = split_notes(B + NTMP, entries(m, i, lim, B + NTMP), lim, c.hi, x.o, x.k);
            }
        }, [&](uint32_t a, uint32_t n) { x = split_notes(a, n, lim, c.hi, x.o, x.k); });
        for (uint32_t* p = cand; p < x.k; p += 2) p[0] = (p[0] - lim) << 18 | (0x3FFFF - order(p[1] >> 19));
    }
    volatile tt_l1_ptr uint32_t* o = x.o;
    const uint32_t ns = o - o0, na = (x.k - cand) / 2, len = (ns * 4 + na * 8 + 15) & ~15u;
    for (uint32_t* p = cand; p < x.k; ++p) *o++ = *p;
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
        uint32_t before[U], round[U], first[U], n = 0, room = B + SHORT;
        Short q[U];
        for (uint32_t s = 0; s < ns; ++s) {
            const Mine m = mine(B, s, n);
            before[s] = n;
            round[s] = 0;
            q[s] = Short{room, 0, (B + SHORT + NSHORT * 8 - room) >> 3, 0, 0, m.nb > LATE + 1, 0};
            for (uint32_t i = 0; i < m.nb; ++i) {
                cb_wait_front(VSB, 1);
                invalidate_l1_cache();
                count(m, i, B + ADR + ring * 256, q[s]);
                ring = (ring + 1) % ADRP;
                cb_pop_front(VSB, 1);
            }
            n += m.nb;
            if (s + 1 == ns) st[1] = clock();
            send_hist(m, B, tag(J.seq, 0));
            room += q[s].n * 8;
        }
        st[2] = clock();
        // until the cuts come. The last user's notes can grow into the room behind them, others' first batches are looked at then
        for (uint32_t s = 0; s < ns; ++s) {
            first[s] = ~0u;
            if (!q[s].late) continue;
            q[s].compact();
            if (s + 1 == ns ? q[s].n + LATE * 64 <= q[s].room : (q[s].n + LATE * 64) * 8 + q[s].from <= q[s + 1].from) first[s] = note_first(mine(B, s, before[s]), q[s]);
        }
        st[5] = clock();
        st[6] = ns ? q[ns - 1].n : 0, st[7] = 0;  // the last user's notes; looks at all scores of a user: no notes + (cut below the threshold << 8)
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
            if (m.nb > LATE + 1) st[7] += !q[s].late ? 1 : (c.tie ? c.v : c.lo) < q[s].low() ? 0x100 : 0;
            if (c.fin) {
                lists(m, c, B, tag(J.seq, m.rel), q[s], first[s]);
                todo &= ~(1u << s);
            } else {
                count_again(m, c, q[s], first[s]);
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
