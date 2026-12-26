// K core, data movement B (NoC 1): a histogram per user of its scores, and after the cut the lists of what is above it
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
// in the RISC's own memory
alignas(4) static uint16_t hist[512];
constexpr uint32_t NPICK = 640;
static uint32_t pick[NPICK + 64];  // notes, user after user: 2 x bucket << 16 | batch * 64 + word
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
// While the scores of a user with more than SMALL batches come in, those from a rising threshold on are noted: the lowest bucket with at least
// WANT scores from there on (a chip's share of the 511 best is 128 or so). After the cut only the noted ones are looked at, and if it lies
// lower, or there was no room, all scores
constexpr uint32_t WANT = 170, SMALL = 5;
struct Short {
    uint16_t from, n, late;             // pick[from .. from + n - 1]; late: there are notes
    uint16_t lim = 0, above = 0;        // that bucket; scores from there on
    uint32_t at = 0;                    // the noted ones as entries, in L1: after a first cut that is not the last one
    inline bool reaches(uint32_t y) const { return late && (!lim || y >= YLO + (lim << YSH)); }  // down to score y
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
        uint32_t *o = pick + from, *const e = o + n;
        for (uint32_t *p = o, l = lim << 17; p < e; ++p) {
            const uint32_t x = *p;
            if (x >= l) *o++ = x;
        }
        n = o - pick - from;
    }
};
template <bool NOTE>
V_ONCE uint32_t* count_batch(uint32_t i, uint32_t a, uint32_t lim, uint32_t* o) {  // bucket tile at a; lim: OFFB + 2 x threshold
    volatile tt_l1_ptr uint32_t *p = W(a), *const e = p + 64;
    const uint32_t base = reinterpret_cast<uint32_t>(hist) - OFFB;
    auto up = [&](uint32_t x, uint32_t w) __attribute__((always_inline)) {
        ++*reinterpret_cast<uint16_t*>(base + x);
        if (NOTE && x >= lim) *o++ = x << 16 | w;
    };
    for (uint32_t w = i * 64; p < e; p += 8, w += 8) {  // a load's result takes long
        const uint32_t x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3], x4 = p[4], x5 = p[5], x6 = p[6], x7 = p[7];
        up(x0, w), up(x1, w + 1), up(x2, w + 2), up(x3, w + 3), up(x4, w + 4), up(x5, w + 5), up(x6, w + 6), up(x7, w + 7);
    }
    return o;
}
inline void count(const Mine& m, uint32_t i, uint32_t a, Short& q) {
    if (q.late && q.from + q.n + 64u > NPICK) {
        q.compact();
        if (q.from + q.n + 64u > NPICK) q.late = q.n = 0;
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
        o = q.late ? count_batch<true>(i, a, OFFB + q.lim * 2, o) : count_batch<false>(i, a, 0, o);
    }
    if (!q.late) return;
    q.n += o - o0;
    q.above += o - o0;
    q.raise();
}
// the noted scores from the threshold on as entries, for more rounds and for equal scores
V_ONCE inline void prepare(const Mine& m, Short& q, uint32_t to) {
    volatile tt_l1_ptr uint32_t *o = W(to), *y = W(m.scores);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    q.compact();
    q.at = to;
    const uint32_t *p = pick + q.from, *const e = p + q.n;
    auto page = [&](uint32_t w) __attribute__((always_inline)) -> uint32_t { return pt[(w >> 6) * 4 + ((w & 1) << 1) + (w >> 5 & 1)]; };
    auto group = [](uint32_t w, uint32_t g) __attribute__((always_inline)) { return w << 19 | (g * 16 + (w & 14) + (w >> 4 & 1)); };
    for (; p < e; p += 4, o += 8) {  // up to three more than there are: in the room between users, not looked at
        const uint32_t a = p[0] & 0xFFFF, b = p[1] & 0xFFFF, c = p[2] & 0xFFFF, d = p[3] & 0xFFFF;
        const uint32_t ya = y[a], yb = y[b], yc = y[c], yd = y[d], ga = page(a), gb = page(b), gc = page(c), gd = page(d);
        o[0] = ya, o[1] = group(a, ga), o[2] = yb, o[3] = group(b, gb), o[4] = yc, o[5] = group(c, gc), o[6] = yd, o[7] = group(d, gd);
    }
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
// f(score, batch * 64 + word, group in the pool) for the scores from lim on, in their order
template <class F>
V_ONCE void each_entry(const Mine& m, const Short& q, uint32_t lim, F f) {
    const uint32_t tmp = arg(A_VB) + NTMP, end = q.reaches(lim) ? 0 : m.nb;
    for (uint32_t i = 0; i < end || !i; ++i) {
        uint32_t a = q.at, n = q.n;
        if (end) n = entries(m, i, lim, a = tmp);
        for (; n; --n, a += 8) {
            const uint32_t y = W(a)[0], w = W(a)[1];
            if (y >= lim) f(y, w >> 19, w & GID);
        }
    }
}
V_ONCE inline void count_again(const Mine& m, const Cut& c, const Short& q) {
    const uint32_t chip = arg(A_CHIP);
    if (c.tie) {  // among equal scores (v) by the group's number, lower first
        each_entry(m, q, c.v, [&](uint32_t y, uint32_t w, uint32_t) {
            const uint32_t x = 0xFFFFF - (m.local(w) * 4 + chip);
            if (y == c.v && x >= c.lo && x < c.hi) ++hist[(x - c.lo) >> c.sh];
        });
    } else {
        each_entry(m, q, c.lo, [&](uint32_t y, uint32_t, uint32_t) { if (y < c.hi) ++hist[(y - c.lo) >> c.sh]; });
    }
}
// from hi on: the group to o; from lim on: the entry to k
struct Out { volatile tt_l1_ptr uint32_t *o, *k; };
V_ONCE Out split_batch(const Mine& m, uint32_t i, uint32_t lim, uint32_t hi, volatile tt_l1_ptr uint32_t *o, volatile tt_l1_ptr uint32_t* k) {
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
V_ONCE Out split_entries(uint32_t a, uint32_t n, uint32_t lim, uint32_t hi, Out x) {
    volatile tt_l1_ptr uint32_t *p = W(a), *const e = p + 2 * n;
    for (; p < e; p += 2) {
        const uint32_t y = p[0], G = p[1];
        if (y >= hi) *x.o++ = G; else if (y >= lim) x.k[0] = y, x.k[1] = G, x.k += 2;
    }
    return x;
}
// straight from the notes after the first cut: lim and hi are borders of buckets then, so only scores between them are looked up
V_ONCE Out split_notes(const Mine& m, const Short& q, uint32_t lim, uint32_t hi, Out x) {
    volatile tt_l1_ptr uint32_t *o = x.o, *y = W(m.scores);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m.pt);
    volatile tt_l1_ptr uint32_t* k = x.k;
    auto edge = [](uint32_t y) { return (y - YLO) >> YSH << 17; };
    const uint32_t l = edge(lim), h = edge(hi);
    auto page = [&](uint32_t w) __attribute__((always_inline)) -> uint32_t { return pt[(w >> 4 & 0xFFC) + ((w & 1) << 1) + (w >> 5 & 1)]; };
    auto take = [&](uint32_t e, uint32_t p) __attribute__((always_inline)) {
        if (e < l) return;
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
// certainly chosen: groups in the pool (with other bits above them); candidates: (order value, group in the pool). One packet, to the end
// of its place: header last
V_ONCE inline void lists(const Mine& m, const Cut& c, uint32_t B, uint32_t t, const Short& q) {
    volatile tt_l1_ptr uint32_t* const cand = W(B + LOK);  // not on the stack: there are 1.1 KB for it beside the notes
    const uint32_t chip = arg(A_CHIP), lim = c.tie ? c.v : c.lo;
    noc_async_writes_flushed();
    volatile tt_l1_ptr uint32_t* const o0 = W(B + LO);
    Out x{o0, cand};
    auto order = [&](uint32_t w) { return m.local(w) * 4 + chip; };
    if (c.tie) {  // among equal scores the lower group number first
        each_entry(m, q, lim, [&](uint32_t y, uint32_t w, uint32_t G) {
            const uint32_t v = y > lim ? 0xFFFFFFFF : 0xFFFFF - order(w);
            if (v >= c.hi) *x.o++ = G;
            else if (v >= c.lo) x.k[0] = v, x.k[1] = G, x.k += 2;
        });
    } else {
        if (q.reaches(lim)) {
            x = q.at ? split_entries(q.at, q.n, lim, c.hi, x) : split_notes(m, q, lim, c.hi, x);
        } else {
            for (uint32_t i = 0; i < m.nb; ++i) {
                if (((m.b0 + i) << 6) + 64 <= m.n) {
                    x = split_batch(m, i, lim, c.hi, x.o, x.k);
                } else {  // the user's last batch, not full
                    x = split_entries(B + NTMP, entries(m, i, lim, B + NTMP), lim, c.hi, x);
                }
            }
        }
        for (volatile tt_l1_ptr uint32_t* p = cand; p < x.k; p += 2) p[0] = (p[0] - lim) << 18 | (0x3FFFF - order(p[1] >> 19));
    }
    volatile tt_l1_ptr uint32_t* o = x.o;
    const uint32_t ns = o - o0, na = (x.k - cand) / 2, len = (ns * 4 + na * 8 + 15) & ~15u;
    for (volatile tt_l1_ptr uint32_t* p = cand; p < x.k; ++p) *o++ = *p;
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
        uint32_t n = 0, used = 0, busy[4] = {0, 0, 0, 0};
        uint16_t before[U];
        uint8_t round[U];
        Short q[U];
        for (uint32_t s = 0; s < ns; ++s) {
            const Mine m = mine(B, s, n);
            before[s] = n;
            round[s] = 0;
            q[s] = Short{(uint16_t)used, 0, m.nb > SMALL};
            for (uint32_t i = 0; i < m.nb; ++i) {
                cb_wait_front(VSB, 1);
                invalidate_l1_cache();
                const uint32_t t0 = clock();
                count(m, i, B + ADR + ring * 256, q[s]);
                busy[q[s].late] += clock() - t0, ++busy[2 + q[s].late];
                ring = (ring + 1) % ADRP;
                cb_pop_front(VSB, 1);
            }
            n += m.nb;
            if (s + 1 == ns) st[1] = clock();
            send_hist(m, B, tag(J.seq, 0));
            if (s + 1 < ns) q[s].compact();  // room for the next
            used += q[s].n;
        }
        st[2] = clock();
        for (uint32_t k = 0; k < 4; ++k) st[16 + k] = busy[k];
        st[6] = used, st[7] = 0;  // notes; looks at all scores of a user: no notes + (cut below the threshold << 8)
        for (uint32_t todo = (1u << ns) - 1, s = 0; todo; s = s + 1 == ns ? 0 : s + 1) {
            if (!(todo >> s & 1)) continue;
            const Mine m = mine(B, s, before[s]);
            volatile tt_l1_ptr uint32_t* p = W(B + CUT + m.u * 32);
            [[maybe_unused]] const uint32_t t0 = st[2];
            invalidate_l1_cache();
            if (p[7] != tag(J.seq, round[s] + 1) && !(V_GIVE_UP(t0, B + CUT + m.u * 32 + 28, tag(J.seq, round[s] + 1)))) continue;
            const Cut c{p[0], p[1], p[2], p[3] & 1, p[3] >> 1, p[4]};
            if (!(todo & (todo - 1))) st[3] = clock();
            if (m.nb > SMALL && !round[s]) st[7] += q[s].reaches(c.tie ? c.v : c.lo) ? 0 : q[s].late ? 0x100 : 1;
            // the first cut: notes that do not reach down to it are no use for later ones either. As entries if this is not all, or among equals
            if (!round[s]++ && q[s].late) {
                q[s].late = q[s].reaches(c.tie ? c.v : c.lo);
                if (q[s].late && (!c.fin || c.tie)) {
                    uint32_t a = B + SHORT;
                    for (uint32_t i = 0; i < s; ++i) a += (q[i].n + 3) * 8;  // prepare() writes up to three too many, and users come in any order
                    prepare(m, q[s], a);
                }
            }
            if (c.fin) {
                lists(m, c, B, LISTED | tag(J.seq, m.rel), q[s]);
                todo &= ~(1u << s);
            } else {
                count_again(m, c, q[s]);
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
