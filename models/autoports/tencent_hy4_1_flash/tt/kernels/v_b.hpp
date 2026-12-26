// K core, data movement B (NoC 1): histograms and lists of its share of the scores (v_count.hpp); alone for users on many cores and for more
// rounds of histograms
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_count.hpp"
namespace vs {
// f(score, batch * 64 + word, group in the pool) for the scores from lim on, even batches first
template <class F>
V_ONCE void each_entry(const Mine& m, uint32_t lim, F f) {
    const uint32_t tmp = arg(A_VB) + NTMP, n0 = (m.nb + 1 - m.odd(0)) >> 1;  // even ones
    for (uint32_t j = 0; j < m.nb; ++j) {
        const uint32_t i = j < n0 ? 2 * j + m.odd(0) : 2 * (j - n0) + 1 - m.odd(0);
        uint32_t a = tmp;
        for (uint32_t n = entries(m, i, lim, tmp); n; --n, a += 8) {
            const uint32_t y = W(a)[0], w = W(a)[1];
            f(y, w >> 19, w & GID);
        }
    }
}
V_ONCE inline void count_again(const Mine& m, const Cut& c) {
    const uint32_t chip = arg(A_CHIP);
    if (c.tie) {  // among equal scores (v) by the group's number, lower first
        each_entry(m, c.v, [&](uint32_t y, uint32_t w, uint32_t) {
            const uint32_t x = 0xFFFFF - (m.local(w) * 4 + chip);
            if (y == c.v && x >= c.lo && x < c.hi) ++hist[(x - c.lo) >> c.sh];
        });
    } else {
        each_entry(m, c.lo, [&](uint32_t y, uint32_t, uint32_t) { if (y < c.hi) ++hist[(y - c.lo) >> c.sh]; });
    }
}
// among equal scores (v) the lower group number first
V_ONCE inline void tie_lists(const Mine& m, const Cut& c, uint32_t B, uint32_t t) {
    uint32_t cand[2 * CAP], ns = 0;
    const uint32_t chip = arg(A_CHIP);
    noc_async_writes_flushed();
    Out x{W(B + LO), cand};
    each_entry(m, c.v, [&](uint32_t y, uint32_t w, uint32_t G) {
        const uint32_t v = y > c.v ? 0xFFFFFFFF : 0xFFFFF - (m.local(w) * 4 + chip);
        if (v >= c.hi) *x.o++ = G, ns += m.odd(w >> 6) ? 0x10000 : 1;
        else if (v >= c.lo) x.k[0] = v, x.k[1] = G, x.k += 2;
    });
    send_list(m, B + LO, m.rel % SELN, ns, cand, x, t);
}
void item(const Job& J) {
    static uint32_t ring = 0;
    const uint32_t B = arg(A_VB);
    volatile tt_l1_ptr uint32_t *st = W(B + STAMPS + (J.seq & 7) * 128 + 32), *h = W(B + SEGH);
    st[0] = clock();
    for (uint32_t pass = 0; ; ++pass) {
        wait_eq(B + SEGH + 12, tag(J.seq, pass));
        const uint32_t ns = h[0], last = h[1];
        volatile tt_l1_ptr uint32_t* y = W(B + BUSY);
        y[1] = *get_cb_tiles_acked_ptr(VSB);  // batches of this pass come after these
        (void)y[1];
        y[2] = tag(J.seq, pass);
        uint32_t before[U], round[U], n = 0, used = 0, busy[4] = {0, 0, 0, 0};
        Short q[U];
        for (uint32_t s = 0; s < ns; ++s) {
            const Mine m = mine(B, s, n);
            before[s] = n;
            round[s] = 0;
            q[s] = Short{used, 0, 1, m.two ? WANT2 : WANT};
            for (uint32_t i = 0; i < m.nb; ++i) {
                cb_wait_front(VSB, 1);
                if (m.two && m.odd(i)) {
                    while (invalidate_l1_cache(), y[3] <= n + i) {}  // A has counted it
                } else {
                    invalidate_l1_cache();
                    const uint32_t t0 = clock();
                    count(m, i, B + ADR + ring * 256, q[s]);
                    busy[q[s].late] += clock() - t0, ++busy[2 + q[s].late];
                }
                ring = (ring + 1) % ADRP;
                cb_pop_front(VSB, 1);
            }
            n += m.nb;
            if (s + 1 == ns) st[1] = clock();
            send_hist(m, B + HS, m.two ? m.rel * 2 : m.rel, tag(J.seq, 0));
            q[s].compact();  // room for the next
            used += q[s].n;
        }
        st[2] = clock();
        st[5] = clock();
        for (uint32_t k = 0; k < 4; ++k) st[16 + k] = busy[k];
        st[6] = used, st[7] = 0;  // notes; looks at all scores of a user: no notes + (cut below the threshold << 8)
        for (uint32_t todo = (1u << ns) - 1, s = 0; todo; s = s + 1 == ns ? 0 : s + 1) {
            if (!(todo >> s & 1)) continue;
            const Mine m = mine(B, s, before[s]);
            Cut c;
            if (!cut_here(B, m.u, tag(J.seq, round[s] + 1), c, st[2])) continue;
            if (!(todo & (todo - 1))) st[3] = clock();
            const bool first = !round[s]++, both = m.two && first, notes = first && reaches(q[s], c);  // after more rounds everything is made here
            if (!c.fin) {
                count_again(m, c);
                send_hist(m, B + HS, m.rel, tag(J.seq, round[s]));
                continue;
            }
            todo &= ~(1u << s);
            if (!c.tie) st[7] += notes ? 0 : q[s].late ? 0x100 : 1;
            if (c.tie) tie_lists(m, c, B, tag(J.seq, m.rel));
            else lists(m, c, q[s], notes, both ? 0 : 2, B + LO, B + NTMP, both ? m.rel * 2 : m.rel % SELN, tag(J.seq, both ? m.rel * 2 : m.rel));
        }
        st[4] = clock();
        noc_async_writes_flushed();
        W(B + BUSY)[0] = 0;
        if (last) break;
    }
}
}  // namespace vs
