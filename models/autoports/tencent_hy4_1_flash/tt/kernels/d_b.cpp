// K core of the DSA layers, data movement B (NoC 1): passes the sums on, histogram and choice of the 511 best groups (with
// the HUB core), its half of the units
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_dm.h"
using namespace dsa;

static uint32_t B, me, chip, seq;
static uint32_t cuts = 0, hists = 0, rounds = 0, cmds = 0, ambs = 0, axs = 0, sels = 0;  // counters that go on over the items
struct Win { uint32_t lo, hi, sh, fin, n, need, tie, v; };

// the scores of this core: batches of 4 blocks, word w of a batch: block 2 (w & 1) + (w >> 5), key (w & 14) + (w >> 4 & 1)
struct Mine {
    uint32_t batches, n;  // n: groups of the chip
    inline uint32_t local(uint32_t i, uint32_t w) const {  // its group on this chip, >= n: no such group
        return ((me + ((i << 2) + ((w & 1) << 1) + (w >> 5)) * K) << 4) + (w & 14) + (w >> 4 & 1);
    }
};
inline volatile tt_l1_ptr uint32_t* batch(uint32_t i) { return W(B + SCORES + i * 256); }

inline void hist_first(uint32_t i, const Mine& m) {
    volatile tt_l1_ptr uint32_t *p = batch(i), *h = W(B + HOWN);
    const bool last = i + 1 == m.batches;
    for (uint32_t w = 0; w < 64; ++w) {
        if (last && m.local(i, w) >= m.n) continue;
        int32_t b = (int32_t)(p[w] - Y_LO) >> Y_SH;
        if ((uint32_t)b > 255) b = b < 0 ? 0 : 255;
        ++h[b];
    }
}
// the value a score is compared by: itself, or among equal scores (tie mode) the group id, lower first
inline bool value(const Win& c, uint32_t y, uint32_t g, uint32_t& x) {
    x = y;
    if (c.tie) {
        if (y < c.v) return false;
        x = y > c.v ? 0xFFFFFFFF : 0xFFFFF - g;
    }
    return x >= c.lo;
}
inline void hist_again(const Win& c, const Mine& m) {
    volatile tt_l1_ptr uint32_t* h = W(B + HOWN);
    for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
    for (uint32_t i = 0; i < m.batches; ++i) {
        volatile tt_l1_ptr uint32_t* p = batch(i);
        for (uint32_t w = 0; w < 64; ++w) {
            const uint32_t g = m.local(i, w);
            uint32_t x;
            if (g < m.n && value(c, p[w], g * 4 + chip, x) && x < c.hi) ++h[(x - c.lo) >> c.sh];
        }
    }
}
inline void send_hist() {
    noc_async_write(B + HOWN, kat(HUB, B + HIN + me * 1024), 1024);
    noc_semaphore_inc(kat(HUB, B + C_HIST), 1);
    noc_async_writes_flushed();
}
inline void command(uint32_t type, uint32_t gen) {
    W(B + CMD)[1] = type;
    W(B + CMD)[2] = gen;
    (void)W(B + CMD)[2];
    W(B + CMD)[0] = ++cmds;
}
// HUB: one histogram of all chips -> the next window. Returns when the cut is known to CAP candidates
void hub_cut(const Mine& m, uint32_t stamp) {
    Win c{Y_LO, 0xFFFFFFFF, Y_SH, 0, 0, PRIOR, 0, 0};
    volatile tt_l1_ptr uint32_t* st = W(stamp);
    for (bool first = true;; first = false) {
        wait_for(B + C_HIST, hists += K);
        if (first) st[4] = get_timestamp_32b();
        command(1, 0);
        take(SB);
        const uint32_t gen = rounds & 1, l0 = arg(A_LXY), LB = arg(A_L);
        noc_async_write(B + HSUM, at(l0, LB + LX2), 1024);
        noc_semaphore_inc(at(l0, LB + L_OWN + 32), 1);
        noc_async_write(B + HSUM, get_noc_addr(B + HXIN + (gen * 4 + chip) * 1024), 1024);
        ++rounds;
        for (uint32_t i = 0; i < 4; ++i) {
            if (i != chip) wait_for(B + C_HX + 16 * i, rounds);
        }
        noc_async_write_barrier();
        if (first) st[5] = get_timestamp_32b();
        command(2, gen);
        take(SB);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* h = W(B + HTOT);
        uint32_t b = 256, above = 0, x = 0;
        while (b) {
            x = h[--b];
            if (above + x >= c.need) break;
            above += x;
        }
        const bool open = first && (b == 0 || b == 255);  // the first window's ends take everything beyond them
        const uint32_t lo = first && b == 0 ? 0 : c.lo + (b << c.sh);
        if (!(first && b == 255)) c.hi = c.lo + ((b + 1) << c.sh);
        c.need -= above;
        c.n = x;
        c.lo = lo;
        if (x == c.need) {  // the whole bucket is wanted
            c.hi = lo;
            c.n = 0;
            c.fin = 1;
        } else if (x <= CAP && !open && c.sh <= 14) {
            c.fin = 1;
        } else if (c.sh == 0) {  // more than CAP equal scores: go on by group id
            c.tie = 1;
            c.v = lo;
            c.lo = 0;
            c.hi = 1 << 20;
            c.sh = 12;
        } else {
            c.sh = open ? 23 : c.sh > 8 ? c.sh - 8 : 0;
        }
        volatile tt_l1_ptr uint32_t* o = W(B + SELOUT);  // free until the lists are made
        o[0] = c.lo; o[1] = c.hi; o[2] = c.sh; o[3] = c.fin; o[4] = c.n; o[5] = c.need; o[6] = c.tie; o[7] = c.v;
        (void)o[7];
        to_k(B + SELOUT, B + CUT, 32, B + C_CUT, cuts + 1, B + FLAG_B, true);
        if (c.fin) break;
        wait_for(B + C_CUT, ++cuts);  // the other cores' way: this core's scores again
        hist_again(c, m);
        send_hist();
    }
    command(3, 0);
    st[6] = get_timestamp_32b();
}
// the k-th largest of n distinct values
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
        // a[lo..j] >= x >= a[j+1..hi]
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
void header(uint32_t m, uint32_t own) {
    volatile tt_l1_ptr uint32_t* h = W(B + HDR2);
    h[0] = m;
    h[1] = own ? own + 4 * (m - 1) : 4 * m;
    (void)h[1];
}
// HUB: joins the cores' lists; then the candidates of all chips, and the second list with the exact rest and the own group
void hub_lists(uint32_t pos, uint32_t ownG, uint32_t stamp) {
    volatile tt_l1_ptr uint32_t *l = W(B + LST), *cut = W(B + CUT), *st = W(stamp);
    const uint32_t cand = cut[4], need = cut[5], gen = axs & 1;
    wait_for(B + C_SEL, sels += K);
    uint32_t n = 0;
    for (uint32_t c = 0; c < K; ++c) {
        volatile tt_l1_ptr uint32_t* s = W(B + SELIN + c * SELS);
        const uint32_t k = s[0];
        for (uint32_t i = 0; i < k; ++i) l[n++] = s[4 + i];
    }
    W(B + HDR1)[0] = n;
    (void)W(B + HDR1)[0];
    to_k(B + HDR1, B + HDR1, 16 + ((n * 4 + 15) & ~15u), B + C_L1, seq, B + FLAG_B, true);
    st[7] = get_timestamp_32b();
    const uint32_t from = n;
    if (cand) {
        wait_for(B + C_AMB, ambs += K);
        volatile tt_l1_ptr uint32_t* x = W(B + AXIN + (gen * 4 + chip) * AXS);
        uint32_t k = 0;
        for (uint32_t c = 0; c < K; ++c) {
            volatile tt_l1_ptr uint32_t* s = W(B + AMBIN + c * AMBS);
            for (uint32_t i = 0, e = s[0]; i < e; ++i) x[4 + k++] = s[4 + 2 * i];
        }
        x[0] = k;
        (void)x[0];
        const uint32_t l1 = arg(A_LXY + 1), LB = arg(A_L);
        noc_async_write(B + AXIN + (gen * 4 + chip) * AXS, at(l1, LB + LX3), 16 + CAP * 4);
        noc_semaphore_inc(at(l1, LB + L_OWN + 48), 1);
        uint32_t a[CAP], t = 0;
        ++axs;
        for (uint32_t i = 0; i < 4; ++i) {
            if (i != chip) wait_for(B + C_AX + 16 * i, axs);
            volatile tt_l1_ptr uint32_t* y = W(B + AXIN + (gen * 4 + i) * AXS);
            for (uint32_t j = 0, e = y[0]; j < e && t < CAP; ++j) a[t++] = y[4 + j];
        }
        const uint32_t th = kth(a, t, need);
        for (uint32_t c = 0; c < K; ++c) {
            volatile tt_l1_ptr uint32_t* s = W(B + AMBIN + c * AMBS);
            for (uint32_t i = 0, e = s[0]; i < e; ++i) {
                if (s[4 + 2 * i] >= th) l[n++] = s[5 + 2 * i];
            }
        }
    }
    const bool mine = (pos >> 2 & 3) == chip;
    if (mine) l[n++] = ownG;
    header(n, mine ? (pos & 3) + 1 : 0);
    noc_async_writes_flushed();
    // the two parts are far apart: header first, then the rest of the list with the flag
    to_k(B + HDR2, B + HDR2, 16, B + FLAG_A, 0, B + FLAG_B, true);
    const uint32_t a0 = (from * 4) & ~15u;
    to_k(B + LST + a0, B + LST + a0, (n * 4 - a0 + 15) & ~15u, B + C_L2, seq, B + FLAG_B, true);
    st[8] = get_timestamp_32b();
}

void kernel_main() {
    me = get_arg_val<uint32_t>(0), B = arg(A_B), chip = arg(A_CHIP);
    const uint32_t N = arg(A_N), LB = arg(A_L);
    volatile tt_l1_ptr uint32_t* h = W(B + HOWN);
    for (uint32_t it = 0; it < N; ++it) {
        seq = it + 1;
        volatile tt_l1_ptr uint32_t *t = W(B + TABLE + it * 32), *st = W(B + STAMPS + it * 192 + 64);
        const uint32_t pos = t[T_POS], own = pos >> 2, lat = t[T_LAT];
        const bool mine = (own & 3) == chip, sel = own > PRIOR;
        volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PT + t[T_SLOT] * 8192);
        const uint32_t ownG = pt[pos >> 8] * 16 + (own >> 2 & 15);
        Mine m{0, groups_of(own, chip)};
        const uint32_t nb = (m.n + 15) >> 4;
        if (sel) {
            m.batches = ((nb > me ? (nb - me + K - 1) / K : 0) + 3) >> 2;
            for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
        } else {  // everything is attended to
            volatile tt_l1_ptr uint32_t* l = W(B + LST);
            uint32_t k = 0;
            for (; k < m.n; ++k) l[k] = pt[k >> 4] * 16 + (k & 15);
            W(B + HDR1)[0] = k;
            if (mine) l[k++] = ownG;
            header(k, mine ? (pos & 3) + 1 : 0);
            *W(B + C_L1) = seq;
            *W(B + C_L2) = seq;
        }
        st[0] = get_timestamp_32b();
        // sums of the W cores' parts
        if (me < 20) {
            take(SB);
            if (me < 8) {
                const uint32_t lane = arg(A_LXY + (me & 1));
                for (uint32_t i = 0; i < 4; ++i) noc_async_write_one_packet(B + SUMOUT + i * 32, at(lane, LB + LX0 + chip * 512 + i * 128 + (me >> 1) * 32), 32);
                noc_semaphore_inc(at(lane, LB + L_OWN), 1);
            } else if (me < 17) {
                noc_async_write_one_packet(B + SUMOUT, kat(HOME, B + HOMEIN + (me - 8) * 256), 256);
                noc_semaphore_inc(kat(HOME, B + C_HOME), 1);
            } else if (me == WCORE) {  // head weights: value h in row h, for the 8 lanes of the even columns
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t *w = W(B + SUMOUT), *o = W(B + SUMOUT + 1024);
                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t x = w[r];
                    for (uint32_t c = 0; c < 16; c += 2) o[r * 16 + c] = x;
                }
                (void)o[254];
                to_k(B + SUMOUT + 1024, B + WTILE, 1024, B + C_W, seq, B + FLAG_B, true);
            }
        } else if (me == HOME) {
            take(SB);
            to_k(B + ROWOUT, B + ROW, 1152, B + C_ROW, seq, B + FLAG_B, true);
            if (mine) {
                const uint64_t a = get_noc_addr_from_bank_id<true>(ownG & 7, lat + (ownG >> 3) * GROUP + (pos & 3) * 32);
                for (uint32_t i = 0; i < PIECES; ++i) noc_async_write_one_packet(B + ROWOUT + i * 32, a + i * 128, 32);
            }
        }
        st[1] = get_timestamp_32b();
        if (sel) {
            for (uint32_t i = 0; i < m.batches; ++i) {
                take(SB);
                invalidate_l1_cache();
                hist_first(i, m);
            }
            st[2] = get_timestamp_32b();  // scored
            send_hist();
            if (me == HUB) {
                hub_cut(m, (uint32_t)st);
                ++cuts;
            }
            volatile tt_l1_ptr uint32_t* cp = W(B + CUT);
            Win c;
            for (;;) {
                if (me != HUB) ++cuts;
                wait_for(B + C_CUT, cuts);
                invalidate_l1_cache();
                c = Win{cp[0], cp[1], cp[2], cp[3], cp[4], cp[5], cp[6], cp[7]};
                if (c.fin) break;
                hist_again(c, m);
                send_hist();
            }
            // lists: certainly chosen (group in the pool), candidates (order value, group in the pool)
            volatile tt_l1_ptr uint32_t *so = W(B + SELOUT), *ao = W(B + AMBOUT);
            uint32_t ns = 0, na = 0;
            for (uint32_t i = 0; i < m.batches; ++i) {
                volatile tt_l1_ptr uint32_t* p = batch(i);
                for (uint32_t w = 0; w < 64; ++w) {
                    const uint32_t y = p[w];
                    if (y < c.lo && !c.tie) continue;
                    const uint32_t g = m.local(i, w);
                    uint32_t x;
                    if (g >= m.n || !value(c, y, g * 4 + chip, x)) continue;
                    const uint32_t G = pt[g >> 4] * 16 + (g & 15);
                    if (x >= c.hi) {
                        so[4 + ns++] = G;
                    } else {
                        ao[4 + 2 * na] = c.tie ? x : (x - c.lo) << 18 | (0x3FFFF - (g * 4 + chip));
                        ao[5 + 2 * na++] = G;
                    }
                }
            }
            so[0] = ns;
            ao[0] = na;
            (void)ao[0];
            noc_async_write(B + SELOUT, kat(HUB, B + SELIN + me * SELS), 16 + ns * 4);
            noc_semaphore_inc(kat(HUB, B + C_SEL), 1);
            if (c.n) {
                noc_async_write(B + AMBOUT, kat(HUB, B + AMBIN + me * AMBS), 16 + na * 8);
                noc_semaphore_inc(kat(HUB, B + C_AMB), 1);
            }
            noc_async_writes_flushed();
            st[3] = get_timestamp_32b();  // lists sent
            if (me == HUB) hub_lists(pos, ownG, (uint32_t)st);
        }
        Units u{B, me, 1, DONE_B, lat, seq};
        u.run(pos, mine, DONE_A);
        st[9] = get_timestamp_32b();
        if (me < COLS) send_columns(B, me, 1);
        st[10] = get_timestamp_32b();
        take(SB);
        noc_async_writes_flushed();
    }
    noc_async_full_barrier();
}
