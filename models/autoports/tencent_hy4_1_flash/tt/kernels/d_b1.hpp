// K core of the DSA layers, data movement B (NoC 1): passes the sums on, histogram and choice of the 511 best groups (with
// the HUB core), its half of the units
// d_b.hpp with three changes, each by its define: DSA_FAST, DSA_LISTS, KV_LATE. A file of its own, so that the 16 users' program, which takes write_key from d_b.hpp, keeps its binary
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_dm.h"
namespace dsa {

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

#ifdef DSA_FAST  // counts in this RISC's own memory; and every batch's highest score, so that the later passes look only into batches that can hold a chosen group
constexpr bool FAST = true;
alignas(4) static uint16_t cnt_[256];  // at most 64 x (2^20 / 4 / 4 / K / 64 + 1) = 2752 scores
static uint32_t top[64];
static_assert((1u << 20) / 16 / K / 64 + 2 < 64);
#else
constexpr bool FAST = false;
#endif
// tests: every path of the choice is counted, and a path never taken is a failure
enum Path : uint32_t { P_AGAIN, P_TIE, P_ABOVE, P_BELOW, P_WHOLE, P_CAND, P_PASSED, P_LOOKED, P_FULL, P_PARTIAL, P_FIRST };
constexpr uint32_t PATHS = 0xC8800;  // [Path] in the K block, behind the stamps
#ifdef DSA_COUNT
#define SEEN(p) (++W(B + PATHS)[p])
#else
#define SEEN(p) (void)0
#endif
// no score of the batch reaches the window: in tie mode the value is >= lo only for scores >= v, else only for scores >= lo
inline bool below(uint32_t i, const Win& c) {
#ifdef DSA_FAST
    const bool b = top[i] < (c.tie ? c.v : c.lo);
    if (b) SEEN(P_PASSED); else SEEN(P_LOOKED);
    return b;
#else
    return false;
#endif
}
inline void hist_first(uint32_t i, const Mine& m) {
#ifdef DSA_FAST
    if (i + 1 != m.batches) {
        volatile tt_l1_ptr uint32_t* p = batch(i);
        uint32_t t = 0;
        auto count = [&](uint32_t y) {
            int32_t b = (int32_t)(y - Y_LO) >> Y_SH;
            if ((uint32_t)b > 255) b = b < 0 ? 0 : 255;
            ++cnt_[b];
            if (y > t) t = y;
        };
        for (volatile tt_l1_ptr uint32_t* e = p + 64; p != e; p += 8) {  // eight loads first: they overlap
            const uint32_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4], a5 = p[5], a6 = p[6], a7 = p[7];
            count(a0); count(a1); count(a2); count(a3); count(a4); count(a5); count(a6); count(a7);
        }
        top[i] = t;
        SEEN(P_FULL);
        return;
    }
    top[i] = 0xFFFFFFFF;  // the last batch has places without a group: always looked at
    SEEN(P_PARTIAL);
#endif
    volatile tt_l1_ptr uint32_t *p = batch(i), *h = W(B + HOWN);
    const bool last = i + 1 == m.batches;
    for (uint32_t w = 0; w < 64; ++w) {
        if (last && m.local(i, w) >= m.n) continue;
        int32_t b = (int32_t)(p[w] - Y_LO) >> Y_SH;
        if ((uint32_t)b > 255) b = b < 0 ? 0 : 255;
#ifdef DSA_FAST
        ++cnt_[b];
#else
        ++h[b];
#endif
    }
}
// the value a score is compared by: itself, or among equal scores (tie mode) the group id, lower first
D_ONCE inline bool value(const Win& c, uint32_t y, uint32_t g, uint32_t& x) {
    x = y;
    if (c.tie) {
        if (y < c.v) return false;
        x = y > c.v ? 0xFFFFFFFF : 0xFFFFF - g;
    }
    return x >= c.lo;
}
D_ONCE inline void hist_again(const Win& c, const Mine& m) {
    volatile tt_l1_ptr uint32_t* h = W(B + HOWN);
    for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
    for (uint32_t i = 0; i < m.batches; ++i) {
        if (below(i, c)) continue;
        volatile tt_l1_ptr uint32_t* p = batch(i);
        for (uint32_t w = 0; w < 64; ++w) {
            if (FAST && p[w] < (c.tie ? c.v : c.lo)) continue;
            const uint32_t g = m.local(i, w);
            uint32_t x;
            if (g < m.n && value(c, p[w], g * 4 + chip, x) && x < c.hi) ++h[(x - c.lo) >> c.sh];
        }
    }
}
D_ONCE inline void send_hist() {
    noc_async_write(B + HOWN, kat(HUB, B + HIN + me * 1024), 1024);
    count_behind(kat(HUB, B + C_HIST));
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
        noc_async_write(B + HSUM, at(l0, LB + lx2(gen)), 1024);
        count_behind(at(l0, LB + L_OWN + 32));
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
        const uint32_t top = c.lo + ((b + 1) << c.sh);  // not above the window's own end: what lies there is counted already
        if (!(first && b == 255) && top < c.hi) c.hi = top;
        if (first && b == 255) SEEN(P_ABOVE);
        if (first && b == 0) SEEN(P_BELOW);
        if (!first) SEEN(P_AGAIN);
        c.need -= above;
        c.n = x;
        c.lo = lo;
        if (x == c.need) {  // the whole bucket is wanted
            c.hi = lo;
            c.n = 0;
            c.fin = 1;
            SEEN(P_WHOLE);
        } else if (x <= CAP && !open && c.sh <= 14) {
            c.fin = 1;
        } else if (c.sh == 0) {  // more than CAP equal scores: go on by group id
            c.tie = 1;
            SEEN(P_TIE);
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
#ifdef DSA_LISTS  // the candidates go to the other chips first: every unit waits for the second list, and that one for them
    constexpr bool FIRST = true;
#else
    constexpr bool FIRST = false;
#endif
    auto candidates = [&]() {  // this chip's candidates, to all chips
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
        count_behind(at(l1, LB + L_OWN + 48));
    };
    if (cand) SEEN(P_CAND);
    if (FIRST && cand) SEEN(P_FIRST), candidates();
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
    // this core gets its own multicast too, up to 3 words behind the list included: only when it has landed may the list go on
    wait_for(B + C_L1, seq);
    st[7] = get_timestamp_32b();
    const uint32_t from = n;
    if (cand) {
        if (!FIRST) candidates();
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
    noc_async_write_barrier();  // the first list's multicasts have arrived everywhere: see to_k
    // the two parts are far apart: header first, then the rest of the list with the flag
    const uint32_t a0 = (from * 4) & ~15u;
    to_k(B + LST + a0, B + LST + a0, (n * 4 - a0 + 15) & ~15u, B + C_L2, seq, B + FLAG_B, true, B + HDR2);
    st[8] = get_timestamp_32b();
}

inline void start() {
    me = get_arg_val<uint32_t>(0), B = arg(A_B), chip = arg(A_CHIP);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* s = W(B + SAVE);
    cuts = s[0], hists = s[1], rounds = s[2], cmds = s[3], ambs = s[4], axs = s[5], sels = s[6];
}
inline void finish() {
    volatile tt_l1_ptr uint32_t* s = W(B + SAVE);
    s[0] = cuts, s[1] = hists, s[2] = rounds, s[3] = cmds, s[4] = ambs, s[5] = axs, s[6] = sels;
}
// 128 fp32 values at src -> key k of a bfp8 page read to `page`, and its bytes to DRAM. Rounded to nearest; never a negative
// zero, which the unpacker reads as a huge number
void write_key(uint32_t src, uint32_t k, uint64_t dram, uint32_t page) {
    noc_async_read(dram, page, KEYPAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t g = 0; g < 8; ++g) {
        volatile tt_l1_ptr uint32_t* v = W(src + g * 64);
        const uint32_t tile = page + (g >> 1) * 544, f = g & 1;
        volatile tt_l1_ptr uint8_t *ex = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile + f * 16), *m = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile + 32 + f * 256 + k * 16);
        uint32_t top = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t e = v[i] >> 23 & 0xFF;
            if (e > top) top = e;
        }
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t x = v[i], e = x >> 23 & 0xFF, d = top - e;
            uint32_t y = e == 0 || d > 7 ? 0 : (((x & 0x7FFFFF) | 0x800000) + (1u << (16 + d))) >> (17 + d);
            if (y > 127) y = 127;
            m[i] = y ? y | (x >> 31) << 7 : 0;
        }
        ex[k] = top;
    }
    (void)*reinterpret_cast<volatile tt_l1_ptr uint8_t*>(page + 3 * 544 + 16 + k);
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t t = (g >> 1) * 544, a = t + (g & 1) * 16, d = t + 32 + (g & 1) * 256 + k * 16;
        noc_async_write_one_packet(page + a, dram + a, 16);
        noc_async_write_one_packet(page + d, dram + d, 16);
    }
}
// core KC of the layer, on the group's chip: keeps the new token's key; with the group's last token the pooled key, appended
void keys(const Job& J, uint32_t p) {  // p: the pool block
    const uint32_t r = J.pos & 3, own = J.pos >> 2;
    take(SB);
    invalidate_l1_cache();
    const uint32_t pg = J.sub * 16 + J.slot;
    const uint64_t part = get_noc_addr_from_bank_id<true>(pg & 7, arg(A_PART) + (pg >> 3) * PARTPAGE);
    noc_async_write_one_packet(B + TKOUT, part + r * 256, 256);
    if (r != 3) return;
    noc_async_read(part, B + TKP, 768);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < 4; ++i) {  // token i in row 4 i of four [16 x 32] tiles
        volatile tt_l1_ptr uint32_t* s = W(i == 3 ? B + TKOUT : B + TKP + i * 256);
        for (uint32_t p = 0; p < 8; ++p) {
            volatile tt_l1_ptr uint32_t* d = W(B + TKS + p * 512 + i * 128);
            for (uint32_t w = 0; w < 8; ++w) d[w] = s[p * 8 + w];
        }
    }
    (void)*W(B + TKS + 4092);
    *W(B + C_TKS) = J.seq;
    take(SB);
    write_key(B + KEYO, own >> 2 & 15, get_noc_addr_from_bank_id<true>(p & 7, arg(A_KEY) + J.sub * arg(A_KEYS) + (p >> 3) * KEYPAGE), B + KG);
}
void item(const Job& J) {
    seq = J.seq;
    const uint32_t LB = arg(A_L);
    volatile tt_l1_ptr uint32_t* h = W(B + HOWN);
    volatile tt_l1_ptr uint32_t* st = W(B + STAMPS + (seq - 1 & 7) * 192 + 64);
    const uint32_t pos = J.pos, own = pos >> 2, lat = arg(A_LAT) + J.sub * arg(A_LATS);
    const bool mine = (own & 3) == chip, sel = own > PRIOR;
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PT);
    wait_for(B + C_PT, seq);
    const uint32_t ownG = pt[pos >> 8] * 16 + (own >> 2 & 15);
    Mine m{0, groups_of(own, chip)};
    const uint32_t nb = (m.n + 15) >> 4;
    if (sel) {
        m.batches = ((nb > me ? (nb - me + K - 1) / K : 0) + 3) >> 2;
#ifdef DSA_FAST
        for (uint32_t i = 0; i < 256; i += 4) cnt_[i] = cnt_[i + 1] = cnt_[i + 2] = cnt_[i + 3] = 0;
#else
        for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
#endif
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
#ifdef KV_LATE  // HOME writes the new token's latents to DRAM behind its histogram: the barrier in front of that is for its multicast only, and the hub waits for it
    constexpr bool LATE = true;
#else
    constexpr bool LATE = false;
#endif
    auto own_latents = [&]() {
#ifdef KV_HOLD  // tests: the writes come much later than they could
        for (const uint32_t t = get_timestamp_32b(); get_timestamp_32b() - t < KV_HOLD;);
#endif
        const uint64_t a = get_noc_addr_from_bank_id<true>(ownG & 7, lat + (ownG >> 3) * GROUP + (pos & 3) * 32);
        for (uint32_t i = 0; i < PIECES; ++i) noc_async_write_one_packet(B + ROWOUT + i * 32, a + i * 128, 32);
    };
    // sums of the W cores' parts
    if (me < 20) {
        take(SB);
        if (me < 8) {
            const uint32_t lane = arg(A_LXY + (me & 1));
            for (uint32_t i = 0; i < 4; ++i) noc_async_write_one_packet(B + SUMOUT + i * 32, at(lane, LB + LX0 + chip * 512 + i * 128 + (me >> 1) * 32), 32);
            count_behind(at(lane, LB + L_OWN));
        } else if (me < 17) {
            noc_async_write_one_packet(B + SUMOUT, kat(HOME, B + HOMEIN + (me - 8) * 256), 256);
            count_behind(kat(HOME, B + C_HOME));
        } else if (me < WCORE) {  // the token key, two halves
            if (mine) {
                noc_async_write_one_packet(B + SUMOUT, kat(J.sub, B + TKIN + (me - 17) * 256), 256);
                count_behind(kat(J.sub, B + C_TK));
            }
        } else if (me == WCORE) {  // head weights: value h in row h, for the 8 lanes of the even columns
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t *w = W(B + SUMOUT), *o = W(B + SUMOUT + 1024);
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t x = w[r];
                for (uint32_t c = 0; c < 16; c += 2) o[r * 16 + c] = x;
            }
            (void)o[254];
            to_k(B + SUMOUT + 1024, B + WTILE, 1024, B + C_W, seq, B + FLAG_B, true);
            noc_async_write_barrier();  // HOME's multicast crosses this one's routers: only when this one is over
            noc_semaphore_inc(kat(HOME, B + C_SENT), 1);
        }
    } else if (me == HOME) {
        take(SB);
        wait_for(B + C_SENT, seq);
        to_k(B + ROWOUT, B + ROW, 1152, B + C_ROW, seq, B + FLAG_B, true);
        if (mine && !(LATE && sel)) own_latents();
    }
    st[1] = get_timestamp_32b();
    if (sel) {
        for (uint32_t i = 0; i < m.batches; ++i) {
            take(SB);
            invalidate_l1_cache();
            hist_first(i, m);
        }
#ifdef DSA_FAST
        for (uint32_t i = 0; i < 256; i += 4) {
            const uint32_t a = cnt_[i], b = cnt_[i + 1], c = cnt_[i + 2], d = cnt_[i + 3];
            h[i] = a; h[i + 1] = b; h[i + 2] = c; h[i + 3] = d;
        }
        (void)h[255];
#endif
        st[2] = get_timestamp_32b();  // scored
        if (me == HOME) noc_async_write_barrier();  // HUB multicasts the cut when it has all histograms: this core's multicast must be over
        send_hist();
        if (LATE && mine && me == HOME) own_latents();  // complete before this core's next item: the barrier at the end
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
            if (below(i, c)) continue;
            volatile tt_l1_ptr uint32_t* p = batch(i);
            for (uint32_t w = 0; w < 64; ++w) {
                const uint32_t y = p[w];
                if (FAST ? y < (c.tie ? c.v : c.lo) : y < c.lo && !c.tie) continue;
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
        count_behind(kat(HUB, B + C_SEL));
        if (c.n) {
            noc_async_write(B + AMBOUT, kat(HUB, B + AMBIN + me * AMBS), 16 + na * 8);
            count_behind(kat(HUB, B + C_AMB));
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
    if (mine && me == J.sub) keys(J, ownG >> 4);
    take(SB);  // the compute threads are done with this item
    noc_async_write_barrier();
}
}  // namespace dsa
