// user core, one data-movement RISC: the query to the user's K cores, the cut of its histogram over all chips, its lists
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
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
struct User {
    uint32_t B, seq, me, chip, lane, cores, cmds = 0, sent = 0;
    bool two;  // both data-movement RISCs of its K cores send: histograms and lists of the even and of the odd batches
    uint32_t xy[K];
    volatile tt_l1_ptr uint32_t* st;
    inline void put(uint32_t src, uint64_t dst, uint32_t len) const { noc_async_write_one_packet(src, dst, len); }
    void command(uint32_t faces, uint32_t from, uint32_t to, uint32_t rows = 0) {
        volatile tt_l1_ptr uint32_t* c = W(B + CMD + (++cmds & 1) * 16);
        c[0] = faces | rows << 8, c[1] = from, c[2] = to;
        (void)c[2];
        c[3] = tag(seq, cmds);
    }
    void sum(uint32_t faces, uint32_t from, uint32_t to, uint32_t rows = 0) {  // rows: 1 + the input face that the sums of the result's rows go to
        command(faces, from, to, rows);
        cb_wait_front(VR, 1);
        cb_pop_front(VR, 1);
        invalidate_l1_cache();
    }
    // a packet for this user's core on the other chips, to the place it has here
    void to_chips(uint32_t src, uint32_t len, bool last) {
        const uint32_t L = arg(A_VL), i = me >> 1, k = last ? 2 : sent & 1;
        volatile tt_l1_ptr uint32_t* d = W(B + UCUT);  // free: its last use has left
        put(src, at(lane, last ? L + LCAND + i * AXS : L + LSLOT + (i * 2 + k) * 1024), len);
        noc_async_writes_flushed();
        d[0] = src, d[1] = len, d[2] = last, d[3] = tag(seq, sent++);
        (void)d[3];
        put(B + UCUT, at(lane, L + LDESC + (i * 4 + k) * 16), 16);
        noc_async_writes_flushed();
    }
    void cut_to(uint32_t r) const { put(B + UCUT, at(xy[r], arg(A_VB) + CUT + me * 32), 32); }
    // rounds of histograms until the cut is known to CAP candidates: their number and how many of them are wanted
    // Returns whether the first histogram was enough
    bool cut(uint32_t& cand, uint32_t& need) {
        uint32_t lo = YLO, hi = 0xFFFFFFFF, sh = YSH, tie = 0, v = 0;
        need = PRIOR;
        for (uint32_t round = 0; ; ++round) {
            const uint32_t faces = two && !round ? cores * 2 : cores;
            for (uint32_t r = 0; r < faces; ++r) wait_eq(B + HIN + r * 1024 + 1020, tag(seq, round));
            if (!round) st[2] = clock();
            const uint32_t in = B + HX + (round & 1) * 4096, own = in + chip * 1024;
            sum(faces, B + HIN, own);
            W(own)[255] = tag(seq, round);
            (void)W(own)[255];
            to_chips(own, 1024, false);
            for (uint32_t c = 0; c < 4; ++c) wait_eq(in + c * 1024 + 1020, tag(seq, round));
            if (!round) st[3] = clock();
            sum(4, in, B + HTOT, chip + 1);
            // from the top: rows of 32 buckets, their sums in own (the last row's holds the tags: added up here), then one by one
            volatile tt_l1_ptr uint32_t *h = W(B + HTOT), *rows = W(own);
            h[252] = h[253] = h[254] = h[255] = 0;
            uint32_t above = 0, i = 16, x = 0, b, s = 0;
            for (uint32_t k = 240; k < 252; k += 4) {
                const uint32_t a0 = h[k], a1 = h[k + 1], a2 = h[k + 2], a3 = h[k + 3];
                s += (a0 >> 16) + (a1 >> 16) + (a2 >> 16) + (a3 >> 16) + (a0 & 0xFFFF) + (a1 & 0xFFFF) + (a2 & 0xFFFF) + (a3 & 0xFFFF);
            }
            while (above + s < need) {
                above += s;
                if (!--i) break;
                s = rows[(i - 1) * 16];
            }
            volatile tt_l1_ptr uint16_t* g = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + HTOT);
            for (b = i * 32; b;) {
                x = g[--b];
                if (above + x >= need) break;
                above += x;
            }
            const bool first = round == 0, open = first && (b == 0 || b == BINS - 1);
            const uint32_t from = first && b == 0 ? 0 : lo + (b << sh);
            const uint32_t end = lo + ((b + 1) << sh);  // the last bucket of a window can reach beyond it
            if (!(first && b == BINS - 1) && end < hi) hi = end;
            need -= above;
            cand = x;
            lo = from;
            uint32_t fin = 0;
            if (x == need) {  // the whole bucket is wanted
                hi = lo;
                cand = 0;
                fin = 1;
            } else if (x <= CAP && !open && sh <= 14) {
                fin = 1;
            } else if (sh == 0) {  // more than CAP equal scores: go on by group number
                tie = 1;
                v = lo;
                lo = 0;
                hi = 1 << 20;
                sh = 12;
            } else {
                sh = open ? 23 : sh > 8 ? sh - 8 : 0;
            }
            volatile tt_l1_ptr uint32_t* o = W(B + UCUT);
            o[0] = lo, o[1] = hi, o[2] = sh, o[3] = fin | tie << 1, o[4] = v, o[5] = round, o[7] = tag(seq, round + 1);
            (void)o[7];
            // lists come to SELN places: more cores than that wait for theirs
            for (uint32_t r = 0; r < cores && !(fin && r >= SELN); ++r) cut_to(r);
            if (!round) st[4] = clock();
            if (fin) return !round;
            noc_async_writes_flushed();
        }
    }
};
void item(const Job& J) {
    const uint32_t me = get_arg_val<uint32_t>(0), B = arg(A_VU), chip = arg(A_CHIP), pos = J.pos[me], own = pos >> 2;
    volatile tt_l1_ptr uint32_t *st = W(B + UST + (J.seq & 3) * 64), *l = W(B + LST), *h1 = W(B + HDR1), *h2 = W(B + HDR2);
    for (uint32_t i = 0; i < 12; ++i) st[i] = 0;
    st[0] = clock();
    uint32_t n = 0;
    auto done = [&](uint32_t a) { *W(B + a) = J.seq; };
    auto header = [&](uint32_t part) {  // part: tokens of the own group, 0: it lives on another chip
        h2[0] = n;
        h2[1] = part ? part + 4 * (n - 1) : 4 * n;
        (void)h2[1];
        done(C_L2);
    };
    if ((int32_t)pos < 0) {
        h1[0] = 0;
        done(C_L1);
        return header(0);
    }
    const uint32_t e = (pos >> 8) * 2, part = (own & 3) == chip ? (pos & 3) + 1 : 0;
    noc_async_read(pt_at(J.slot[me], 0), B + PTB, 64);
    noc_async_read(pt_at(J.slot[me], e & ~63u), B + PTB + 64, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PTB);
    const uint32_t ownG = pt[32 + (e & 63) / 2] * 16 + (own >> 2 & 15);
    if (own <= PRIOR) {  // everything is attended to
        for (const uint32_t g = groups_of(own, chip); n < g; ++n) l[n] = pt[n >> 4] * 16 + (n & 15);
        h1[0] = n;
        (void)h1[0];
        done(C_L1);
        if (part) l[n++] = ownG;
        return header(part);
    }
    User u;
    u.B = B, u.seq = J.seq, u.me = me, u.chip = chip, u.lane = arg(A_LXY + (me & 1)), u.st = st;
    uint32_t nb, a = 0, z = pass_end(J.pos, 0, chip, nb);
    while (z <= me) a = z, z = pass_end(J.pos, z, chip, nb);
    for (z = 0; a < me; ++a) z += batches_of(J.pos[a], chip);
    a = z + batches_of(pos, chip);  // the user's batches: z .. a - 1
    u.cores = 0;
    for (uint32_t c = 0; c < K; ++c) {
        const uint32_t p = core_begin(nb, c), q = core_begin(nb, c + 1);
        if (p < q && p < a && q > z) u.xy[u.cores++] = arg(A_KXY + c);
    }
    u.two = shared(nb, u.cores);
    // the query with the weight tile: value h in row h, the even columns
    volatile tt_l1_ptr uint32_t* w = W(B + UQ + WQ);
    wait_eq(B + V_IN, J.seq);
    st[1] = clock();
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t x = W(B + UW)[r];
        for (uint32_t c = 0; c < 16; c += 2) w[r * 16 + c] = x;
    }
    W(B + UQ + QTAG)[0] = J.seq;
    (void)W(B + UQ + QTAG)[0];
    for (uint32_t r = 0; r < u.cores; ++r) noc_async_write_one_packet(B + UQ, at(u.xy[r], arg(A_VB) + Q + me * QS), QTAG + 4);
    uint32_t cand, need;
    const bool two = u.cut(cand, need) && u.two;
    // the lists: groups of the even batches core by core, then those of the odd ones, which wait in t if they come in the same packets
    volatile tt_l1_ptr uint32_t *x = W(B + AX + chip * AXS), *t = W(B + HX + 4096);
    uint32_t mineG[CAP], k = 0, nt = 0;
    auto copy = [](volatile tt_l1_ptr uint32_t* d, volatile tt_l1_ptr uint32_t* s, uint32_t n) __attribute__((noinline)) {
        for (; n >= 8; n -= 8, s += 8, d += 8) {
            const uint32_t a = s[0], b = s[1], c = s[2], e = s[3], f = s[4], g = s[5], h = s[6], i = s[7];
            d[0] = a & GID, d[1] = b & GID, d[2] = c & GID, d[3] = e & GID, d[4] = f & GID, d[5] = g & GID, d[6] = h & GID, d[7] = i & GID;
        }
        for (; n; --n) *d++ = *s++ & GID;
    };
    for (uint32_t i = 0, np = two ? u.cores * 2 : u.cores; i < np; ++i) {
        const uint32_t p = !two ? i : i < u.cores ? i * 2 : (i - u.cores) * 2 + 1;  // number of the packet
        volatile tt_l1_ptr uint32_t* s = W(B + SEL + (p % SELN + 1) * SELS - 16);  // its header, behind the list
        wait_eq((uint32_t)(s + 3), tag(J.seq, p));
        const uint32_t n0 = s[0] & 0xFFFF, n1 = s[0] >> 16, na = s[1];
        s -= s[2] / 4;
        copy(l + n, s, n0);
        n += n0, s += n0;
        if (two) copy(l + n, s, n1), n += n1; else copy(t + nt, s, n1), nt += n1;
        s += n1;
        for (uint32_t j = 0; j < na && k < CAP; ++j) x[1 + k] = s[2 * j], mineG[k++] = s[2 * j + 1] & GID;
        if (!two && i + SELN < u.cores) u.cut_to(i + SELN);
    }
    copy(l + n, t, nt);
    n += nt;
    noc_async_writes_flushed();
    h1[0] = n;
    (void)h1[0];
    done(C_L1);
    st[5] = clock();
    // candidates of all chips. The packet goes even without any: then a chip cannot be an item ahead with its histograms
    x[0] = k;
    x[AXS / 4 - 1] = J.seq;
    (void)x[AXS / 4 - 1];
    u.to_chips((uint32_t)x, AXS, true);
    uint32_t v[CAP], nv = 0;
    for (uint32_t c = 0; c < 4; ++c) {
        volatile tt_l1_ptr uint32_t* y = W(B + AX + c * AXS);
        wait_eq((uint32_t)(y + AXS / 4 - 1), J.seq);
        for (uint32_t j = 0, m = y[0]; j < m && nv < CAP; ++j) v[nv++] = y[1 + j];
    }
    st[6] = clock();
    if (cand) {  // in the order of their values
        const uint32_t th = kth(v, nv, need), n0 = n;
        uint32_t w[CAP];
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t y = x[1 + i];
            if (y < th) continue;
            uint32_t j = n++ - n0;
            for (; j && w[j - 1] < y; --j) w[j] = w[j - 1], l[n0 + j] = l[n0 + j - 1];
            w[j] = y, l[n0 + j] = mineG[i];
        }
    }
    if (part) l[n++] = ownG;
    header(part);
    st[7] = clock();
    u.command(0, 0, 0);
}
}  // namespace vs
