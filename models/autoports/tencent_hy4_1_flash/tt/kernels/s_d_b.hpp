// K core of the sparse layers, data movement B (NoC 1), a batch of rows (s_d_map.h): passes the sums on, new keys, histograms and choice of the
// 511 best groups of every row (with the row's hub core), its half of the units
#pragma once
#include "s_d_dm.h"
namespace dsa {

static uint32_t B, me, chip, seq;
static uint32_t wide = 0, chosen = 0;  // cuts of a hub that lay outside the first window, and all: for tests
static uint32_t cuts[NB], hists = 0, rounds = 0, cmds = 0, ambs = 0, axs = 0, sels = 0;  // counters that go on over the items; the last six: of a hub's row
// SV_LOOPS (tests: stages): when the choice's parts end, and the time spent in its loops. Without it nothing is compiled in
#ifdef SV_LOOPS
static uint32_t loops_at, loops_sum[3];  // the item's stamps; cycles in first histograms, further ones, lists
inline void mark(uint32_t k) { W(loops_at)[k] = get_timestamp_32b(); }
struct Spent {
    uint32_t i, t0 = get_timestamp_32b();
    ~Spent() { loops_sum[i] += get_timestamp_32b() - t0; }
};
#define SPENT(i) Spent spent_{i}
#else
#define mark(k)
#define SPENT(i)
#endif
struct Win { uint32_t lo, hi, sh, fin, n, need, tie, v; };

// the scores of this core: batches of 4 blocks, word w of a batch: block 2 (w & 1) + (w >> 5), key (w & 14) + (w >> 4 & 1)
struct Mine {
    uint32_t batches, n;  // n: groups of the chip
    inline uint32_t local(uint32_t i, uint32_t w) const {  // its group on this chip, >= n: no such group
        return ((me + ((i << 2) + ((w & 1) << 1) + (w >> 5)) * K) << 4) + (w & 14) + (w >> 4 & 1);
    }
};
inline volatile tt_l1_ptr uint32_t* batch(uint32_t row, uint32_t i) { return W(B + SCO + row * SCO1 + i * 256); }
inline volatile tt_l1_ptr uint32_t* hown(uint32_t row) { return W(B + fb(row) + FHOWN); }

inline void hist_first(uint32_t row, uint32_t i, const Mine& m) {
    SPENT(0);
    volatile tt_l1_ptr uint32_t *p = batch(row, i), *h = hown(row);
    const bool last = i + 1 == m.batches;
    for (uint32_t w = 0; w < 64; ++w) {
        if (last && m.local(i, w) >= m.n) continue;
        int32_t b = (int32_t)(p[w] - YLO) >> Y_SH;
        if ((uint32_t)b > 255) b = b < 0 ? 0 : 255;
        ++h[b];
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
D_ONCE inline void hist_again(uint32_t row, const Win& c, const Mine& m) {
    SPENT(1);
    volatile tt_l1_ptr uint32_t* h = hown(row);
    for (uint32_t i = 0; i < 256; ++i) h[i] = 0;
    for (uint32_t i = 0; i < m.batches; ++i) {
        volatile tt_l1_ptr uint32_t* p = batch(row, i);
        for (uint32_t w = 0; w < 64; ++w) {
            const uint32_t g = m.local(i, w);
            uint32_t x;
            if (g < m.n && value(c, p[w], g * 4 + chip, x) && x < c.hi) ++h[(x - c.lo) >> c.sh];
        }
    }
}
D_ONCE inline void send_hist(uint32_t row) {
    const uint32_t hub = hub_of(row);
    noc_async_write((uint32_t)hown(row), kat(hub, B + YIN + me * 1024), 1024);
    noc_async_writes_flushed();
    noc_semaphore_inc(kat(hub, B + C_HIST), 1);
}
// the rows whose cut is not final yet, and their groups: looked at while a hub waits for anything, since the other hubs wait for this core too
static uint32_t open_rows;
static Mine mine_of[NB];
static uint32_t pos_of[NB];
void lists(uint32_t row, const Win& c);
D_ONCE void look() {
    invalidate_l1_cache();
    for (uint32_t i = 0; i < NB; ++i) {
        if (!(open_rows >> i & 1) || !reached(B + C_CUT + 4 * i, cuts[i] + 1)) continue;
        ++cuts[i];
        volatile tt_l1_ptr uint32_t* cp = W(B + fb(i) + FCUT);
        const Win c{cp[0], cp[1], cp[2], cp[3], cp[4], cp[5], cp[6], cp[7]};
        if (c.fin) {
            lists(i, c);
            open_rows &= ~(1u << i);
        } else {
            hist_again(i, c, mine_of[i]);
            send_hist(i);
        }
    }
}
D_ONCE void look_until(uint32_t a, uint32_t v) {
    const uint32_t t0 = get_timestamp_32b();
    for (;;) {
        invalidate_l1_cache();
        if (reached(a, v) || gave_up(t0, a, v)) return;
        look();
    }
}
D_ONCE void look_until_closed(uint32_t rows) {  // the lists of these rows are sent
    const uint32_t t0 = get_timestamp_32b();
    while (open_rows & rows) {
        look();
        if (gave_up(t0, B + C_CUT, open_rows)) return;
    }
}
inline void command(uint32_t type, uint32_t gen) {
    W(B + CMD)[1] = type;
    W(B + CMD)[2] = gen;
    (void)W(B + CMD)[2];
    W(B + CMD)[0] = ++cmds;
}
// hub of the row: one histogram of all chips -> the next window. Returns when the cut is known to CAP candidates
void hub_cut(uint32_t row) {
    Win c{YLO, 0xFFFFFFFF, Y_SH, 0, 0, PRIOR, 0, 0};
    uint32_t said = cuts[row];
    for (bool first = true;; first = false) {
        look_until(B + C_HIST, hists += K);
        command(1, 0);
        take(SB);
        const uint32_t gen = rounds & 1, l0 = arg(A_LXY), LB = arg(A_L) + row * L_SIZE;
        noc_async_write(B + YSUM, at(l0, LB + lx2(gen)), 1024);
        noc_async_writes_flushed();
        noc_semaphore_inc(at(l0, LB + L_OWN + 32), 1);
        noc_async_write(B + YSUM, get_noc_addr(B + YXIN + (gen * 4 + chip) * 1024), 1024);
        ++rounds;
        for (uint32_t i = 0; i < 4; ++i) {
            if (i != chip) look_until(B + C_HX + 16 * i, rounds);
        }
        noc_async_write_barrier();
        command(2, gen);
        take(SB);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* h = W(B + YTOT);
        uint32_t b = 256, above = 0, x = 0;
        while (b) {
            x = h[--b];
            if (above + x >= c.need) break;
            above += x;
        }
        const bool open = first && (b == 0 || b == 255);  // the first window's ends take everything beyond them
        wide += open;
        const uint32_t lo = first && b == 0 ? 0 : c.lo + (b << c.sh);
        const uint32_t top = c.lo + ((b + 1) << c.sh);  // not above the window's own end: what lies there is counted already
        if (!(first && b == 255) && top < c.hi) c.hi = top;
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
        volatile tt_l1_ptr uint32_t* o = W(B + fb(row) + FSO);  // free until the row's lists are made
        o[0] = c.lo; o[1] = c.hi; o[2] = c.sh; o[3] = c.fin; o[4] = c.n; o[5] = c.need; o[6] = c.tie; o[7] = c.v;
        (void)o[7];
        to_each(B + fb(row) + FSO, B + fb(row) + FCUT, 32, B + C_CUT + 4 * row, ++said, B + FLAG_B + 4 * row);
        if (c.fin) break;
    }
    ++chosen;
    command(3, 0);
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
void header(uint32_t row, uint32_t m, uint32_t own) {
    volatile tt_l1_ptr uint32_t* h = W(B + fb(row) + FHDR);
    h[0] = m;
    h[1] = own ? own + 4 * (m - 1) : 4 * m;
    (void)h[1];
}
// the row's lists on this core: certainly chosen (group in the pool), candidates (order value, group in the pool)
void lists(uint32_t row, const Win& c) {
    SPENT(2);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PT);
    volatile tt_l1_ptr uint32_t *so = W(B + fb(row) + FSO), *ao = W(B + fb(row) + FAO);
    const Mine& m = mine_of[row];
    const uint32_t hub = hub_of(row);
    uint32_t ns = 0, na = 0;
    for (uint32_t i = 0; i < m.batches; ++i) {
        volatile tt_l1_ptr uint32_t* p = batch(row, i);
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
    noc_async_write((uint32_t)so, kat(hub, B + YSEL + me * SELS), 16 + ns * 4);
    if (c.n) noc_async_write((uint32_t)ao, kat(hub, B + YAMB + me * AMBS), 16 + na * 8);
    noc_async_writes_flushed();
    noc_semaphore_inc(kat(hub, B + C_SEL), 1);
    if (c.n) noc_semaphore_inc(kat(hub, B + C_AMB), 1);
}
// hub of the row: joins the cores' lists; then the exact rest among the candidates of all chips, and the own group
void hub_lists(uint32_t row, uint32_t ownG) {
    volatile tt_l1_ptr uint32_t *l = W(B + fb(row) + FLST), *cut = W(B + fb(row) + FCUT);
    const uint32_t cand = cut[4], need = cut[5], gen = axs & 1;
    look_until(B + C_SEL, sels += K);
    uint32_t n = 0;
    for (uint32_t c = 0; c < K; ++c) {
        volatile tt_l1_ptr uint32_t* s = W(B + YSEL + c * SELS);
        const uint32_t k = s[0];
        for (uint32_t i = 0; i < k; ++i) l[n++] = s[4 + i];
    }
    if (cand) {
        look_until(B + C_AMB, ambs += K);
        volatile tt_l1_ptr uint32_t* x = W(B + YAX + (gen * 4 + chip) * AXS);
        uint32_t k = 0;
        for (uint32_t c = 0; c < K; ++c) {
            volatile tt_l1_ptr uint32_t* s = W(B + YAMB + c * AMBS);
            for (uint32_t i = 0, e = s[0]; i < e; ++i) x[4 + k++] = s[4 + 2 * i];
        }
        x[0] = k;
        (void)x[0];
        const uint32_t l1 = arg(A_LXY + 1), LB = arg(A_L) + row * L_SIZE;
        noc_async_write(B + YAX + (gen * 4 + chip) * AXS, at(l1, LB + LX3), 16 + CAP * 4);
        noc_async_writes_flushed();
        noc_semaphore_inc(at(l1, LB + L_OWN + 48), 1);
        uint32_t a[CAP], t = 0;
        ++axs;
        for (uint32_t i = 0; i < 4; ++i) {
            if (i != chip) look_until(B + C_AX + 16 * i, axs);
            volatile tt_l1_ptr uint32_t* y = W(B + YAX + (gen * 4 + i) * AXS);
            for (uint32_t j = 0, e = y[0]; j < e && t < CAP; ++j) a[t++] = y[4 + j];
        }
        const uint32_t th = kth(a, t, need);
        for (uint32_t c = 0; c < K; ++c) {
            volatile tt_l1_ptr uint32_t* s = W(B + YAMB + c * AMBS);
            for (uint32_t i = 0, e = s[0]; i < e; ++i) {
                if (s[4 + 2 * i] >= th) l[n++] = s[5 + 2 * i];
            }
        }
    }
    if (ownG != ~0u) l[n++] = ownG;
    header(row, n, ownG != ~0u ? (pos_of[row] & 3) + 1 : 0);
    const uint32_t h = B + fb(row) + FHDR;
    to_each(h, h, 16 + ((n * 4 + 15) & ~15u), B + C_L2 + 4 * row, seq, B + FLAG_B + 4 * row);
}

inline void start() {
    me = get_arg_val<uint32_t>(0), B = arg(A_B), chip = arg(A_CHIP);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* s = W(B + SAVE);
    for (uint32_t i = 0; i < NB; ++i) cuts[i] = s[i];
    hists = s[4], rounds = s[5], cmds = s[6], ambs = s[7], axs = s[8], sels = s[9];
    Units::parts() = s[12];
    wide = s[13], chosen = s[14];
}
inline void finish() {
    volatile tt_l1_ptr uint32_t* s = W(B + SAVE);
    for (uint32_t i = 0; i < NB; ++i) s[i] = cuts[i];
    s[4] = hists, s[5] = rounds, s[6] = cmds, s[7] = ambs, s[8] = axs, s[9] = sels;
    s[12] = Units::parts();
    s[13] = wide, s[14] = chosen;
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
void keys(const Batch& J, uint32_t i, uint32_t p) {  // p: the pool block
    const uint32_t r = J.pos[i] & 3, own = J.pos[i] >> 2, tko = B + TKO + i * 1024;
    take(SB);
    invalidate_l1_cache();
    const uint32_t pg = J.sub * 16 + J.slot;
    const uint64_t part = get_noc_addr_from_bank_id<true>(pg & 7, arg(A_PART) + (pg >> 3) * PARTPAGE);
    noc_async_write_one_packet(tko, part + r * 256, 256);
    if (r != 3) return;
    noc_async_write_barrier();  // the group's tokens before it may be of this batch
    noc_async_read(part, B + TKP, 768);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t t = 0; t < 4; ++t) {  // token t in row 4 t of four [16 x 32] tiles
        volatile tt_l1_ptr uint32_t* s = W(t == 3 ? tko : B + TKP + t * 256);
        for (uint32_t q = 0; q < 8; ++q) {
            volatile tt_l1_ptr uint32_t* d = W(B + TKS + q * 512 + t * 128);
            for (uint32_t w = 0; w < 8; ++w) d[w] = s[q * 8 + w];
        }
    }
    (void)*W(B + TKS + 4092);
    *W(B + C_TKS) = J.seq;
    take(SB);
    write_key(B + KEYO, own >> 2 & 15, get_noc_addr_from_bank_id<true>(p & 7, arg(A_KEY) + J.sub * arg(A_KEYS) + (p >> 3) * KEYPAGE), B + KG);
    const uint32_t late = late_block(J, chip);
    if (late == ~0u) return;
    noc_async_write_barrier();
    *W(B + KDF) = J.seq;
    (void)*W(B + KDF);
    noc_async_write_one_packet(B + KDF, kat(late % K, B + C_KD), 4);
}
void item(const Batch& J) {
    seq = J.seq;
    const uint32_t LA = arg(A_L), lat = arg(A_LAT) + pool_of(J.sub) * arg(A_LATS);
    volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PT);
    wait_for(B + C_PT, seq);
    invalidate_l1_cache();
    uint32_t own[NB];
    open_rows = 0;
#ifdef DFLY
    // the list for position p - 1 = J.pos[0] - 1, its own group g last. A row adds the block's tokens up to itself: in g, or in the group behind it, on another chip
    const uint32_t l0 = B + fb(0) + FHDR, g = (J.pos[0] - 1) >> 2;
    noc_async_read(list_page(pool_of(J.sub) - FSUB, W(B - DBLK + sv::HDR)[sv::H_ACC]), l0, 16 + 2048);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t m = W(l0)[0];
    for (uint32_t i = 1; i < J.n; ++i) noc_async_read(get_noc_addr(l0 + 16), B + fb(i) + FLST, (m * 4 + 15) & ~15u);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < J.n; ++i) {
        const uint32_t pos = J.pos[i];
        own[i] = own_group(J, i, chip, pt);
        if ((g & 3) == chip) {
            const uint32_t t = pos - 4 * g + 1;
            header(i, m, t < 4 ? t : 4);
        } else if (((g + 1) & 3) == chip && pos >= 4 * (g + 1)) {
            W(B + fb(i) + FLST)[m] = own[i];
            header(i, m + 1, pos - 4 * (g + 1) + 1);
        } else {
            header(i, m, 0);
        }
        *W(B + C_L2 + 4 * i) = seq;
    }
#else
    for (uint32_t i = 0; i < J.n; ++i) {
        const uint32_t pos = J.pos[i], n = groups_of(pos >> 2, chip), nb = (n + 15) >> 4;
        own[i] = own_group(J, i, chip, pt);
        pos_of[i] = pos;
        mine_of[i].n = n;
        mine_of[i].batches = 0;
        if ((pos >> 2) > PRIOR) {
            mine_of[i].batches = ((nb > me ? (nb - me + K - 1) / K : 0) + 3) >> 2;
            volatile tt_l1_ptr uint32_t* h = hown(i);
            for (uint32_t k = 0; k < 256; ++k) h[k] = 0;
            open_rows |= 1u << i;
        } else {  // everything is attended to
            volatile tt_l1_ptr uint32_t* l = W(B + fb(i) + FLST);
            uint32_t k = 0;
            for (; k < n; ++k) l[k] = pt[k >> 4] * 16 + (k & 15);
            if (own[i] != ~0u) l[k++] = own[i];
            header(i, k, own[i] != ~0u ? (pos & 3) + 1 : 0);
            *W(B + C_L2 + 4 * i) = seq;
        }
    }
#endif
    // sums of the W cores' parts
    for (uint32_t i = 0; i < J.n; ++i) {
        const uint32_t out = B + fb(i) + FOUT, LB = LA + i * L_SIZE;
        if (me < 20) {
            take(SB);
            if (me < 8) {
                const uint32_t lane = arg(A_LXY + (me & 1));
                for (uint32_t k = 0; k < 4; ++k) noc_async_write_one_packet(out + k * 32, at(lane, LB + LX0 + chip * 512 + k * 128 + (me >> 1) * 32), 32);
                noc_async_writes_flushed();
                noc_semaphore_inc(at(lane, LB + L_OWN), 1);
            } else if (me < 17) {
                noc_async_write_one_packet(out, kat(HOME, B + ZIN + i * 4096 + (me - 8) * 256), 256);
                noc_async_writes_flushed();
                noc_semaphore_inc(kat(HOME, B + C_HOME), 1);
            } else if (me < WCORE) {  // the token key, two halves
                if (HAS_INDEX && own[i] != ~0u) {
                    noc_async_write_one_packet(out, kat(J.sub, B + TKI + i * 4096 + (me - 17) * 256), 256);
                    noc_async_writes_flushed();
                    noc_semaphore_inc(kat(J.sub, B + C_TK), 1);
                }
            } else {  // head weights: value h in row h, for the 8 lanes of the even columns
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t *w = W(out), *o = W(out + 1024);
                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t x = w[r];
                    for (uint32_t c = 0; c < 16; c += 2) o[r * 16 + c] = x;
                }
                (void)o[254];
                to_each(out + 1024, B + fb(i) + FWT, 1024, B + C_W + 4 * i, seq, B + FLAG_B + 4 * i);
            }
        } else if (me == HOME) {
            take(SB);
            const uint32_t row = B + ZOUT + i * 2048;
            to_each(row, B + fb(i) + FROW, 1152, B + C_ROW + 4 * i, seq, B + FLAG_B + 4 * i);
            if (HAS_INDEX && own[i] != ~0u) {
                const uint64_t a = get_noc_addr_from_bank_id<true>(own[i] & 7, lat + (own[i] >> 3) * GROUP + (J.pos[i] & 3) * 32);
                for (uint32_t k = 0; k < PIECES; ++k) noc_async_write_one_packet(row + k * 32, a + k * 128, 32);
            }
        }
    }
    if (HAS_INDEX && me == J.sub)
        for (uint32_t i = 0; i < J.n; ++i)
            if (own[i] != ~0u) keys(J, i, own[i] >> 4);
    mark(1);
    if (open_rows) {
        const uint32_t sel = open_rows;
        for (uint32_t b0 = 0; b0 < mine_of[J.n - 1].batches; b0 += RINGP / 4) {  // in the compute kernel's order
            for (uint32_t i = 0; i < J.n; ++i) {
                for (uint32_t b = b0; b < b0 + RINGP / 4 && b < mine_of[i].batches; ++b) {
                    take(SB);
                    invalidate_l1_cache();
                    hist_first(i, b, mine_of[i]);
                }
            }
        }
        for (uint32_t i = 0; i < J.n; ++i)
            if (sel >> i & 1) send_hist(i);
        mark(4);
        for (uint32_t i = 0; i < J.n; ++i) {
            if (!(sel >> i & 1) || me != hub_of(i)) continue;
            hub_cut(i);
            mark(6);
            look_until_closed(1u << i);  // the cut has come back to this core
            mark(7);
            hub_lists(i, own[i]);
            mark(8);
        }
        look_until_closed(~0u);
        mark(5);
    }
#ifndef DFLY
#ifdef SV_FIRST  // tests: those of the first five sparse layers in their place, nothing for a drafter
    if (J.sub < 5)
#else
    if (J.sub >= FSUB)  // for the drafter: the final lists
#endif
        for (uint32_t i = 0; i < J.n; ++i)
            if (me == hub_of(i)) {
                wait_for(B + C_L2 + 4 * i, seq);
                noc_async_write(B + fb(i) + FHDR, list_page(J.sub - LIST0, J.first + i), 16 + 2048);
            }
#endif
    Units u{B, me, 1, DONE_B, lat, J};
    u.run(own);
    take(SB);  // the compute threads are done with this batch
    noc_async_write_barrier();
    mark(9);
#ifdef SV_LOOPS
    for (uint32_t i = 0; i < 3; ++i) W(loops_at)[10 + i] = loops_sum[i];
#endif
}
}  // namespace dsa
