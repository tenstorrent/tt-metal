// data movement of the sparse attention for a batch of rows (s_d_map.h), from d_dm.h: helpers of the K cores and lanes; the units
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "s_d_map.h"
namespace dsa {
inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(DSA_ARG0 + i); }
inline uint64_t at(uint32_t xy, uint32_t a) { return get_noc_addr(xy & 0xFF, xy >> 8 & 0xFF, a); }
inline uint64_t kat(uint32_t c, uint32_t a) { return at(arg(A_KXY + c), a); }
inline bool reached(uint32_t a, uint32_t v) { return (int32_t)(*W(a) - v) >= 0; }
inline bool gave_up([[maybe_unused]] uint32_t t0, [[maybe_unused]] uint32_t a, [[maybe_unused]] uint32_t v) {
#ifdef DEC_BAIL
#ifdef COMPILE_FOR_BRISC
    volatile tt_l1_ptr uint32_t* k = W(arg(A_B) - DBLK + D_STUCK);
#else
    volatile tt_l1_ptr uint32_t* k = W(arg(A_B) - DBLK + D_STUCK + 16);
#endif
    if (get_timestamp_32b() - t0 > DEC_BAIL || k[0]) {
        if (k[0] == 0) { k[1] = v; k[2] = *W(a); k[0] = a; }
        return true;
    }
#endif
    return false;
}
__attribute__((noinline)) inline void wait_for(uint32_t a, uint32_t v) {
    const uint32_t t0 = get_timestamp_32b();
    do { invalidate_l1_cache(); } while (!reached(a, v) && !gave_up(t0, a, v));
}
inline void take(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
inline uint32_t groups_of(uint32_t own, uint32_t chip) { return (own + 3 - chip) >> 2; }  // groups < own with g % 4 == chip
// to the same address on all K cores: data, then `flag` = v (from `fsrc`, a word of this RISC). For the lanes
// one copy of the longer helpers: sliding-window and sparse kernels together must fit the kernel buffer
#define D_ONCE __attribute__((noinline, noclone))
D_ONCE inline void to_k(uint32_t src, uint32_t dst, uint32_t len, uint32_t flag, uint32_t v, uint32_t fsrc) {
    noc_async_writes_flushed();
    *W(fsrc) = v;
    (void)*W(fsrc);
    for (uint32_t b = 0; b < 2; ++b) {
        const uint32_t x = arg(A_BOX + b), x0 = x & 0xFF, y0 = x >> 8 & 0xFF, x1 = x >> 16 & 0xFF, y1 = x >> 24, n = b ? 8 : 16;
        const uint64_t box = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0) : get_noc_multicast_addr(x1, y1, x0, y0, 0);
        for (uint32_t o = 0; o < len; o += 16384) noc_async_write_multicast(src + o, box | (dst + o), len - o < 16384 ? len - o : 16384, n, true);
        noc_async_write_multicast(fsrc, box | flag, 4, n, false);
    }
    noc_async_writes_flushed();
}
// The same from a K core, one write per core: several K cores send at the same time and their paths cross, which multicasts with path reservation must not
// (multicasts.md). At most 2 KB and a flag to 24 cores: under 1 us
D_ONCE inline void to_each(uint32_t src, uint32_t dst, uint32_t len, uint32_t flag, uint32_t v, uint32_t fsrc) {
    noc_async_writes_flushed();
    *W(fsrc) = v;
    (void)*W(fsrc);
    for (uint32_t t = 0; t < K; ++t) {
        const uint64_t to = kat(t, 0);
        if (len && !(src == dst && t == get_arg_val<uint32_t>(0))) noc_async_write_one_packet(src, to + dst, len);
        noc_async_write_one_packet(fsrc, to + flag, 4);
    }
    noc_async_writes_flushed();
}
// pool number of the group of row i, ~0 if it is on another chip
inline uint32_t own_group(const Batch& J, uint32_t i, uint32_t chip, const volatile tt_l1_ptr uint16_t* pt) {
    const uint32_t own = J.pos[i] >> 2;
    return (own & 3) == chip ? pt[own >> 6] * 16 + (own >> 2 & 15) : ~0u;
}
// a row that completes a group of this chip which rows behind it can choose: the block with its key, else ~0
inline uint32_t late_block(const Batch& J, uint32_t chip) {
    for (uint32_t i = 0; i + 1 < J.n; ++i) {
        const uint32_t own = J.pos[i] >> 2;
        if ((J.pos[i] & 3) == 3 && (own & 3) == chip && (J.pos[J.n - 1] >> 2) > PRIOR) return own >> 6;
    }
    return ~0u;
}
// The drafter's layers (sub 12-16) read the pools of the target's layers 25, 29, 33, 37, 41 (sub 7-11) at the groups these chose for the last right token
constexpr uint32_t LSUB = 12, FSUB = 7, A_FSEL = A_WXY + 32;  // A_FSEL: the lists' buffer
#ifdef SV_FIRST
constexpr uint32_t LIST0 = 0;
#else
constexpr uint32_t LIST0 = FSUB;
#endif
#ifdef DFLY
inline uint32_t pool_of(uint32_t sub) { return sub - LSUB + FSUB; }
#else
inline uint32_t pool_of(uint32_t sub) { return sub; }
#endif
// a row's list as it lies at FHDR, a page per layer of these and row of the pass
inline uint64_t list_page(uint32_t k, uint32_t row) { return get_noc_addr_from_bank_id<true>(k, arg(A_FSEL) + row * TS); }
// behind the tile at a, before it is sent: it belongs to part `tag`. Read back: a NoC command could overtake the stores
inline void sign_tile(uint32_t a, uint32_t tag) {
    volatile tt_l1_ptr uint32_t* w = W(a + 2048);
    w[1] = MARK;
    w[0] = tag;
    (void)w[0];
}
// ---- the units: read the selected groups of 4 tokens into tiles, pass the tiles to the column cores
struct Units {
    uint32_t B, me, half, done, lat;  // half 0: slots 0-3 of a unit (DM a), 1: slots 4-7 (DM b)
    const Batch& J;
    inline volatile tt_l1_ptr uint32_t* head(uint32_t i) const { return W(B + fb(i) + FHDR); }
    // group G (block * 16 + slot in block): 36 pieces of 128 B = [4 tokens x 16 values]
    D_ONCE void read(uint32_t G, uint32_t u) const {
        const uint64_t a = get_noc_addr_from_bank_id<true>(G & 7, lat + (G >> 3) * GROUP);
        noc_async_read_one_packet_set_state(a, 128);
        uint32_t src = (uint32_t)a, d = u;
        for (uint32_t t = 0; t < 18; ++t) {
            noc_async_read_one_packet_with_state(src, d);
            noc_async_read_one_packet_with_state(src + 128, d + 512);
            src += 256;
            d += TS;
        }
    }
    D_ONCE void token(uint32_t u, uint32_t j) const {  // the token of row j into its group
        const uint32_t r = J.pos[j] & 3;
        wait_for(B + C_ROW + 4 * j, J.seq);
        for (uint32_t i = 0; i < PIECES; ++i) {
            volatile tt_l1_ptr uint32_t *d = W(u + r * 32 + (i >> 1) * TS + (i & 1) * 512), *x = W(B + fb(j) + FROW + i * 32);
            for (uint32_t w = 0; w < 8; ++w) d[w] = x[w];
        }
    }
    // own[j]: pool number of row j's group if it is on this chip, else ~0. The rows' lists are final
    void run(const uint32_t* own) {
        uint32_t m[NB];
        for (uint32_t i = 0; i < J.n; ++i) wait_for(B + C_L2 + 4 * i, J.seq), m[i] = head(i)[0];
        const uint32_t cb = half ? SB : SA, other = half ? DONE_A : DONE_B;
        for (uint32_t i0 = 0, part = 0; i0 < J.n; ++part) {
            const uint32_t i1 = part_end(i0, J.n, [&](uint32_t i) { return m[i]; }), tag = tag_of(J.seq, part);
            struct { uint32_t at, j; } put[NB * NB];  // tokens of the batch in groups that were read
            uint32_t np = 0, n0 = 0;
            // The groups of the next part go where those of the last one lie, and either data movement processor of any core may still be sending tiles from there: each
            // sends half of the tiles, but every tile has pieces from both. So nobody reads before all have finished the part
            if (part) wait_for(B + C_PG, tag);
            for (uint32_t i = i0; i < i1; n0 += units_of(m[i++])) {
                for (uint32_t u = 0; u < units_of(m[i]); ++u) {
                    if ((n0 + u) % K != me) continue;
                    for (uint32_t s = u * 8 + half * 4; s < u * 8 + half * 4 + 4 && s < m[i]; ++s) {
                        const uint32_t G = head(i)[4 + s], a = B + UNIT4 + (n0 + u) / K * UNIT + half * 1024 + (s & 3) * 128;
                        read(G, a);
                        for (uint32_t j = 0; j <= i; ++j)
                            if (own[j] == G) put[np].at = a, put[np++].j = j;
                    }
                }
            }
            noc_async_read_barrier();
            for (uint32_t k = 0; k < np; ++k) token(put[k].at, put[k].j);
            *W(B + done) = tag;
            wait_for(B + other, tag);
            // every core is done with the batch before, or with this one's part before: the tiles there may be overwritten
            if (part == 0) wait_for(B + C_QI, J.seq);
            for (uint32_t n = me; n < n0; n += K) {
                const uint32_t a = B + UNIT4 + n / K * UNIT;
                for (uint32_t t = half * 8; t < half * 8 + 8; ++t) {
                    sign_tile(a + t * TS, tag);
                    noc_async_write_one_packet(a + t * TS, kat(t, B + lin(n)), 2064);
                }
            }
            noc_async_writes_flushed();
            for (uint32_t n = me; n < n0; n += K) {  // P of the same units, to the 17 column cores
                cb_wait_front(cb, 1);
                const uint32_t a = B + pin(n);
                sign_tile(a, tag);
                for (uint32_t t = half * 9; t < (half ? COLS : 9); ++t) {
                    if (t != me) noc_async_write_one_packet(a, kat(t, a), 2064);
                }
                cb_pop_front(cb, 1);
            }
            if (me < COLS)
                for (uint32_t i = i0; i < i1; ++i) columns(i);
            i0 = i1;
            if (i0 < J.n) {  // rare: more units than there is room for
                noc_async_write_barrier();
                if (half) take(SB);  // the compute kernel is done with the part
                noc_semaphore_inc(kat(HUB, B + C_PN), 1);
                if (half && me == HUB) {
                    uint32_t& all = parts();
                    wait_for(B + C_PN, all += 2 * K);
                    to_each(B, B, 0, B + C_PG, tag + 1, B + PGF);
                }
            }
        }
        noc_async_writes_flushed();
    }
    static uint32_t& parts() { static uint32_t n = 0; return n; }
    // column core `me`: 16 heads (half) of row i's [32 heads x 32] tile to the lanes, by owner chip
    D_ONCE void columns(uint32_t i) const {
        take(half ? SB : SA);
        const uint32_t LB = arg(A_L) + i * L_SIZE, out = B + OOUTS + i * 4096;
        for (uint32_t h = half * 16; h < half * 16 + 16; ++h) {
            const uint32_t dst = LB + LX4O + (h >> 3) * X4;
            const uint32_t lane = arg(A_LXY + (h >> 2 & 1)), row = (h >> 4) * 2;  // faces of the head's row
            if (me < 16) {
                for (uint32_t f = 0; f < 2; ++f) noc_async_write_one_packet(out + (row + f) * 512 + (h & 15) * 32, at(lane, dst + (h & 3) * 1024 + me * 64 + f * 32), 32);
            } else {
                noc_async_write_one_packet(out + row * 1024 + (h & 15) * 64, at(lane, dst + 4096 + (h & 3) * 64), 64);
            }
        }
        noc_async_writes_flushed();
        for (uint32_t l = 0; l < 2; ++l) noc_semaphore_inc(at(arg(A_LXY + l), LB + L_OWN + 64), 1);
    }
};
}  // namespace dsa
