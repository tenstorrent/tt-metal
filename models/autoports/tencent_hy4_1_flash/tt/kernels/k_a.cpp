// K core, data movement A: reads the window ahead, puts the new token into it and into DRAM, sends the partial sums of the
// exponentials, sends o of heads 0-7.
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_dm.h"

static uint32_t base, ring;
inline uint64_t page(uint32_t p, uint32_t off) { return get_noc_addr_from_bank_id<true>(p & 7, ring + (p >> 3) * UNIT + off); }
inline uint32_t face_row(uint32_t t, uint32_t f, uint32_t r) { return t * LT + (r >> 4) * 1024 + f * 512 + (r & 15) * 32; }

inline void zero_unit(uint32_t dst) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < 4096; o += MEM_ZEROS_SIZE) noc_async_read(z, dst + o, MEM_ZEROS_SIZE);
    noc_async_read_barrier();
    for (uint32_t o = 4096; o < UNIT; o += 4096) noc_async_read(get_noc_addr(dst), dst + o, 4096);
    noc_async_read_barrier();
}

// issue the reads of window unit i for position p; unit of p: the older page (or zeros), merged later
inline void read_unit(uint32_t i, uint32_t p, uint32_t first, uint32_t dst) {
    const uint32_t back = ((p >> 5) - i) & 15;
    int32_t a = (int32_t)(p >> 5) - (int32_t)(back ? back : 16);
    if (a >= 0) {
        noc_async_read(page(first + (a & 31), 0), dst, UNIT);
    } else {
        zero_unit(dst);
    }
}
// rows of the unit of p that are already of the current page
inline void merge_unit(uint32_t p, uint32_t first, uint32_t dst) {
    const uint32_t r = p & 31, pg = first + ((p >> 5) & 31);
    if (r == 0) return;
    for (uint32_t t = 0; t < NQ; ++t) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(page(pg, t * LT + f * 512), dst + t * LT + f * 512, (r < 16 ? r : 16) * 32);
            if (r > 16) noc_async_read(page(pg, t * LT + 1024 + f * 512), dst + t * LT + 1024 + f * 512, (r - 16) * 32);
        }
    }
}

#ifdef KV_PAGE
constexpr uint32_t OFF_M = OFF_L + UNIT;  // the current page as it lies in DRAM
static_assert(SPREAD && OFF_M % 64 == 0 && 0x5800 + OFF_M + UNIT <= 0x40000);  // dec.hpp: KBLK, KTOK
// merge_unit from a copy of the page in L1. Its 40 to 80 small reads from one DRAM bank each waited behind the readers' bursts of weights (up to 0.6 ms in a step)
inline void merge_local(uint32_t p, uint32_t src, uint32_t dst) {
    const uint32_t r = p & 31;
    auto copy = [&](uint32_t o, uint32_t n) { noc_async_read(get_noc_addr(src + o), dst + o, n); };
    for (uint32_t t = 0; t < NQ * LT; t += LT) {
        if (r >= 16) {
            copy(t, 1024);
        } else {
            copy(t, r * 32);
            copy(t + 512, r * 32);
        }
        if (r > 16) {
            copy(t + 1024, (r - 16) * 32);
            copy(t + 1536, (r - 16) * 32);
        }
    }
}
#endif

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    base = get_common_arg_val<uint32_t>(A_BASE);
    ring = get_common_arg_val<uint32_t>(A_RING);
    const uint32_t cnt_o = get_common_arg_val<uint32_t>(A_CNT_O);
    const uint32_t L = base + OFF_L, D = base + OFF_D, T = base + OFF_T, SUM = base + OFF_SUM;
    const uint32_t user = SPREAD ? 0 : me;
    uint32_t kcore[K], wcore[2 * H];
    for (uint32_t c = 0; c < K; ++c) kcore[c] = Tx::core(kxy(c));
    for (uint32_t w = 0; w < 2 * H; ++w) wcore[w] = Tx::core(wxy(w >> 1, w & 1));
    uint32_t act = 0;  // layers with an active row so far
    for_layers(WHO_A, user, refresh, [&](const Layer& y) {
        const uint32_t seq = y.seq, first = y.first, kv = y.kv, dst = y.dst;
        const int32_t pos = y.pos;
        volatile uint32_t* st = y.st;
        if (pos < 0) {
            skip_out(0, cnt_o, seq * 2 * H);
            return;
        }
#ifdef DEC_K
        act = seq;  // all of them, over all launches
#else
        act++;
#endif
        // exp(sink) of the 16 heads goes with the partial sums: third face of the same tile, high and low parts
        for (uint32_t i = 0; i < 16; ++i) W(T + 1024)[i] = W(y.sink)[i];
        const uint32_t p = pos, ip = (p >> 5) & 15, r = p & 31, pg = first + ((p >> 5) & 31);
        // the window, 16 units at window slot p % 512
        for (uint32_t k = 0; k < UNITS; ++k) {
            const uint32_t i = (me + k) & 15;
            read_unit(i, p, first, SPREAD ? L : L + i * UNIT);
        }
#ifdef KV_PAGE
        if (ip == me && r) noc_async_read(page(pg, 0), base + OFF_M, UNIT);  // together with the older page
#endif
        noc_async_read_barrier();
        const bool mine = !SPREAD || ip == me;
        const uint32_t lp = SPREAD ? L : L + ip * UNIT;
        if (mine) {
#ifdef KV_PAGE
            if (r) merge_local(p, base + OFF_M, lp);
#else
            merge_unit(p, first, lp);
#endif
            noc_async_read_barrier();
        }
        if constexpr (SPREAD) {  // latent column block d of my positions to core d
            for (uint32_t d = 0; d < K; ++d) {
                noc_async_write_one_packet(L + d * LT, at(kxy(d), D + me * LT), LT);
            }
            for (uint32_t d = 0; d < K; ++d) count_up(at(kxy(d), base + CNT_D));
            wait_count(base + CNT_D, act * K);
        }
        st[0] = get_timestamp_32b();  // window in L1
        // the new token: 40 pieces of 16 values, into the window here and into the ring in DRAM
        wait_count(base + CNT_KV, seq);
#ifdef KV_LATE  // the window is complete without the copy in DRAM: that one goes out behind the mark, and the barrier at the item's end is for it
        auto row = [&](bool dram) {
            for (uint32_t t = 0; t < NQ; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t src = kv + t * 64 + f * 32, o = face_row(t, f, r);
                    noc_async_write_one_packet(src, dram ? page(pg, o) : get_noc_addr(lp + o), 32);
                }
            }
        };
        if (mine) row(false);
#else
        if (mine) {
            for (uint32_t t = 0; t < NQ; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t src = kv + t * 64 + f * 32, o = face_row(t, f, r);
                    noc_async_write_one_packet(src, get_noc_addr(lp + o), 32);
                    noc_async_write_one_packet(src, page(pg, o), 32);
                }
            }
        }
#endif
        if constexpr (SPREAD) {
            for (uint32_t f = 0; f < 2; ++f) noc_async_write_one_packet(kv + me * 64 + f * 32, get_noc_addr(D + ip * LT + face_row(0, f, r)), 32);
        }
        noc_async_write_barrier();
        *W(base + WIN) = seq;
#ifdef KV_LATE
#ifdef KV_HOLD  // tests: the writes come much later than they could
        for (const uint32_t t = get_timestamp_32b(); mine && get_timestamp_32b() - t < KV_HOLD;);
#endif
        if (mine) row(true);  // they have left L1 before Q_DONE below, so before o is made and the next token's row can come
#endif
        st[1] = get_timestamp_32b();  // window complete
        if constexpr (SPREAD) {
            if (me < 4) {  // rotary q tiles, gathered on cores 0-3
                const uint32_t a = base + OFF_Q + (16 + me) * SLOT;
                wait_count(base + CNT_ROT, seq * H);
                *W(a + 1024) = seq;
                to_others(kcore, me, a, SLOT, 1, K);
            }
            // half of the exchange of the qv tiles, k_b does the other half
            wait_q_tile(base + OFF_Q + me * SLOT);
            *W(base + OFF_Q + me * SLOT + 1024) = seq;
            to_others(kcore, me, base + OFF_Q + me * SLOT, SLOT, 8, K);
            noc_async_writes_flushed();
            *W(base + Q_DONE) = seq;
        }
        // partial sums of the exponentials (one row of 16 heads as bf16 high, one low, per window unit)
        uint32_t bad = 0;
        if constexpr (SPREAD) {  // the exponentials to the far half of the cores, k_b does the near half
            cb_wait_front(SIG_A, 1);
            const uint32_t a = base + OFF_P + me * SLOT;
            *W(a + 1024) = seq;
            to_groups(kcore, me, a, SLOT, 2, 4);
            cb_pop_front(SIG_A, 1);
        }
        for (uint32_t i = 0; i < UNITS; ++i) {
            cb_wait_front(SIG_A, 1);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* v = W(SUM + i * 1024);
            const uint32_t row = SPREAD ? me : i, a = T + (row >> 3) * 512 + (row & 7) * 64;
            volatile tt_l1_ptr uint32_t* o = W(a);
            for (uint32_t h = 0; h < H; h += 2) {
                const uint32_t x = v[h * 8], y = v[h * 8 + 8];  // low half: high part, high half: low part
                o[h >> 1] = (x & 0xffff) | (y << 16);
                o[8 + (h >> 1)] = (x >> 16) | (y & 0xffff0000);
                bad += ((x & 0x7f80) == 0x7f80) + ((y & 0x7f80) == 0x7f80);
            }
            cb_pop_front(SIG_A, 1);
            o[15] |= 0x10000;  // the row's last word is never 0: the receiver's mark that it is there
            if constexpr (SPREAD) to_others(kcore, me, a, 64, 1, K);
        }
        if (bad) *W(base + BAD) += bad;
        st[2] = get_timestamp_32b();  // sums sent
        for (uint32_t d = 0; d < OUT_TILES; d += CT) {
            cb_wait_front(SIG_A, 1);
            if (d == 0) {  // the sums are used up: clear their marks
                for (uint32_t i = 0; i < K; ++i) *W(T + i * 64 + 60) = 0;
            }
            send_out(wcore, 0, base + OFF_O, dst, cnt_o, SPREAD ? me : d, CT, user, d + CT == OUT_TILES);
            cb_pop_front(SIG_A, 1);
        }
        st[3] = get_timestamp_32b();  // o sent
        noc_async_write_barrier();
    });
    noc_async_full_barrier();
}
