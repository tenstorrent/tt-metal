// boundary, data movement of an owner (ROOT 0) or the root (ROOT 1), NoC 1. Timestamps are of the last iteration
#include "api/dataflow/dataflow_api.h"
#include "bnd.hpp"
using namespace bnd;
inline volatile tt_l1_ptr uint32_t* L(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline void wait_eq(uint32_t a, uint32_t v) {
    do { invalidate_l1_cache(); } while (*L(a) < v);
}
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), rx = get_common_arg_val<uint32_t>(1), ry = get_common_arg_val<uint32_t>(2), gen0 = get_common_arg_val<uint32_t>(3),
                   iters = get_common_arg_val<uint32_t>(4), chip = get_common_arg_val<uint32_t>(5);
    volatile tt_l1_ptr uint32_t* res = L(B + RES);
#if ROOT
    const uint32_t x0 = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2), y1 = get_arg_val<uint32_t>(3), nd = get_arg_val<uint32_t>(4);
    auto bcast = [&](uint32_t off, uint32_t len, uint32_t sem, uint32_t gen) {
        const uint64_t box = get_noc_multicast_addr(x1, y1, x0, y0, 0);  // NoC 1: from the far corner
        *L(B + sem) = gen;
        noc_async_write_multicast_loopback_src(B + off, box | (B + off), len, nd, true);
        noc_async_write_multicast_loopback_src(B + sem, box | (B + sem), 4, nd, false);
        noc_async_writes_flushed();
    };
    for (uint32_t gen = gen0; gen < gen0 + iters; ++gen) {
    wait_eq(B + SEM_G, gen * OWNERS);
    res[1] = get_timestamp_32b();
    cb_reserve_back(H_P, 1);
    cb_push_back(H_P, 1);
    cb_wait_front(H_STATS, 1);
    cb_pop_front(H_STATS, 1);
    res[2] = get_timestamp_32b();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t *g = L(B + GS) + 768, *f = L(B + FS) + 768, *t = L(B + T);
    (void)g; (void)f;
    volatile tt_l1_ptr uint32_t *gs = L(B + GS), *fs = L(B + FS);
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 4; ++j) t[word_of(4 * i + j)] = gs[16 * i + j];
        t[word_of(PL_SA + i)] = gs[16 * i + 4];
    }
    t[word_of(PL_AA)] = gs[8];
    t[word_of(PL_OO)] = gs[9];
    for (uint32_t c = 0; c < 32; ++c) {
        const uint32_t w = c < 16 ? c : 256 + c - 16;
        t[word_of(PL_M + c)] = fs[w];
        t[word_of(PL_FD + c)] = fs[w + 16];
    }
    cb_reserve_back(H_K, 1);
    cb_push_back(H_K, 1);
    cb_wait_front(H_STATS, 1);
    cb_pop_front(H_STATS, 1);
    res[3] = get_timestamp_32b();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t *o = L(B + O), *k = L(B + K);
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t u = o[word_of(PL_U + i - 96)], q = o[word_of(PL_K + i - 96)];
        for (uint32_t c = 0; c < 16; ++c) {
            k[16 * i + c] = u;
            k[256 + 16 * i + c] = u;
            k[64 + 16 * i + c] = q;
            k[320 + 16 * i + c] = q;
        }
    }
    bcast(K, 1536, SEM_K, gen);
    res[4] = get_timestamp_32b();
    wait_eq(B + SEM_XG, gen * OWNERS);
    res[5] = get_timestamp_32b();
    bcast(XALL, 6144, SEM_X, gen);
    }
#else
    const uint32_t me = get_arg_val<uint32_t>(0), lx = get_arg_val<uint32_t>(1), ly = get_arg_val<uint32_t>(2);
    const uint64_t lane = get_noc_addr(lx, ly, B);
    for (uint32_t gen = gen0; gen < gen0 + iters; ++gen) {
    wait_eq(B + SEM_IN, gen * SENDERS);
    res[0] = get_timestamp_32b();
    cb_reserve_back(H_P, 1);
    cb_push_back(H_P, 1);
    cb_wait_front(H_STATS, 1);
    cb_pop_front(H_STATS, 1);
    noc_async_write(B + PO, lane + LS + ((gen & 1) * 4 + chip) * PKT + me % (OWNERS / LANES) * PART, PART);
    noc_semaphore_inc(lane + SEM_O, 1);
    res[4] = get_timestamp_32b();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < PART / 4; ++i) L(B + P + (gen & 1) * 512 + chip * PART)[i] = L(B + PO)[i];
    wait_eq(B + SEM_P, gen * 3);
    res[5] = get_timestamp_32b();
    cb_reserve_back(H_P, 1);
    cb_push_back(H_P, 1);
    cb_wait_front(H_STATS, 1);
    cb_pop_front(H_STATS, 1);
    res[1] = get_timestamp_32b();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* g = L(B + G);
    g[8] = g[4 * 16 + 4];  // <a, a>
    g[9] = g[8 * 16 + 8];  // <o, o>
    const uint64_t r = get_noc_addr(rx, ry, B);
    noc_async_write(B + G, r + GI + me / 16 * T32 + me % 16 / 4 * 1024 + me % 4 * 256, 256);
    const uint32_t fd = FI + me / 8 * T32 + me % 8 / 4 * 2048 + me % 4 * 256;
    noc_async_write(B + FO, r + fd, 256);
    noc_async_write(B + FO + 1024, r + fd + 1024, 256);
    noc_semaphore_inc(r + SEM_G, 1);
    wait_eq(B + SEM_K, gen);
    res[2] = get_timestamp_32b();
    cb_reserve_back(H_K, 1);
    cb_push_back(H_K, 1);
    for (uint32_t j = 0; j < 2; ++j) {
        cb_wait_front(H_STATS, 1);
        cb_pop_front(H_STATS, 1);
        noc_async_write(B + X + 64 * j, r + XALL + 128 * me + 64 * j, 64);
    }
    noc_semaphore_inc(r + SEM_XG, 1);
    res[3] = get_timestamp_32b();
    }
#endif
    wait_eq(B + SEM_X, gen0 + iters - 1);
    res[6] = get_timestamp_32b();
    noc_async_full_barrier();
}
