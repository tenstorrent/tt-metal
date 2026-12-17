// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV4.1 router matmul, reader (NCRISC).  Core (n, s) owns output column tile n and the K slice s of S (KS tiles of 32
// rows of the 5120-wide hidden dim): it reads the x tiles [s*KS, (s+1)*KS) (only the first XB bytes of each bf16 tile
// page: 1 KB = rows 0..15, enough for T <= 16) and the KS weight tiles of its slice (pre-arranged: page j * NC + core,
// so that step j of all cores reads consecutive pages), in blocks of B tiles so that compute starts after the first
// block.

#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

static inline uint32_t fkey(uint32_t b) { return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u); }

void kernel_main() {
    DeviceZoneScopedN("RR_ALL");
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t KS = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);
    constexpr uint32_t XB = get_compile_time_arg_val(4);
    constexpr uint32_t NC = get_compile_time_arg_val(5);  // cores per K step
    constexpr uint32_t S = NC / 12;
    constexpr uint32_t T = get_compile_time_arg_val(6);
    constexpr uint32_t cb_g = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_FA = get_compile_time_arg_val(8);  // writer -> reader: row gathered (counter)
    constexpr uint32_t SEM_FB = get_compile_time_arg_val(9);  // reader -> writer: second half scanned (counter)
    constexpr uint32_t K = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 2048;
#if defined(RWBFP8)
    constexpr uint32_t WT = 1088;  // DSV41_ROUTER_WBFP8: bfp8 weight tiles (not bit-exact)
#else
    constexpr uint32_t WT = TILE;
#endif

    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t s = get_arg_val<uint32_t>(1);
#ifdef CHAIN
    const uint32_t sl =
        S - 1 - s;  // chained split-K: core s holds K slice S - 1 - s (the running sum ends on core (n, 0))
#else
    const uint32_t sl = s;
#endif
    const uint32_t kx0 = sl * KS;     // first x tile page of the slice
    const uint32_t kw0 = n * S + sl;  // weight core index
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);

    Noc noc;
    const auto x_acc = TensorAccessor(x_args, x_addr, TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, WT);
    experimental::CB cbx(cb_x), cbw(cb_w);
    cbx.reserve_back(KS);
    cbw.reserve_back(KS);
#if defined(RBANK)
    // bank-paged weights (DSV41_ROUTER_RBANK, tt/router_mm.py relayout_weight_bank): this core's KS tiles are one
    // contiguous run in bank kw0 % 8, so a block of B tiles is ONE B * 2 KB read; every block in flight (tag 1 + b %
    // 15), then one push per landed block
    static_assert(NUM_DRAM_BANKS == 8, "relayout_weight_bank places pages for 8 DRAM banks");
    const uint32_t wp0 = NUM_DRAM_BANKS * ((kw0 / NUM_DRAM_BANKS) * KS) + kw0 % NUM_DRAM_BANKS;
    for (uint32_t b = 0; b < KS / B; ++b) {
        const NocOptVals tag{.trid = 1 + b % 15};
        noc.async_read<NocOptions::TXN_ID>(
            w_acc,
            cbw,
            B * WT,
            {.page_id = wp0 + NUM_DRAM_BANKS * b * B, .offset_bytes = 0},
            {.offset_bytes = b * B * WT},
            tag);
        for (uint32_t j = b * B; j < (b + 1) * B; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                x_acc, cbx, XB, {.page_id = kx0 + j, .offset_bytes = 0}, {.offset_bytes = j * TILE}, tag);
        }
    }
    for (uint32_t b = 0; b < KS / B; ++b) {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + b % 15});
        cbw.push_back(B);
        cbx.push_back(B);
    }
    noc_async_read_set_trid(0);
    noc.async_read_barrier();
#elif defined(STREAM)
    // the whole slice in flight (block b tagged 1 + b % 15), then one push per landed block; a barrier per block of B
    // tiles leaves the 3.9 MB gate weight stream latency-bound (12-15 us vs 7.8 us at the DRAM ceiling)
    for (uint32_t b = 0; b < KS / B; ++b) {
        const NocOptVals tag{.trid = 1 + b % 15};
        for (uint32_t j = b * B; j < (b + 1) * B; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                w_acc, cbw, WT, {.page_id = j * NC + kw0, .offset_bytes = 0}, {.offset_bytes = j * WT}, tag);
            noc.async_read<NocOptions::TXN_ID>(
                x_acc, cbx, XB, {.page_id = kx0 + j, .offset_bytes = 0}, {.offset_bytes = j * TILE}, tag);
        }
    }
    for (uint32_t b = 0; b < KS / B; ++b) {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + b % 15});
        cbw.push_back(B);
        cbx.push_back(B);
    }
    noc_async_read_set_trid(0);
    noc.async_read_barrier();
#else
#ifdef KFT_RPF
    // DSV41_KF_TAIL_RPF: the KS weight tiles of this core (pages j * NC + kw0, j = 0..KS-1) are already in the L1
    // buffer at the last common arg, in j order: block b is a local copy of B tiles instead of B DRAM reads
#ifdef SIGNAL_N
    const uint32_t rpf_addr = get_common_arg_val<uint32_t>(2 + 2 * SIGNAL_N);
#else
    const uint32_t rpf_addr = get_common_arg_val<uint32_t>(2);
#endif
#endif
    for (uint32_t b = 0; b < KS / B; ++b) {
#ifdef KFT_RPF
        noc_async_read(
            get_noc_addr(my_x[noc_index], my_y[noc_index], rpf_addr + b * B * WT), cbw.get_write_ptr(), B * WT);
        for (uint32_t j = b * B; j < (b + 1) * B; ++j) {
            noc.async_read(
                x_acc, cbx, XB, {.page_id = kx0 + j, .offset_bytes = 0}, {.offset_bytes = (j - b * B) * TILE});
        }
#else
        for (uint32_t j = b * B; j < (b + 1) * B; ++j) {
            noc.async_read(
                w_acc, cbw, WT, {.page_id = j * NC + kw0, .offset_bytes = 0}, {.offset_bytes = (j - b * B) * WT});
            noc.async_read(
                x_acc, cbx, XB, {.page_id = kx0 + j, .offset_bytes = 0}, {.offset_bytes = (j - b * B) * TILE});
        }
#endif
        noc.async_read_barrier();
        cbw.push_back(B);
        cbx.push_back(B);
    }
#endif
#ifdef SIGNAL_N
    {
        // merged with SkinnyShared (tt/router_shared.py): its bank readers start once every router core's reads have
        // landed
        const uint32_t sa = get_semaphore(SIGNAL_SEM);
        for (uint32_t i = 0; i < SIGNAL_N; ++i) {
            noc_semaphore_inc(
                get_noc_addr(get_common_arg_val<uint32_t>(2 + 2 * i), get_common_arg_val<uint32_t>(3 + 2 * i), sa), 1);
        }
        noc_async_atomic_barrier();
    }
#endif

    // ---- row owner assist: scan the second half (ranks 192..383) of every row this core owns while the writer kernel
    // scans the first half; the K best (key, index) go to L1 for the writer to merge (ascending-index order is kept:
    // lowest index wins ties, this half holds the higher indices)
    uint32_t nrows = 0;
    for (uint32_t t = n + 12 * s; t < T; t += 12 * S) {
        ++nrows;
    }
    if (nrows == 0) {
        return;
    }
    const uint32_t g_rank = get_write_ptr(cb_g);
    volatile tt_l1_ptr uint32_t* rk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g_rank);
    volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g_rank + 3072);
    volatile tt_l1_ptr uint32_t* fa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FA));
    volatile tt_l1_ptr uint32_t* fb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FB));
    for (uint32_t r = 0; r < nrows; ++r) {
        noc_semaphore_wait_min(fa, r + 1);
        uint32_t bk[K];
        uint32_t bi[K];
        for (uint32_t j = 0; j < K; ++j) {
            bk[j] = 0;
            bi[j] = 0;
        }
        for (uint32_t c0 = 192; c0 < 384; c0 += 4) {
            const uint32_t k0 = fkey(rk[c0]), k1 = fkey(rk[c0 + 1]), k2 = fkey(rk[c0 + 2]), k3 = fkey(rk[c0 + 3]);
            const uint32_t thr = bk[K - 1];
            if (__builtin_expect(k0 > thr || k1 > thr || k2 > thr || k3 > thr, 0)) {
                const uint32_t kk[4] = {k0, k1, k2, k3};
                for (uint32_t q = 0; q < 4; ++q) {
                    const uint32_t key = kk[q];
                    if (key > bk[K - 1]) {
                        uint32_t p = K - 1;
                        while (p > 0 && key > bk[p - 1]) {
                            bk[p] = bk[p - 1];
                            bi[p] = bi[p - 1];
                            --p;
                        }
                        bk[p] = key;
                        bi[p] = c0 + q;
                    }
                }
            }
        }
        for (uint32_t j = 0; j < K; ++j) {
            cand[j] = bk[j];
            cand[8 + j] = bi[j];
        }
        *fb = r + 1;
    }
}
