// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK), writer + merge (BRISC).
//
// Exact top-32 per row from group maxima: a group is (row r, tile t), the row's 32 logits in tile t. Let T be the
// 32nd largest of the row's 2048 group maxima. At least 32 elements are >= T, so the row's top-32 values are >= T,
// and every element > T lies in a group whose maximum is > T (at most 31 such groups). Hence the top-32 values of the
// 32 groups with the largest maxima (ties broken by tile) are the row's top-32 values. Ties among equal values pick
// arbitrary indices, as the stock unstable ttnn.topk does.
//
// Every core: the row maxima of its n tiles (compute output, column 0) as order-preserving 16-bit keys go to the
// merge core of each row (landing CB 4 at offset core * n * 2, the same address on every core), then a semaphore
// increment there. Merge core r (cores 0..31, row r): waits for all G cores, selects the 32 best groups, reads those
// groups' row from DRAM, takes the top-32 of the 1024 values and writes row r of the outputs (sorted descending):
// values bf16 TILE [32, 32], indices uint16 TILE [32, 32] (index within the shard).
// Common args: n, G, logits address, out values address, out indices address. Per-core args: core index, then the
// NoC x, y of the merge cores of rows 0..31.
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t A = 64, TILE = 2048, K = 32;
constexpr uint32_t CB_OUT = 2, CB_STAGE = 3, CB_LAND = 4, CB_MSCR = 5;

FORCE_INLINE uint32_t key(uint32_t b) {
    if ((b & 0x7FFFu) == 0) {
        return 0x8000u;
    }
    return (b & 0x8000u) ? (0xFFFFu - b) : (b | 0x8000u);
}
FORCE_INLINE uint32_t elem_off(uint32_t r, uint32_t c) {  // bf16 / uint16 tile
    return ((((r >> 4) * 2 + (c >> 4)) * 256) + (r & 15) * 16 + (c & 15)) * 2;
}
}  // namespace

void kernel_main() {
    const uint32_t n = get_common_arg_val<uint32_t>(0);
    const uint32_t G = get_common_arg_val<uint32_t>(1);
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_i_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(0);

    // ---- group maxima -> keys, staged per row: stage[r * n + j]
    const uint32_t land = get_write_ptr(CB_LAND);
    {
    DeviceZoneScopedN("TK-WAITC");
    cb_wait_front(CB_OUT, n);
    }
    {
    DeviceZoneScopedN("TK-STAGE");
    const uint32_t outs = get_read_ptr(CB_OUT);
    volatile tt_l1_ptr uint16_t* stage = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_STAGE));
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t tile = outs + j * TILE;
        for (uint32_t r = 0; r < 32; ++r) {
            stage[r * n + j] = uint16_t(key(*reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + elem_off(r, 0))));
        }
    }
    cb_pop_front(CB_OUT, n);
    const uint32_t stage_addr = get_write_ptr(CB_STAGE);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t x = get_arg_val<uint32_t>(1 + 2 * r), y = get_arg_val<uint32_t>(2 + 2 * r);
        noc_async_write(stage_addr + r * n * 2, get_noc_addr(x, y, land + me * n * 2), n * 2);
    }
    noc_async_write_barrier();
    }
    const uint32_t sem = get_semaphore(0);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t x = get_arg_val<uint32_t>(1 + 2 * r), y = get_arg_val<uint32_t>(2 + 2 * r);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    }
    if (me >= 32) {
        noc_async_atomic_barrier();
        return;
    }

    // ---- merge: row r = me
    const uint32_t r = me;
    volatile tt_l1_ptr uint32_t* semp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    {
    DeviceZoneScopedN("TK-WAITS");
    noc_semaphore_wait_min(semp, G);
    }
    volatile tt_l1_ptr uint16_t* keys = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(land);
    const uint32_t total = G * n;
    uint32_t tk[K], tt[K];  // best groups, keys descending
    uint32_t cnt = 0;
    uint32_t thr = 0;
    {
    DeviceZoneScopedN("TK-SEL");
    for (uint32_t p = 0; p < total; ++p) {
        const uint32_t k = keys[p];
        if (cnt == K && k <= thr) {
            continue;
        }
        uint32_t i = cnt < K ? cnt++ : K - 1;
        while (i > 0 && tk[i - 1] < k) {
            tk[i] = tk[i - 1];
            tt[i] = tt[i - 1];
            --i;
        }
        tk[i] = k;
        tt[i] = p;
        thr = tk[K - 1];
    }
    }

    // the 32 groups' row r from DRAM: two 64 B chunks per group
    const uint32_t scr = get_write_ptr(CB_MSCR);
    const InterleavedAddrGen<true> lg = {.bank_base_address = logits_addr, .page_size = TILE};
    {
    DeviceZoneScopedN("TK-GRD");
    for (uint32_t q = 0; q < K; ++q) {
        for (uint32_t h = 0; h < 2; ++h) {
            noc_async_read(lg.get_noc_addr(tt[q], elem_off(r, 16 * h) & ~(A - 1)), scr + (q * 2 + h) * A, A);
        }
    }
    noc_async_read_barrier();
    }

    // top-32 of the 1024 values (keys descending; value bits and shard index alongside)
    uint32_t ek[K], ev[K], ei[K];
    cnt = 0;
    thr = 0;
    {
    DeviceZoneScopedN("TK-TOP");
    for (uint32_t q = 0; q < K; ++q) {
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t h = c >> 4;
            const uint32_t b =
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + (q * 2 + h) * A + (elem_off(r, c) & (A - 1)));
            const uint32_t k = key(b);
            if (cnt == K && k <= thr) {
                continue;
            }
            uint32_t i = cnt < K ? cnt++ : K - 1;
            while (i > 0 && ek[i - 1] < k) {
                ek[i] = ek[i - 1];
                ev[i] = ev[i - 1];
                ei[i] = ei[i - 1];
                --i;
            }
            ek[i] = k;
            ev[i] = b;
            ei[i] = tt[q] * 32 + c;
            thr = ek[K - 1];
        }
    }
    }

    // row r of the outputs: rank c at column c
    const uint32_t ov = scr + 2 * K * A;  // 2 halves x 32 B values, then 2 halves x 32 B indices
    volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ov);
    for (uint32_t c = 0; c < K; ++c) {
        o[c] = uint16_t(ev[c]);
        o[32 + c] = uint16_t(ei[c]);
    }
    const InterleavedAddrGen<true> gv = {.bank_base_address = out_v_addr, .page_size = TILE};
    const InterleavedAddrGen<true> gi = {.bank_base_address = out_i_addr, .page_size = TILE};
    for (uint32_t h = 0; h < 2; ++h) {
        noc_async_write(ov + h * 32, gv.get_noc_addr(0, elem_off(r, 16 * h)), 32);
        noc_async_write(ov + 64 + h * 32, gi.get_noc_addr(0, elem_off(r, 16 * h)), 32);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *semp = 0;
}
