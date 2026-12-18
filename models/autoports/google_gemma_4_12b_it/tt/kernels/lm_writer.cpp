// SPDX-License-Identifier: Apache-2.0
// LM head worker dataflow (BRISC): ones tile, x multicast handshake, logits tiles out to DRAM, and an exact
// per-row top-64 of this worker's columns (min-heap on order-preserving integer keys of the fp32 logits; a row of a
// tile is scanned only if the compute's row max can exceed the heap's minimum) written
// as candidates: values [32, 2048] fp32 and labels (chip-local vocab ids) [32, 2048] uint32 per chip, this worker
// owning columns [64*w, 64*w + 64). The logits tensor has 32x32 fp32 tiles; a [TH, 32] tile (faces 0, 1) is its
// first TH*128 bytes for TH = 16 or 32.
// Compile-time args: cb_x, cb_ones, cb_lg, TH, KTX, sem_in, B, cb_heap, cb_mx (per-row max of each logits tile, from
//                    the compute), BW (users scanned here; the rest on the compute's pack thread), then TensorAccessor
//                    args of logits, candidate values, candidate labels
// Runtime args: NT, tile0 (first vocab column tile), lg_addr, cv_addr, ci_addr, w (candidate slot)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "lm_topk.hpp"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
constexpr uint32_t cb_lg = get_compile_time_arg_val(2);
constexpr uint32_t TH = get_compile_time_arg_val(3);
constexpr uint32_t KTX = get_compile_time_arg_val(4);
constexpr uint32_t sem_in_id = get_compile_time_arg_val(5);
constexpr uint32_t B = get_compile_time_arg_val(6);
constexpr uint32_t cb_heap = get_compile_time_arg_val(7);
constexpr uint32_t cb_mx = get_compile_time_arg_val(8);
constexpr uint32_t BW = get_compile_time_arg_val(9);  // users [0, BW) here, [BW, B) on the compute's pack thread
constexpr uint32_t T32 = TH * 128;
using lmtopk::f_of;
using lmtopk::K;

void kernel_main() {
    const uint32_t NT = get_arg_val<uint32_t>(0);
    const uint32_t tile0 = get_arg_val<uint32_t>(1);
    const uint32_t lg_addr = get_arg_val<uint32_t>(2);
    const uint32_t cv_addr = get_arg_val<uint32_t>(3);
    const uint32_t ci_addr = get_arg_val<uint32_t>(4);
    const uint32_t wslot = get_arg_val<uint32_t>(5);
    constexpr auto lg_args = TensorAccessorArgs<10>();
    constexpr auto cv_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
    constexpr auto ci_args = TensorAccessorArgs<cv_args.next_compile_time_args_offset()>();
    const auto lg = TensorAccessor(lg_args, lg_addr, 4096);
    const auto cv = TensorAccessor(cv_args, cv_addr, 4096);
    const auto ci = TensorAccessor(ci_args, ci_addr, 4096);

    cb_reserve_back(cb_ones, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
    }
    cb_push_back(cb_ones, 1);

    // heaps: B x K keys, B x K ids; then 4 output tiles (2 values, 2 labels)
    cb_reserve_back(cb_heap, 1);
    uint32_t* const hkey = reinterpret_cast<uint32_t*>(get_write_ptr(cb_heap));
    uint32_t* const hid = hkey + B * K;
    uint32_t* const otile = hid + B * K;  // 16 B aligned: B*K*8 bytes before it
    volatile uint32_t* const done = otile + 2048;  // set by the pack thread when its users' heaps are final
    for (uint32_t i = 0; i < BW * K; ++i) {
        hkey[i] = 0;  // below every real key (the pack thread clears its own users)
        hid[i] = 0;
    }
    *done = 0;  // before x is released: the pack thread sets it only after its last tile

    cb_reserve_back(cb_x, KTX);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_in_id)), 1);
    cb_push_back(cb_x, KTX);
    for (uint32_t n = 0; n < NT; ++n) {
        cb_wait_front(cb_lg, 1);
        cb_wait_front(cb_mx, 1);
        const uint32_t src = get_read_ptr(cb_lg);
        const uint32_t* mx = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_mx));  // row b's max at [b * 16]
        noc_async_write(src, lg.get_noc_addr(tile0 + n), T32);
        invalidate_l1_cache();
        const uint32_t* t = reinterpret_cast<const uint32_t*>(src);
        const uint32_t vbase = (tile0 + n) * 32;
        lmtopk::scan_tile<TH>(t, mx, 0, BW, hkey, hid, vbase);
        noc_async_writes_flushed();
        cb_pop_front(cb_lg, 1);
        cb_pop_front(cb_mx, 1);
    }
    if constexpr (BW < B) {
        do {
            invalidate_l1_cache();
        } while (*done != 1);
        invalidate_l1_cache();
    }
    // candidates: two 32x32 tiles per tensor; element (row b, col j) of a tile at face (b/16)*2 + j/16
    for (uint32_t q = 0; q < 2; ++q) {
        uint32_t* tv = otile;
        uint32_t* tl = otile + 1024;
        for (uint32_t i = 0; i < 1024; ++i) {
            tv[i] = 0xff800000u;  // -inf
            tl[i] = 0;
        }
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t s = q * 32 + j;
                const uint32_t e = ((b >> 4) * 2 + (j >> 4)) * 256 + (b & 15) * 16 + (j & 15);
                tv[e] = f_of(hkey[b * K + s]);
                tl[e] = hid[b * K + s];
            }
        }
        noc_async_write(reinterpret_cast<uint32_t>(tv), cv.get_noc_addr(wslot * 2 + q), 4096);
        noc_async_write(reinterpret_cast<uint32_t>(tl), ci.get_noc_addr(wslot * 2 + q), 4096);
        noc_async_write_barrier();
    }
    noc_async_write_barrier();
}
