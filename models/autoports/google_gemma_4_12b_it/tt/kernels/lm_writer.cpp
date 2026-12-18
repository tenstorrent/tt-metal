// SPDX-License-Identifier: Apache-2.0
// LM head worker dataflow (BRISC): ones tile, x multicast handshake, logits tiles out to DRAM, and an exact
// per-row top-64 of this worker's columns (min-heap on order-preserving integer keys of the fp32 logits) written
// as candidates: values [32, 2048] fp32 and labels (chip-local vocab ids) [32, 2048] uint32 per chip, this worker
// owning columns [64*w, 64*w + 64). The logits tensor has 32x32 fp32 tiles; a [TH, 32] tile (faces 0, 1) is its
// first TH*128 bytes for TH = 16 or 32.
// Compile-time args: cb_x, cb_ones, cb_lg, TH, KTX, sem_in, B, cb_heap, cb_mx (per-row max of each logits tile, from
//                    the compute), then TensorAccessor args of logits,
//                    candidate values, candidate labels
// Runtime args: NT, tile0 (first vocab column tile), lg_addr, cv_addr, ci_addr, w (candidate slot)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
constexpr uint32_t cb_lg = get_compile_time_arg_val(2);
constexpr uint32_t TH = get_compile_time_arg_val(3);
constexpr uint32_t KTX = get_compile_time_arg_val(4);
constexpr uint32_t sem_in_id = get_compile_time_arg_val(5);
constexpr uint32_t B = get_compile_time_arg_val(6);
constexpr uint32_t cb_heap = get_compile_time_arg_val(7);
constexpr uint32_t cb_mx = get_compile_time_arg_val(8);
constexpr uint32_t T32 = TH * 128;
constexpr uint32_t K = 64;

static inline uint32_t key_of(uint32_t f) { return (f & 0x80000000u) ? ~f : (f | 0x80000000u); }
static inline uint32_t f_of(uint32_t k) { return (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k; }

static inline void heap_replace_root(uint32_t* key, uint32_t* id, uint32_t k, uint32_t v) {
    uint32_t i = 0;
    while (true) {
        uint32_t l = 2 * i + 1;
        if (l >= K) {
            break;
        }
        uint32_t r = l + 1;
        uint32_t m = (r < K && key[r] < key[l]) ? r : l;
        if (key[m] >= k) {
            break;
        }
        key[i] = key[m];
        id[i] = id[m];
        i = m;
    }
    key[i] = k;
    id[i] = v;
}

void kernel_main() {
    const uint32_t NT = get_arg_val<uint32_t>(0);
    const uint32_t tile0 = get_arg_val<uint32_t>(1);
    const uint32_t lg_addr = get_arg_val<uint32_t>(2);
    const uint32_t cv_addr = get_arg_val<uint32_t>(3);
    const uint32_t ci_addr = get_arg_val<uint32_t>(4);
    const uint32_t wslot = get_arg_val<uint32_t>(5);
    constexpr auto lg_args = TensorAccessorArgs<9>();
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
    for (uint32_t i = 0; i < B * K; ++i) {
        hkey[i] = 0;  // below every real key
        hid[i] = 0;
    }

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
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t* key = hkey + b * K;
            uint32_t* id = hid + b * K;
            uint32_t thr = key[0];
            if (thr & 0x80000000u) {
                // positive threshold (fp32 bits tf). mx is this row's max from the FPU reduce, at bf16 precision
                // (measured; within 1 << 16 of the true max's bits): a negative mx, or mx + 2 bf16 ulps <= tf,
                // means no value of the row exceeds thr
                const uint32_t tf = thr & 0x7fffffffu;
                const uint32_t m = mx[b * 16];
                if ((m & 0x80000000u) || m + (1u << 17) <= tf) {
                    continue;
                }
            }
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t* row = t + face * TH * 16 + b * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t k = key_of(row[c]);
                    if (k > thr) {
                        heap_replace_root(key, id, k, vbase + face * 16 + c);
                        thr = key[0];
                    }
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_lg, 1);
        cb_pop_front(cb_mx, 1);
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
