// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v head post-processing (PQ) reader (NCRISC): a ones tile and the q/k norm weights once, then per item
// (row r, slot) the head's DHt tiles of the fused qkv row, and a row's cos/sin when the core starts a row that has a
// q/k item here (see pq_compute.cpp).
// Compile-time args: cb_x, cb_ones, cb_wq, cb_wk, cb_cos, cb_sin, DHt, NQ, NKV, NCT, then TensorAccessor args:
//                    qkv, wq, wk, cos, sin
// Runtime args: item0, n_items, qkv_addr, wq_addr, wk_addr, cos_addr, sin_addr
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
constexpr uint32_t cb_wq = get_compile_time_arg_val(2);
constexpr uint32_t cb_wk = get_compile_time_arg_val(3);
constexpr uint32_t cb_cos = get_compile_time_arg_val(4);
constexpr uint32_t cb_sin = get_compile_time_arg_val(5);
constexpr uint32_t DHt = get_compile_time_arg_val(6);
constexpr uint32_t NQ = get_compile_time_arg_val(7);
constexpr uint32_t NKV = get_compile_time_arg_val(8);
constexpr uint32_t NCT = get_compile_time_arg_val(9);  // column tiles of the fused qkv row
constexpr uint32_t TA0 = 10;
constexpr uint32_t NSLOT = NQ + 2 * NKV;

template <typename A>
FORCE_INLINE void read_tiles(uint32_t cb, const A& acc, uint32_t t0, uint32_t n, uint32_t tb) {
    cb_reserve_back(cb, n);
    uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; ++i, l1 += tb) {
        noc_async_read_tile(t0 + i, acc, l1);
    }
    noc_async_read_barrier();
    cb_push_back(cb, n);
}

void kernel_main() {
    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    if (n_items == 0) {
        return;
    }
    const uint32_t qkv_addr = get_arg_val<uint32_t>(2);
    const uint32_t wq_addr = get_arg_val<uint32_t>(3);
    const uint32_t wk_addr = get_arg_val<uint32_t>(4);
    const uint32_t cos_addr = get_arg_val<uint32_t>(5);
    const uint32_t sin_addr = get_arg_val<uint32_t>(6);
    constexpr auto x_args = TensorAccessorArgs<TA0>();
    constexpr auto wq_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    const uint32_t tb = get_tile_size(cb_x);
    const auto xa = TensorAccessor(x_args, qkv_addr, tb);
    const auto wqa = TensorAccessor(wq_args, wq_addr, tb);
    const auto wka = TensorAccessor(wk_args, wk_addr, tb);
    const auto ca = TensorAccessor(c_args, cos_addr, tb);
    const auto sa = TensorAccessor(s_args, sin_addr, tb);

    cb_reserve_back(cb_ones, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3F803F80u;
        }
    }
    cb_push_back(cb_ones, 1);
    bool first = true;
    for (uint32_t it = item0; it < item0 + n_items; ++it) {
        const uint32_t r = it / NSLOT;
        const uint32_t slot = it % NSLOT;
        read_tiles(cb_x, xa, r * NCT + slot * DHt, DHt, tb);
        if (first) {  // weights after the first x (off the first item's critical path)
            read_tiles(cb_wq, wqa, 0, DHt, tb);
            read_tiles(cb_wk, wka, 0, DHt, tb);
            first = false;
        }
        if ((it == item0 || slot == 0) && slot < NQ + NKV) {
            read_tiles(cb_cos, ca, r * DHt, DHt, tb);
            read_tiles(cb_sin, sa, r * DHt, DHt, tb);
        }
    }
}
