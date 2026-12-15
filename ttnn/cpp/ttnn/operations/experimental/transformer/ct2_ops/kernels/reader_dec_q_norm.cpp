// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fast fused decoder cross-attention Q reader:
// Issues cqn reads, disjoint zeroing of unused rows [8..31], and all H=8 Q head reads in
// ONE single concurrent NOC burst with ONE single noc_async_read_barrier().

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// Zero rows [8..31] of 4 BF16 tiles (100% disjoint from rows [0..7] at [0..256) and [512..768)).
FORCE_INLINE void zero_4tiles_rows_8_31_async(uint32_t base_addr) {
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t t = base_addr + k * 2048u;
        noc_async_read(zeros_noc, t + 256u, 256u);   // Face 0 rows 8..15
        noc_async_read(zeros_noc, t + 768u, 256u);   // Face 1 rows 8..15
        noc_async_read(zeros_noc, t + 1024u, 512u);  // Face 2 rows 16..31
        noc_async_read(zeros_noc, t + 1536u, 512u);  // Face 3 rows 16..31
    }
}

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t WT_Q = get_compile_time_arg_val(1);  // H * 4 = 32
    constexpr uint32_t EPS_PAIR = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER_PAIR = get_compile_time_arg_val(3);  // 0x3c003c00 = 1/128

    constexpr auto q_args  = TensorAccessorArgs<4>();
    constexpr auto qn_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();

    const uint32_t q_addr  = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr = get_arg_val<uint32_t>(1);
    const uint32_t b       = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_q_in   = tt::CBIndex::c_0;  // 4 tiles
    constexpr uint32_t cb_qn     = tt::CBIndex::c_2;  // 4 tiles
    constexpr uint32_t cb_scaler = tt::CBIndex::c_7;  // 1 tile
    constexpr uint32_t cb_eps    = tt::CBIndex::c_8;  // 1 tile

    constexpr uint32_t tile_bytes = 2048;

    const auto q_acc  = TensorAccessor(q_args,  q_addr,  tile_bytes);
    const auto qn_acc = TensorAccessor(qn_args, qn_addr, tile_bytes);

    // 1. Issue ALL NOC reads (cqn + disjoint zeroing of rows 8..31 + Q rows 0..7) concurrently,
    // staggered by core index b so 32 cores sharing row_base hit 32 distinct L1 banks in parallel!
    cb_reserve_back(cb_qn, 4);
    uint32_t qn_l1 = get_write_ptr(cb_qn);
    for (uint32_t ki = 0; ki < 4; ++ki) {
        const uint32_t k = (ki + b) & 3u;
        noc_async_read_page(k, qn_acc, qn_l1 + k * tile_bytes);
    }

    cb_reserve_back(cb_q_in, 4);
    uint32_t q_l1 = get_write_ptr(cb_q_in);
    if constexpr (H == 8) {
        zero_4tiles_rows_8_31_async(q_l1);
    } else {
        const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t off = 0; off < 8192; off += MEM_ZEROS_SIZE) {
            noc_async_read(zeros_noc, q_l1 + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }

    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31;
    const uint32_t src_off0 = (r < 16) ? (r * 32) : (1024 + (r - 16) * 32);
    const uint32_t src_off1 = src_off0 + 512;
    const uint32_t row_base = tr * WT_Q;
    const uint32_t h_off = (b >> 2);
    const uint32_t k_off = (b & 3u);

    for (uint32_t hi = 0; hi < H; ++hi) {
        const uint32_t h = (hi + h_off) % H;
        const uint32_t dst_r0 = h * 32;
        const uint32_t dst_r1 = 512 + h * 32;
        const uint32_t t_base = row_base + h * 4;
        for (uint32_t ki = 0; ki < 4; ++ki) {
            const uint32_t k = (ki + k_off) & 3u;
            uint64_t src_noc = q_acc.get_noc_addr(t_base + k);
            uint32_t dst_t = q_l1 + k * tile_bytes;
            noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32);
            noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32);
        }
    }

    // 2. Fill scaler & eps while ALL NOC reads are in flight!
    cb_reserve_back(cb_scaler, 1);
    fill_words_fast(get_write_ptr(cb_scaler), 512, SCALER_PAIR);
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_eps, 1);
    fill_words_fast(get_write_ptr(cb_eps), 512, EPS_PAIR);
    cb_push_back(cb_eps, 1);

    // 3. Single barrier for everything!
    noc_async_read_barrier();
    cb_push_back(cb_qn, 4);
    cb_push_back(cb_q_in, 4);
}
