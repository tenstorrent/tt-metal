// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// layer_kernels.gate_mul_gseg: reader_gate_expand.cpp reading the attention output straight from the ring SDPA's
// per-segment outputs [1, H, R_s, 128] (segment s: rows [0, R0T) and [R0T, RT) in row tiles) instead of their
// concat + nlp_concat_heads [1, 1, R, H * 128]: position p = r * CT + c (head h = c / HT, column tile c % HT) is page
// (h * R_sT + r - r_s) * HT + c % HT of segment s. The gate tile of head h (fp32, from linear_g's bf16 [R, 32]) is
// built once per (r, h) run of this core's positions and copied in L1 for the run's other positions. G_SPLIT: g in two
// row parts, pages from G_SPLIT on in the second (common arg 3; split_pages.hpp).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "split_pages.hpp"

#ifndef G_SPLIT
#define G_SPLIT 0
#endif

void kernel_main() {
    const uint32_t a0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t a1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t CT = get_compile_time_arg_val(3);
    constexpr uint32_t HT = get_compile_time_arg_val(4);
    constexpr uint32_t RT = get_compile_time_arg_val(5);
    constexpr uint32_t R0T = get_compile_time_arg_val(6);
    constexpr auto a0_args = TensorAccessorArgs<7>();
    constexpr auto a1_args = TensorAccessorArgs<a0_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<a1_args.next_compile_time_args_offset()>();
    constexpr uint32_t R1T = RT - R0T;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t BP = 2048, FP = 4096;
    const auto s_a0 = TensorAccessor(a0_args, a0_addr);
    const auto s_a1 = TensorAccessor(a1_args, a1_addr);
    const auto s_g = TensorAccessor(g_args, g_addr);
    const auto s_g1 = TensorAccessor(g_args, G_SPLIT ? get_common_arg_val<uint32_t>(3) : g_addr);
    Noc noc;
    CircularBuffer cba(cb_a), cbb(cb_b), cbg(cb_g);
    cbg.reserve_back(1);
    const uint32_t gl1 = get_write_ptr(cb_g);
    volatile tt_l1_ptr uint16_t* gt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gl1);
    uint32_t cur_r = 0xFFFFFFFFu, cur_h = 0xFFFFFFFFu, prev_b = 0;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        const uint32_t c = p - r * CT;
        const uint32_t h = c / HT;
        const uint32_t cc = c - h * HT;
        cba.reserve_back(1);
        cbb.reserve_back(1);
        if (r < R0T) {
            noc.async_read(s_a0, cba, BP, {.page_id = (h * R0T + r) * HT + cc}, {.offset_bytes = 0});
        } else {
            noc.async_read(s_a1, cba, BP, {.page_id = (h * R1T + r - R0T) * HT + cc}, {.offset_bytes = 0});
        }
        const uint32_t bl1 = get_write_ptr(cb_b);
        const bool same = r == cur_r && h == cur_h;
        if (same) {  // the previous position's gate tile (still in CB_B: two slots, this is the other one)
            noc_async_read(get_noc_addr(prev_b), bl1, FP);
        } else if (r != cur_r) {
            uint32_t gpage = r;
            const auto& sg = split_part<G_SPLIT>(s_g, s_g1, gpage);
            noc.async_read(sg, cbg, BP, {.page_id = gpage}, {.offset_bytes = 0});
        }
        noc.async_read_barrier();
        if (!same) {
            volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bl1);
            for (uint32_t t = 0; t < 32; ++t) {
                const uint32_t v = static_cast<uint32_t>(gt[((t >> 4) * 2 + (h >> 4)) * 256 + (t & 15) * 16 + (h & 15)])
                                   << 16;
                volatile tt_l1_ptr uint32_t* row = b + (t >> 4) * 512 + (t & 15) * 16;  // face (t/16, 0), row t%16
                for (uint32_t j = 0; j < 16; ++j) {
                    row[j] = v;
                    row[256 + j] = v;  // face (t/16, 1)
                }
            }
            cur_r = r;
            cur_h = h;
        }
        prev_b = bl1;
        cba.push_back(1);
        cbb.push_back(1);
    }
}
