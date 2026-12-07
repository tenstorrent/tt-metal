// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36_kernels.gate_mul_g (a52): per position p = r * CT + c of this core, tile A[p] (out, bf16) into CB_A and into CB_B
// the fp32 gate tile of head h = c / HT: element (t, j) = float(G[r](t, h)) for every column j (G: linear_g's bf16
// [R, 32] output, one tile per row-tile; bf16 -> fp32 is exact). That is the expand matmul's output tile, made here.
//
// tile layout: datum (t, c) at element ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t CT = get_compile_time_arg_val(3);
    constexpr uint32_t HT = get_compile_time_arg_val(4);
    constexpr auto a_args = TensorAccessorArgs<5>();
    constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t BP = 2048;
    const auto s_a = TensorAccessor(a_args, a_addr);
    const auto s_g = TensorAccessor(g_args, g_addr);
    Noc noc;
    CircularBuffer cba(cb_a), cbb(cb_b), cbg(cb_g);
    cbg.reserve_back(1);
    const uint32_t gl1 = get_write_ptr(cb_g);
    volatile tt_l1_ptr uint16_t* gt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gl1);
    uint32_t cur_r = 0xFFFFFFFFu;
    // a73: the previous position's gate tile (same row tile and head) is copied by a local NoC read instead of
    // rebuilt with 1024 scalar stores (the head's HT column tiles share it)
    uint32_t prev_r = 0xFFFFFFFFu, prev_h = 0xFFFFFFFFu, prev_b = 0;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        const uint32_t c = p - r * CT;
        const uint32_t h = c / HT;
        cba.reserve_back(1);
        cbb.reserve_back(1);
        noc.async_read(s_a, cba, BP, {.page_id = p}, {.offset_bytes = 0});
#ifndef GEXP_COPY
#define GEXP_COPY 0
#endif
        const uint32_t b_l1 = get_write_ptr(cb_b);
        if (GEXP_COPY && r == prev_r && h == prev_h) {
            noc_async_read(get_noc_addr(prev_b), b_l1, 2 * BP);  // the fp32 tile (4 KB)
            noc.async_read_barrier();
            prev_b = b_l1;
            cba.push_back(1);
            cbb.push_back(1);
            continue;
        }
        if (r != cur_r) {
            noc.async_read(s_g, cbg, BP, {.page_id = r}, {.offset_bytes = 0});
            cur_r = r;
        }
        noc.async_read_barrier();
        prev_r = r;
        prev_h = h;
        prev_b = b_l1;
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_l1);
        for (uint32_t t = 0; t < 32; ++t) {
            const uint32_t v = static_cast<uint32_t>(gt[((t >> 4) * 2 + (h >> 4)) * 256 + (t & 15) * 16 + (h & 15)]) << 16;
            volatile tt_l1_ptr uint32_t* row = b + (t >> 4) * 512 + (t & 15) * 16;  // face (t/16, 0), row t%16
            for (uint32_t j = 0; j < 16; ++j) {
                row[j] = v;
                row[256 + j] = v;  // face (t/16, 1)
            }
        }
        cba.push_back(1);
        cbb.push_back(1);
    }
}
