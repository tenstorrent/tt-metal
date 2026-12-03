// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv_nr 2D, writer (NOC_1): the core's head (h < NQ: q, < NQ + NKV: k, else v) for every owned row,
// Dt tiles per row, head-major as tt/kernels/qkv_nr/writer.cpp (no bias-channel pad tiles: the pad route keeps the 1D
// kernel).
// CTAs: Dt, NQ, NKV, Rt, Rs, TensorAccessorArgs q, k, v. RTAs: q, k, v addrs, row0, nrows, head

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    const uint32_t h = get_arg_val<uint32_t>(5);
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t NKV = get_compile_time_arg_val(2);
    constexpr uint32_t Rt = get_compile_time_arg_val(3);  // tile rows of x (one sequence when Rs == 0)
    constexpr uint32_t Rs = get_compile_time_arg_val(4);  // tile rows per sequence (batched layout), 0 = one sequence
    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t ob = get_tile_size(tt::CBIndex::c_16);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto v = TensorAccessor(v_args, v_addr);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t row = row0 + r;
        uint32_t b = 0, rr = row, rows = Rt;
        if constexpr (Rs > 0) {
            constexpr uint32_t rs = Rs > 0 ? Rs : 1;
            b = row / rs;
            rr = row % rs;
            rows = rs;
        }
        cb_o.wait_front(Dt);
        for (uint32_t d = 0; d < Dt; ++d) {
            const uint32_t off = d * ob;
            if (h < NQ) {
                noc.async_write(cb_o, q, ob, {.offset_bytes = off}, {.page_id = ((b * NQ + h) * rows + rr) * Dt + d});
            } else if (h < NQ + NKV) {
                noc.async_write(cb_o, k, ob, {.offset_bytes = off}, {.page_id = ((b * NKV + h - NQ) * rows + rr) * Dt + d});
            } else {
                noc.async_write(
                    cb_o, v, ob, {.offset_bytes = off}, {.page_id = ((b * NKV + h - NQ - NKV) * rows + rr) * Dt + d});
            }
        }
        noc.async_writes_flushed();
        cb_o.pop_front(Dt);
    }
    noc.async_write_barrier();
}
