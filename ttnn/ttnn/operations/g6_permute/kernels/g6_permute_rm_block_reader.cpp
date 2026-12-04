// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute generic regime rm_block_transpose, reader: load_block.
// ROW_MAJOR, the output's last dim is input dim k != last. A block is the 2-D slab
//     in[..., k0 + kk, ..., w0 + ww]   kk < nk <= Kb, ww < nw <= Wb   (all other indices fixed),
// i.e. nk input sticks (stride ISS_k sticks apart), each read from element w0 for nw elements into
// staging row kk (row_bytes apart, 64-B aligned: w0 * elem_bytes is a multiple of 64 whenever Wb < W).
// Accumulators: 0 input stick of (k0, w0 stick), 1 output stick, 2 w0, 3 k0.
// Raw dataflow: no kernel_lib helper reads strided partial sticks.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_generic_common.hpp"

using namespace g6_permute_generic;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t elem_bytes = get_compile_time_arg_val(1);
constexpr uint32_t K = get_compile_time_arg_val(2);
constexpr uint32_t W = get_compile_time_arg_val(3);
constexpr uint32_t Kb = get_compile_time_arg_val(4);
constexpr uint32_t Wb = get_compile_time_arg_val(5);
constexpr uint32_t in_row_bytes = get_compile_time_arg_val(6);
constexpr uint32_t in_stick_stride_k = get_compile_time_arg_val(7);
constexpr uint32_t in_aligned_page_bytes = get_compile_time_arg_val(8);
constexpr auto input_args = TensorAccessorArgs<9>();

void kernel_main() {
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    Odometer odo;
    odo.load();
    const auto input = TensorAccessor(input_args, input_addr, in_aligned_page_bytes);

    for (; remaining > 0; --remaining) {
        const uint32_t nk = min_u32(Kb, K - odo.acc[3]);
        const uint32_t nw = min_u32(Wb, W - odo.acc[2]);
        const uint32_t offset = odo.acc[2] * elem_bytes;
        cb_reserve_back(cb_stage, 1);
        uint32_t row = align64(get_write_ptr(cb_stage));
        uint32_t stick = odo.acc[0];
        for (uint32_t kk = 0; kk < nk; ++kk) {
            noc_async_read(input.get_noc_addr(stick, offset), row, nw * elem_bytes);
            row += in_row_bytes;
            stick += in_stick_stride_k;
        }
        noc_async_read_barrier();
        cb_push_back(cb_stage, 1);
        odo.advance();
    }
}
