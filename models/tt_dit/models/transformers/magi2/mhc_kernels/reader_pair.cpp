// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// layer_kernels._pair_op: per position p = r * CT + c of this core (the column-major deal of MHC_TOTAL), tile
// A[r * A_STRIDE + A_OFF + c] into CB_A and B[r * B_STRIDE + B_OFF + c] into CB_B (A and B may be one tensor).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t A_STRIDE = get_compile_time_arg_val(3);
    constexpr uint32_t A_OFF = get_compile_time_arg_val(4);
    constexpr uint32_t B_STRIDE = get_compile_time_arg_val(5);
    constexpr uint32_t B_OFF = get_compile_time_arg_val(6);
    constexpr auto a_args = TensorAccessorArgs<7>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t a_page = get_local_cb_interface(cb_a).fifo_page_size;
    const uint32_t b_page = get_local_cb_interface(cb_b).fifo_page_size;
    const auto s_a = TensorAccessor(a_args, a_addr);
    const auto s_b = TensorAccessor(b_args, b_addr);
    Noc noc;
    CircularBuffer cba(cb_a), cbb(cb_b);
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        const uint32_t c = p - r * CT;
        cba.reserve_back(1);
        cbb.reserve_back(1);
        noc.async_read(s_a, cba, a_page, {.page_id = r * A_STRIDE + A_OFF + c}, {.offset_bytes = 0});
        noc.async_read(s_b, cbb, b_page, {.page_id = r * B_STRIDE + B_OFF + c}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cba.push_back(1);
        cbb.push_back(1);
    }
}
