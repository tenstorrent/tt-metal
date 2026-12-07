// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a68 "qkh" writer (writer_a36_qknr.cpp with per-segment outputs): unit u (u < UT q, else k; ur = head * RT + r) ->
// q_s / k_s [1, H, R_s, 128] of segment s (rows [0, R0T) and [R0T, RT) in row tiles), page (head * R_sT + r - r_s) * 4 + c.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t q0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t q1_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k1_addr = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t UT = get_compile_time_arg_val(1);
    constexpr uint32_t RTM = get_compile_time_arg_val(2);
    constexpr uint32_t R0T = get_compile_time_arg_val(3);
    constexpr auto q0_args = TensorAccessorArgs<4>();
    constexpr auto k0_args = TensorAccessorArgs<q0_args.next_compile_time_args_offset()>();
    constexpr auto q1_args = TensorAccessorArgs<k0_args.next_compile_time_args_offset()>();
    constexpr auto k1_args = TensorAccessorArgs<q1_args.next_compile_time_args_offset()>();
    constexpr uint32_t DT = 4;
    constexpr uint32_t HH = UT / RTM;
    constexpr uint32_t R1T = RTM - R0T;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_q0 = TensorAccessor(q0_args, q0_addr);
    const auto s_k0 = TensorAccessor(k0_args, k0_addr);
    const auto s_q1 = TensorAccessor(q1_args, q1_addr);
    const auto s_k1 = TensorAccessor(k1_args, k1_addr);
    Noc noc;
    CircularBuffer cbo(cb_out);
    for (uint32_t ui = start; ui < start + count; ++ui) {
#if QK_RMAJ
        const uint32_t rr = ui / (2 * HH), rem = ui - rr * (2 * HH);
        const uint32_t u = (rem >= HH ? UT : 0) + (rem >= HH ? rem - HH : rem) * RTM + rr;
#else
        const uint32_t u = ui;
#endif
        const bool is_k = u >= UT;
        const uint32_t ur = is_k ? u - UT : u;
        const uint32_t head = ur / RTM, r = ur - head * RTM;
        const bool seg0 = r < R0T;
        const uint32_t base = seg0 ? (head * R0T + r) * DT : (head * R1T + r - R0T) * DT;
        for (uint32_t c = 0; c < DT; ++c) {
            cbo.wait_front(1);
            if (seg0) {
                if (is_k) {
                    noc.async_write(cbo, s_k0, page, {.offset_bytes = 0}, {.page_id = base + c});
                } else {
                    noc.async_write(cbo, s_q0, page, {.offset_bytes = 0}, {.page_id = base + c});
                }
            } else {
                if (is_k) {
                    noc.async_write(cbo, s_k1, page, {.offset_bytes = 0}, {.page_id = base + c});
                } else {
                    noc.async_write(cbo, s_q1, page, {.offset_bytes = 0}, {.page_id = base + c});
                }
            }
            noc_async_writes_flushed();  // the tile has left L1 (completion: the barrier at the end)
            cbo.pop_front(1);
        }
    }
    noc_async_write_barrier();
}
