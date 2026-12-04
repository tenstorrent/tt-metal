// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36_kernels.qk_norm_rope, writer: per unit u of this core the 4 bf16 output tiles to q' (u < UT) or k' (u - UT).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ok_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t UT = get_compile_time_arg_val(1);
    constexpr auto oq_args = TensorAccessorArgs<2>();
    constexpr auto ok_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();
    constexpr uint32_t DT = 4;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_oq = TensorAccessor(oq_args, oq_addr);
    const auto s_ok = TensorAccessor(ok_args, ok_addr);
    Noc noc;
    CircularBuffer cbo(cb_out);
    for (uint32_t ui = start; ui < start + count; ++ui) {
#if QK_RMAJ
        // a42 "qkrm": idx = r * 2H + (is_k * H + head) (reader_a36_qknr.cpp)
        constexpr uint32_t HH = UT / QK_RTM;
#ifndef QK_HK
#define QK_HK (UT / QK_RTM)
#endif
        constexpr uint32_t PER = HH + QK_HK;  // a73: GQA k (QK_HK k heads)
        const uint32_t rr = ui / PER, rem = ui - rr * PER;
        const uint32_t u = (rem >= HH ? UT : 0) + (rem >= HH ? rem - HH : rem) * QK_RTM + rr;
#else
        const uint32_t u = ui;
#endif
        const bool is_k = u >= UT;
        const uint32_t ur = is_k ? u - UT : u;
        for (uint32_t c = 0; c < DT; ++c) {
            cbo.wait_front(1);
            if (is_k) {
                noc.async_write(cbo, s_ok, page, {.offset_bytes = 0}, {.page_id = ur * DT + c});
            } else {
                noc.async_write(cbo, s_oq, page, {.offset_bytes = 0}, {.page_id = ur * DT + c});
            }
            noc.async_write_barrier();
            cbo.pop_front(1);
        }
    }
}
