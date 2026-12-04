// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a60 router logits on the matrix unit: per unit (h, eg, r) the RF_EG fp32 output tiles, page (h * RT + r) * ET +
// eg * EG + ee (reader_router_fpu.cpp's deal). RF_EPI: also the second output (scores + bias), same pages.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t core_i = get_absolute_logical_x() * RF_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RF_TOTAL / RF_NCORES, REM = RF_TOTAL % RF_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t CB_OUT = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    constexpr uint32_t EG = RF_EG, ET = RF_ET, RT = RF_RT, NEG = RF_NEG;
    const uint32_t opage = get_local_cb_interface(CB_OUT).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);
#if RF_EPI
    constexpr uint32_t CB_OUT2 = 17;
    constexpr auto out2_args = TensorAccessorArgs<RF_O2_CTA>();
    const auto s_out2 = TensorAccessor(out2_args, get_common_arg_val<uint32_t>(1));
    CircularBuffer cbo2(CB_OUT2);
#endif

    Noc noc;
    CircularBuffer cbo(CB_OUT);
    constexpr uint32_t GR = RF_GR, RTG = RT / GR, NT = GR * EG;  // output tile ri * EG + ee of the unit
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t key = u / RTG;
        const uint32_t r0 = (u - key * RTG) * GR;
        const uint32_t h = key / NEG;
        const uint32_t eg = key - h * NEG;
        cbo.wait_front(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            const uint32_t page = (h * RT + r0 + t / EG) * ET + eg * EG + t % EG;
            noc.async_write(cbo, s_out, opage, {.offset_bytes = t * opage}, {.page_id = page});
        }
#if RF_EPI
        cbo2.wait_front(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            const uint32_t page = (h * RT + r0 + t / EG) * ET + eg * EG + t % EG;
            noc.async_write(cbo2, s_out2, opage, {.offset_bytes = t * opage}, {.page_id = page});
        }
#endif
        noc.async_write_barrier();
        cbo.pop_front(NT);
#if RF_EPI
        cbo2.pop_front(NT);
#endif
    }
}
