// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a66 rf_kernels.side_merge, reader. Input: the gathered side partials G [1, SP * H, TT * 32, (DT + 2) * 32] bf16
// (shard-major heads; per row of tiles DT output tiles, then the (max, sum) stats tiles). Per unit p = h * TT + r of
// this core: the SP partials' DT output tiles into CB_O (partial s at s * DT) and their 2 stats tiles into CB_ST
// (partial s: max at 2s, sum at 2s + 1).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_o = get_compile_time_arg_val(0);
    constexpr uint32_t cb_st = get_compile_time_arg_val(1);
    constexpr uint32_t SP = get_compile_time_arg_val(2);
    constexpr uint32_t H = get_compile_time_arg_val(3);
    constexpr uint32_t TT = get_compile_time_arg_val(4);
    constexpr uint32_t DT = get_compile_time_arg_val(5);
    constexpr uint32_t W = DT + 2;
    constexpr auto g_args = TensorAccessorArgs<6>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_o).fifo_page_size;
    const auto s_g = TensorAccessor(g_args, g_addr);
    Noc noc;
    CircularBuffer cbo(cb_o), cbs(cb_st);
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t h = p / TT;
        const uint32_t r = p - h * TT;
        cbo.reserve_back(SP * DT);
        cbs.reserve_back(2 * SP);
        for (uint32_t s = 0; s < SP; ++s) {
            const uint32_t row = ((s * H + h) * TT + r) * W;
            for (uint32_t c = 0; c < DT; ++c) {
                noc.async_read(s_g, cbo, page, {.page_id = row + c}, {.offset_bytes = (s * DT + c) * page});
            }
            noc.async_read(s_g, cbs, page, {.page_id = row + DT}, {.offset_bytes = (2 * s) * page});
            noc.async_read(s_g, cbs, page, {.page_id = row + DT + 1}, {.offset_bytes = (2 * s + 1) * page});
        }
        noc.async_read_barrier();
        cbo.push_back(SP * DT);
        cbs.push_back(2 * SP);
    }
}
