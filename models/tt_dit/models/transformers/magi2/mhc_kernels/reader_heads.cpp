// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 head split / merge as a tile permutation (heads_kernel.py): this core's output tiles p (the column-major
// deal of MHC_TOTAL), each read from its source tile, BLOCK at a time.
//   TO_HEADS 1 (split): out [H, RT, DT] tile p = (h, rt, c) <- in [RT, H * DT] tile rt * H * DT + h * DT + c
//   TO_HEADS 0 (merge): out [RT, H * DT] tile p = (rt, h, c) <- in [H, RT, DT] tile h * RT * DT + rt * DT + c

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t RT = get_compile_time_arg_val(2);
    constexpr uint32_t DT = get_compile_time_arg_val(3);
    constexpr uint32_t TO_HEADS = get_compile_time_arg_val(4);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(5);
    constexpr auto in_args = TensorAccessorArgs<6>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb).fifo_page_size;
    const auto s_in = TensorAccessor(in_args, in_addr);
    Noc noc;
    CircularBuffer cbo(cb);
    for (uint32_t p0 = start; p0 < start + count; p0 += BLOCK) {
        const uint32_t nb = (start + count - p0) < BLOCK ? (start + count - p0) : BLOCK;
        cbo.reserve_back(BLOCK);
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t p = p0 + b;
            uint32_t src;
            if constexpr (TO_HEADS) {
                const uint32_t h = p / (RT * DT), rem = p - h * (RT * DT);
                const uint32_t rt = rem / DT, c = rem - rt * DT;
                src = rt * (H * DT) + h * DT + c;
            } else {
                const uint32_t rt = p / (H * DT), rem = p - rt * (H * DT);
                const uint32_t h = rem / DT, c = rem - h * DT;
                src = h * (RT * DT) + rt * DT + c;
            }
            noc.async_read(s_in, cbo, page, {.page_id = src}, {.offset_bytes = b * page});
        }
        noc.async_read_barrier();
        cbo.push_back(BLOCK);
    }
}
