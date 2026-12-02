// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 expert-parallel routed experts (expert_kernel.py), writer: per unit of this core's plan (written by the
// reader), each output tile-row (32 untilized bf16 rows) to rows g * n + row0 + 32 m + r of y, valid rows only.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(1);
    constexpr auto y_args = TensorAccessorArgs<2>();
    constexpr uint32_t ROW_BYTES = EX_DT * 32 * 2;
    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);

    Noc noc;
    CircularBuffer cbo(cb_out), cbplan(cb_plan);
    cbplan.wait_front(1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr());
    const uint32_t units = plan[0];
    for (uint32_t u = 0; u < units; ++u) {
        volatile tt_l1_ptr uint32_t* unit = plan + 1 + u * 4;
        const uint32_t g = unit[0], row0 = unit[1], mt = unit[2], rows = unit[3];
        for (uint32_t m = 0; m < mt; ++m) {
            cbo.wait_front(EX_DT);
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            const uint32_t base = g * EX_N + row0 + m * 32;
            for (uint32_t r = 0; r < valid; ++r) {
                noc.async_write(cbo, y_acc, ROW_BYTES, {.offset_bytes = r * ROW_BYTES}, {.page_id = base + r});
            }
            noc.async_write_barrier();
            cbo.pop_front(EX_DT);
        }
    }
}
