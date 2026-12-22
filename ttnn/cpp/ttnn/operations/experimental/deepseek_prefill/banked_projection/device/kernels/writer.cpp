// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "plan.hpp"

void kernel_main() {
    using namespace banked_projection;
    constexpr Plan plan{get_compile_time_arg_val(0) != 0};
    constexpr auto args = TensorAccessorArgs<1>();
    constexpr uint32_t bytes = get_tile_size(output);
    const auto dest = TensorAccessor(args, get_common_arg_val<uint32_t>(0), bytes);
    const uint32_t column = get_arg_val<uint32_t>(0);
    const uint32_t width = get_arg_val<uint32_t>(1);
    cb_wait_front(output, mt * width);
    uint32_t src = get_read_ptr(output);
    // Group-major columns feed WO-B directly, with no separate head concatenation.
    for (uint32_t row = 0; row < mt; ++row) {
        for (uint32_t j = 0; j < width; ++j) {
            noc_async_write(src, dest.get_noc_addr(row * banks * plan.columns + column + j), bytes);
            src += bytes;
        }
    }
    noc_async_write_barrier();
    cb_pop_front(output, mt * width);
}
