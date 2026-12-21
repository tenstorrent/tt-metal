// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"

#include "isunique_common.hpp"

void kernel_main() {
    using namespace isunique;

    const uint32_t output_address = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto output = TensorAccessor(output_args, output_address);
    Noc noc;
    CircularBuffer output_cb(cb_output);

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit unit = unit_at(u);
        if (unit.len == 0) {
            continue;
        }
        output_cb.wait_front(1);
        const uint32_t read_ptr = output_cb.get_read_ptr();
        noc.async_write(
            output_cb,
            output,
            unit.len * sizeof(uint32_t),
            {.offset_bytes = align_power_of_2(read_ptr, align_bytes) - read_ptr},
            {.page_id = unit.page, .offset_bytes = unit.offset * sizeof(uint32_t)});
        noc.async_write_barrier();
        output_cb.pop_front(1);
    }
}
