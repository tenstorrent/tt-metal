// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start_unit = get_arg(args::start_unit);
    const uint32_t num_units = get_arg(args::num_units);

    constexpr uint32_t new_stick_bytes = get_arg(args::new_stick_bytes);
    constexpr uint32_t slab_bytes = get_arg(args::slab_bytes);
    constexpr uint32_t slot_bytes = get_arg(args::slot_bytes);
    constexpr uint32_t slabs_per_stick = get_arg(args::slabs_per_stick);
    constexpr uint32_t batch = get_arg(args::batch);

    const auto destination = TensorAccessor(tensor::dst);
    Noc noc;
    DataflowBuffer out_buffer(dfb::in);

    uint32_t unit = start_unit;
    uint32_t units_left = num_units;
    while (units_left > 0) {
        const uint32_t n = units_left < batch ? units_left : batch;
        out_buffer.wait_front(n);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t stick = (unit + j) / slabs_per_stick;
            const uint32_t column = (unit + j - stick * slabs_per_stick) * slab_bytes;
            const uint32_t stick_left = new_stick_bytes - column;
            // A slab never exceeds one NOC burst.
            noc.async_write(
                out_buffer,
                destination,
                stick_left < slab_bytes ? stick_left : slab_bytes,
                {.offset_bytes = j * slot_bytes},
                {.page_id = stick, .offset_bytes = column});
        }
        // The slots are free once the writes have left L1; completion is only awaited at exit.
        noc.async_writes_flushed();
        out_buffer.pop_front(n);
        unit += n;
        units_left -= n;
    }
    noc.async_write_barrier();
}
