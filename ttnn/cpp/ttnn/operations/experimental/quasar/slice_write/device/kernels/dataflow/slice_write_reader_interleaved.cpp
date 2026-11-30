// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar (Metal-2) slice_write reader for an interleaved input. Ported from the shared
// experimental/slice_write reader to the Metal-2 bound/named model:
//   * input CB -> bound DataflowBuffer `dfb::in0` (produced here, drained by the writer).
//   * source   -> bound TensorAccessor `tensor::src` (the interleaved input, one stick per page).
// When the slice begins off the source alignment, each stick is shifted right by `page_offset` bytes
// after it lands, so it sits at the same alignment as its destination in the output row.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"

void kernel_main() {
    const uint32_t stick_size = get_arg(args::stick_size);
    const uint32_t stick_size_offset = get_arg(args::stick_size_offset);
    const uint32_t num_sticks_per_core = get_arg(args::num_sticks_per_core);
    const uint32_t num_sticks_per_core_read = get_arg(args::num_sticks_per_core_read);
    const uint32_t num_read_per_barrier = get_arg(args::num_read_per_barrier);
    const uint32_t start_id = get_arg(args::start_id);

    constexpr uint32_t page_offset = get_arg(args::page_offset);

    const auto s0 = TensorAccessor(tensor::src);

    Noc noc;
    DataflowBuffer cb_in0(dfb::in0);

    uint32_t i_stick = start_id;
    uint32_t sticks_read = 0;
    for (uint32_t iter = 0; iter < num_sticks_per_core_read and sticks_read < num_sticks_per_core; ++iter) {
        cb_in0.reserve_back(num_read_per_barrier);
        uint32_t l1_offset = 0;

        for (uint32_t i = 0; i < num_read_per_barrier and sticks_read < num_sticks_per_core; ++i) {
            sticks_read++;
            noc.async_read(s0, cb_in0, stick_size, {.page_id = i_stick}, {.offset_bytes = l1_offset});
            if constexpr (page_offset != 0) {
                // Shift the stick right so it keeps the destination's alignment (slice begins mid-row).
                noc.async_read_barrier();
                const uint32_t l1_write_addr = cb_in0.get_write_ptr() + l1_offset;
                tt::data_movement::common::tt_memmove<false, false, false, 0>(
                    noc, l1_write_addr + page_offset, l1_write_addr, stick_size);
            }
            l1_offset += stick_size_offset;
            i_stick += 1;
        }
        noc.async_read_barrier();
        cb_in0.push_back(num_read_per_barrier);
    }
}
