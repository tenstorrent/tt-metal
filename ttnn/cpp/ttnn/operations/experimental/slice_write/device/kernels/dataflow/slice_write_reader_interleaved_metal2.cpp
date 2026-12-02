// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: This is the Metal 2.0 fork of slice_write_reader_interleaved.cpp, which lives beside it. Ops
// ported to Metal 2.0 bind this file; the original serves the consumers still on the legacy API. Until
// the last of them migrates and the original is retired, changes here likely belong there too.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t stick_size = get_arg(args::stick_size);
    uint32_t stick_size_offset = get_arg(args::stick_size_offset);
    uint32_t num_sticks_per_core = get_arg(args::num_sticks_per_core);
    uint32_t num_sticks_per_core_read = get_arg(args::num_sticks_per_core_read);
    uint32_t num_read_per_barrier = get_arg(args::num_read_per_barrier);
    uint32_t start_id = get_arg(args::start_id);

    constexpr uint32_t page_offset = get_arg(args::page_offset);

    const auto s0 = TensorAccessor(tensor::src);

    Noc noc;
    DataflowBuffer dfb_in0(dfb::in0);

    uint32_t i_stick = start_id;
    uint32_t sticks_read = 0;
    for (uint32_t iter = 0; iter < num_sticks_per_core_read and sticks_read < num_sticks_per_core; ++iter) {
        dfb_in0.reserve_back(num_read_per_barrier);
        uint32_t l1_offset = 0;

        for (uint32_t i = 0; i < num_read_per_barrier and sticks_read < num_sticks_per_core; ++i) {
            sticks_read++;
            noc.async_read(s0, dfb_in0, stick_size, {.page_id = i_stick}, {.offset_bytes = l1_offset});
#ifdef LAST_DIM
            // align data if slicing on last dim
            noc.async_read_barrier();
            const uint32_t l1_write_addr = dfb_in0.get_write_ptr() + l1_offset;
            tt::data_movement::common::tt_memmove<false, false, false, 0>(
                noc,
                l1_write_addr + page_offset,  // destination (shifted right)
                l1_write_addr,                // source (original location)
                stick_size                    // total bytes to move
            );
#endif
            l1_offset += stick_size_offset;
            i_stick += 1;
        }
        noc.async_read_barrier();
        dfb_in0.push_back(num_read_per_barrier);
    }
}
