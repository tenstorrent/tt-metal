// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version: named runtime args, a DataflowBuffer binding "in" (consumer) and a tensor binding "dst_tensor"
// (one page per stick). Referenced only by test_interleaved_layouts.cpp.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_sticks = get_arg(args::num_sticks);
    const uint32_t stick_size = get_arg(args::stick_size);

    // TODO(agrebenisan): This isn't good... here we are assuming
    // that the stick size dictates tiles c, but stick size
    // doesn't necessarily need to be divisible by tiles c...
    // this is only the case really for tilize
    const uint32_t num_tiles_c = stick_size / 64;  // Assuming 2 bytes per datum, there are 64 bytes per tile row
    uint32_t stick_id = 0;

    Noc noc;
    DataflowBuffer dfb_in(dfb::in);
    const auto s = TensorAccessor(tensor::dst_tensor);

    for (uint32_t i = 0; i < num_sticks / 32; i++) {
        // We wait for an entire tile row and issue a bunch of writes
        dfb_in.wait_front(num_tiles_c);
        uint32_t dfb_read_offset = 0;
        for (uint32_t j = 0; j < 32; j++) {
            noc.async_write(dfb_in, s, stick_size, {.offset_bytes = dfb_read_offset}, {.page_id = stick_id});
            dfb_read_offset += stick_size;
            stick_id++;
        }

        noc.async_write_barrier();
        dfb_in.pop_front(num_tiles_c);
    }
}
