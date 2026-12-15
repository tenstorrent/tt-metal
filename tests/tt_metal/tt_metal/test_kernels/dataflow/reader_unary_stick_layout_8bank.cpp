// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version: named runtime args, a DataflowBuffer binding "out" (producer) and a tensor binding "src_tensor"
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
    DataflowBuffer dfb_out(dfb::out);
    const auto s = TensorAccessor(tensor::src_tensor);

    for (uint32_t i = 0; i < num_sticks / 32; i++) {
        // We reserve back an entire tile row and issue a bunch of reads
        dfb_out.reserve_back(num_tiles_c);
        uint32_t dfb_write_offset = 0;
        for (uint32_t j = 0; j < 32; j++) {
            noc.async_read(s, dfb_out, stick_size, {.page_id = stick_id}, {.offset_bytes = dfb_write_offset});
            dfb_write_offset += stick_size;
            stick_id++;
        }
        noc.async_read_barrier();
        dfb_out.push_back(num_tiles_c);
    }
}
