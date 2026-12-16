// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/debug/dprint.h"  // required in all kernels using DPRINT
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    // Fetch the data from on-device memory and debug print.
    // Make sure to export TT_METAL_DPRINT_CORES=0,0 before runtime.

    // tensor::input and scratch::staging are generated from the host-side bindings of this kernel.
    Noc noc;
    TensorAccessor input(tensor::input);
    Scratchpad<float> staging(scratch::staging);

    // Copy page 0 of the tensor (all of its floats) from device DRAM into the scratchpad in this core's SRAM.
    noc.async_read(input, staging, staging.size_in_bytes(), {.page_id = 0}, {});
    noc.async_read_barrier();

    // Read a floating point value from SRAM and print it.
    DPRINT("Master, I have retrieved the value stored on Device 0 DRAM. Here we go.  It is: {}\n", staging[0]);
}
