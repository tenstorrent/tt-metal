// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The hub core of a chip in Z, the DFly2 draft section's final norm (fused/dfly2/section.py EndsZ; spec
// hy4_specs/dfly2_device_spec.md 3.4 row Z): the HEAD's hub (fused/model/kernels/head_hub.cpp) up to the broadcast
// and no further. Data movement only (BRISC, NOC1).
//
//   1. wait (bounded) for z in this core's x buffer: word W_X of the MLP half's transport words, counted by the root
//      chip's sender (the broadcast's op); take the count off, so that the next program's hub finds it at rest.
//   2. the root (runtime arg 1): z as it arrived ([8, 32] BF16 row tiles, the hub's x layout) to the z tensor in
//      DRAM, one page a row tile (the steps of WP7 read it there; L1 does not keep it).
// A wait that runs out leaves its code in this core's status word (W_STATUS) and the kernel carries on.
//
// compile-time args: [pages, page bytes, <the z tensor's accessor args>]
// runtime args: 0 the x buffer's address (this core), 1 root (1) or not (0), 2 the z tensor's address
// Defines: HY4L_* (the transport's).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "layer_common.hpp"

void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr auto z_args = TensorAccessorArgs<2>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t root = get_arg_val<uint32_t>(1);
    const uint32_t z_addr = get_arg_val<uint32_t>(2);

    hy4l::stamp(0);
    volatile tt_l1_ptr uint32_t* runs = hy4l::word(hy4l::W_RUNS);
    runs[0] = runs[0] + 1;
    if (hy4l::wait_word(hy4l::W_X, 1, hy4l::ST_X)) {
        hy4l::take_word(hy4l::W_X, 1);
    }
    hy4l::stamp(1);
    if (root != 0) {
        const auto z = TensorAccessor(z_args, z_addr, page_bytes);
        for (uint32_t p = 0; p < pages; ++p) {
            noc_async_write(x_addr + p * page_bytes, z.get_noc_addr(p), page_bytes);
        }
        noc_async_write_barrier();
    }
    volatile tt_l1_ptr uint32_t* fed = hy4l::word(hy4l::W_FED);
    fed[0] = fed[0] + 1;
    hy4l::stamp(2);
}
