// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Inline-writes three 32-bit values to this node's own L1 at offsets 0, 4 and 16 of a NoC word.
// The host checks that exactly those 12 bytes change.

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t buf_addr = get_arg(args::buf_addr);
    const uint32_t value = get_arg(args::value);

    noc_inline_dw_write(get_noc_addr(buf_addr + 0), value);
    noc_inline_dw_write(get_noc_addr(buf_addr + 4), value + 1);
    noc_inline_dw_write(get_noc_addr(buf_addr + 16), value + 2);
    noc_async_write_barrier();
}
