// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero a byte range of this core's L1 (BRISC, 4-byte stores) (DFLASH_B1_LOOK16: the 8-row pad bytes of the flat
// partial that the 16-row verify shares, after a 16-row pass, dflash/runner.py).
//
// runtime args: [dst_addr, bytes] (both multiples of 4)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst = get_arg_val<uint32_t>(0);
    const uint32_t bytes = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t i = 0; i < bytes / 4; i++) {
        p[i] = 0;
    }
}
