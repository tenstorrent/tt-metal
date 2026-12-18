// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

// Test helper: fill CB 0 (sized by the host to cover the whole CB region of L1) with a 32-bit pattern, so that a
// later program that reads any L1 byte before writing it sees garbage (read-before-write check).
// common runtime args: nbytes, pattern
void kernel_main() {
    const uint32_t nbytes = get_common_arg_val<uint32_t>(0);
    const uint32_t pat = get_common_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
    for (uint32_t i = 0; i < nbytes / 4; i++) {
        p[i] = pat;
    }
}
