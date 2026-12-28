// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The three compute RISC-Vs as rank workers 0 to 2 (see scan_select_common.hpp). No Tensix instruction is issued.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "ttnn/operations/experimental/topk_large_indices/device/kernels/scan_select_rank.hpp"

void kernel_main() {
    constexpr uint32_t cb_block = get_compile_time_arg_val(0);
    constexpr uint32_t k = get_compile_time_arg_val(1);
    static_assert(k <= scan_select::max_k && 2 * k <= scan_select::cand_capacity);
    const uint32_t num_rows = get_arg_val<uint32_t>(0);

    cb_wait_front(cb_block, 1);
    // Unpack reads the address from its CB interface and mails it to the other two, which also starts them.
    const uint32_t base = get_tile_address(cb_block, 0);

    UNPACK((scan_select::run_worker<k>(base, 0, num_rows, [] {})));
    MATH((scan_select::run_worker<k>(base, 1, num_rows, [] {})));
    PACK((scan_select::run_worker<k>(base, 2, num_rows, [] {})));
}
