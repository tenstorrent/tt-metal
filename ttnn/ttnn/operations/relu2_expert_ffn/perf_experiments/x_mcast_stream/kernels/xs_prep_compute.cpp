// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prep core compute: tilize each owned [M_BLK x KB] block cb_x_rm -> cb_x_tilized (the op's prep branch).
#include <stdint.h>
#include "api/compute/common.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "xs_common.hpp"

using namespace xs;

void kernel_main() {
    compute_kernel_hw_startup(cb_x_rm_id, cb_x_tilized_id);
    Table table;
    table.load();
    const uint32_t q = get_arg_val<uint32_t>(0);
    uint32_t round = 0;
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        const uint32_t n_chunks = table.chunks(e);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            for (uint32_t b = 0; b < NKB; ++b, ++round) {
                if (round % N_PREP != q) {
                    continue;
                }
                compute_kernel_lib::tilize<KB, cb_x_rm_id, cb_x_tilized_id>(M_BLK);
            }
        }
    }
}
