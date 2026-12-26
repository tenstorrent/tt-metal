// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t width = get_arg_val<uint32_t>(1);
    if (core >= width) {
        return;
    }
    const uint32_t k = get_arg_val<uint32_t>(2);
    const uint32_t waves = get_arg_val<uint32_t>(3);
    const uint32_t layout = get_arg_val<uint32_t>(4);
    const uint32_t span = get_arg_val<uint32_t>(5);
    const uint32_t axis = get_arg_val<uint32_t>(6);
    const uint32_t split = get_arg_val<uint32_t>(7);
    const InterleavedAddrGen<true> data = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 2048};
    const uint32_t dest = get_write_ptr(0) + noc_index * 24 * 2048;
    if (axis == 1 && ((core % 7 < split) != (noc_index == 0))) {
        return;
    }
    if (axis == 2 && ((core * 7 < width * split) != (noc_index == 0))) {
        return;
    }
    const uint32_t stride = layout == 0 ? width : 15;
    const uint32_t first = layout == 0 ? core : (core / 15) * 15 * k + core % 15;
    // Split K in whole tiles. Round the cut per wave to balance
    // strided 15-tile reads when the desired split is fractional.
    for (uint32_t e = 0; e < waves; e++) {
        const uint32_t start = first + e * k * width;
        const auto cut = ((e + 1) * k * split) / 7 - (e * k * split) / 7;
        const auto stop = axis == 0 && noc_index == 0 ? cut : k;
        for (uint32_t i = axis == 0 && noc_index == 1 ? cut : 0; i < stop; i += span) {
            for (uint32_t j = 0; j < span && i + j < stop; j++) {
                noc_async_read_page(start + (i + j) * stride, data, dest + j * 2048);
            }
            noc_async_read_barrier();
        }
    }
}
