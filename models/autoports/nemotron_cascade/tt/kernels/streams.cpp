// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// One worker per output column. The extent is an integer number of waves.
void kernel_main() {
    const auto core = get_arg_val<uint32_t>(0);
    const auto width = get_arg_val<uint32_t>(1);
    const auto k = get_arg_val<uint32_t>(2);
    const auto n = get_arg_val<uint32_t>(3);
    const auto per_packet = get_arg_val<uint32_t>(4);
    const auto span = get_arg_val<uint32_t>(5);
    const auto layout = get_arg_val<uint32_t>(6);
    if (core >= width) {
        return;
    }
    const uint32_t bytes = 2048 * per_packet;
    const InterleavedAddrGen<true> data = {.bank_base_address = get_arg_val<uint32_t>(7), .page_size = bytes};
    auto dest = get_write_ptr(0);
    const uint32_t rows = k / per_packet;
    // Layout 0 is K-major, 1 is column-major, 2 is expert-major.
    auto stride = layout == 0 ? width : layout == 1 ? 1 : 15;
    auto first = layout == 0 ? core : layout == 1 ? core * rows : (core / 15) * 15 * rows + core % 15;
    for (uint32_t e = 0; e < n; e++) {
        uint32_t start = first + e * rows * width;
        for (uint32_t i = 0; i < rows; i += span) {
            for (uint32_t j = 0; j < span && i + j < rows; j++) {
                noc_async_read(data.get_noc_addr(start + (i + j) * stride), dest + j * bytes, bytes);
            }
            noc_async_read_barrier();
        }
    }
}
