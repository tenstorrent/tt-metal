// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// For steps sampled on the host: a stream core's raw logits from L1 to a row-major DRAM tensor (page = a user's row of this
// chip's logits), so that the host copies rows instead of untilizing.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0), dst = get_arg_val<uint32_t>(1), first = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3), rows = get_arg_val<uint32_t>(4), page = get_arg_val<uint32_t>(5);
    const uint32_t face = (rows > 16 ? 16 : rows) * 64;
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), dst, page);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint64_t to = t.get_noc_addr(r) + first * 128;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t tile = src + i * rows * 128 + r / 16 * 2 * face + r % 16 * 64;  // two faces of `rows` rows, or four of 16
            noc_async_write(tile, to + i * 128, 64);
            noc_async_write(tile + face, to + i * 128 + 64, 64);
        }
    }
    noc_async_write_barrier();
}
