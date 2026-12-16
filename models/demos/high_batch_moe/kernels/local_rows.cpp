// SPDX-License-Identifier: Apache-2.0
// Populate the local rows at their native sparse dispatch offsets, without staging
// 32 copies of the empty receive buffers on the host. Both tensors have BF16 rows.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr uint32_t bytes = 7680;
    const auto input = TensorAccessor(args, get_arg_val<uint32_t>(0), bytes);
    const auto buffer = TensorAccessor(args, get_arg_val<uint32_t>(1), bytes);
    const uint32_t scratch = get_arg_val<uint32_t>(2);
    const uint32_t chip = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t piece = get_arg_val<uint32_t>(5);
    for (uint32_t t = get_arg_val<uint32_t>(6); t < n; t += get_arg_val<uint32_t>(7)) {
        uint32_t row = (t / piece * 32 + chip) * piece + t % piece;
        noc_async_read(input.get_noc_addr(t), scratch, bytes);
        noc_async_read_barrier();
        noc_async_write(scratch, buffer.get_noc_addr(row), bytes);
        noc_async_write_barrier();
    }
}
