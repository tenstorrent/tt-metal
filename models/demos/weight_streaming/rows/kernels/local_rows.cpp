// SPDX-License-Identifier: Apache-2.0
// Populate the local rows at their native sparse dispatch offsets, without staging
// 32 copies of the empty receive buffers on the host. Both tensors have BF16 rows.
// Arguments: kernel_args.LOCAL_ROWS_CT / LOCAL_ROWS_RT. CT_ACCESSOR: TensorAccessorArgs(x), used for both tensors.
//   RT_X_ADDR, RT_BUF_ADDR, RT_SCRATCH (L1), RT_CHIP, RT_TX (tokens), RT_SP (piece tokens), RT_FIRST / RT_STRIDE:
//   this core's first token and token stride.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<CT_ACCESSOR>();
    constexpr uint32_t bytes = 4096;
    const auto input = TensorAccessor(args, get_arg_val<uint32_t>(RT_X_ADDR), bytes);
    const auto buffer = TensorAccessor(args, get_arg_val<uint32_t>(RT_BUF_ADDR), bytes);
    const uint32_t scratch = get_arg_val<uint32_t>(RT_SCRATCH);
    const uint32_t chip = get_arg_val<uint32_t>(RT_CHIP);
    const uint32_t n = get_arg_val<uint32_t>(RT_TX);
    const uint32_t piece = get_arg_val<uint32_t>(RT_SP);
    for (uint32_t t = get_arg_val<uint32_t>(RT_FIRST); t < n; t += get_arg_val<uint32_t>(RT_STRIDE)) {
        uint32_t row = (t / piece * LB_N + chip) * piece + t % piece;
        noc_async_read(input.get_noc_addr(t), scratch, bytes);
        noc_async_read_barrier();
        noc_async_write(scratch, buffer.get_noc_addr(row), bytes);
        noc_async_write_barrier();
    }
}
