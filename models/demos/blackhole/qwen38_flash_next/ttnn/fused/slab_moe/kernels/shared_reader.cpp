// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Shared expert activation, reader: per product its gate tile and its up tile, per scalar gate its tile (twice).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), end = get_arg_val<uint32_t>(2);
    constexpr uint32_t half = get_named_compile_time_arg_val("half");
    constexpr auto args = TensorAccessorArgs<0>();
    const auto gate_up = TensorAccessor(args, addr);
    const uint32_t bytes = get_tile_size(0);
    for (uint32_t u = first; u < end; ++u) {
        const uint32_t at = u % (half + 1), row = u / (half + 1) * (2 * half + 1);
        const bool scalar = at == half;
        const uint32_t gate = row + (scalar ? 2 * half : at);
        cb_reserve_back(0, 2);
        const uint32_t l1 = get_write_ptr(0);
        noc_async_read(gate_up.get_noc_addr(gate), l1, bytes);
        noc_async_read(gate_up.get_noc_addr(scalar ? gate : gate + half), l1 + bytes, bytes);
        noc_async_read_barrier();
        cb_push_back(0, 2);
    }
}
