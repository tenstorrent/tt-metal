// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// R1 tail writer for the packed all-reduce payload (ar_pack, F-HC PACK, env QWEN4_AR_PACK): replaces the stock
// deepseek_moe_fast_reduce_nc writer.  Core c holds the output tile c of the tail (hidden 32 c .. 32 c + 31, one tile
// in cb_out as the stock compute produces it, rows 0 .. B - 1 = the live tokens, the other rows are don't-care); only
// faces 0 and 1 rows 0 .. B - 1 are sent: 2 transactions of B * 32 B into the packed [32, 64 B] payload
// (../../ar_pack/kernels/ar_pack.h). Compile-time args: 0 cb_out, 1 users (B), TensorAccessorArgs(packed output)
// from 2.  Runtime args: 0 tile c, 1 packed output addr.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "../../ar_pack/kernels/ar_pack.h"

void kernel_main() {
    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t users = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    DataflowBuffer tile(cb_out);
    tile.wait_front(1);
    ar_pack::scatter_tile<users>(noc, tile, 0, out, c);
    noc.async_write_barrier();
    tile.pop_front(1);
}
