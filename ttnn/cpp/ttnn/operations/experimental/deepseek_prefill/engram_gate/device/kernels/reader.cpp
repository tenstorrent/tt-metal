// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "plan.hpp"

void kernel_main() {
    using namespace engram;
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto stream_bytes = get_tile_size(cb_h);
    const auto h = TensorAccessor(h_args, get_common_arg_val<uint32_t>(0), stream_bytes);
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), page / 2);
    const auto w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2), page);
    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t begin = get_arg_val<uint32_t>(1) * block;
    cb_reserve_back(cb_h, block);
    cb_reserve_back(cb_k, block);
    cb_reserve_back(cb_w, block);
    for (uint32_t c = 0; c < block; ++c) {
        noc_async_read_page(row * streams * columns + begin + c, h, get_write_ptr(cb_h) + c * stream_bytes);
        noc_async_read_page(row * (streams + 1) * columns + begin + c, k, get_write_ptr(cb_k) + c * (page / 2));
        noc_async_read_page(begin + c, w, get_write_ptr(cb_w) + c * page);
    }
    noc_async_read_barrier();
    cb_push_back(cb_h, block);
    cb_push_back(cb_k, block);
    cb_push_back(cb_w, block);
}
