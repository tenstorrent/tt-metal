// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "window_requests.hpp"

void kernel_main() {
    using namespace flash_window;
    constexpr auto ma = TensorAccessorArgs<0>();
    constexpr auto ia = TensorAccessorArgs<ma.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    const auto meta = TensorAccessor(ma, get_arg_val<uint32_t>(0), 12);
    const auto ids = TensorAccessor(ia, get_arg_val<uint32_t>(1), 4 * requests);
    const auto slot = TensorAccessor(sa, get_arg_val<uint32_t>(2), 4);
    const uint32_t chip = get_arg_val<uint32_t>(3);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t start = words[1], end = words[2] / 64 * 64;
    noc_async_write(buf, slot.get_noc_addr(0), 4);
    noc_async_write_barrier();
    for (uint32_t i = 0; i < requests; ++i) {
        const uint32_t pos = position(i, chip, start, end);
        words[i] = pos == invalid ? invalid : (pos >= start && pos < end ? past + pos - start : pos % depth);
    }
    noc_async_write(buf, ids.get_noc_addr(0), 4 * requests);
    noc_async_write_barrier();
}
