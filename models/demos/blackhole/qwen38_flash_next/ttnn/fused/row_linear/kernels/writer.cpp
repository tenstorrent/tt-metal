// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// row_linear, writer: the high half of K of the core's weight columns, then the output tiles: faces 0 and 1 the
// product, faces 2 and 3 zeros. Compile-time args: row_linear.h's four, then TensorAccessorArgs output. Runtime args:
// row_linear.h's three, 3 output address, 4 first output tile.
#include "row_linear.h"

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0), width = get_compile_time_arg_val(3);
    constexpr auto args = TensorAccessorArgs<4>();
    const auto out = TensorAccessor(args, get_arg_val<uint32_t>(3));
    const uint32_t first = get_arg_val<uint32_t>(4), count = get_arg_val<uint32_t>(2);
    const WeightHalf high{CB_HIGH, k_tiles / 2};
    high.issue();
    const uint32_t zeros =
        get_write_ptr(CB_OUT) + width * HALF_BYTES;  // the buffer's upper part: compute packs below it
    for (uint32_t done = 0; done < HALF_BYTES; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zeros + done, MEM_ZEROS_SIZE);
    }
    high.land();
    noc_async_read_barrier();
    cb_wait_front(CB_OUT, count);
    const uint32_t from = get_read_ptr(CB_OUT);
    for (uint32_t t = 0; t < count; ++t) {
        noc_async_write(from + t * HALF_BYTES, out.get_noc_addr(first + t), HALF_BYTES);
        noc_async_write(zeros, out.get_noc_addr(first + t, HALF_BYTES), HALF_BYTES);
    }
    noc_async_write_barrier();
}
