// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ids tail, the residual cores: row u of the selected residual's tiles from row u R + a_u of the residual's, for a
// run of tiles (the branches' column tiles, page after page). Compile-time args: 0 lanes, 1 rows, then
// TensorAccessorArgs accept row, residual, selected residual. Runtime args: those three addresses, 3 first tile, 4
// tiles.
#include "lane_ids.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    static_assert(lanes * rows <= 16 && lanes % 2 == 0, "rows in the upper faces, selected rows in whole DRAM runs");
    constexpr auto accept_args = TensorAccessorArgs<2>();
    constexpr auto residual_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
    constexpr auto selected_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(1));
    const auto selected = TensorAccessor(selected_args, get_arg_val<uint32_t>(2));
    const uint32_t first = get_arg_val<uint32_t>(3), tiles = get_arg_val<uint32_t>(4);
    const uint32_t accept = get_write_ptr(1), upper = accept + ROW_BYTES, picked = upper + tiles * 2 * FACE_BF16;
    noc_async_read(TensorAccessor(accept_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), accept, 2 * lanes * 4);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_read(residual.get_noc_addr(first + t), upper + t * 2 * FACE_BF16, 2 * FACE_BF16);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t u = 0; u < lanes; ++u) {
        const uint32_t row = u * rows + int_of(words(accept)[u]);
        for (uint32_t face = 0; face < 2 * tiles; ++face) {
            noc_async_read(get_noc_addr(upper + face * FACE_BF16 + row * 32), picked + face * FACE_BF16 + u * 32, 32);
        }
    }
    noc_async_read_barrier();
    for (uint32_t face = 0; face < 2 * tiles; ++face) {
        noc_async_write(
            picked + face * FACE_BF16, selected.get_noc_addr(first + face / 2, face % 2 * FACE_BF16), lanes * 32);
    }
    noc_async_write_barrier();
}
