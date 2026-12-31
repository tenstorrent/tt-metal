// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Half of this core's update, its sums of squares to the forwarder, then the new residual, unless it stays here, and the
// normalized tiles.
//
// Compile-time args: 0 semaphore "arrived", 1 write the residual, 2.. accessors of the update, the new residual and
// the output. Common runtime args: 0-2 their addresses, 3 this chip's block on the forwarder.
// Runtime args: 0 first tile, 1-2 the forwarder's noc x and y, 3 tile row in the group, 4 core in the tile row.

#include "api/dataflow/dataflow_api.h"
#include "read_half.hpp"

using namespace residual_norm;

namespace {

template <typename Accessor>
void write_tiles(uint32_t cb, const Accessor& tensor, uint32_t first) {
    const uint32_t bytes = get_tile_size(cb);
    const uint32_t l1 = get_read_ptr(cb);
    for (uint32_t i = 0; i < TILES; ++i) {
        cb_wait_front(cb, i + 1);  // the buffer holds all of them
        noc_async_write(l1 + i * bytes, tensor.get_noc_addr(first + i), bytes);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t ARRIVED = get_compile_time_arg_val(0);
    constexpr bool WRITE_RESIDUAL = get_compile_time_arg_val(1) != 0;
    constexpr auto update_args = TensorAccessorArgs<2>();
    constexpr auto sum_args = TensorAccessorArgs<update_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<sum_args.next_compile_time_args_offset()>();
    const auto update = TensorAccessor(update_args, get_common_arg_val<uint32_t>(0));
    const auto sum = TensorAccessor(sum_args, get_common_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(2));
    const uint32_t block = get_common_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t x = get_arg_val<uint32_t>(1), y = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3), core = get_arg_val<uint32_t>(4);

    read_half(CB_UPDATE_2, 1, update, first);

    cb_wait_front(CB_STICK, 1);
    const uint32_t stick = get_read_ptr(CB_STICK);
    noc_async_write(stick, get_noc_addr(x, y, block + stick_offset(row, core, 0)), LINE_BYTES);
    noc_async_write(stick + FACE_BYTES, get_noc_addr(x, y, block + stick_offset(row, core, 1)), LINE_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(ARRIVED)), 1);

    if constexpr (WRITE_RESIDUAL) {
        write_tiles(CB_SUM_OUT, sum, first);
    }
    write_tiles(CB_OUT, out, first);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
