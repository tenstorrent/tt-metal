// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_glue.finish: the end of a verify body.  The readback row [a, t', d_1, the rows' ids ..], the accept count a in
// its persistent fp32 scalar tile and the position P + a + 1 in its uint32 scalar.  Compile-time args: 0 cb, 1 id
// lanes, accessors (accept lane fp32, t' lane, d_1 lane, id lanes, readback, accept tile, position).  Runtime args: the
// seven buffers.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

constexpr uint32_t cb = get_compile_time_arg_val(0), lanes = get_compile_time_arg_val(1), fixed = 3;
constexpr auto accept_args = TensorAccessorArgs<2>();
constexpr auto next_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
constexpr auto first_args = TensorAccessorArgs<next_args.next_compile_time_args_offset()>();
constexpr auto ids_args = TensorAccessorArgs<first_args.next_compile_time_args_offset()>();
constexpr auto readback_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
constexpr auto tile_args = TensorAccessorArgs<readback_args.next_compile_time_args_offset()>();
constexpr auto position_args = TensorAccessorArgs<tile_args.next_compile_time_args_offset()>();
constexpr uint32_t grain = 64, tile_bytes = 4096, row_bytes = ((fixed + lanes) * 4 + grain - 1) / grain * grain;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t at) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
}

void kernel_main() {
    const uint32_t scalars = get_write_ptr(cb), ids = scalars + 4 * grain, row = ids + lanes * 4,
                   tile = row + row_bytes;
    const auto position = TensorAccessor(position_args, get_arg_val<uint32_t>(6));
    noc_async_read(TensorAccessor(accept_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), scalars, 4);
    noc_async_read(TensorAccessor(next_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), scalars + grain, 4);
    noc_async_read(TensorAccessor(first_args, get_arg_val<uint32_t>(2)).get_noc_addr(0), scalars + 2 * grain, 4);
    noc_async_read(position.get_noc_addr(0), scalars + 3 * grain, 4);
    noc_async_read(TensorAccessor(ids_args, get_arg_val<uint32_t>(3)).get_noc_addr(0), ids, lanes * 4);
    for (uint32_t w = 0; w < tile_bytes / 4; ++w) {
        words(tile)[w] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < fixed; ++i) {
        words(row)[i] = words(scalars + i * grain)[0];
    }
    for (uint32_t i = 0; i < lanes; ++i) {
        words(row)[fixed + i] = words(ids)[i];
    }
    const union {
        uint32_t bits;
        float value;
    } count{.bits = words(scalars)[0]};
    words(tile)[0] = count.bits;
    words(scalars + 3 * grain)[0] = words(scalars + 3 * grain)[0] + static_cast<uint32_t>(count.value) + 1;
    settle(scalars + 3 * grain);
    noc_async_write(row, TensorAccessor(readback_args, get_arg_val<uint32_t>(4)).get_noc_addr(0), (fixed + lanes) * 4);
    noc_async_write(tile, TensorAccessor(tile_args, get_arg_val<uint32_t>(5)).get_noc_addr(0), tile_bytes);
    noc_async_write(scalars + 3 * grain, position.get_noc_addr(0), 4);
    noc_async_write_barrier();
}
