// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR down, writer: the slice's gamma and weight block, then the row tiles' partials to the members that add them, and
// the sums of this member's row tiles.
#include "slices.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), gamma_addr = get_arg_val<uint32_t>(1),
                   weight_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   count = get_arg_val<uint32_t>(4), self = get_arg_val<uint32_t>(5),
                   k = get_arg_val<uint32_t>(
                       6);  // the slice's first hidden tile; then the group's members, then WeightBlock's
    constexpr uint32_t columns = get_named_compile_time_arg_val("columns"),
                       members = get_named_compile_time_arg_val("members"),
                       slice = get_named_compile_time_arg_val("slice"),
                       stride = get_named_compile_time_arg_val("stride"), MEMBERS_XY = 7;
    constexpr uint32_t cb_gamma = 2, cb_weight = 5, cb_part = 7, cb_sum = 8, cb_out = 16;
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const WeightBlock scale(
        cb_gamma, TensorAccessor(gamma_args, gamma_addr), k, 1, slice, slice, 1, MEMBERS_XY + 2 * members);
    const WeightBlock block(
        cb_weight,
        TensorAccessor(weight_args, weight_addr),
        k * stride,
        slice,
        columns,
        stride,
        0,
        MEMBERS_XY + 2 * members);
    noc_async_read_barrier();
    scale.share();
    block.share();
    const GroupSum<members, columns, cb_part, cb_sum, 2> group{self, MEMBERS_XY};
    const auto reduce = [&](uint32_t r) {
        group.collect(r);
        write_front(out, cb_out, (first + r) * columns, columns);
        group.release();
    };
    for (uint32_t r = 0; r < count; ++r) {
        group.send(r);
        group.sums(r, count, reduce);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
