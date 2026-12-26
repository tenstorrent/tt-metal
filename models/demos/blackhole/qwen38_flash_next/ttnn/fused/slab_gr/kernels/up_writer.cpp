// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR up, writer: the slice's weight block; this member's low-rank row tiles to every member of the group and the
// branches' injection coefficients to their tensor; then the gated partials to the members that add them over the
// branches, and the sums of this member's row tiles.
#include "slices.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), inject_addr = get_arg_val<uint32_t>(1),
                   weight_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   count = get_arg_val<uint32_t>(4), self = get_arg_val<uint32_t>(5), branch = get_arg_val<uint32_t>(6),
                   offset = get_arg_val<uint32_t>(7);
    // then the group's members, the four of this half, WeightBlock's
    constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                       slice = get_named_compile_time_arg_val("slice"),
                       tile_rows = get_named_compile_time_arg_val("tile_rows"),
                       rank = get_named_compile_time_arg_val("rank"),
                       members = get_named_compile_time_arg_val("members"),
                       branches = get_named_compile_time_arg_val("branches"),
                       stride = get_named_compile_time_arg_val("stride");
    constexpr uint32_t cb_rank = 1, cb_inject = 2, cb_low = 3, cb_scratch = 4, cb_weight = 5, cb_part = 7, cb_sum = 8,
                       cb_out = 16;
    constexpr uint32_t sem_low = 1, sem_low_free = 2, sem_arrived = 3, tile_bytes = 2048, MEMBERS_XY = 8;
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto inject_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<inject_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const WeightBlock block(
        cb_weight,
        TensorAccessor(weight_args, weight_addr),
        self * slice,
        rank,
        slice,
        stride,
        0,
        MEMBERS_XY + 2 * (members + branches));
    noc_async_read_barrier();
    block.share();
    const auto inject = TensorAccessor(inject_args, inject_addr);
    const uint32_t low = get_write_ptr(cb_low), scratch = get_write_ptr(cb_scratch);
    const auto member = [&](uint32_t m, uint32_t addr) {
        return get_noc_addr(
            get_arg_val<uint32_t>(MEMBERS_XY + 2 * m), get_arg_val<uint32_t>(MEMBERS_XY + 2 * m + 1), addr);
    };
    for (uint32_t i = 0; self < count && i < branches * tile_bytes / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[i] = 0;
    }
    // the low rank of a batch of `members` row tiles, one from each member, once every member is done with the last
    // batch's
    const auto low_rank = [&](uint32_t batch) {
        const uint32_t r = batch * members + self,
                       n = count - batch * members < members ? count - batch * members : members;
        if (r < count) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_low_free)), batch * members);
            cb_wait_front(cb_rank, rank);
            const uint32_t src = get_read_ptr(cb_rank);
            for (uint32_t m = 0; m < members; ++m) {
                noc_async_write(src, member(m, low + self * rank * tile_bytes), rank * tile_bytes);
                noc_semaphore_inc(member(m, get_semaphore(sem_low)), 1);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_rank, rank);
            cb_wait_front(cb_inject, 1);
            const auto* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(cb_inject));
            for (uint32_t b = 0; b < branches; ++b) {
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + b * tile_bytes);
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t at = (i < 16 ? 0 : 512) + (i & 15) * 16;
                    dst[at] = tile[at + b];
                }
                noc_async_write(scratch + b * tile_bytes, inject.get_noc_addr(b * tile_rows + first + r), tile_bytes);
            }
            noc_async_writes_flushed();  // the scratch tiles are rewritten for the next row tile
            cb_pop_front(cb_inject, 1);
        }
        cb_reserve_back(cb_low, members * rank);
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_low)), batch * members + n);
        cb_push_back(cb_low, members * rank);
    };
    const GroupSum<branches, slice, cb_part, cb_sum, sem_arrived> group{branch, MEMBERS_XY + 2 * members};
    const auto reduce = [&](uint32_t r) {
        group.collect(r);
        write_front(out, cb_out, (first + r) * hidden + offset, slice);
        group.release();
    };
    for (uint32_t r = 0; r < count; ++r) {
        if (r % members == 0) {
            if (r) {  // compute has popped the last batch
                cb_reserve_back(cb_low, members * rank);
                for (uint32_t m = 0; m < members; ++m) {
                    noc_semaphore_inc(member(m, get_semaphore(sem_low_free)), 1);
                }
            }
            low_rank(r / members);
        }
        group.send(r);
        group.sums(r, count, reduce);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
