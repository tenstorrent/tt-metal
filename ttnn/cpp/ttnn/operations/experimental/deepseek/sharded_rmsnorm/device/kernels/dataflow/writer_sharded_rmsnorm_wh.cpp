// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <utility>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "sharded_rmsnorm_common.hpp"

// Wormhole single-row sharded RMSNorm writer: gathers the cores' sum(x^2) scalars on the hub, which computes
// rsqrt(sum / D + eps) itself and multicasts it (the Blackhole program does that step on the hub's compute), then the
// output from compute's 32x32 tiles (cb_tile_out, row 0 meaningful): the tiles themselves (TILE: sharded = already in
// place, else written out) or their row 0 (ROW_MAJOR).

void kernel_main() {
    constexpr uint32_t cb_local_stat_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gather_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scale_src_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scale_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_tile_out_id = get_compile_time_arg_val(5);
    constexpr uint32_t w_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t num_cores = get_compile_time_arg_val(7);
    constexpr uint32_t stat_tile_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t row_tile_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t arrive_sem_id = get_compile_time_arg_val(10);
    constexpr uint32_t ready_sem_id = get_compile_time_arg_val(11);
    constexpr uint32_t hub_noc_x = get_compile_time_arg_val(12);
    constexpr uint32_t hub_noc_y = get_compile_time_arg_val(13);
    constexpr bool is_rect = get_compile_time_arg_val(14) != 0;
    uint32_t mcast_start_x = get_compile_time_arg_val(15);
    uint32_t mcast_start_y = get_compile_time_arg_val(16);
    uint32_t mcast_end_x = get_compile_time_arg_val(17);
    uint32_t mcast_end_y = get_compile_time_arg_val(18);
    constexpr bool output_is_sharded = get_compile_time_arg_val(19) != 0;
    constexpr bool output_is_rm = get_compile_time_arg_val(20) != 0;
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(21);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(22);
    constexpr bool has_residual = get_compile_time_arg_val(23) != 0;
    constexpr uint32_t cb_hw_id = get_compile_time_arg_val(24);  // x + residual, to store back into x
    constexpr auto out_args = TensorAccessorArgs<25>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_idx = get_arg_val<uint32_t>(1);
    const bool is_hub = (core_idx == 0);
    const uint32_t x_addr = get_arg_val<uint32_t>(2);  // this core's input shard (same L1 address on every core)

    const uint32_t arrive_sem_addr = get_semaphore(arrive_sem_id);
    const uint32_t ready_sem_addr = get_semaphore(ready_sem_id);
    volatile tt_l1_ptr uint32_t* arrive_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_sem_addr);
    volatile tt_l1_ptr uint32_t* ready_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);

    CircularBuffer cb_local_stat(cb_local_stat_id);
    CircularBuffer cb_gather(cb_gather_id);
    CircularBuffer cb_scale_src(cb_scale_src_id);
    CircularBuffer cb_scale(cb_scale_id);

    // 1. Gather each core's sum(x^2) -- element [0][0] of its fp32 stat tile, the first 4 of 16 bytes sent -- into
    //    16-byte slots of the hub's cb_gather.
    constexpr uint32_t kSlot = 16;
    cb_local_stat.wait_front(1);
    const uint32_t gather_addr = cb_gather.get_write_ptr();
    const uint32_t scale_addr = cb_scale.get_write_ptr();
    if (is_hub) {
        invalidate_l1_cache();
        sharded_rmsnorm_detail::copy_l1_words(gather_addr, cb_local_stat.get_read_ptr(), kSlot);
        cb_local_stat.pop_front(1);
        if constexpr (num_cores > 1) {
            noc_semaphore_wait(arrive_sem_ptr, num_cores - 1);
            noc_semaphore_set(arrive_sem_ptr, 0);
        }
        invalidate_l1_cache();

        // 2. scale = rsqrt(sum / D + eps) in fp32 on this core (the cores' partials summed in core order), into
        //    element [0][0] of every core's cb_scale (the compute's bcast-scalar operand).
        float sum = 0.0f;
        for (uint32_t c = 0; c < num_cores; ++c) {
            sum += *reinterpret_cast<volatile tt_l1_ptr float*>(gather_addr + c * kSlot);
        }
        const float y = sum * __builtin_bit_cast(float, inv_d_bits) + __builtin_bit_cast(float, eps_bits);
        float r = __builtin_bit_cast(float, 0x5f3759dfu - (__builtin_bit_cast(uint32_t, y) >> 1));
        for (uint32_t it = 0; it < 4; ++it) {
            r = r * (1.5f - 0.5f * y * r * r);  // Newton: rel. error ~1e-3 -> ~1e-7 after 3 steps
        }
        cb_scale.reserve_back(1);
        auto* scale_ptr = reinterpret_cast<volatile tt_l1_ptr float*>(scale_addr);
        scale_ptr[0] = r;
        if constexpr (num_cores > 1) {
            if constexpr (is_rect) {
                if (noc_index == 1) {
                    std::swap(mcast_start_x, mcast_end_x);
                    std::swap(mcast_start_y, mcast_end_y);
                }
                noc_async_write_multicast(
                    scale_addr,
                    get_noc_multicast_addr(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, scale_addr),
                    kSlot,
                    num_cores - 1);
                noc_async_write_barrier();
                *ready_sem_ptr = 1;
                noc_semaphore_set_multicast(
                    ready_sem_addr,
                    get_noc_multicast_addr(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, ready_sem_addr),
                    num_cores - 1);
                noc_async_write_barrier();
                *ready_sem_ptr = 0;
            } else {
                for (uint32_t c = 1; c < num_cores; ++c) {
                    const uint32_t dst_x = get_arg_val<uint32_t>(3 + 2 * (c - 1));
                    const uint32_t dst_y = get_arg_val<uint32_t>(3 + 2 * (c - 1) + 1);
                    noc_async_write(scale_addr, get_noc_addr(dst_x, dst_y, scale_addr), kSlot);
                }
                noc_async_write_barrier();
                for (uint32_t c = 1; c < num_cores; ++c) {
                    const uint32_t dst_x = get_arg_val<uint32_t>(3 + 2 * (c - 1));
                    const uint32_t dst_y = get_arg_val<uint32_t>(3 + 2 * (c - 1) + 1);
                    noc_semaphore_inc(get_noc_addr(dst_x, dst_y, ready_sem_addr), 1);
                }
                noc_async_atomic_barrier();
            }
        }
        cb_scale.push_back(1);
    } else {
        cb_scale.reserve_back(1);
        noc_async_write(
            cb_local_stat.get_read_ptr(), get_noc_addr(hub_noc_x, hub_noc_y, gather_addr + core_idx * kSlot), kSlot);
        noc_async_write_barrier();
        cb_local_stat.pop_front(1);
        noc_semaphore_inc(get_noc_addr(hub_noc_x, hub_noc_y, arrive_sem_addr), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(ready_sem_ptr, 1);
        noc_semaphore_set(ready_sem_ptr, 0);
        cb_scale.push_back(1);
    }

    // 3. Emit output according to target layout and memory config.
    constexpr uint32_t kFaceRowBytes = 16 * sizeof(uint16_t);
    constexpr uint32_t kFaceBytes = 16 * kFaceRowBytes;
    constexpr uint32_t kTile32x32Bytes = 32 * 32 * sizeof(uint16_t);
    if constexpr (has_residual) {
        // the fused residual add: row 0 of x + residual back into the input shard
        CircularBuffer cb_hw(cb_hw_id);
        cb_hw.wait_front(w_tiles);
        invalidate_l1_cache();
        const uint32_t h_addr = cb_hw.get_read_ptr();
        for (uint32_t t = 0; t < w_tiles; ++t) {
            const uint32_t tile_base = h_addr + t * kTile32x32Bytes;
            sharded_rmsnorm_detail::copy_l1_words(x_addr + t * row_tile_bytes, tile_base, kFaceRowBytes);
            sharded_rmsnorm_detail::copy_l1_words(
                x_addr + t * row_tile_bytes + kFaceRowBytes, tile_base + kFaceBytes, kFaceRowBytes);
        }
        cb_hw.pop_front(w_tiles);
    }
    CircularBuffer cb_tiles(cb_tile_out_id);
    cb_tiles.wait_front(w_tiles);
    const uint32_t tiles_addr = cb_tiles.get_read_ptr();
    if constexpr (output_is_sharded && !output_is_rm) {
        // cb_tile_out aliases the output shard: compute packed into it.
    } else if constexpr (!output_is_rm) {
        const auto out_acc = TensorAccessor(out_args, out_addr);
        for (uint32_t t = 0; t < w_tiles; ++t) {
            noc_async_write(
                tiles_addr + t * kTile32x32Bytes, out_acc.get_noc_addr(core_idx * w_tiles + t, 0), kTile32x32Bytes);
        }
        noc_async_write_barrier();
    } else {
        // Row 0 of each tile (face 0 row 0, face 1 row 0) into cb_out: the output shard, or a scratch row.
        CircularBuffer cb_out(cb_out_id);
        cb_out.reserve_back(w_tiles);
        const uint32_t row_addr = cb_out.get_write_ptr();
        invalidate_l1_cache();
        for (uint32_t t = 0; t < w_tiles; ++t) {
            const uint32_t tile_base = tiles_addr + t * kTile32x32Bytes;
            sharded_rmsnorm_detail::copy_l1_words(row_addr + t * row_tile_bytes, tile_base, kFaceRowBytes);
            sharded_rmsnorm_detail::copy_l1_words(
                row_addr + t * row_tile_bytes + kFaceRowBytes, tile_base + kFaceBytes, kFaceRowBytes);
        }
        if constexpr (!output_is_sharded) {
            const auto out_acc = TensorAccessor(out_args, out_addr);
            noc_async_write(
                row_addr, out_acc.get_noc_addr(0, core_idx * w_tiles * row_tile_bytes), w_tiles * row_tile_bytes);
            noc_async_write_barrier();
        }
        cb_out.push_back(w_tiles);
    }
    cb_tiles.pop_front(w_tiles);
}
