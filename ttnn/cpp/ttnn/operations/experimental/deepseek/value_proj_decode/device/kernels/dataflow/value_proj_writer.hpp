// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/common.hpp"

namespace value_proj_decode {

// Weight core, RISCV_0: sends this core's columns of input @ W_uv to the hub, which multicasts all of them to every
// weight core (one multicast: many into one rectangle on one NoC can deadlock), then this core's columns of the partial
// to its link's sender. REDUCES: then scatters the summed group to the output shards.
inline void run_writer(uint32_t arg) {
    constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
    constexpr uint32_t cb_v_all = get_named_compile_time_arg_val("cb_v_all");
    constexpr uint32_t cb_v_stage = get_named_compile_time_arg_val("cb_v_stage");
    constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");
    constexpr uint32_t cb_o_stage = get_named_compile_time_arg_val("cb_o_stage");
    constexpr uint32_t uv_n = get_named_compile_time_arg_val("uv_n");
    constexpr uint32_t o_n = get_named_compile_time_arg_val("o_n");
    constexpr uint32_t k_o = get_named_compile_time_arg_val("k_o");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t link_cores = get_named_compile_time_arg_val("link_cores");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t v_bytes = uv_n * tokens * 64;  // this core's columns, in [tokens, 32] tiles
    constexpr uint32_t o_bytes = o_n * get_tile_size(cb_o);
    const uint32_t stage_sem = get_semaphore(get_named_compile_time_arg_val("stage_sem"));
    const uint32_t done_sem = get_semaphore(get_named_compile_time_arg_val("done_sem"));
    const uint32_t link_sem = get_semaphore(get_named_compile_time_arg_val("link_sem"));

    const uint32_t index = get_arg_val<uint32_t>(arg++);
    const bool is_hub = get_arg_val<uint32_t>(arg++) == 1;
    const uint32_t hub_x = get_arg_val<uint32_t>(arg++);
    const uint32_t hub_y = get_arg_val<uint32_t>(arg++);
    const uint32_t end_x = get_arg_val<uint32_t>(arg++);
    const uint32_t end_y = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_x = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_y = get_arg_val<uint32_t>(arg++);

    const uint32_t v_all = get_write_ptr(cb_v_all);
    const uint32_t v_stage = get_write_ptr(cb_v_stage);
    volatile tt_l1_ptr uint32_t* done = sem_ptr(done_sem);

    cb_reserve_back(cb_v_all, k_o);
    const uint64_t v_dst = get_noc_addr(hub_x, hub_y, v_stage + index * v_bytes);
#ifdef VALUE_PROJ_TOKEN_TILES
    // Compute multiplied whole [heads, 32] tiles, one row of them a token: this core's head is row `head` of each.
    constexpr uint32_t face_row = 32;
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v);
    const uint32_t head = get_arg_val<uint32_t>(arg++);
    cb_wait_front(cb_v, tokens * uv_n);
    const uint32_t v_src = get_read_ptr(cb_v) + head * face_row;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t n = 0; n < uv_n; ++n) {
            const uint32_t src = v_src + (t * uv_n + n) * v_tile_bytes;
            const uint64_t dst = v_dst + n * tokens * 2 * face_row + t * face_row;
            noc_async_write(src, dst, face_row);
            noc_async_write(src + v_tile_bytes / 2, dst + tokens * face_row, face_row);
        }
    }
#else
    cb_wait_front(cb_v, uv_n);
    noc_async_write(get_read_ptr(cb_v), v_dst, v_bytes);
#endif
    noc_semaphore_inc(get_noc_addr(hub_x, hub_y, stage_sem), 1);
    if (is_hub) {
        noc_semaphore_wait(sem_ptr(stage_sem), num_cores);
        multicast_flagged(
            v_stage, v_all, num_cores * v_bytes, hub_x, hub_y, end_x, end_y, num_cores, stage_sem, done_sem);
    }
    noc_semaphore_wait(done, 1);
    cb_push_back(cb_v_all, k_o);

    // Same address on every core of the CB, the senders included.
    const uint32_t o_stage = get_write_ptr(cb_o_stage);
    cb_wait_front(cb_o, o_n);
    noc_async_write(
        get_read_ptr(cb_o), get_noc_addr(sender_x, sender_y, o_stage + (index % link_cores) * o_bytes), o_bytes);
    noc_semaphore_inc(get_noc_addr(sender_x, sender_y, link_sem), 1);

#ifdef REDUCES
    constexpr uint32_t cb_sum = get_named_compile_time_arg_val("cb_sum");
    constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t chunks = get_arg_val<uint32_t>(arg++);
    cb_wait_front(cb_sum, group_tiles);
    uint32_t src = get_read_ptr(cb_sum);
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t x = get_arg_val<uint32_t>(arg++);
        const uint32_t y = get_arg_val<uint32_t>(arg++);
        const uint32_t offset = get_arg_val<uint32_t>(arg++);
        const uint32_t bytes = get_arg_val<uint32_t>(arg++);
        noc_async_write(src, get_noc_addr(x, y, out_addr + offset), bytes);
        src += bytes;
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}  // namespace value_proj_decode
