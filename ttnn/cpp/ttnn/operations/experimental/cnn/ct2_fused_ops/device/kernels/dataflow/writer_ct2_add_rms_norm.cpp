// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NoC 1) for ct2_add_rms_norm v3:
// Reads delta (44KB) + incrementally writes x_new in-place from cb_xbuf (82KB) = 125KB on NoC 1,
// then immediately loops to prefetch row r+1 delta while BRISC writes row r h_out on NoC 0!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    const uint32_t d_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t row_start = get_arg_val<uint32_t>(2);
    const uint32_t row_count = get_arg_val<uint32_t>(3);
    const uint32_t split_row = get_arg_val<uint32_t>(4);
    const uint32_t split_tc_start = get_arg_val<uint32_t>(5);
    const uint32_t split_tc_count = get_arg_val<uint32_t>(6);
    const uint32_t peer0_x = get_arg_val<uint32_t>(7);
    const uint32_t peer0_y = get_arg_val<uint32_t>(8);
    const uint32_t dst_slot0 = get_arg_val<uint32_t>(9);
    const uint32_t peer1_x = get_arg_val<uint32_t>(10);
    const uint32_t peer1_y = get_arg_val<uint32_t>(11);
    const uint32_t dst_slot1 = get_arg_val<uint32_t>(12);

    constexpr uint32_t cb_d_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xbuf_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xsig_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_xack_id = get_compile_time_arg_val(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(4);
    constexpr uint32_t blk = get_compile_time_arg_val(5);
    constexpr uint32_t blk_rw = get_compile_time_arg_val(6);
    constexpr uint32_t D_TILE_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t use_split_rem = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ss_send_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_ss_peer_id = get_compile_time_arg_val(10);
    constexpr uint32_t sem_id = get_compile_time_arg_val(11);

    constexpr auto d_args = TensorAccessorArgs<12>();
    constexpr auto x_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

    const auto sd = TensorAccessor(d_args, d_addr);
    const auto sx = TensorAccessor(x_args, x_addr);
    const Noc noc;

    CircularBuffer cb_d(cb_d_id);
    CircularBuffer cb_xbuf(cb_xbuf_id);
    CircularBuffer cb_xsig(cb_xsig_id);
    CircularBuffer cb_xack(cb_xack_id);

    for (uint32_t r = 0; r < row_count; ++r) {
        const uint32_t row_base = (row_start + r) * Wt;

        // Pass 0 (NoC 1): stream delta row into cb_d (44KB BFP8!)
        for (uint32_t tc = 0; tc < Wt; tc += blk_rw) {
            const uint32_t n = (Wt - tc < blk_rw) ? (Wt - tc) : blk_rw;
            cb_d.reserve_back(n);
            for (uint32_t i = 0; i < n; ++i) {
                noc.async_read(sd, cb_d, D_TILE_BYTES, {.page_id = row_base + tc + i}, {.offset_bytes = i * D_TILE_BYTES});
            }
            noc.async_read_barrier();
            cb_d.push_back(n);
        }

        // Pass 1 (NoC 1): incrementally write x_new = x + delta IN-PLACE back to x (82KB) as Stage 1 finishes each blk!
        for (uint32_t tc = 0; tc < Wt; tc += blk) {
            const uint32_t n = (Wt - tc < blk) ? (Wt - tc) : blk;
            cb_xsig.wait_front(1);
            for (uint32_t i = 0; i < n; ++i) {
                noc.async_write(
                    cb_xbuf,
                    sx,
                    TILE_BYTES,
                    {.offset_bytes = (tc + i) * TILE_BYTES},
                    {.page_id = row_base + tc + i, .offset_bytes = 0});
            }
            cb_xsig.pop_front(1);
        }
        noc.async_writes_flushed();
        cb_xack.reserve_back(1);
        cb_xack.push_back(1);
    }

    if constexpr (use_split_rem != 0) {
        if (split_tc_count > 0) {
            const uint32_t s_base = split_row * Wt + split_tc_start;
            for (uint32_t tc = 0; tc < split_tc_count; tc += blk_rw) {
                const uint32_t n = (split_tc_count - tc < blk_rw) ? (split_tc_count - tc) : blk_rw;
                cb_d.reserve_back(n);
                for (uint32_t i = 0; i < n; ++i) {
                    noc.async_read(sd, cb_d, D_TILE_BYTES, {.page_id = s_base + tc + i}, {.offset_bytes = i * D_TILE_BYTES});
                }
                noc.async_read_barrier();
                cb_d.push_back(n);
            }

            for (uint32_t tc = 0; tc < split_tc_count; tc += blk) {
                const uint32_t n = (split_tc_count - tc < blk) ? (split_tc_count - tc) : blk;
                cb_xsig.wait_front(1);
                for (uint32_t i = 0; i < n; ++i) {
                    noc.async_write(
                        cb_xbuf,
                        sx,
                        TILE_BYTES,
                        {.offset_bytes = (tc + i) * TILE_BYTES},
                        {.page_id = s_base + tc + i, .offset_bytes = 0});
                }
                cb_xsig.pop_front(1);
            }
            noc.async_writes_flushed();
            cb_xack.reserve_back(1);
            cb_xack.push_back(1);

            CircularBuffer cb_ss_send(cb_ss_send_id);
            CircularBuffer cb_ss_peer(cb_ss_peer_id);
            cb_ss_send.wait_front(1);
            cb_ss_peer.reserve_back(2);
            const uint32_t send_l1 = cb_ss_send.get_read_ptr();
            const uint32_t peer_l1 = cb_ss_peer.get_write_ptr();
            noc_async_write(send_l1, get_noc_addr(peer0_x, peer0_y, peer_l1 + dst_slot0 * TILE_BYTES), TILE_BYTES);
            noc_async_write(send_l1, get_noc_addr(peer1_x, peer1_y, peer_l1 + dst_slot1 * TILE_BYTES), TILE_BYTES);
            noc_async_write_barrier();
            const uint32_t sem_l1 = get_semaphore(sem_id);
            noc_semaphore_inc(get_noc_addr(peer0_x, peer0_y, sem_l1), 1);
            noc_semaphore_inc(get_noc_addr(peer1_x, peer1_y, sem_l1), 1);
            volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1);
            noc_semaphore_wait(sem_ptr, 2);
            *sem_ptr = 0;
            cb_ss_peer.push_back(2);
            cb_ss_send.pop_front(1);
            noc_async_atomic_barrier();
        }
    }
    noc.async_write_barrier();
}
