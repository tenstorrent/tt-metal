// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NoC 0) for ct2_add_rms_norm:
// 1. Exact 50/50 byte split: BRISC (NoC 0) = read x (82KB) + write h_out (44KB) = 125KB,
//    matching NCRISC's read delta (44KB) + incremental write x_new (82KB) = 125KB on NoC 1!
// 2. Defers weight DRAM read until after row-0 x reads finish (zero stall on Stage 1;
//    weight arrives during TRISC Stage 2-4, long before Stage 5b!).
// 3. Software-pipelines x[r+1] prefetch into Wt-deep cb_x during TRISC Stage 2-4 of row r.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t hout_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_start = get_arg_val<uint32_t>(3);
    const uint32_t row_count = get_arg_val<uint32_t>(4);
    const uint32_t scaler_bf16_packed = get_arg_val<uint32_t>(5);
    const uint32_t eps_bf16_u32 = get_arg_val<uint32_t>(6);
    const uint32_t split_row = get_arg_val<uint32_t>(7);
    const uint32_t split_tc_start = get_arg_val<uint32_t>(8);
    const uint32_t split_tc_count = get_arg_val<uint32_t>(9);
    const uint32_t is_core0 = get_arg_val<uint32_t>(10);

    constexpr uint32_t cb_x_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w_rm_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_hout_id = get_compile_time_arg_val(5);
    constexpr uint32_t Wt = get_compile_time_arg_val(6);
    constexpr uint32_t blk = get_compile_time_arg_val(7);
    constexpr uint32_t H_TILE_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t is_rm_weight = get_compile_time_arg_val(9);
    constexpr uint32_t use_split_rem = get_compile_time_arg_val(10);
    constexpr uint32_t use_w_mcast = get_compile_time_arg_val(11);
    constexpr uint32_t w_mcast_sem_id = get_compile_time_arg_val(12);
    constexpr uint32_t mcast_x0 = get_compile_time_arg_val(13);
    constexpr uint32_t mcast_y0 = get_compile_time_arg_val(14);
    constexpr uint32_t mcast_x1 = get_compile_time_arg_val(15);
    constexpr uint32_t mcast_y1 = get_compile_time_arg_val(16);
    constexpr uint32_t num_mcast_dests = get_compile_time_arg_val(17);

    constexpr auto x_args = TensorAccessorArgs<18>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto hout_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sw = TensorAccessor(w_args, w_addr);
    const auto shout = TensorAccessor(hout_args, hout_addr);
    const Noc noc;

    CircularBuffer cb_x(cb_x_id);
    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);
    CircularBuffer cb_w_rm(cb_w_rm_id);
    CircularBuffer cb_hout(cb_hout_id);

    bool consts_done = false;
    auto gen_consts = [&]() {
        cb_scaler.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
            for (uint32_t i = 0; i < 512; i += 8) {
                p[i + 0] = scaler_bf16_packed;
                p[i + 1] = scaler_bf16_packed;
                p[i + 2] = scaler_bf16_packed;
                p[i + 3] = scaler_bf16_packed;
                p[i + 4] = scaler_bf16_packed;
                p[i + 5] = scaler_bf16_packed;
                p[i + 6] = scaler_bf16_packed;
                p[i + 7] = scaler_bf16_packed;
            }
        }
        cb_scaler.push_back(1);

        cb_eps.reserve_back(1);
        {
            const uint16_t eps_val = static_cast<uint16_t>(eps_bf16_u32 >> 16);
            volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_eps.get_write_ptr());
            for (uint32_t k = 0; k < 4; k += 2) {
                uint32_t idx = k << 8;
                for (uint32_t j = 0; j < 256; j += 16) {
                    p[idx + j] = eps_val;
                }
            }
        }
        cb_eps.push_back(1);
        consts_done = true;
    };

    if (row_count == 0) {
        gen_consts();
        return;
    }

    if constexpr (use_w_mcast != 0) {
        cb_w_rm.reserve_back(1);
        if (is_core0) {
            noc.async_read(sw, cb_w_rm, Wt * 64, {.page_id = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            const uint32_t w_rm_l1 = cb_w_rm.get_write_ptr();
            const uint32_t w_sem_l1 = get_semaphore(w_mcast_sem_id);
            volatile tt_l1_ptr uint32_t* w_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_sem_l1);
            const uint64_t mcast_data = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, w_rm_l1);
            noc_async_write_multicast(w_rm_l1, mcast_data, Wt * 64, num_mcast_dests);
            noc_async_write_barrier();
            *w_sem_ptr = 1;
            const uint64_t mcast_sem = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, w_sem_l1);
            noc_semaphore_set_multicast(w_sem_l1, mcast_sem, num_mcast_dests);
            noc_async_writes_flushed();
            *w_sem_ptr = 0;
        }
    }

    auto read_x_row = [&](uint32_t r) {
        const uint32_t row_base = (row_start + r) * Wt;
        for (uint32_t tc = 0; tc < Wt; tc += blk) {
            const uint32_t n = (Wt - tc < blk) ? (Wt - tc) : blk;
            cb_x.reserve_back(n);
            for (uint32_t i = 0; i < n; ++i) {
                noc.async_read(sx, cb_x, TILE_BYTES, {.page_id = row_base + tc + i}, {.offset_bytes = i * TILE_BYTES});
            }
            if (!consts_done) {
                gen_consts();
            }
            noc.async_read_barrier();
            cb_x.push_back(n);
        }
    };

    // 1. Stream row-0 x immediately with ZERO stall on DRAM weight read
    read_x_row(0);

    // 2. Load weight AFTER row-0 x reads complete (overlapped with TRISC Stage 1-4!)
    cb_w.reserve_back(Wt);
    if constexpr (is_rm_weight != 0) {
        if constexpr (use_w_mcast != 0) {
            if (!is_core0) {
                volatile tt_l1_ptr uint32_t* w_sem_ptr =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_mcast_sem_id));
                noc_semaphore_wait(w_sem_ptr, 1);
                *w_sem_ptr = 0;
            }
        } else {
            cb_w_rm.reserve_back(1);
            noc.async_read(sw, cb_w_rm, Wt * 64, {.page_id = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
        }
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* src =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_w_rm.get_write_ptr());
        volatile tt_l1_ptr uint32_t* dst =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_w.get_write_ptr());
        for (uint32_t wtc = 0; wtc < Wt; ++wtc) {
            const volatile tt_l1_ptr uint32_t* s = src + wtc * 16;
            volatile tt_l1_ptr uint32_t* d = dst + wtc * 512;
            for (uint32_t k = 0; k < 8; ++k) {
                d[k] = s[k];
                d[128 + k] = s[8 + k];
            }
        }
        cb_w_rm.push_back(1);
    } else {
        for (uint32_t tc = 0; tc < Wt; ++tc) {
            noc.async_read(sw, cb_w, TILE_BYTES, {.page_id = tc}, {.offset_bytes = tc * TILE_BYTES});
        }
        noc.async_read_barrier();
    }
    cb_w.push_back(Wt);

    // 3. Software-pipelined loop: prefetch x[r+1] (or Phase 2 split x) during TRISC Stage 2-4, then write h_out
    if constexpr (use_split_rem != 0) {
        if (split_tc_count > 0) {
            const uint32_t s_base = split_row * Wt + split_tc_start;
            for (uint32_t tc = 0; tc < split_tc_count; tc += blk) {
                const uint32_t n = (split_tc_count - tc < blk) ? (split_tc_count - tc) : blk;
                cb_x.reserve_back(n);
                for (uint32_t i = 0; i < n; ++i) {
                    noc.async_read(sx, cb_x, TILE_BYTES, {.page_id = s_base + tc + i}, {.offset_bytes = i * TILE_BYTES});
                }
                noc.async_read_barrier();
                cb_x.push_back(n);
            }
        }
    }
    for (uint32_t r = 0; r < row_count; ++r) {
        if (r + 1 < row_count) {
            read_x_row(r + 1);
        }
        const uint32_t row_base = (row_start + r) * Wt;
        for (uint32_t tc = 0; tc < Wt; tc += blk) {
            const uint32_t n = (Wt - tc < blk) ? (Wt - tc) : blk;
            cb_hout.wait_front(n);
            for (uint32_t i = 0; i < n; ++i) {
                noc.async_write(
                    cb_hout,
                    shout,
                    H_TILE_BYTES,
                    {.offset_bytes = i * H_TILE_BYTES},
                    {.page_id = row_base + tc + i, .offset_bytes = 0});
            }
            noc.async_writes_flushed();
            cb_hout.pop_front(n);
        }
    }
    if constexpr (use_split_rem != 0) {
        if (split_tc_count > 0) {
            const uint32_t s_base = split_row * Wt + split_tc_start;
            for (uint32_t tc = 0; tc < split_tc_count; tc += blk) {
                const uint32_t n = (split_tc_count - tc < blk) ? (split_tc_count - tc) : blk;
                cb_hout.wait_front(n);
                for (uint32_t i = 0; i < n; ++i) {
                    noc.async_write(
                        cb_hout,
                        shout,
                        H_TILE_BYTES,
                        {.offset_bytes = i * H_TILE_BYTES},
                        {.page_id = s_base + tc + i, .offset_bytes = 0});
                }
                noc.async_writes_flushed();
                cb_hout.pop_front(n);
            }
        }
    }
    noc.async_write_barrier();
}
