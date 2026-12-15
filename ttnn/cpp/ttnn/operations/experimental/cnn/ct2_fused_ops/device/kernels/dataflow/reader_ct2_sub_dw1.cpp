// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t len_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t e_addr = get_arg_val<uint32_t>(3);
    const uint32_t pw1_w_addr = get_arg_val<uint32_t>(4);
    const uint32_t pw1_b_addr = get_arg_val<uint32_t>(5);
    const uint32_t unit_start = get_arg_val<uint32_t>(6);
    const uint32_t unit_count = get_arg_val<uint32_t>(7);
    const uint32_t is_sender = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_w_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_e_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_in_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_pw1_w_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_pw1_b_id = get_compile_time_arg_val(5);
    constexpr uint32_t B = get_compile_time_arg_val(6);
    constexpr uint32_t H2 = get_compile_time_arg_val(7);
    constexpr uint32_t pairs_per_batch = get_compile_time_arg_val(8);  // H3 / 2 = 224
    constexpr uint32_t use_w_mcast = get_compile_time_arg_val(9);
    constexpr uint32_t w_mcast_sem_id = get_compile_time_arg_val(10);
    constexpr uint32_t mcast_x0 = get_compile_time_arg_val(11);
    constexpr uint32_t mcast_y0 = get_compile_time_arg_val(12);
    constexpr uint32_t mcast_x1 = get_compile_time_arg_val(13);
    constexpr uint32_t mcast_y1 = get_compile_time_arg_val(14);
    constexpr uint32_t num_mcast_dests = get_compile_time_arg_val(15);

    constexpr auto x_args = TensorAccessorArgs<16>();
    constexpr auto len_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<len_args.next_compile_time_args_offset()>();
    constexpr auto e_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto pw1_w_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    constexpr auto pw1_b_args = TensorAccessorArgs<pw1_w_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto slen = TensorAccessor(len_args, len_addr);
    const auto sw = TensorAccessor(w_args, w_addr);
    const auto se = TensorAccessor(e_args, e_addr);
    const auto spw1_w = TensorAccessor(pw1_w_args, pw1_w_addr);
    const auto spw1_b = TensorAccessor(pw1_b_args, pw1_b_addr);
    const Noc noc;

    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_e(cb_e_id);
    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_scratch(cb_scratch_id);
    CircularBuffer cb_pw1_w(cb_pw1_w_id);
    CircularBuffer cb_pw1_b(cb_pw1_b_id);

    // 1. Load resident weights via single-core DRAM read + NoC multicast (110x less DRAM traffic!) + lengths
    cb_e.reserve_back(6);
    cb_w.reserve_back(80);
    cb_pw1_w.reserve_back(64);
    cb_pw1_b.reserve_back(8);
    noc.async_read(slen, cb_scratch, 3 * B * 4, {.page_id = 0}, {.offset_bytes = 0});
    if constexpr (use_w_mcast != 0) {
        if (is_sender) {
            for (uint32_t i = 0; i < 6; ++i) {
                noc.async_read(se, cb_e, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            for (uint32_t i = 0; i < 80; ++i) {
                noc.async_read(sw, cb_w, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            for (uint32_t i = 0; i < 64; ++i) {
                noc.async_read(spw1_w, cb_pw1_w, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(spw1_b, cb_pw1_b, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
            }
            noc.async_read_barrier();
            auto mcast_cb = [&](uint32_t l1_addr, uint32_t nbytes) {
                const uint64_t dst = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, l1_addr);
                noc_async_write_multicast(l1_addr, dst, nbytes, num_mcast_dests);
            };
            mcast_cb(cb_e.get_write_ptr(), 6 * TILE_BYTES);
            mcast_cb(cb_w.get_write_ptr(), 80 * TILE_BYTES);
            mcast_cb(cb_pw1_w.get_write_ptr(), 64 * TILE_BYTES);
            mcast_cb(cb_pw1_b.get_write_ptr(), 8 * TILE_BYTES);
            noc_async_write_barrier();
            const uint32_t w_sem_l1 = get_semaphore(w_mcast_sem_id);
            volatile tt_l1_ptr uint32_t* w_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_sem_l1);
            *w_sem_ptr = 1;
            const uint64_t mcast_sem = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, w_sem_l1);
            noc_semaphore_set_multicast(w_sem_l1, mcast_sem, num_mcast_dests);
            noc_async_write_barrier();
            *w_sem_ptr = 0;
        } else {
            noc.async_read_barrier();
            volatile tt_l1_ptr uint32_t* w_sem_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_mcast_sem_id));
            noc_semaphore_wait(w_sem_ptr, 1);
            *w_sem_ptr = 0;
        }
    } else {
        for (uint32_t i = 0; i < 6; ++i) {
            noc.async_read(se, cb_e, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
        }
        for (uint32_t i = 0; i < 80; ++i) {
            noc.async_read(sw, cb_w, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
        }
        for (uint32_t i = 0; i < 64; ++i) {
            noc.async_read(spw1_w, cb_pw1_w, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
        }
        for (uint32_t i = 0; i < 8; ++i) {
            noc.async_read(spw1_b, cb_pw1_b, TILE_BYTES, {.page_id = i}, {.offset_bytes = i * TILE_BYTES});
        }
        noc.async_read_barrier();
    }
    invalidate_l1_cache();
    cb_e.push_back(6);
    cb_w.push_back(80);
    cb_pw1_w.push_back(64);
    cb_pw1_b.push_back(8);

    volatile tt_l1_ptr int32_t* len_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_scratch.get_write_ptr());
    int32_t L2[16];
    for (uint32_t b = 0; b < B; ++b) {
        L2[b] = len_ptr[B + b];
    }

    // 2. For each output pair unit (b, p): load 5 input rows h2 = 4*p - 1 .. 4*p + 3 (40 tiles)
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t b = u / pairs_per_batch;
        const uint32_t p = u % pairs_per_batch;
        const int32_t l2_b = L2[b];
        const int32_t h2_base = static_cast<int32_t>(4 * p) - 1;

        cb_in.reserve_back(40);
        for (uint32_t r = 0; r < 5; ++r) {
            const int32_t h2 = h2_base + static_cast<int32_t>(r);
            const uint32_t dst_row_off = r * 8 * TILE_BYTES;
            if (h2 >= 0 && h2 < l2_b) {
                const uint32_t src_row_tile = (b * H2 + static_cast<uint32_t>(h2)) * 8;
                for (uint32_t c = 0; c < 8; ++c) {
                    noc.async_read(
                        sx,
                        cb_in,
                        TILE_BYTES,
                        {.page_id = src_row_tile + c},
                        {.offset_bytes = dst_row_off + c * TILE_BYTES});
                }
            } else {
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t off0 = dst_row_off + c * TILE_BYTES;
                    for (uint32_t f = 0; f < 4; ++f) {
                        noc.async_read(
                            UnicastEndpoint{},
                            cb_in,
                            FACE_BYTES,
                            {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                            {.offset_bytes = off0 + f * FACE_BYTES});
                    }
                }
            }
        }
        noc.async_read_barrier();
        cb_in.push_back(40);
    }
}
