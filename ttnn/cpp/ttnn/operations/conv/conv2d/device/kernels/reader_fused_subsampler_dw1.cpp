// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Stage 2 Reader (dw1: 3x3 stride 2 depthwise over [B, 896, 32, 256] TILE -> [B, 1, 7168, 256] TILE).
// Applies mask1 (zeroes input rows h2 >= L2[b]) directly while reading!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t dw1_w_addr = get_arg_val<uint32_t>(1);
    const uint32_t dw1_b_addr = get_arg_val<uint32_t>(2);
    const uint32_t shift_addr = get_arg_val<uint32_t>(3);
    const uint32_t lens_addr = get_arg_val<uint32_t>(4);
    const uint32_t start_pair = get_arg_val<uint32_t>(5);
    const uint32_t num_pairs = get_arg_val<uint32_t>(6);
    const uint32_t is_sender = get_arg_val<uint32_t>(7);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H2 = get_compile_time_arg_val(1);     // 896
    constexpr uint32_t P_per_b = get_compile_time_arg_val(2); // 224 (= H3/2 = 448/2)
    constexpr uint32_t do_mcast = get_compile_time_arg_val(3);
    constexpr uint32_t ready_sem_id = get_compile_time_arg_val(4);
    constexpr uint32_t valid_sem_id = get_compile_time_arg_val(5);
    constexpr uint32_t mcast_x0 = get_compile_time_arg_val(6);
    constexpr uint32_t mcast_y0 = get_compile_time_arg_val(7);
    constexpr uint32_t mcast_x1 = get_compile_time_arg_val(8);
    constexpr uint32_t mcast_y1 = get_compile_time_arg_val(9);
    constexpr uint32_t mcast_num_dests = get_compile_time_arg_val(10);
    constexpr uint32_t sender_x = get_compile_time_arg_val(11);
    constexpr uint32_t sender_y = get_compile_time_arg_val(12);
    constexpr auto in_args = TensorAccessorArgs<13>();
    constexpr auto dw1_w_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto dw1_b_args = TensorAccessorArgs<dw1_w_args.next_compile_time_args_offset()>();
    constexpr auto shift_args = TensorAccessorArgs<dw1_b_args.next_compile_time_args_offset()>();
    constexpr auto lens_args = TensorAccessorArgs<shift_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_id_dw1_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_id_dw1_b = tt::CBIndex::c_2;
    constexpr uint32_t cb_id_shift = tt::CBIndex::c_3;
    constexpr uint32_t cb_id_scratch = tt::CBIndex::c_4;

    const uint32_t in_tile_bytes = get_tile_size(cb_id_in);
    const uint32_t bf16_tile_bytes = get_tile_size(cb_id_dw1_w);
    const uint32_t row_zero_words = 8 * (in_tile_bytes >> 2);
    constexpr uint32_t lens_row_bytes = 64;

    const auto s_in = TensorAccessor(in_args, in_addr);
    const auto s_dw1_w = TensorAccessor(dw1_w_args, dw1_w_addr);
    const auto s_dw1_b = TensorAccessor(dw1_b_args, dw1_b_addr);
    const auto s_shift = TensorAccessor(shift_args, shift_addr);
    const auto s_lens = TensorAccessor(lens_args, lens_addr);

    CircularBuffer cb_in(cb_id_in);
    CircularBuffer cb_dw1_w(cb_id_dw1_w);
    CircularBuffer cb_dw1_b(cb_id_dw1_b);
    CircularBuffer cb_shift(cb_id_shift);
    CircularBuffer cb_scratch(cb_id_scratch);

    cb_dw1_w.reserve_back(72);
    cb_dw1_b.reserve_back(8);
    cb_shift.reserve_back(6);
    cb_scratch.reserve_back(2);

    uint32_t w_l1 = cb_dw1_w.get_write_ptr();
    uint32_t b_l1 = cb_dw1_b.get_write_ptr();
    uint32_t sh_l1 = cb_shift.get_write_ptr();
    const uint32_t lens_l1 = cb_scratch.get_write_ptr();

    if constexpr (do_mcast == 1) {
        const uint32_t ready_sem_addr = get_semaphore(ready_sem_id);
        const uint32_t valid_sem_addr = get_semaphore(valid_sem_id);
        volatile tt_l1_ptr uint32_t* ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
        volatile tt_l1_ptr uint32_t* valid_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_sem_addr);

        if (is_sender) {
            for (uint32_t i = 0; i < 72; ++i) {
                noc.async_read(s_dw1_w, CoreLocalMem<uint32_t>(w_l1 + i * bf16_tile_bytes), bf16_tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_read(s_dw1_b, CoreLocalMem<uint32_t>(b_l1 + i * bf16_tile_bytes), bf16_tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t i = 0; i < 6; ++i) {
                noc.async_read(s_shift, CoreLocalMem<uint32_t>(sh_l1 + i * bf16_tile_bytes), bf16_tile_bytes, {.page_id = i}, {});
            }
            for (uint32_t b = 0; b < B; ++b) {
                noc.async_read(s_lens, CoreLocalMem<uint32_t>(lens_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
            }
            noc.async_read_barrier();
            noc_semaphore_wait(ready_ptr, mcast_num_dests);
            *ready_ptr = 0;

            uint64_t mcast_w = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, w_l1);
            uint64_t mcast_b = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, b_l1);
            uint64_t mcast_sh = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sh_l1);
            noc_async_write_multicast(w_l1, mcast_w, 72u * bf16_tile_bytes, mcast_num_dests, true /*linked*/);
            noc_async_write_multicast(b_l1, mcast_b, 8u * bf16_tile_bytes, mcast_num_dests, true /*linked*/);
            noc_async_write_multicast(sh_l1, mcast_sh, 6u * bf16_tile_bytes, mcast_num_dests, true /*linked*/);

            *valid_ptr = 1;
            uint64_t mcast_sem = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, valid_sem_addr);
            noc_semaphore_set_multicast(valid_sem_addr, mcast_sem, mcast_num_dests, false /*linked*/);
            noc_async_writes_flushed();
            *valid_ptr = 0;
        } else {
            uint64_t sender_ready_addr = get_noc_addr(sender_x, sender_y, ready_sem_addr);
            noc_semaphore_inc(sender_ready_addr, 1);
            for (uint32_t b = 0; b < B; ++b) {
                noc.async_read(s_lens, CoreLocalMem<uint32_t>(lens_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
            }
            noc.async_read_barrier();
            noc_semaphore_wait(valid_ptr, 1);
            *valid_ptr = 0;
        }
    } else {
        for (uint32_t i = 0; i < 72; ++i) {
            noc.async_read(s_dw1_w, CoreLocalMem<uint32_t>(w_l1 + i * bf16_tile_bytes), bf16_tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t i = 0; i < 8; ++i) {
            noc.async_read(s_dw1_b, CoreLocalMem<uint32_t>(b_l1 + i * bf16_tile_bytes), bf16_tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t i = 0; i < 6; ++i) {
            noc.async_read(s_shift, CoreLocalMem<uint32_t>(sh_l1 + i * bf16_tile_bytes), bf16_tile_bytes, {.page_id = i}, {});
        }
        for (uint32_t b = 0; b < B; ++b) {
            noc.async_read(s_lens, CoreLocalMem<uint32_t>(lens_l1 + b * lens_row_bytes), lens_row_bytes, {.page_id = b}, {});
        }
        noc.async_read_barrier();
    }

    cb_dw1_w.push_back(72);
    cb_dw1_b.push_back(8);
    cb_shift.push_back(6);

    volatile tt_l1_ptr uint32_t* lens_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lens_l1);
    uint32_t L2_arr[64];
    uint32_t L3_arr[64];
    for (uint32_t b = 0; b < B; ++b) {
        L2_arr[b] = lens_ptr[b * 16 + 2];
        L3_arr[b] = lens_ptr[b * 16 + 3];
    }

    for (uint32_t i = 0; i < num_pairs; ++i) {
        const uint32_t pair_id = start_pair + i;
        const uint32_t b = pair_id / P_per_b;
        const uint32_t p = pair_id - b * P_per_b;
        const uint32_t h3_a = p << 1;
        const uint32_t L2 = L2_arr[b];
        const uint32_t L3 = L3_arr[b];
        const int32_t h2_base = static_cast<int32_t>(4 * p) - 1;
        const uint32_t b_row_off = b * H2;

        // Read 5 input rows (40 tiles) into cb_in (size=40 -> always starts at ptr 0)
        cb_in.reserve_back(40);
        const uint32_t in_l1 = cb_in.get_write_ptr();
        if (h3_a < L3) {
            bool any_read = false;
            for (int32_t r = 0; r < 5; ++r) {
                const int32_t h2 = h2_base + r;
                const uint32_t row_l1 = in_l1 + static_cast<uint32_t>(r) * 8 * in_tile_bytes;
                if (h2 >= 0 && static_cast<uint32_t>(h2) < L2) {
                    const uint32_t page_base = (b_row_off + static_cast<uint32_t>(h2)) * 8;
                    for (uint32_t ct = 0; ct < 8; ++ct) {
                        noc.async_read(
                            s_in,
                            CoreLocalMem<uint32_t>(row_l1 + ct * in_tile_bytes),
                            in_tile_bytes,
                            {.page_id = page_base + ct},
                            {});
                    }
                    any_read = true;
                } else {
                    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1);
                    for (uint32_t k = 0; k < row_zero_words; ++k) {
                        z[k] = 0;
                    }
                }
            }
            if (any_read) {
                noc.async_read_barrier();
            }
        }
        cb_in.push_back(40);
    }
    if constexpr (do_mcast == 1) {
        if (is_sender) {
            noc_async_write_barrier();
        }
    }
}
