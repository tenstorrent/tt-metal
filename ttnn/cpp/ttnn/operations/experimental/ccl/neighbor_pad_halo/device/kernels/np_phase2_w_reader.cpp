// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase 2 W fabric reader for neighbor_pad_halo

#include "api/dataflow/dataflow_api.h"
#include "api/buffer_types.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_common/kernels/np_reorder.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_common/kernels/np_zero_pad.hpp"
#include <cstdint>

using address_t = uint32_t;

// Compile-time args (uniform across all W fabric reader cores)
constexpr uint32_t cb_output_id = get_compile_time_arg_val(0);
constexpr bool is_padding_zeros = get_compile_time_arg_val(1);
constexpr uint32_t stick_size = get_compile_time_arg_val(2);
// Halo buffer TensorAccessorArgs start at index 3 (variable length)
constexpr auto dst_args = TensorAccessorArgs<3>();
constexpr uint32_t ct_after_dst = dst_args.next_compile_time_args_offset();
// Input tensor TensorAccessorArgs follow the halo buffer args
constexpr auto src_args = TensorAccessorArgs<ct_after_dst>();
constexpr uint32_t ct_after_src = src_args.next_compile_time_args_offset();
// W-send bank-major coalesce factor (0 = per-stick)
constexpr uint32_t W_COALESCE = get_compile_time_arg_val(ct_after_src);
// Uniform-mux mode: all W devices
constexpr uint32_t W_MUX_MODE = get_compile_time_arg_val(ct_after_src + 1);
constexpr uint32_t NP_NUM_DRAM_BANKS = NP_DRAM_BANKS;

void kernel_main() {
    // Common runtime args (uniform across all cores, updated between dispatches)
    const address_t output_tensor_address = get_common_arg_val<address_t>(0);
    const uint32_t barrier_sem_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_neighbor_sem_addr = get_common_arg_val<uint32_t>(2);
    const address_t input_tensor_address = get_common_arg_val<address_t>(3);

    // Per-core runtime args
    uint32_t arg_idx = 0;
    const uint32_t outer_dim_size = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t outer_dim_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t padding = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t barrier_count = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_interior_sticks = get_arg_val<uint32_t>(arg_idx++);
    const bool is_first_chip = get_arg_val<uint32_t>(arg_idx++);
    const bool is_last_chip = get_arg_val<uint32_t>(arg_idx++);
    const bool direction = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t input_H_dev = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t padding_h = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t h_halo_hbot_base = get_arg_val<uint32_t>(arg_idx++);
    // Padded-input mode (0 = contiguous)
    const uint32_t input_pad_h = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t input_pad_w = get_arg_val<uint32_t>(arg_idx++);
    // Input page for interior (t, h_in, w_col); honors padded-input strides (identity when pad==0).
    const uint32_t in_Wp = num_interior_sticks + 2 * input_pad_w;
    auto in_page = [&](uint32_t t, uint32_t h_in, uint32_t w_col) -> uint32_t {
        return t * (input_H_dev + 2 * input_pad_h) * in_Wp + (h_in + input_pad_h) * in_Wp + (w_col + input_pad_w);
    };
    const uint32_t h_total = input_H_dev + 2 * padding_h;

    const auto input_accessor = TensorAccessor(src_args, input_tensor_address, stick_size);
    const auto dst_accessor = TensorAccessor(dst_args, output_tensor_address, stick_size);

    volatile tt_l1_ptr uint32_t* w_neighbor_sem_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_neighbor_sem_addr);

    // Frames in this core's slice
    const uint32_t slice_frames = (h_total > 0) ? (outer_dim_size / h_total) : 0;
    // Interior-first layout: rows [0, interior_rows) are H-independent (read from INPUT)
    const uint32_t interior_rows = slice_frames * input_H_dev;

    const bool w_coalesce_active = (W_COALESCE > 0) && (W_MUX_MODE || (!is_first_chip && !is_last_chip));
    // Send-side neighbor for THIS direction (writer sends only when it exists)
    const bool has_send_neighbor = !is_last_chip;
    const bool interior_first = (barrier_count > 0) && (outer_dim_size == slice_frames * h_total) && !w_coalesce_active;
    if (!interior_first && barrier_count > 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem_addr), barrier_count);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem_addr), 0);
    }

    // Coalesced bank-major gather (middle device): read the W-edge stick for rows in dst-bank order
    if constexpr (W_COALESCE > 0) {
        if (w_coalesce_active) {
            const uint32_t w_col = direction ? 0u : (num_interior_sticks - 1u);
            for (uint32_t j = 0; has_send_neighbor && j < NP_NUM_DRAM_BANKS; j++) {
                uint32_t r = j;
                while (r < outer_dim_size) {
                    uint32_t g = 0;
                    for (uint32_t rr = r; g < W_COALESCE && rr < outer_dim_size; rr += NP_NUM_DRAM_BANKS) {
                        g++;
                    }
                    // Always a full group of entries, so that a short tail group never leaves a later one crossing the
                    // CB's end.
                    cb_reserve_back(cb_output_id, W_COALESCE);
                    const uint32_t base_l1 = get_write_ptr(cb_output_id);
                    for (uint32_t m = 0; m < g; m++) {
                        const uint32_t rel = r + m * NP_NUM_DRAM_BANKS;
                        const uint32_t global_idx = outer_dim_start + rel;
                        const uint32_t t_idx = global_idx / h_total;
                        const uint32_t hp = global_idx % h_total;
                        const uint32_t l1_addr = base_l1 + m * stick_size;
                        if (hp >= padding_h && hp < padding_h + input_H_dev) {
                            const uint32_t page = in_page(t_idx, hp - padding_h, w_col);
                            noc_async_read(get_noc_addr(page, input_accessor), l1_addr, stick_size);
                        } else {
                            uint32_t halo_page;
                            if (hp < padding_h) {
                                halo_page = t_idx * padding_h * num_interior_sticks + hp * num_interior_sticks + w_col;
                            } else {
                                const uint32_t pad_row = hp - padding_h - input_H_dev;
                                halo_page = h_halo_hbot_base + t_idx * padding_h * num_interior_sticks +
                                            pad_row * num_interior_sticks + w_col;
                            }
                            noc_async_read(get_noc_addr(halo_page, dst_accessor), l1_addr, stick_size);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_output_id, W_COALESCE);
                    r += g * NP_NUM_DRAM_BANKS;  // next group start on this bank
                }
            }
            // Receive-completion: wait for all incoming W-halo rows to land before the op returns.
            if (!is_first_chip) {
                noc_semaphore_wait_min(w_neighbor_sem_ptr, outer_dim_size);
                noc_semaphore_set(w_neighbor_sem_ptr, 0);
            }
            return;
        }
    }

    // Main loop: read W-boundary sticks → CB for the paired writer.
    for (uint32_t outer_dim = 0; outer_dim < outer_dim_size; outer_dim++) {
        // outer_dim maps to (t, h_padded)
        uint32_t t_idx;
        uint32_t h_padded;
        if (interior_first) {
            // Interior rows first (H-independent), corners last. W does interior work while H produces.
            uint32_t frame_in_slice;
            np_reorder_batch(outer_dim, slice_frames, input_H_dev, padding_h, frame_in_slice, h_padded);
            t_idx = (outer_dim_start / h_total) + frame_in_slice;
        } else {
            const uint32_t global_idx = outer_dim_start + outer_dim;
            t_idx = global_idx / h_total;
            h_padded = global_idx % h_total;
        }
        const bool h_interior = (h_padded >= padding_h && h_padded < padding_h + input_H_dev);

        // Take the H->W barrier ONCE at the first corner row (all interior done).
        if (interior_first && outer_dim == interior_rows) {
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem_addr), barrier_count);
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem_addr), 0);
        }

        if (is_first_chip) {
            if (!is_padding_zeros) {
                cb_reserve_back(cb_output_id, 1);
                uint32_t dst_l1_addr = get_write_ptr(cb_output_id);
                uint32_t w_col = direction ? (num_interior_sticks - 1) : 0;
                if (h_interior) {
                    uint32_t h_in = h_padded - padding_h;
                    uint32_t page = in_page(t_idx, h_in, w_col);
                    noc_async_read(get_noc_addr(page, input_accessor), dst_l1_addr, stick_size);
                } else {
                    uint32_t halo_page;
                    if (h_padded < padding_h) {
                        uint32_t pad_row = h_padded;
                        halo_page = t_idx * padding_h * num_interior_sticks + pad_row * num_interior_sticks + w_col;
                    } else {
                        uint32_t pad_row = h_padded - padding_h - input_H_dev;
                        halo_page = h_halo_hbot_base + t_idx * padding_h * num_interior_sticks +
                                    pad_row * num_interior_sticks + w_col;
                    }
                    noc_async_read(get_noc_addr(halo_page, dst_accessor), dst_l1_addr, stick_size);
                }
                noc_async_read_barrier();
                cb_push_back(cb_output_id, 1);
            } else {
                cb_reserve_back(cb_output_id, 1);
                zeroPadCb<stick_size>(cb_output_id);
                noc_async_read_barrier();
                cb_push_back(cb_output_id, 1);
            }
        }

        if (!is_last_chip) {
            for (uint32_t pad_id = padding; pad_id > 0; pad_id--) {
                cb_reserve_back(cb_output_id, 1);
                uint32_t dst_l1_addr = get_write_ptr(cb_output_id);
                uint32_t w_col;
                if (direction) {
                    w_col = padding - pad_id;
                } else {
                    w_col = num_interior_sticks - pad_id;
                }
                if (h_interior) {
                    uint32_t h_in = h_padded - padding_h;
                    uint32_t page = in_page(t_idx, h_in, w_col);
                    noc_async_read(get_noc_addr(page, input_accessor), dst_l1_addr, stick_size);
                } else {
                    uint32_t halo_page;
                    if (h_padded < padding_h) {
                        uint32_t pad_row = h_padded;
                        halo_page = t_idx * padding_h * num_interior_sticks + pad_row * num_interior_sticks + w_col;
                    } else {
                        uint32_t pad_row = h_padded - padding_h - input_H_dev;
                        halo_page = h_halo_hbot_base + t_idx * padding_h * num_interior_sticks +
                                    pad_row * num_interior_sticks + w_col;
                    }
                    noc_async_read(get_noc_addr(halo_page, dst_accessor), dst_l1_addr, stick_size);
                }
                noc_async_read_barrier();
                cb_push_back(cb_output_id, 1);
            }
        }
    }

    // Wait for all incoming W-halo rows to land before the op returns.
    if (!is_first_chip) {
        noc_semaphore_wait_min(w_neighbor_sem_ptr, outer_dim_size);
        noc_semaphore_set(w_neighbor_sem_ptr, 0);
    }
}
