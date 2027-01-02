// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Phase 2 W fabric reader for neighbor_pad_halo

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_common/kernels/np_reorder.hpp"
#include <cstdint>

constexpr bool is_padding_zeros = get_arg(args::is_padding_zeros);
constexpr uint32_t stick_size = get_arg(args::stick_size);
// W-send bank-major coalesce factor (0 = per-stick)
constexpr uint32_t W_COALESCE = get_arg(args::coalesce);
// Mux mode: the edge devices coalesce too, and write no outward padding.
constexpr bool W_MUX_MODE = get_arg(args::mux_mode);
constexpr uint32_t NUM_BANKS = get_arg(args::num_dram_banks);

void kernel_main() {
    GlobalSemaphore barrier_sem(global_sem::barrier_sem);
    GlobalSemaphore w_neighbor_sem(global_sem::neighbor_sem);

    // Number of H cores that signal the H->W barrier
    const uint32_t barrier_count = get_arg(args::barrier_count);
    const uint32_t num_interior_sticks = get_arg(args::num_interior_sticks);
    const uint32_t input_H_dev = get_arg(args::input_halo_dim_size);
    const uint32_t padding_h = get_arg(args::padding_h);
    const uint32_t h_halo_hbot_base = get_arg(args::h_halo_hbot_base);
    // Padded-input mode (0 = contiguous)
    const uint32_t input_pad_h = get_arg(args::input_pad_h);
    const uint32_t input_pad_w = get_arg(args::input_pad_w);

    const uint32_t outer_dim_size = get_arg(args::outer_dim_size);
    const uint32_t outer_dim_start = get_arg(args::outer_dim_start);
    const uint32_t padding = get_arg(args::padding);
    const bool is_first_chip = get_arg(args::is_first_chip);
    const bool is_last_chip = get_arg(args::is_last_chip);
    const bool direction = get_arg(args::direction);

    const uint32_t h_total = input_H_dev + 2 * padding_h;
    const uint32_t input_row_sticks = num_interior_sticks + 2 * input_pad_w;
    const uint32_t input_frame_sticks = (input_H_dev + 2 * input_pad_h) * input_row_sticks;

    const auto input_accessor = TensorAccessor(tensor::input);
    const auto halo_accessor = TensorAccessor(tensor::halo);

    Noc noc;
    DataflowBuffer send_dfb(dfb::send);

    // Read the stick at column w_col of padded row h_padded of frame t: interior rows come from the input, the rest
    // from the H sections of the halo buffer.
    auto read_stick = [&](uint32_t t, uint32_t h_padded, uint32_t w_col, uint32_t entry_offset) {
        if (h_padded >= padding_h && h_padded < padding_h + input_H_dev) {
            const uint32_t page =
                t * input_frame_sticks + (h_padded - padding_h + input_pad_h) * input_row_sticks + w_col + input_pad_w;
            noc.async_read(input_accessor, send_dfb, stick_size, {.page_id = page}, {.offset_bytes = entry_offset});
        } else {
            const bool is_top = h_padded < padding_h;
            const uint32_t pad_row = is_top ? h_padded : (h_padded - padding_h - input_H_dev);
            const uint32_t page =
                (is_top ? 0 : h_halo_hbot_base) + (t * padding_h + pad_row) * num_interior_sticks + w_col;
            noc.async_read(halo_accessor, send_dfb, stick_size, {.page_id = page}, {.offset_bytes = entry_offset});
        }
    };

    auto wait_h_barrier = [&]() {
        barrier_sem.wait_min(barrier_count);
        barrier_sem.set(0);
    };

    // Frames in this core's slice
    const uint32_t slice_frames = outer_dim_size / h_total;
    // Interior-first layout: rows [0, interior_rows) are H-independent (read from the input)
    const uint32_t interior_rows = slice_frames * input_H_dev;

    const bool w_coalesce_active = (W_COALESCE > 0) && (W_MUX_MODE || (!is_first_chip && !is_last_chip));
    const bool interior_first = (outer_dim_size == slice_frames * h_total) && !w_coalesce_active;
    if (!interior_first) {
        wait_h_barrier();
    }

    if (w_coalesce_active) {
        // Coalesced bank-major gather: read the W-edge stick for rows in dst-bank order
        if constexpr (W_COALESCE > 0) {
            const uint32_t w_col = direction ? 0u : (num_interior_sticks - 1u);
            for (uint32_t j = 0; !is_last_chip && j < NUM_BANKS; j++) {
                for (uint32_t r = j; r < outer_dim_size;) {
                    // Always a full group of entries, so that a short tail group never leaves a later one crossing the
                    // DFB's end.
                    send_dfb.reserve_back(W_COALESCE);
                    for (uint32_t m = 0; m < W_COALESCE && r < outer_dim_size; m++, r += NUM_BANKS) {
                        const uint32_t global_idx = outer_dim_start + r;
                        read_stick(global_idx / h_total, global_idx % h_total, w_col, m * stick_size);
                    }
                    noc.async_read_barrier();
                    send_dfb.push_back(W_COALESCE);
                }
            }
        }
    } else {
        // Read W-boundary sticks for the paired writer.
        for (uint32_t outer_dim = 0; outer_dim < outer_dim_size; outer_dim++) {
            // outer_dim maps to (t, h_padded)
            uint32_t t_idx;
            uint32_t h_padded;
            if (interior_first) {
                // Interior rows first (H-independent), corners last. W does interior work while H produces.
                uint32_t frame_in_slice;
                np_reorder_batch(outer_dim, slice_frames, input_H_dev, padding_h, frame_in_slice, h_padded);
                t_idx = (outer_dim_start / h_total) + frame_in_slice;
                // Take the H->W barrier once, at the first corner row (all interior done).
                if (outer_dim == interior_rows) {
                    wait_h_barrier();
                }
            } else {
                const uint32_t global_idx = outer_dim_start + outer_dim;
                t_idx = global_idx / h_total;
                h_padded = global_idx % h_total;
            }

            if (is_first_chip) {
                send_dfb.reserve_back(1);
                if (!is_padding_zeros) {
                    read_stick(t_idx, h_padded, direction ? (num_interior_sticks - 1) : 0, 0);
                    noc.async_read_barrier();
                } else {
                    noc.async_write_zeros(send_dfb, stick_size);
                    noc.write_zeros_l1_barrier();
                }
                send_dfb.push_back(1);
            }

            if (!is_last_chip) {
                const uint32_t first_col = direction ? 0 : (num_interior_sticks - padding);
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    send_dfb.reserve_back(1);
                    read_stick(t_idx, h_padded, first_col + pad_id, 0);
                    noc.async_read_barrier();
                    send_dfb.push_back(1);
                }
            }
        }
    }

    // Wait for all incoming W-halo rows to land before the op returns.
    if (!is_first_chip) {
        w_neighbor_sem.wait_min(outer_dim_size);
        w_neighbor_sem.set(0);
    }
}
