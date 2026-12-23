// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include <cstdint>

constexpr bool is_padding_zeros = get_arg(args::is_padding_zeros);
constexpr uint32_t stick_size = get_arg(args::stick_size);
// Incoming corner sticks land in the recv scratchpad, from where the paired writer commits them to DRAM.
constexpr bool use_l1_intermediate = get_arg(args::use_l1_intermediate);
// H-send bank-major coalesce factor (0 = row-contiguous)
constexpr uint32_t H_COALESCE = get_arg(args::coalesce);
constexpr uint32_t NUM_BANKS = get_arg(args::num_dram_banks);

void kernel_main() {
    GlobalSemaphore h_neighbor_sem(global_sem::neighbor_sem);

    // Interior H and W of the device, the halo rows per side, and the strides of the (possibly padded) input
    const uint32_t input_halo_dim_size = get_arg(args::input_halo_dim_size);
    const uint32_t num_sticks_to_read = get_arg(args::num_sticks_to_read);
    const uint32_t padding = get_arg(args::padding);
    const uint32_t input_row_sticks = get_arg(args::input_row_sticks);
    const uint32_t input_frame_rows = get_arg(args::input_frame_rows);
    const uint32_t stick_start_id = get_arg(args::stick_start_id);
    // Number of corner sticks per pad row in the recv scratchpad
    const uint32_t num_l1_recv_sticks_per_row = get_arg(args::num_l1_recv_sticks_per_row);

    const uint32_t outer_dim_offset_start_id = get_arg(args::outer_dim_offset_start_id);
    const uint32_t outer_dim_size = get_arg(args::outer_dim_size);
    const bool is_first_chip = get_arg(args::is_first_chip);
    const bool is_last_chip = get_arg(args::is_last_chip);
    const bool direction = get_arg(args::direction);

    const auto src_accessor = TensorAccessor(tensor::input);

    Noc noc;
    DataflowBuffer pad_dfb(dfb::pad);
    DataflowBuffer send_dfb(dfb::send);

    uint32_t outer_dim_offset = outer_dim_offset_start_id;
    uint32_t recv_offset = 0;  // accumulates across all outer_dims (no L1 reuse)
    for (uint32_t outer_dim = 0; outer_dim < outer_dim_size; outer_dim++) {
        if (is_first_chip) {
            if (!is_padding_zeros) {
                // Replicate a slice of 1 from input to output
                uint32_t src_stick_id = outer_dim_offset + stick_start_id;
                if (direction) {
                    src_stick_id += input_row_sticks * (input_halo_dim_size - 1);
                }
                for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
                    pad_dfb.reserve_back(1);
                    noc.async_read(src_accessor, pad_dfb, stick_size, {.page_id = src_stick_id}, {});
                    src_stick_id++;
                    noc.async_read_barrier();
                    pad_dfb.push_back(1);
                }
            } else {
                pad_dfb.reserve_back(1);
                noc.async_write_zeros(pad_dfb, stick_size);
                noc.write_zeros_l1_barrier();
                pad_dfb.push_back(1);
            }
        }

        if (!is_last_chip) {
            // Read the "end" of each slice into the send DFB
            for (uint32_t pad_id = padding; pad_id > 0; pad_id--) {
                const uint32_t src_row = direction ? (padding - pad_id) : (input_halo_dim_size - pad_id);
                const uint32_t src_stick_id = outer_dim_offset + stick_start_id + src_row * input_row_sticks;
                send_dfb.reserve_back(num_sticks_to_read);
                if constexpr (H_COALESCE > 0) {
                    // Bank-major gather: entry m = column w in dst-bank order
                    uint32_t entry_offset = 0;
                    for (uint32_t j = 0; j < NUM_BANKS; j++) {
                        for (uint32_t w = j; w < num_sticks_to_read; w += NUM_BANKS) {
                            noc.async_read(
                                src_accessor,
                                send_dfb,
                                stick_size,
                                {.page_id = src_stick_id + w},
                                {.offset_bytes = entry_offset});
                            entry_offset += stick_size;
                        }
                    }
                } else {
                    for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
                        noc.async_read(
                            src_accessor,
                            send_dfb,
                            stick_size,
                            {.page_id = src_stick_id + iter},
                            {.offset_bytes = iter * stick_size});
                    }
                }
                noc.async_read_barrier();
                send_dfb.push_back(num_sticks_to_read);
            }
        }

        outer_dim_offset += input_row_sticks * input_frame_rows;

        // Per-batch H-commit: hand this outer_dim's incoming corner sticks to the writer as soon as they land
        if constexpr (use_l1_intermediate) {
            if (!is_first_chip) {
                Scratchpad<uint8_t> recv(*scratch::get_token_if_present<"recv">());
                h_neighbor_sem.wait_min(outer_dim + 1);
                for (uint32_t iter = 0; iter < padding * num_l1_recv_sticks_per_row; iter++) {
                    pad_dfb.reserve_back(1);
                    noc.async_read(recv, pad_dfb, stick_size, {.offset_bytes = recv_offset}, {});
                    noc.async_read_barrier();
                    pad_dfb.push_back(1);
                    recv_offset += stick_size;
                }
            }
        }
    }

    if (!is_first_chip) {
        h_neighbor_sem.wait_min(outer_dim_size);
        h_neighbor_sem.set(0);
    }

#ifdef SIGNAL_W_READERS
    // The incoming H halo has landed in DRAM. The writer frees the pad DFB once the outward padding is there too: then
    // release the W readers, which read the corners.
    pad_dfb.reserve_back(get_arg(args::pad_dfb_entries));
    GlobalSemaphore barrier_sem(global_sem::barrier_sem);
    const auto w_reader_noc_x = get_arg(args::w_reader_noc_x);
    const auto w_reader_noc_y = get_arg(args::w_reader_noc_y);
    for (uint32_t t = 0; t < get_arg(args::num_w_readers); t++) {
        barrier_sem.up(noc, w_reader_noc_x[t], w_reader_noc_y[t], 1);
    }
    noc.async_atomic_barrier();
#endif
}
