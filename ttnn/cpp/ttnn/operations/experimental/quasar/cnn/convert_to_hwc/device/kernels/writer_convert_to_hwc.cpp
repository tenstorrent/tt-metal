// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

constexpr uint32_t TILE_SIZE = 32;

template <uint32_t StickSize, uint32_t PaddedStickSize, uint32_t NumSticks>
FORCE_INLINE void copy_padded_sticks(Noc noc, uint32_t l1_read_addr, uint32_t& l1_write_addr) {
    experimental::set_read_state<StickSize>(noc, l1_read_addr);
    for (uint32_t row = 0; row < NumSticks; row++) {
        experimental::read_with_state(noc, l1_write_addr, l1_read_addr);
        l1_read_addr += PaddedStickSize;
        l1_write_addr += StickSize;
    }
}

// Writer 0 (IS_READER) also gathers the input into in_batch; writer 1 only drains its transpose buffer.
void kernel_main() {
    constexpr uint32_t num_output_channels_padded = get_arg(args::num_output_channels_padded);  // (min 8)
    constexpr uint32_t num_full_tiles = get_arg(args::num_full_tiles);
    constexpr uint32_t initial_l1_write_stick_offset = get_arg(args::initial_l1_write_stick_offset);
    constexpr uint32_t element_size_bytes = get_arg(args::element_size_bytes);
    constexpr uint32_t input_num_blocks = get_arg(args::input_num_blocks);
    constexpr uint32_t l1_write_output_addr_stride = get_arg(args::l1_write_output_addr_stride);
    constexpr uint32_t block_size_bytes = get_arg(args::block_size_bytes);

    constexpr uint32_t channel_size = num_output_channels_padded * element_size_bytes;
    constexpr uint32_t tile_size_stick_bytes = TILE_SIZE * element_size_bytes;
    constexpr uint32_t initial_l1_write_addr_offset = initial_l1_write_stick_offset * channel_size;

    Noc noc;
    DataflowBuffer in_transpose(dfb::in_transpose);
    DataflowBuffer out(dfb::out);

#ifdef IS_READER
    constexpr uint32_t input_block_size_sticks_per_core = get_arg(args::input_block_size_sticks_per_core);
    // transfers[0] is the block count, which the host checks equals input_num_blocks on every core.
    const auto transfers = get_arg(args::transfers);
    uint32_t args_idx = 1;

    DataflowBuffer in_batch(dfb::in_batch);
#ifdef INPUT_IN_DRAM
    // DRAM bank-id read via a BankView of the input tensor: src_offset_bytes is the offset into the
    // tensor's region of bank bank_id.
    const auto input_accessor = TensorAccessor(tensor::input);
    const BankView dram_bank(input_accessor);
#else
    DataflowBuffer in(dfb::in);
    const uint32_t in_base_addr = in.get_read_ptr();
#endif
#endif

    const uint32_t base_l1_write_addr = out.get_write_ptr() + initial_l1_write_addr_offset;

    // Process each blocked transfer group
    for (uint32_t block_id = 0; block_id < input_num_blocks; block_id++) {
        // Output write address for this block. Per-tile advance skips the other
        // writer, so it is not used to move from one block to the next.
        // Assumes equal-width blocks (select_block_size + TT_FATAL in the program factory).
        uint32_t l1_output_write_addr = base_l1_write_addr + block_id * block_size_bytes;
#ifdef IS_READER
        in_batch.reserve_back(input_block_size_sticks_per_core);

        // Process all transfers in this group
        const uint32_t group_size = transfers[args_idx++];
        for (uint32_t transfer_idx = 0; transfer_idx < group_size; transfer_idx++) {
            uint32_t src_x = transfers[args_idx++];
            uint32_t src_y = transfers[args_idx++];
            uint32_t src_offset_bytes = transfers[args_idx++];
            uint32_t dst_offset_bytes = transfers[args_idx++];
            uint32_t transfer_size_bytes = transfers[args_idx++];
            uint32_t bank_id = transfers[args_idx++];

            // dst_offset_bytes is already relative to block buffer start (includes channel * block_size + column)
#ifdef INPUT_IN_DRAM
            (void)src_x;
            (void)src_y;
            noc.async_read(
                dram_bank,
                in_batch,
                transfer_size_bytes,
                {.bank_id = bank_id, .offset_bytes = src_offset_bytes},
                {.offset_bytes = dst_offset_bytes});
#else
            (void)bank_id;
            UnicastEndpoint src_ep;
            noc.async_read(
                src_ep,
                in_batch,
                transfer_size_bytes,
                {.noc_x = src_x, .noc_y = src_y, .addr = in_base_addr + src_offset_bytes},
                {.offset_bytes = dst_offset_bytes});
#endif
        }

        noc.async_read_barrier();
        in_batch.push_back(input_block_size_sticks_per_core);
#endif

        for (uint32_t i = 0; i < num_full_tiles; i++) {
            in_transpose.wait_front(1);

            const uint32_t l1_read_addr = in_transpose.get_read_ptr();

            copy_padded_sticks<channel_size, tile_size_stick_bytes, TILE_SIZE>(noc, l1_read_addr, l1_output_write_addr);
            noc.async_read_barrier();
            in_transpose.pop_front(1);

            // Stride by a number of sticks when splitting writers across cores
            l1_output_write_addr += l1_write_output_addr_stride;
        }
    }
}
