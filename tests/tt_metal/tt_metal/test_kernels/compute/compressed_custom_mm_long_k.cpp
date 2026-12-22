// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/experimental/2_0/compressed_custom_mm.h"
#include "api/compute/experimental/2_0/custom_mm.h"
#include "api/compute/experimental/pack_block.h"
#include "api/dataflow/circular_buffer.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/cb_operand_helpers.h"

// Runs compressed_custom_mm_block over kt_dim k-tiles through one of its three wrappers. Above 255 k-tiles the
// unpack places every SrcB face walk after the first with the activation stride the wrapper derives.
void kernel_main() {
    constexpr std::uint32_t blocks = get_compile_time_arg_val(0);
    constexpr std::uint32_t rows = get_compile_time_arg_val(1);
    constexpr std::uint32_t wrapper = get_compile_time_arg_val(2);  // 0 operands, 1 activation CB, 2 legacy CBs
    constexpr std::uint32_t kt_dim = get_compile_time_arg_val(3);
    constexpr std::uint32_t input_block_tiles = kt_dim + 1;
    using Activation = experimental::LLKOperand<DataFormat::Float16_b, TensorShape{rows, 16, 1, 2}>;
    using Weight = experimental::LLKOperand<DataFormat::Bfp8_b, TensorShape{16, 16, 2, 2}>;
    CircularBuffer activation(tt::CBIndex::c_0);
    CircularBuffer weight(tt::CBIndex::c_1);
    CircularBuffer output(tt::CBIndex::c_16);

    // Full init must run once, before tile-register traffic.
    if constexpr (wrapper == 2) {
        compressed_custom_mm_block_init<false, CustomMmDestLayout::Dense>(
            tt::CBIndex::c_0, tt::CBIndex::c_1, tt::CBIndex::c_16);
    } else if constexpr (wrapper == 1) {
        custom_mm_block_init<false, CustomMmDestLayout::Dense>(tt::CBIndex::c_0, Weight(0), tt::CBIndex::c_16, 1);
    } else {
        custom_mm_block_init<false, CustomMmDestLayout::Dense>(Activation(0), Weight(0), tt::CBIndex::c_16, 1);
    }
    pack_block_contiguous_init(tt::CBIndex::c_16);

    // Every tile is BFP8 and fetches a new activation tile: use_b and format 3 in each 3-bit slot, above the
    // previous tile's format in bits 1:0, which is 0 before the first tile. Ten tiles per word; the last word
    // is the one both threads load after the final tile.
    constexpr std::uint32_t metadata_words = kt_dim / 10 + 1;
    alignas(16) std::uint32_t metadata[metadata_words];
    for (auto& word : metadata) {
        word = 0xffffffff;
    }
    metadata[0] = 0xfffffffc;
    const auto metadata_address = reinterpret_cast<std::uint32_t>(metadata);

    for (std::uint32_t block = 0; block < blocks; ++block) {
        activation.wait_front(input_block_tiles);
        weight.wait_front(input_block_tiles);
        output.reserve_back(1);
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);

        // Poisoned input tile zero must be skipped: a CB wrapper reads from the CB's read pointer, so its tile is
        // popped first; an operand takes the address of tile one.
        if constexpr (wrapper == 2) {
            activation.pop_front(1);
            weight.pop_front(1);
            compressed_custom_mm_block_init_short<false, CustomMmDestLayout::Dense>(
                tt::CBIndex::c_0, tt::CBIndex::c_1, tt::CBIndex::c_16);
            compressed_custom_mm_block<CustomMmDestLayout::Dense>(
                tt::CBIndex::c_0, tt::CBIndex::c_1, metadata_address, 0, kt_dim);
        } else {
            const Weight b(experimental::cb_read_address(tt::CBIndex::c_1, 1));
            if constexpr (wrapper == 1) {
                activation.pop_front(1);
                compressed_custom_mm_block_init_short<false, CustomMmDestLayout::Dense>(
                    tt::CBIndex::c_0, b, tt::CBIndex::c_16);
                compressed_custom_mm_block<CustomMmDestLayout::Dense>(tt::CBIndex::c_0, b, metadata_address, 0, kt_dim);
            } else {
                const Activation a(experimental::cb_read_address(tt::CBIndex::c_0, 1));
                compressed_custom_mm_block_init_short<false, CustomMmDestLayout::Dense>(a, b, tt::CBIndex::c_16);
                compressed_custom_mm_block<CustomMmDestLayout::Dense>(a, b, metadata_address, 0, kt_dim);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_block_contiguous(0, tt::CBIndex::c_16, 1);
        tile_regs_release();
        output.push_back(1);
        activation.pop_front(wrapper == 0 ? input_block_tiles : kt_dim);
        weight.pop_front(wrapper == 2 ? kt_dim : input_block_tiles);
    }
    if constexpr (wrapper == 2) {
        compressed_custom_mm_block_uninit<CustomMmDestLayout::Dense>(tt::CBIndex::c_16);
    } else {
        custom_mm_block_uninit<CustomMmDestLayout::Dense>(tt::CBIndex::c_16);
    }
}
