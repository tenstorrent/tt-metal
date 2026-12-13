// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

// Only the K3.1 reader exchange can change how many tiles each half sends.
// The serialized two-block gather diagnostic uses the original writer exchange.
constexpr bool balance_outputs = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) != 0 &&
                                 get_named_compile_time_arg_val(moe_tail_named_args::kRingSlots) >= 3 &&
                                 get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks) == resident_blocks &&
                                 (resident_blocks == 1 || pipeline_blocks);

// On a five-tile column, the upper half normally finishes tiles 0 through 2
// and the lower half finishes 3 and 4. Move tile 2 between halves so each
// worker finishes two or three tiles. The helper keeps its own
// fixed split, including the step its reducer finishes locally.
struct OutputPartition {
    uint32_t original_count;
    bool alternate;

    // A tile in this column, including the half offset on the reader.
    uint32_t tile;

    constexpr uint32_t shift(uint32_t step) const {
        // In each eight-step window give the lower half two more turns
        // on columns 1 and 10. Bit i selects the lower half on step i.
        if constexpr (
            finish_workers && pipeline_blocks && get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps) == 8) {
            const uint32_t mask = tile >= 6 && tile < 11    ? 0b10111011u
                                  : tile >= 51 && tile < 56 ? 0b11101110u
                                                            : 0b10101010u;
            return balance_outputs && alternate && ((mask >> step) & 1);
        }
        return balance_outputs && alternate &&
               (step & 1) == (get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps) == 8);
    }

    constexpr uint32_t count(uint32_t step) const { return shift(step) ? 5 - original_count : original_count; }

    constexpr uint32_t first(uint32_t original, uint32_t step) const {
        return original - (original_count == 2 && shift(step));
    }

    // Two fixed slots in each six-page CB. Only count(step) pages carry data.
    constexpr uint32_t pages() const { return balance_outputs ? 3 : original_count; }
};
