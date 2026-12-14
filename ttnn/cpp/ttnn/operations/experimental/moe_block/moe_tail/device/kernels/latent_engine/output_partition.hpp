// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

// Only the K3.1 reader exchange can change how many tiles each half sends.
constexpr bool balance_outputs = get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) != 0 &&
                                 get_named_compile_time_arg_val(moe_tail_named_args::kRingSlots) >= 3 &&
                                 get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks) == resident_blocks;

// On a five-tile column, the upper half normally finishes tiles 0 through 2
// and the lower half finishes 3 and 4. Move tile 2 between halves so each
// worker finishes two or three tiles. The helper keeps its own
// fixed split, including the step its reducer finishes locally.
struct OutputPartition {
    uint32_t original_count;
    bool alternate;

    constexpr uint32_t shift(uint32_t step) const {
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
