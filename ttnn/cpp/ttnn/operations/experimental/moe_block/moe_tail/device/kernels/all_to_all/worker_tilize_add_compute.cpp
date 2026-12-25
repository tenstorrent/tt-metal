// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// worker_tilize_add_compute: an all-to-all worker's compute - each owned row tile's worker_columns tiles tilized
// (CB_ROWS -> CB_TILIZED, or straight to CB_OUTPUT without a shared expert), then + the shared expert's tiles into
// CB_OUTPUT, for each row block in turn. skip_padding: only the live row tiles (the reader's mask, CB_LIVE_ROW_TILES).

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

void kernel_main() {
    using namespace moe_tail_all_to_all;
    using namespace compute_kernel_lib;
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    static_assert(worker_columns <= DEST_AUTO_LIMIT);
    constexpr bool has_shared_expert = get_named_compile_time_arg_val(moe_tail_named_args::kHasSharedExpert) != 0;
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    constexpr bool skip_padding = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
    // (without a shared expert the tilized tiles are the output)
    constexpr uint32_t tilize_output_cb = has_shared_expert ? CB_TILIZED : CB_OUTPUT;
    const uint32_t owned_row_tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(CB_ROWS, CB_SHARED_EXPERT, CB_OUTPUT);
    DataflowBuffer rows(CB_ROWS), tilized(CB_TILIZED), shared(CB_SHARED_EXPERT), out(CB_OUTPUT);
    for (uint32_t block = 0; block < row_blocks; ++block) {
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {
            cb_wait_front(CB_LIVE_ROW_TILES, 1);  // (the reader's live row tiles of this block: every thread the same)
            // All three threads must read the mailbox words in the same order.
            const uint32_t low = read_tile_value(CB_LIVE_ROW_TILES, 0, 0);
            const uint32_t high = read_tile_value(CB_LIVE_ROW_TILES, 0, 1);
            live_mask = low | (uint64_t{high} << 32);
        }
        for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
            if (!row_tile_is_live<skip_padding>(live_mask, row_tile)) {
                continue;
            }
            tilize<worker_columns, CB_ROWS, tilize_output_cb>(rows, has_shared_expert ? tilized : out, 1);
            if constexpr (has_shared_expert) {
                // Publish a complete row at once, matching the writer's window.
                add<input(CB_TILIZED, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                    input(CB_SHARED_EXPERT, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                    output(CB_OUTPUT, ReservePolicy::Upfront, PushPolicy::AtEnd)>(
                    IterationShape::row(worker_columns).block_size(worker_columns), tilized, shared, out);
            }
        }
        if constexpr (skip_padding) {
            cb_pop_front(CB_LIVE_ROW_TILES, 1);
        }
    }
}
