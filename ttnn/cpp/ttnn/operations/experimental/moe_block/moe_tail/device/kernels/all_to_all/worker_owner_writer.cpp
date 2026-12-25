// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Each worker owns contiguous tile columns of the unexchanged local BF16 sum.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr bool padded = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes, cb_output = 3;
    const auto output = TensorAccessor(TensorAccessorArgs<0>(), moe_block_args::arg(0), tile_bytes);
    const uint32_t first_column = moe_block_args::arg(1), rows = moe_block_args::arg(2), width = moe_block_args::arg(3);
    uint64_t mask = 0;
    uint32_t zero = 0;
    if constexpr (padded) {
        const uint32_t scratch = get_write_ptr(CB_PADDING_SCRATCH);
        mask = read_live_row_tile_mask(4, scratch + PADDING_SCRATCH_WRITER_OFFSET, rows, 0);
        zero = scratch + PADDING_SCRATCH_ZERO_TILE_OFFSET;
        if (mask != ((uint64_t(1) << rows) - 1)) {
            volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
            for (uint32_t i = 0; i < tile_bytes / sizeof(uint32_t); ++i) {
                words[i] = 0;
            }
        }
    }
    for (uint32_t row = 0; row < rows; ++row) {
        const bool live = row_tile_is_live<padded>(mask, row);
        uint32_t source = zero;
        if (live) {
            cb_wait_front(cb_output, columns);
            source = get_read_ptr(cb_output);
        }
        for (uint32_t col = 0; col < columns; ++col) {
            noc_async_write(source, output.get_noc_addr(row * width + first_column + col), tile_bytes);
            if (live) {
                source += tile_bytes;
            }
        }
        noc_async_write_barrier();
        if (live) {
            cb_pop_front(cb_output, columns);
        }
    }
}
