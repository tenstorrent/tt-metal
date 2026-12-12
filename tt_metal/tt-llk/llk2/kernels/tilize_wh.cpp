// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/data_movement/tilize/device/kernels/compute/tilize_wh.cpp, selected behind
// the LLK 2.0 switch by the tilize and tilize_with_val_padding block factories (llk2_datamove_select.hpp). Same DFB
// bindings (dfb::in, dfb::out: the region's buffer pair), named compile-time args (block_size_col, block_size_row,
// third_dim), runtime args and data movement; the factory adds LLK2_DEST_FP32 and LLK2_MATH_FIDELITY.
//
// As 1.0's compute_kernel_lib::tilize<block_size_row, ...>(block_size_col * third_dim): per block, wait
// block_size_row pages of rows, reserve as many tiles, tilize the tile row, push, pop (llk2_datamove::tilize_blocks:
// fast chunks for bf16 at width >= 2, else exact chunks of a Dest section; Float32 is lossless, straight to Dest).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    constexpr std::uint32_t block_size_col = get_arg(args::block_size_col);
    constexpr std::uint32_t block_size_row = get_arg(args::block_size_row);
    constexpr std::uint32_t third_dim      = get_arg(args::third_dim);
    constexpr llk::DataFormat in_format    = llk2_datamove::format_of(dfb::in);
    constexpr llk::DataFormat out_format   = llk2_datamove::format_of(dfb::out);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    llk2_datamove::tilize_blocks<block_size_row, in_format, out_format>(in, out, block_size_col * third_dim);
}
