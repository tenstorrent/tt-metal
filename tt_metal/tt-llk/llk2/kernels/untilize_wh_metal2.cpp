// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_wh_metal2.cpp,
// selected behind the LLK 2.0 switch by the untilize_with_unpadding block factory (llk2_datamove_select.hpp). Same DFB
// bindings (dfb::src, dfb::out: the region's buffer set), named compile-time args (block_size_col, block_size_row,
// third_dim), runtime args and data movement; the factory adds LLK2_DEST_FP32, LLK2_MATH_FIDELITY and
// LLK2_SRC_UNPACK_TO_DEST.
//
// As 1.0's compute_kernel_lib::untilize<block_size_row, ...>(block_size_col * third_dim): llk2_datamove::untilize_blocks
// (fast_untilize for bf16 at width >= 2, else pack_untilize; a Float32 input with UnpackToDestFp32 straight to Dest).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifndef LLK2_SRC_UNPACK_TO_DEST
#error "untilize_wh_metal2 2.0: the factory sets LLK2_SRC_UNPACK_TO_DEST"
#endif

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    constexpr std::uint32_t block_size_col = get_arg(args::block_size_col);
    constexpr std::uint32_t block_size_row = get_arg(args::block_size_row);
    constexpr std::uint32_t third_dim      = get_arg(args::third_dim);
    constexpr llk::DataFormat in_format    = llk2_datamove::format_of(dfb::src);
    constexpr llk::DataFormat out_format   = llk2_datamove::format_of(dfb::out);

    DataflowBuffer src(dfb::src);
    DataflowBuffer out(dfb::out);
    llk2_datamove::untilize_blocks<block_size_row, in_format, out_format, LLK2_SRC_UNPACK_TO_DEST != 0>(src, out, block_size_col * third_dim);
}
