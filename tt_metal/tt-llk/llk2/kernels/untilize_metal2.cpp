// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp (tiles ->
// row-major), selected behind the LLK 2.0 switch by the untilize_with_unpadding factories (llk2_datamove_select.hpp).
// Same DFB bindings (dfb::src consumer, dfb::out producer), named compile-time args (per_core_block_cnt,
// per_core_block_tile_cnt), runtime args and data movement; the factory adds LLK2_DEST_FP32, LLK2_MATH_FIDELITY and
// LLK2_SRC_UNPACK_TO_DEST (1 when the 1.0 kernel unpacks dfb::src with UnpackToDestFp32).
//
// As 1.0's compute_kernel_lib::untilize<W, src, out, InitAndUninit, WaitBlock, NoReconfigure>: fast_untilize for bf16
// in and out at W >= 2, else pack_untilize (in Dest-section sub-blocks when W does not fit); per row wait, reserve,
// untilize, pop, push (llk2_datamove::untilize_blocks).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifndef LLK2_SRC_UNPACK_TO_DEST
#error "untilize_metal2 2.0: the factory sets LLK2_SRC_UNPACK_TO_DEST"
#endif

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    constexpr std::uint32_t per_core_block_cnt      = get_arg(args::per_core_block_cnt);
    constexpr std::uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);
    constexpr llk::DataFormat in_format             = llk2_datamove::format_of(dfb::src);
    constexpr llk::DataFormat out_format            = llk2_datamove::format_of(dfb::out);

    DataflowBuffer src(dfb::src);
    DataflowBuffer out(dfb::out);
    llk2_datamove::untilize_blocks<per_core_block_tile_cnt, in_format, out_format, LLK2_SRC_UNPACK_TO_DEST != 0>(src, out, per_core_block_cnt);
}
