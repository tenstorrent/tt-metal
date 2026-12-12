// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp (row-major -> tiles), selected behind the LLK 2.0
// switch by the tilize, tilize_with_val_padding and embeddings program factories (llk2_datamove_select.hpp). Same DFB
// bindings (dfb::in consumer, dfb::out producer), named compile-time args (per_core_block_cnt,
// per_core_block_tile_cnt), runtime args and data movement as the 1.0 kernel; the factory adds LLK2_DEST_FP32 and
// LLK2_MATH_FIDELITY. Formats come from the DFB binding tokens.
//
// As 1.0's compute_kernel_lib::tilize<W, in, out, InitAndUninit, WaitBlock, NoReconfigure, fp32_mode>: per block,
// wait W pages of rows, reserve W tiles, tilize the tile row, push W, pop W. 1.0 picks fast_tilize for a bf16 input
// at width >= 2 and the lossless tilize_block for Float32 (UnpackToDestFp32, 32-bit Dest) and at width 1;
// llk2_datamove::tilize_row makes the same choice (fast chunks of 4 / 2 + 3, exact chunks of a Dest section).
// Not ported: OUT_SELF_LOOP (sharded embeddings output; not traced), which the factory keeps on 1.0.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifdef OUT_SELF_LOOP
#error "tilize_metal2 2.0: OUT_SELF_LOOP is not ported (the factory keeps 1.0)"
#endif

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    constexpr std::uint32_t per_core_block_cnt      = get_arg(args::per_core_block_cnt);
    constexpr std::uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);
    constexpr llk::DataFormat in_format             = llk2_datamove::format_of(dfb::in);
    constexpr llk::DataFormat out_format            = llk2_datamove::format_of(dfb::out);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    llk2_datamove::tilize_blocks<per_core_block_tile_cnt, in_format, out_format>(in, out, per_core_block_cnt);
}
