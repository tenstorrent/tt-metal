// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/data_movement/untilize/codegen/kernels/compute_untilize.cpp, selected
// behind the LLK 2.0 switch by the untilize codegen program factory (untilize_codegen_program_factory.cpp). Same CBs,
// positional compile-time args [per_core_block_cnt, Wt, cb_in, cb_out, max_bct], runtime args and data movement; the
// factory adds LLK2_DEST_FP32, LLK2_MATH_FIDELITY, LLK2_SRC_UNPACK_TO_DEST and the named args in_format / out_format
// (the CB formats: a ProgramDescriptor kernel has no binding token to read them from).
//
// As 1.0: per tile row, reserve Wt pages of rows; per block of block_ct tiles (the largest divisor of Wt not above
// max_bct), wait, pack_untilize_block into that block's columns of the row, pop; push Wt. 1.0 calls pack_untilize
// directly, so the plain plan (untilize_modifiers .fast = false), never fast_untilize.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/untilize.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#ifndef LLK2_SRC_UNPACK_TO_DEST
#error "compute_untilize 2.0: the factory sets LLK2_SRC_UNPACK_TO_DEST"
#endif

namespace
{

// 1.0's compute_num_blocks_per_column.
constexpr std::uint32_t compute_num_blocks_per_column(std::uint32_t per_core_block_tile_cnt, std::uint32_t max_bct)
{
    for (std::uint32_t bct = max_bct; bct >= 1; --bct)
    {
        if (per_core_block_tile_cnt % bct == 0)
        {
            return per_core_block_tile_cnt / bct;
        }
    }
    return 1;
}

constexpr std::uint32_t per_core_block_cnt      = get_compile_time_arg_val(0);
constexpr std::uint32_t per_core_block_tile_cnt = get_compile_time_arg_val(1);
constexpr std::uint32_t src_cb_id               = get_compile_time_arg_val(2);
constexpr std::uint32_t out_cb_id               = get_compile_time_arg_val(3);
constexpr std::uint32_t max_bct                 = get_compile_time_arg_val(4);

constexpr std::uint32_t num_blocks_per_col = compute_num_blocks_per_column(per_core_block_tile_cnt, max_bct);
constexpr std::uint32_t block_ct_dim       = per_core_block_tile_cnt / num_blocks_per_col;
constexpr std::uint32_t full_ct_dim        = per_core_block_tile_cnt;

constexpr llk::DataFormat in_format  = LLK2_FORMAT_ARG("in_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("out_format");

constexpr const llk::Spec& in_spec  = llk::l1_spec<32, 32 * block_ct_dim, in_format>;
constexpr const llk::Spec& out_spec = llk::l1_rows_spec<32, 32 * full_ct_dim, out_format>;
constexpr llk::untilize_modifiers mods {false, LLK2_SRC_UNPACK_TO_DEST != 0};

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer src(src_cb_id);
    DataflowBuffer out(out_cb_id);

    for (std::uint32_t r = 0; r < per_core_block_cnt; ++r)
    {
        auto o = llk::reserve_back<out_spec>(out);
        for (std::uint32_t b = 0; b < num_blocks_per_col; ++b)
        {
            auto x = llk::wait_front<in_spec>(src);
            auto z = llk::untilize<mods>(x, llk::cols<block_ct_dim>(o, b * block_ct_dim));
            (void)z;
            llk::release(x);
        }
        llk::release(o);
    }
}
