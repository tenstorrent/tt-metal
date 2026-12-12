// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/compute/
// transpose_xw_rm_single_tile_size.cpp (permute of a row-major tensor that swaps X and W, one 32 x 32 block at a time),
// selected behind the LLK 2.0 switch by the permute row-major program factory (llk2_datamove_select.hpp). Same DFB
// bindings (dfb::cb_in, dfb::cb_tilize, dfb::cb_out), named compile-time args (x_block_size, w_block_size), runtime
// arg num_blocks and data movement; the factory adds LLK2_DEST_FP32 and LLK2_MATH_FIDELITY.
//
// Per block, as 1.0:
//   1. tilize: wait x_block_size row pages of cb_in (one page per row), reserve one cb_tilize tile, tilize the 32 rows
//      (1.0 compute_kernel_lib::tilize<1> with total_input_pages = x_block_size: tilize_block, the exact plan for
//      UInt16 / width 1), push it, pop the rows;
//   2. wait the tile, copy<{.transpose = true}> into a Dest section (1.0 transpose_init / transpose_tile), reserve
//      w_block_size row pages of cb_out, pack<{.untilize = true}> the section as 32 rows (1.0
//      pack_untilize_dest<1>), give the section back, push the rows, pop the tile.
// Ported: x_block_size = w_block_size = 32 (the traced form: a whole tile of rows each way); the factory keeps 1.0
// for others.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/datamove.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace
{

constexpr std::uint32_t x_block_size = get_arg(args::x_block_size);
constexpr std::uint32_t w_block_size = get_arg(args::w_block_size);
static_assert(x_block_size == 32 && w_block_size == 32, "transpose_xw_rm_single_tile_size 2.0: one whole tile each way");

constexpr llk::DataFormat in_format     = llk2_datamove::format_of(dfb::cb_in);
constexpr llk::DataFormat tilize_format = llk2_datamove::format_of(dfb::cb_tilize);
constexpr llk::DataFormat out_format    = llk2_datamove::format_of(dfb::cb_out);

constexpr const llk::Spec& in_rows   = llk::l1_rows_spec<32, 32, in_format>;
constexpr const llk::Spec& tile_spec = llk::l1_spec<32, 32, tilize_format>;
constexpr const llk::Spec& out_rows  = llk::l1_rows_spec<32, 32, out_format>;

// The row pages as the unpacker reads them, and the output row pages as the packer writes them: the waits and
// reservations count rows (x_block_size, w_block_size pages), not tiles, so they are made on the buffers directly.
using InRows  = llk::Tensor<llk::spec_object<llk::with_owner(in_rows, llk::Thread::Unpack, llk::Exu::Unpacker)>>;
using OutRows = llk::Tensor<out_rows>;

constexpr llk::copy_modifiers transpose_mods {true, llk::Broadcast::None, true};
constexpr llk::DataFormat dest_format = llk::copy_dest_format(tile_spec, transpose_mods, llk::kernel_settings);
using AccRing                         = llk::DestRing<llk::dst_spec<32, 32, dest_format>>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    const std::uint32_t num_blocks = get_arg(args::num_blocks);

    DataflowBuffer dfb_in(dfb::cb_in);
    DataflowBuffer dfb_tilize(dfb::cb_tilize);
    DataflowBuffer dfb_out(dfb::cb_out);

    for (std::uint32_t n = 0; n < num_blocks; n++)
    {
        // 1. Tilize the block's 32 rows into one tile.
        dfb_in.wait_front(x_block_size);
        {
            const InRows x(llk::read_address(dfb_in));
            auto t = llk::reserve_back<tile_spec>(dfb_tilize);
            llk2_datamove::tilize_row<llk::tilize_modifiers {}, 1>(x, t);
            llk::release(t);
        }
        dfb_in.pop_front(x_block_size);

        // 2. Transpose it and write it back out as rows.
        auto y_in = llk::wait_front<tile_spec>(dfb_tilize);
        auto acc  = llk::reserve_back<AccRing>();
        auto y    = llk::copy<transpose_mods>(y_in, acc);
        dfb_out.reserve_back(w_block_size);
        {
            const OutRows o(llk::write_address(dfb_out));
            auto p = llk::pack<llk::pack_modifiers {.untilize = true}>(y, o);
            (void)p;
        }
        llk::release(y);
        dfb_out.push_back(w_block_size);
        llk::release(y_in);
    }
}
