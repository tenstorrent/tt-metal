// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp (run rung2-bt, unit u02-tilize).
//
// Same bindings as the original: dfb::in (row-major, consumed), dfb::out (tiled, produced), named compile-time args
// per_core_block_cnt and per_core_block_tile_cnt. OUT_SELF_LOOP (sharded embeddings output) is not ported: no variant
// bert_tiny compiles defines it, and with it this file is the original.
//
// Per block, the same CB traffic as 1.0's compute_kernel_lib::tilize<WaitBlock> (R-12): in waits for and pops
// per_core_block_tile_cnt pages, out reserves and pushes per_core_block_tile_cnt pages.
//
//   x = wait_front_deferred(in)              R-07: copy configures the unpacker, then waits for the block
//   y = copy<.tilize>(x, a Dest section)     the block's tiles in Dest
//   pack(y, reserve_back(out))               one pack for the block's pages (R-06)
//
// The two variants bert_tiny compiles, and what differs from 1.0 (no numerical difference intended in either):
//   Float16_b in, 16-bit Dest   1.0 takes BH fast tilize (unpack in 8-row groups, MOVA2D, strided pack). llk2's
//                               copy<.tilize> unpacks each tile in tileize mode, then MOVA2D / MOVD2B / MOVB2D put
//                               its rows into face order (llk2.ext.tilize). Both are exact moves of BF16 datums.
//   Float32 in, 32-bit Dest     the input CB unpacks to Dest (the factories set UnpackToDest for every Float32
//                               input), so copy<.tilize> unpacks straight to Dest in tileize mode and the packer
//                               writes the interleaved rows in face order, pack<.interleaved_rows> (llk2.ext.tilize32).
//                               1.0's tilize_block (Fp32Mode::Lossless) does the same: unpack to Dest, PackMode::Tilize.
//                               1.0 packs tile by tile in separate Dest sections; llk2 packs the block from one.

#if defined(OUT_SELF_LOOP)
#include "ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp"
#else

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/llk2_kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "experimental/kernel_args.h"

namespace
{

constexpr std::uint32_t per_core_block_cnt      = get_arg(args::per_core_block_cnt);
constexpr std::uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);
constexpr std::uint32_t td                      = llk::default_tile_dim;

constexpr DataFormat in_format = static_cast<DataFormat>(LLK2_CB_ID_FORMAT(dfb::in));
#if defined(UCK_CHLKC_PACK)
// The pack thread has no unpack_dst_format (LLK2_CB_ID_UNPACK_TO_DEST is false there): the rule the factories set,
// which unpack and math check below.
constexpr bool in_unpacks_to_dest = in_format == DataFormat::Float32 && llk::kernel_settings.dest_fp32;
#else
constexpr bool in_unpacks_to_dest = LLK2_CB_ID_UNPACK_TO_DEST(dfb::in);
static_assert(
    in_unpacks_to_dest == (in_format == DataFormat::Float32 && llk::kernel_settings.dest_fp32),
    "LLK 2.0 tilize_metal2: a Float32 input with a 32-bit Dest must unpack to Dest (UnpackToDest), and nothing else does");
#endif

/// One block: 32 rows of per_core_block_tile_cnt tiles' width, row-major in L1 (per_core_block_tile_cnt pages).
inline constexpr const auto& in_spec  = llk::l1_spec<td, per_core_block_tile_cnt * td, llk::L1Format {.format = in_format, .unpack_to_dest = in_unpacks_to_dest}>;
inline constexpr const auto& out_spec = llk::l1_spec<td, per_core_block_tile_cnt * td, LLK2_CB_ID_FORMAT(dfb::out)>;
using AccRing = llk::DestRing<llk::dst_spec<td, per_core_block_tile_cnt * td, llk::kernel_dest_format>>;

constexpr llk::copy_modifiers tilize {.tilize = true};
/// Straight to Dest the rows stay interleaved: only pack<.interleaved_rows> reads them (compute_api/copy.h).
constexpr llk::pack_modifiers pack_mods {.interleaved_rows = in_unpacks_to_dest};

} // namespace

void kernel_main()
{
    DataflowBuffer in(dfb::in), out(dfb::out);
    for (std::uint32_t b = 0; b < per_core_block_cnt; ++b)
    {
        auto x         = llk::wait_front_deferred<in_spec>(in);
        const auto acc = llk::reserve_back<AccRing>();
        const auto y   = llk::copy<tilize>(x, acc);
        llk::release(x);
        llk::release(llk::pack<pack_mods>(y, llk::reserve_back<out_spec>(out)));
        llk::release(y);
    }
}

#endif
