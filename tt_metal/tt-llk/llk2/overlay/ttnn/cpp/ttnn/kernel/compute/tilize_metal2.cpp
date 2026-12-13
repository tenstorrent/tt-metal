// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp (run rung2-bt, unit u02-tilize).
//
// Same bindings as the original: dfb::in (row-major, consumed), dfb::out (tiled, produced), named compile-time args
// per_core_block_cnt and per_core_block_tile_cnt. No defines of its own; OUT_SELF_LOOP is not ported (no variant
// bert_tiny compiles defines it) and falls back to the original.
//
// Per block, the same CB traffic as 1.0's compute_kernel_lib::tilize<WaitBlock>: in waits for and pops
// per_core_block_tile_cnt pages, out reserves and pushes per_core_block_tile_cnt pages (R-12).
//
//   x   = wait_front_deferred(in)              R-07: copy configures the unpacker, then waits
//   y   = copy<.tilize>(x, Dest section)       the block's tiles in Dest (MOVA2D, then rows into face order)
//   pack(y, reserve_back(out))                 one pack for the block's pages (R-06)
//
// Variants:
//   Float16_b in, 16-bit Dest   ported. 1.0 runs BH fast tilize (unpack in 8-row groups, MOVA2D, strided pack); llk2's
//                               copy<.tilize> unpacks each tile in tileize mode and moves it with MOVA2D / MOVD2B /
//                               MOVB2D. Both are exact moves of BF16 datums: no numerical difference intended.
//   Float32 in, 32-bit Dest     falls back to the 1.0 kernel (llk2's copy<.tilize> takes Float16_b only; 1.0 unpacks
//                               fp32 straight to Dest in tileize mode and packs with PackMode::Tilize).

#if defined(OUT_SELF_LOOP) || (defined(LLK2_JIT_DEST_FP32) && LLK2_JIT_DEST_FP32)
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

/// One block: 32 rows of per_core_block_tile_cnt tiles' width, row-major in L1 (per_core_block_tile_cnt pages).
inline constexpr const auto& in_spec  = llk::l1_spec<td, per_core_block_tile_cnt * td, LLK2_CB_ID_FORMAT(dfb::in)>;
inline constexpr const auto& out_spec = llk::l1_spec<td, per_core_block_tile_cnt * td, LLK2_CB_ID_FORMAT(dfb::out)>;
using AccRing = llk::DestRing<llk::dst_spec<td, per_core_block_tile_cnt * td, llk::kernel_dest_format>>;

} // namespace

void kernel_main()
{
    DataflowBuffer in(dfb::in), out(dfb::out);
    for (std::uint32_t b = 0; b < per_core_block_cnt; ++b)
    {
        auto x         = llk::wait_front_deferred<in_spec>(in);
        const auto acc = llk::reserve_back<AccRing>();
        const auto y   = llk::copy<llk::copy_modifiers {.tilize = true}>(x, acc);
        llk::release(x);
        llk::release(llk::pack(y, llk::reserve_back<out_spec>(out)));
        llk::release(y);
    }
}

#endif
