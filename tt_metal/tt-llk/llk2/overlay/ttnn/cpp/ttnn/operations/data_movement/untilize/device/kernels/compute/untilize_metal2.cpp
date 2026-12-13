// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp:
// the untilize compute kernel on Tensors and the Compute API. Same named args (per_core_block_cnt,
// per_core_block_tile_cnt), no runtime args, same bindings (dfb::src, dfb::out) and the same CB traffic as the
// original (R-12): per block, Ct pages waited and popped on src, Ct pages reserved and pushed on out.
//
// Flow, per block (one tile row of Ct = per_core_block_tile_cnt tiles):
//   x   = wait_front_deferred(src, Ct)                     the copy configures, then waits (R-07)
//   acc = the next Dest section
//   copy<.untilize>(x, acc)                               Dest holds the block's 32 rows, row after row
//   pack(acc, reserve_back(out, Ct))                       one pack for the block's Ct pages (R-06)
//   release x (pop), the output (push), acc (R-08: every reserved section is packed, then released)
// No init, hw_startup, uninit or reconfig (R-05); formats from the CBs' specs, LLK2_CB_ID_FORMAT (R-10).
//
// Covered here: the variants LLK 1.0 runs on Blackhole's fast untilize (untilize_helpers.inl, can_use_fast_untilize):
// Float16_b in and out, 32x32 tiles, Ct of 2 to 8 (the 2..4 of a direct fast_untilize_block and the wider rows it
// splits into 2..4-tile units; the Dest section holds 8 16-bit tiles), a 16-bit Dest. Both are moves of 16-bit datums
// on the operand rule's Src zero flag, so the bits match (R-01; resolver/copy.h, "Untilize"). Everything else
// (Ct of 1, which 1.0 sends through pack_untilize on copy_init's zero flag; Bfp8 / Bfp4 / Float32 inputs; a 32-bit
// Dest; Wormhole) runs the original kernel, included below under another name.
//
// Deliberate differences from 1.0, none in the bits: Dest is written by one-row MOVA2Ds in row-major order and the
// packer reads it linearly (1.0: eight-row MOVA2Ds into the order its strided packer reads, with Dest remap on).
// Dest remap is not touched.

#include <cstdint>

// The original, as the fallback for the variants this file does not cover: its kernel_main under another name.
#define kernel_main untilize_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp"
#undef kernel_main

#if defined(ARCH_BLACKHOLE)
#include "api/compute/llk2_kernel_args.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#endif

namespace untilize_llk2
{

constexpr std::uint32_t block_cnt  = get_arg(args::per_core_block_cnt);
constexpr std::uint32_t block_cols = get_arg(args::per_core_block_tile_cnt); // Ct

#if defined(ARCH_BLACKHOLE)
using namespace llk;

constexpr std::uint32_t src_id = static_cast<std::uint32_t>(dfb::src);
constexpr std::uint32_t out_id = static_cast<std::uint32_t>(dfb::out);

// 1.0's own choice of the fast untilize (Blackhole, Ct >= 2, 32x32 tiles, Float16_b / Bfp8_b / Bfp4_b in, Float16_b
// out), narrowed to Float16_b in, a 16-bit Dest and a Ct one Dest section holds.
constexpr bool covered = compute_kernel_lib::can_use_fast_untilize<block_cols, src_id, out_id>() && !kernel_settings.dest_fp32 && block_cols <= 8 &&
                         static_cast<DataFormat>(LLK2_CB_ID_FORMAT(src_id)) == DataFormat::Float16_b &&
                         static_cast<DataFormat>(LLK2_CB_ID_FORMAT(out_id)) == DataFormat::Float16_b;
#else
constexpr bool covered = false;
#endif

#if defined(ARCH_BLACKHOLE)
constexpr std::uint32_t spec_cols = covered ? block_cols : 2; // a placeholder width where the port does not run

// One block: a tile row of Ct tiles in, the same Ct pages out, row-major.
inline constexpr const auto& in_spec  = l1_spec<default_tile_dim, spec_cols * default_tile_dim, LLK2_CB_ID_FORMAT(src_id)>;
inline constexpr const auto& out_spec = l1_spec<default_tile_dim, spec_cols * default_tile_dim, LLK2_CB_ID_FORMAT(out_id)>;
using AccRing                         = DestRing<dst_spec<default_tile_dim, spec_cols * default_tile_dim, kernel_dest_format>>;

inline __attribute__((always_inline)) void run()
{
    DataflowBuffer in(dfb::src);
    DataflowBuffer out(dfb::out);
    for (std::uint32_t b = 0; b < block_cnt; b++)
    {
        auto x         = wait_front_deferred<in_spec>(in);
        const auto acc = reserve_back<AccRing>();
        const auto y   = copy<copy_modifiers {.untilize = true}>(x, acc);
        release(x);
        release(pack(y, reserve_back<out_spec>(out)));
        release(acc);
    }
}
#endif

} // namespace untilize_llk2

void kernel_main()
{
#if defined(ARCH_BLACKHOLE)
    if constexpr (untilize_llk2::covered)
    {
        untilize_llk2::run();
    }
    else
#endif
    {
        untilize_llk1_kernel_main();
    }
}
