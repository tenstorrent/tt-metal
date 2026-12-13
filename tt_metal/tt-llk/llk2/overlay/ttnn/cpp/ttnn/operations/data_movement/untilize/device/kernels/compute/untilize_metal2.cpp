// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's untilize_metal2 compute kernel (data_movement/untilize/device/kernels/compute/): the same
// binding names (dfb::src, dfb::out), named args (per_core_block_cnt, per_core_block_tile_cnt), CBs and CB traffic as
// the file it replaces. One body for all three threads; no LLK 1.0 call, no init / uninit / reconfig.
//
// What the 1.0 kernel does: compute_kernel_lib::untilize (kernel_lib/untilize_helpers.inl) with InitAndUninit,
// WaitBlock, NoReconfigure. On Blackhole, for a row of 2..4 Float16_b tiles (every variant bert_tiny compiles: 4, 2
// and 2 tiles per row, 16-bit Dest) it takes the fast_untilize path: per row, wait for the row's tiles, reserve as
// many output pages, fast_untilize_block, pop, push. This kernel, per row:
//   x = wait_front_deferred(src, n)          the row's n tiles (R-07: the wait after the unpack configure)
//   y = copy<.untilize>(x, acc)              into a Dest ring section, faces where pack's strided read takes them
//   release(x)                               pop n pages
//   pack<.untilize>(y, reserve_back(out, n)) the row as 32 row-major rows, the bytes 1.0 writes; push n pages
// The same CB traffic: n pages waited, popped, reserved and pushed per row, in 1.0's order (pop before push).
//
// Deliberate differences from 1.0 (none changes a bit of the output):
//   - unpack: one whole tile per SrcA bank (llk2's copy) where 1.0 hands over one face at a time; math moves each face
//     to the Dest row 1.0 moves it to (MOVA2D, eight rows at a time, as 1.0)
//   - Dest: the kernel's llk2 Dest ring (two sections, SyncHalf, as 1.0's private fast-untilize sync); a section is
//     zeroed on release (llk2's ring), where 1.0 zeroes it at section done
//   - the Dest address remap (needed by the strided read) is turned on at the first row of a launch, not by every
//     init; nothing turns it off, as in 1.0
// Variants this port does not take (a row of 1 or more than 4 tiles, other formats, a 32-bit Dest) run the 1.0 kernel,
// included below.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/llk2_kernel_args.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "experimental/kernel_args.h"

// The 1.0 kernel, for the variants not ported: its kernel_main under another name.
#define kernel_main untilize_metal2_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp"
#undef kernel_main

namespace
{

using namespace llk;

constexpr std::uint32_t per_core_block_cnt      = get_arg(args::per_core_block_cnt);      // rows of tiles
constexpr std::uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt); // tiles per row

/// The variants ported: LLK 1.0's fast_untilize domain on Blackhole (untilize_helpers.inl, can_use_fast_untilize) that
/// llk2's untilize takes: 2..4 Float16_b tiles per row, a 16-bit Dest.
constexpr bool ported = per_core_block_tile_cnt >= 2 && per_core_block_tile_cnt <= 4 && !kernel_settings.dest_fp32 &&
                        DataFormat(LLK2_CB_ID_FORMAT(dfb::src)) == DataFormat::Float16_b &&
                        DataFormat(LLK2_CB_ID_FORMAT(dfb::out)) == DataFormat::Float16_b;

constexpr std::uint32_t row_tiles = ported ? per_core_block_tile_cnt : 2; // a placeholder width when not ported

inline constexpr const auto& src_spec = l1_spec<default_tile_dim, row_tiles * default_tile_dim, LLK2_CB_ID_FORMAT(dfb::src)>;
inline constexpr const auto& out_spec = l1_spec<default_tile_dim, row_tiles * default_tile_dim, LLK2_CB_ID_FORMAT(dfb::out)>;
using AccRing                         = DestRing<dst_spec<default_tile_dim, row_tiles * default_tile_dim, kernel_dest_format>>;

/// One row: src's next row_tiles tiles to out's next row_tiles pages, untilized.
inline __attribute__((always_inline)) void untilize_row(DataflowBuffer& src, DataflowBuffer& out)
{
    auto x         = wait_front_deferred<src_spec>(src);
    const auto acc = reserve_back<AccRing>();
    const auto y   = copy<copy_modifiers {.untilize = true}>(x, acc);
    release(x);
    release(pack<pack_modifiers {.untilize = true}>(y, reserve_back<out_spec>(out)));
    release(acc);
}

} // namespace

void kernel_main()
{
    if constexpr (ported)
    {
        DataflowBuffer src(dfb::src);
        DataflowBuffer out(dfb::out);
        for (std::uint32_t r = 0; r < per_core_block_cnt; ++r)
        {
            untilize_row(src, out);
        }
    }
    else
    {
        untilize_metal2_llk1_kernel_main();
    }
}
