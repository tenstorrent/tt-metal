// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's permute compute kernel transpose_xw_tiled (data_movement/permute/device/kernels/compute/):
// the same binding names (dfb::cb_in, dfb::cb_tilize, dfb::cb_out), runtime args (start_block, end_block), CBs and CB
// traffic as the file it replaces. One body for all three threads; no LLK 1.0 call, no init / uninit / reconfig (R-05).
//
// What the 1.0 kernel does, per block (one 32x32 page): tilize the row-major page from cb_in into cb_tilize
// (compute_kernel_lib::tilize<1>: on Blackhole a 1-tile fast_tilize is tilize_block), then transpose_tile of that tile
// (unpacker transposes, datacopy A2D) and pack_untilize_dest<1> of it into cb_out (the tile as 32 row-major rows).
// This kernel, per block:
//   t   = reserve_back(cb_tilize, 1); x = wait_front_deferred(cb_in, 1)
//   y   = copy<.tilize, .dest_remap>(x, acc); release(x)           pop cb_in
//   pack(y, t); release(acc); release(t)                           push cb_tilize
//   z   = wait_front_deferred(cb_tilize, 1)
//   y   = copy<.transpose, .dest_remap>(z, acc); release(z)        pop cb_tilize
//   o   = reserve_back(cb_out, 1)
//   pack<.untilize>(y, row_major_cols<1>(o, 0)); release(acc); release(o)   push cb_out
// The same CB traffic: one page waited and popped on cb_in, reserved, pushed, waited and popped on cb_tilize, and
// reserved and pushed on cb_out per block. cb_in is popped before cb_tilize is pushed (1.0: after); both are this
// kernel's own order between two of its buffers and change no count.
//
// Deliberate differences from 1.0 (none changes a bit of the output):
//   - tilize: llk2's copy<.tilize> (math reorders the unpacker's interleaved rows, pack is a plain pack) where 1.0's
//     packer undoes the interleave (PackMode::Tilize); the same datums
//   - Src zero flag: llk2's tilize and transpose copies run with the operand rule's (0 for Float16_b), 1.0 with
//     copy_init's 1 for the whole kernel; their moves into a 16-bit Dest (MOVA2D, MOVD2B / MOVB2D) move every datum
//     either way (R-04, P2-DN1)
//   - untilize pack: one open output for the tile (Last once at the end) where 1.0 closes every output row and writes
//     the next row's L1 address; the same bytes
//   - Dest: the kernel's llk2 Dest ring (two sections, SyncHalf); the Dest address remap (the strided read needs it)
//     is turned on by the first copy of a launch, before any Dest data, not by every pack_untilize_dest_init
// Variants this port does not take (other formats, a 32-bit Dest) run the 1.0 kernel, included below.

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
#define kernel_main transpose_xw_tiled_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/compute/transpose_xw_tiled.cpp"
#undef kernel_main

namespace
{

using namespace llk;

/// The variants ported: every buffer Float16_b, a 16-bit Dest (the one variant bert_tiny compiles).
constexpr bool ported = !kernel_settings.dest_fp32 && DataFormat(LLK2_CB_ID_FORMAT(dfb::cb_in)) == DataFormat::Float16_b &&
                        DataFormat(LLK2_CB_ID_FORMAT(dfb::cb_tilize)) == DataFormat::Float16_b &&
                        DataFormat(LLK2_CB_ID_FORMAT(dfb::cb_out)) == DataFormat::Float16_b;

static_assert(ported, "PROBE: this variant would fall back to LLK 1.0");
inline constexpr const auto& in_spec     = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::cb_in)>; // row-major page
inline constexpr const auto& tilize_spec = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::cb_tilize)>;
inline constexpr const auto& out_spec    = l1_spec<default_tile_dim, default_tile_dim, LLK2_CB_ID_FORMAT(dfb::cb_out)>;
using AccRing                            = DestRing<dst_spec<default_tile_dim, default_tile_dim, kernel_dest_format>>;

inline constexpr copy_modifiers tilize_mods {.tilize = true, .dest_remap = true};
inline constexpr copy_modifiers transpose_mods {.transpose = true, .dest_remap = true};

/// One block: cb_in's row-major page -> tilized into cb_tilize -> transposed and untilized into cb_out.
inline __attribute__((always_inline)) void transpose_block(DataflowBuffer& in, DataflowBuffer& tz, DataflowBuffer& out)
{
    {
        const auto t   = reserve_back<tilize_spec>(tz);
        auto x         = wait_front_deferred<in_spec>(in);
        const auto acc = reserve_back<AccRing>();
        const auto y   = copy<tilize_mods>(x, acc);
        release(x);
        pack(y, t);
        release(acc);
        release(t);
    }
    {
        auto z         = wait_front_deferred<tilize_spec>(tz);
        const auto acc = reserve_back<AccRing>();
        const auto y   = copy<transpose_mods>(z, acc);
        release(z);
        const auto o = reserve_back<out_spec>(out);
        pack<pack_modifiers {.untilize = true}>(y, row_major_cols<1>(o, 0));
        release(acc);
        release(o);
    }
}

} // namespace

void kernel_main()
{
    if constexpr (ported)
    {
        const std::uint32_t start_block = get_arg(args::start_block);
        const std::uint32_t end_block   = get_arg(args::end_block);
        DataflowBuffer in(dfb::cb_in);
        DataflowBuffer tz(dfb::cb_tilize);
        DataflowBuffer out(dfb::cb_out);
        for (std::uint32_t block = start_block; block < end_block; block++)
        {
            transpose_block(in, tz, out);
        }
    }
    else
    {
        transpose_xw_tiled_llk1_kernel_main();
    }
}
