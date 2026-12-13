// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 overlay of ttnn's codegen untilize compute kernel (data_movement/untilize/codegen/kernels/compute_untilize.cpp):
// the same compile-time args ([per_core_block_cnt, Wt, cb_in, cb_out, max_bct]), CBs and CB traffic as the file it
// replaces. One body for all three threads; no LLK 1.0 call, no init / uninit / reconfig (R-05).
//
// What the 1.0 kernel does: pack_untilize_init<block_ct_dim, full_ct_dim>, then per tile row: reserve Wt output pages;
// per block of block_ct_dim tiles (the row split in num_blocks_per_col blocks of at most max_bct): wait the block,
// pack_untilize_block (unpack_A + datacopy A2D of each tile into Dest, then the strided untilize pack at the block's
// column offset), pop the block; push Wt pages. This kernel, per row, for a row that is one block (Wt <= max_bct:
// every variant bert_tiny compiles, BF16, 16-bit Dest):
//   out = reserve_back(cb_out, Wt)
//   x   = wait_front_deferred(cb_in, Wt)                 R-07: the wait after the unpack configure
//   y   = copy<.dest_remap>(x, acc)                      the row's tiles into a Dest ring section, as tiles
//   release(x)                                           pop Wt
//   pack<.untilize>(y, row_major_cols<Wt>(out, 0))       the row as 32 row-major rows, the bytes 1.0 writes
//   release(out)                                         push Wt
// The same CB traffic: Wt pages reserved, waited, popped and pushed per row, in 1.0's order.
//
// Deliberate differences from 1.0 (none changes a bit of the output):
//   - unpack: the row's tiles in one llk2 copy (whole tiles per SrcA bank), math MOVA2Ds each into Dest as 1.0's
//     datacopy A2D; the Src zero flag is copy's (1, 1.0's copy_init value) where 1.0 keeps hw_startup's (0 for
//     Float16_b): MOVA2D into a 16-bit Dest moves every datum either way (R-04, P2-DN1)
//   - pack: one open output for the whole row (Last once at the end, the rows follow each other in L1), where 1.0
//     closes every output row and writes the next row's L1 address; tiles stepped with Z instead of W
//   - Dest: the kernel's llk2 Dest ring (two sections, SyncHalf, as 1.0); a section is zeroed on release
//   - the Dest address remap (the strided read needs it) is turned on by the first copy of a launch, not by the init
// Variants this port does not take (a row split into several blocks: Wt > max_bct; other formats; a 32-bit Dest) run
// the 1.0 kernel, included below.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/llk2_kernel_args.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"

// The 1.0 kernel, for the variants not ported: its kernel_main under another name (and its blocking helper).
#define kernel_main compute_untilize_llk1_kernel_main
#include "ttnn/cpp/ttnn/operations/data_movement/untilize/codegen/kernels/compute_untilize.cpp"
#undef kernel_main

namespace
{

using namespace llk;

constexpr std::uint32_t per_core_block_cnt      = get_compile_time_arg_val(0); // tile rows this core handles
constexpr std::uint32_t per_core_block_tile_cnt = get_compile_time_arg_val(1); // Wt: tiles per tile row
constexpr std::uint32_t src_cb_id               = get_compile_time_arg_val(2);
constexpr std::uint32_t out_cb_id               = get_compile_time_arg_val(3);
constexpr std::uint32_t max_bct                 = get_compile_time_arg_val(4);

/// The variants ported: the row is one block (1.0's num_blocks_per_col == 1: block_ct_dim = full_ct_dim = Wt <= 8),
/// Float16_b in and out, a 16-bit Dest.
constexpr bool ported = compute_num_blocks_per_column(per_core_block_tile_cnt, max_bct) == 1 && per_core_block_tile_cnt >= 1 &&
                        per_core_block_tile_cnt <= 8 && !kernel_settings.dest_fp32 &&
                        DataFormat(LLK2_CB_ID_FORMAT(src_cb_id)) == DataFormat::Float16_b &&
                        DataFormat(LLK2_CB_ID_FORMAT(out_cb_id)) == DataFormat::Float16_b;

static_assert(ported, "PROBE: this variant would fall back to LLK 1.0");
constexpr std::uint32_t row_tiles = ported ? per_core_block_tile_cnt : 1; // a placeholder width when not ported

inline constexpr const auto& src_spec = l1_spec<default_tile_dim, row_tiles * default_tile_dim, LLK2_CB_ID_FORMAT(src_cb_id)>;
inline constexpr const auto& out_spec = l1_spec<default_tile_dim, row_tiles * default_tile_dim, LLK2_CB_ID_FORMAT(out_cb_id)>;
using AccRing                         = DestRing<dst_spec<default_tile_dim, row_tiles * default_tile_dim, kernel_dest_format>>;

/// One row: src's next row_tiles tiles to out's next row_tiles pages, untilized.
inline __attribute__((always_inline)) void untilize_row(DataflowBuffer& src, DataflowBuffer& out)
{
    const auto o   = reserve_back<out_spec>(out);
    auto x         = wait_front_deferred<src_spec>(src);
    const auto acc = reserve_back<AccRing>();
    const auto y   = copy<copy_modifiers {.dest_remap = true}>(x, acc);
    release(x);
    pack<pack_modifiers {.untilize = true}>(y, row_major_cols<row_tiles>(o, 0));
    release(acc);
    release(o);
}

} // namespace

void kernel_main()
{
    if constexpr (ported)
    {
        DataflowBuffer src(src_cb_id);
        DataflowBuffer out(out_cb_id);
        for (std::uint32_t r = 0; r < per_core_block_cnt; ++r)
        {
            untilize_row(src, out);
        }
    }
    else
    {
        compute_untilize_llk1_kernel_main();
    }
}
