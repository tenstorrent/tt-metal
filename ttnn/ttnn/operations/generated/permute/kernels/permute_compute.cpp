// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// permute compute: one NEO of C. Each NEO sees its own slice of every STRIDED ring, so the kernel is the
// single-threaded one over this NEO's share; the dealing lives in the reader, the writer and the host split.
//
//   RowTranspose (per stripe; every NEO runs `rounds` stripes)
//     tilize_stripe              compute_kernel_lib::tilize: the stripe entry (32 rows x stripe_width_tiles*32
//                                elements, one entry: the helper's asymmetric mode) -> stripe_width_tiles tiles
//     transpose_stripe           per block of <= transpose_block_tiles tiles: transpose_tile into DEST, then
//                                - in the bank-run domain (CT bank_runs, the host's bank_run_domain):
//                                  pack_tile of the block in TILE format, so each output page of <= 16
//                                  elements is one face row and the writer stores a DRAM bank's run of pages
//                                  in one write. A block is split at the end of this NEO's slice of the ring:
//                                  Quasar's out-of-order pack index does not wrap (llk_pack_tile_api.h,
//                                  get_output_tile_index);
//                                - elsewhere (transpose_untilize_stripe): pack_untilize_dest of each DEST tile
//                                  into one compute_out entry. Not the TILE pack there: its face-row writes
//                                  measured slower, on output pages of two face rows and on an L1 output.
//   TileTranspose / TileSlabTranspose
//     transpose_block            per block of <= transpose_block_tiles tiles: transpose_tile, pack_tile
//
// Raw LLK for the transposes: the kernel library has no tile transpose (no eltwise chain element, no
// convenience op; its transposes are internal to reduce / matmul),
// and the untilize helper reads tiles from a ring, so it would need the transposed tiles packed to a second
// ring and unpacked again. pack_untilize_dest untilizes them straight out of DEST.
//
// One entry per pack_untilize_dest: on Quasar llk_pack_untilize addresses the ring from its write cursor
// without the STRIDED ring's per-NEO stride (llk_pack_untilize_api.h), so a multi-tile pack would land in
// other NEOs' entries; reserving, packing and pushing one entry at a time keeps every tile at the cursor.
//
// bfloat16 through SrcA and a 16-bit DEST (datacopy, no arithmetic) is bit-exact: every element arrives unchanged.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "permute_common.hpp"
#if PERMUTE_REGIME == PERMUTE_ROW_TRANSPOSE
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#endif

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);  // this cluster's units
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t block = get_arg(args::transpose_block_tiles);

    DataflowBuffer in(dfb::compute_in);
    DataflowBuffer out(dfb::compute_out);

#if PERMUTE_REGIME == PERMUTE_ROW_TRANSPOSE
    constexpr uint32_t swt = get_arg(args::stripe_width_tiles);
    constexpr bool tile_out = get_arg(args::bank_runs);                   // TILE-format pack, else pack-untilize
    constexpr uint32_t ring_per_neo = get_arg(args::out_ring_per_neo);  // this NEO's entries of compute_out
    uint32_t pos = 0;                                                     // this NEO's write slot, mod ring_per_neo
    DataflowBuffer stripe_tiles(dfb::stripe_tiles);
    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster

    compute_kernel_hw_startup(dfb::compute_in, dfb::stripe_tiles);
    for (uint32_t round = 0; round < rounds; ++round) {
        // tilize_stripe: one stripe entry in, swt tiles out (the helper re-aims the packer at stripe_tiles).
        compute_kernel_lib::tilize<swt, dfb::compute_in, dfb::stripe_tiles>(in, stripe_tiles, 1, 1);

        // transpose_stripe
        transpose_init(dfb::stripe_tiles);
        if constexpr (tile_out) {
            pack_init(dfb::compute_out);  // the tilize helper left the packer aimed at stripe_tiles
        } else {
            pack_untilize_dest_init<1>(dfb::compute_out);
        }
        for (uint32_t t0 = 0; t0 < swt; t0 += block) {
            const uint32_t n = swt - t0 < block ? swt - t0 : block;
            stripe_tiles.wait_front(n);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                transpose_tile(dfb::stripe_tiles, i, i);
            }
            tile_regs_commit();
            stripe_tiles.pop_front(n);

            tile_regs_wait();
            if constexpr (tile_out) {
                for (uint32_t i = 0; i < n;) {
                    const uint32_t room = ring_per_neo - pos;
                    const uint32_t m = n - i < room ? n - i : room;
                    out.reserve_back(m);
                    for (uint32_t k = 0; k < m; ++k) {
                        pack_tile<true>(i + k, dfb::compute_out, k);
                    }
                    out.push_back(m);
                    pos = pos + m == ring_per_neo ? 0 : pos + m;
                    i += m;
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    out.reserve_back(1);
                    pack_untilize_dest<1>(dfb::compute_out, 1, 0, i);
                    out.push_back(1);
                }
            }
            tile_regs_release();
        }
        if constexpr (!tile_out) {
            pack_untilize_uninit(dfb::compute_out);
        }
    }

#else  // TileTranspose, TileSlabTranspose: tiles dealt round-robin, NEO t takes this cluster's tiles t, t+C, ...
    const uint32_t t = get_my_thread_id();
    const uint32_t my_tiles = num_units / C + (t < num_units % C ? 1u : 0u);

    compute_kernel_hw_startup(dfb::compute_in, dfb::compute_out);
    transpose_init(dfb::compute_in);
    pack_init(dfb::compute_out);
    // Blocks start at multiples of `block` and the ring holds whole blocks per NEO, so no block straddles
    // the ring's end; only the last block may be short.
    for (uint32_t b0 = 0; b0 < my_tiles; b0 += block) {
        const uint32_t n = my_tiles - b0 < block ? my_tiles - b0 : block;
        in.wait_front(n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            transpose_tile(dfb::compute_in, i, i);
        }
        tile_regs_commit();
        in.pop_front(n);

        out.reserve_back(n);
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, dfb::compute_out, i);
        }
        tile_regs_release();
        out.push_back(n);
    }
#endif
}
