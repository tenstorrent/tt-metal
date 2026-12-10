// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold compute, regime ChannelsLastSlots: one NEO of C. A channels-last input from DRAM
// whose pages (C <= 32 elements) each sit in a 64-B DRAM slot, read by bank runs: a region of slot rows lands with
// one input position per 32-element row, its C channels in columns 0..C-1 and garbage after them.
//
// Per unit (image n, i-block of I_u output row-groups), per region (padded row y_local < Y, stride column a; a
// cb_slots entry holds k rows x sw regions, region rho at slot row rho * F * 32):
//   slots_to_channel_rows   tilize the region read as rows of V * 32 elements (V = the DRAM bank count = sw): chunk
//                           q of 32 * V slot rows gives V tiles, tile e holding the positions j = q * 32V + V * jh + e
//                           (jh = tile row): [jh x c]. Transpose each and pack-untilize them side by side into one
//                           cb_st entry at tile column e * Wq + q: row c of the entry is channel c of every position
//                           of the region, parity-major ([c x F * 32]); rows >= C are garbage.
//   (the writer copies rows 0..C-1 of the entry, C * F * 64 B in one local transfer, into the B entry at row
//    f = (y_local * sw + a) * Cp + c_front: the narrow channel dimension of a slot cannot be packed at a sub-tile
//    row offset, a local copy of whole rows can)
//   gather_output_rows      the B entry (I_u * C' rows f of F * 32 positions) tilized 32 rows at a time with block
//                           width F (block kb gives F tiles [f x position]), transposed to [position x f]: output
//                           row-group i_local = kb / m (m = C' / 32), its m tiles kk side by side per position tile t
//                           in one cb_out entry: 32 result rows of C' elements, all of one parity e, so one DRAM bank.
//
// Raw LLK for the transposes, the pack-untilizes into a wider block and the indexed tilizes (as TripleTranspose,
// fold_compute.cpp): the library has no tile transpose, its untilize helper would pack
// the transposed tiles to a ring and unpack them again, and its tilize helper always reads the front entry at
// index 0 and pops it per block, where these tilizes read chunk q (stage S) or block kb (stage C) of a held entry.
//
// bfloat16 through SrcA and a 16-bit DEST (datacopies, no arithmetic) is bit-exact.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"

namespace {
constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);  // this cluster's units
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t V = get_arg(args::deinterleave);         // positions per tilize row: the bank count
    constexpr uint32_t Wq = get_arg(args::chunks);              // chunks of 32 * V positions per region
    constexpr uint32_t F = get_arg(args::region_tiles);         // V * Wq tiles per region
    constexpr uint32_t regions = get_arg(args::unit_regions);   // Y * sw regions per unit
    constexpr uint32_t kblocks = get_arg(args::unit_f_blocks);  // I_u * m blocks of 32 rows f per unit
    constexpr uint32_t m = get_arg(args::out_row_tiles);        // C' / 32
    constexpr uint32_t block = get_arg(args::dest_block_tiles);
    constexpr uint32_t per_entry = get_arg(args::rows_per_entry) * get_arg(args::stride_w);  // regions a slot entry
    static_assert(regions % per_entry == 0, "a unit is whole slot entries");
    static_assert(F == V * Wq, "a region is Wq chunks of V tiles");
    static_assert(kblocks % m == 0, "a unit is whole output row-groups");

    DataflowBuffer slots(dfb::slots);
    DataflowBuffer s_tiles(dfb::s_tiles);
    DataflowBuffer st_rows(dfb::st_rows);
    DataflowBuffer b_rows(dfb::b_rows);
    DataflowBuffer c_tiles(dfb::c_tiles);
    DataflowBuffer out(dfb::out);

    compute_kernel_hw_startup(dfb::slots, dfb::s_tiles);

    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t r = 0; r < regions; ++r) {
            // slots_to_channel_rows: tilize the region's chunks (block width V) ...
            const uint32_t rho = r % per_entry;  // the region's place in its slot entry
            tilize_init(dfb::slots, V, dfb::s_tiles);
            if (rho == 0) {
                slots.wait_front(1);
            }
            s_tiles.reserve_back(F);
            for (uint32_t q = 0; q < Wq; ++q) {
                tilize_block(dfb::slots, V, dfb::s_tiles, (rho * Wq + q) * V, q * V);
            }
            s_tiles.push_back(F);
            if (rho == per_entry - 1) {
                slots.pop_front(1);
            }
            tilize_uninit(dfb::slots, dfb::s_tiles);

            // ... transpose each tile and pack-untilize it at tile column e * Wq + q of one cb_st entry.
            transpose_init(dfb::s_tiles);
            pack_untilize_dest_init<1, F>(dfb::st_rows);
            s_tiles.wait_front(F);
            st_rows.reserve_back(1);
            for (uint32_t t0 = 0; t0 < F; t0 += block) {
                const uint32_t n = min_u32(block, F - t0);
                tile_regs_acquire();
                for (uint32_t d = 0; d < n; ++d) {
                    transpose_tile(dfb::s_tiles, t0 + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < n; ++d) {
                    const uint32_t t = t0 + d;  // tile e of chunk q
                    const uint32_t q = t / V, e = t % V;
                    pack_untilize_dest<1, F>(dfb::st_rows, 1, e * Wq + q, d);
                }
                tile_regs_release();
            }
            st_rows.push_back(1);
            s_tiles.pop_front(F);
            pack_untilize_uninit(dfb::st_rows);
        }

        // gather_output_rows: the B entry, m blocks (one output row-group) at a time.
        b_rows.wait_front(1);
        for (uint32_t k0 = 0; k0 < kblocks; k0 += m) {
            tilize_init(dfb::b_rows, F, dfb::c_tiles);
            c_tiles.reserve_back(m * F);
            for (uint32_t kk = 0; kk < m; ++kk) {
                tilize_block(dfb::b_rows, F, dfb::c_tiles, (k0 + kk) * F, kk * F);
            }
            c_tiles.push_back(m * F);
            tilize_uninit(dfb::b_rows, dfb::c_tiles);

            transpose_init(dfb::c_tiles);
            pack_untilize_dest_init<1, m>(dfb::out);
            c_tiles.wait_front(m * F);
            for (uint32_t t = 0; t < F; ++t) {
                out.reserve_back(1);
                for (uint32_t kk0 = 0; kk0 < m; kk0 += block) {
                    const uint32_t n = min_u32(block, m - kk0);
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < n; ++d) {
                        transpose_tile(dfb::c_tiles, (kk0 + d) * F + t, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < n; ++d) {
                        pack_untilize_dest<1, m>(dfb::out, 1, kk0 + d, d);
                    }
                    tile_regs_release();
                }
                out.push_back(1);
            }
            c_tiles.pop_front(m * F);
            pack_untilize_uninit(dfb::out);
        }
        b_rows.pop_front(1);
    }
}
