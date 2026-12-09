// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy compute, regime `tile_transpose` — block operation `transpose_tile_block`.
//
// The tile_transpose regime is the pre-transpose view's regime (tile_copy, tile_copy_repeat or row_gather) with this
// stage between its reader and its writer:
//   reader  -> cb_src_tiles   pre-transpose tiles: valid data + zeroed padding in PRE-transpose coordinates (zero is a
//                             fixed point of the permutation, so the fill commutes with the transpose)
//   compute -> cb_tile_block  each tile transposed 32x32 (B[w, h] = A[h, w]), whole tiles in L1, never through DRAM
//   writer                    each finished tile to its transposed output page (dst-page walk)
//
// Bit-exact: the host declares both CBs in an integer data format of the element width (bfloat16 -> UInt16), so the
// unpacker, DEST and the packer move bit patterns, never floats (the float path turns NaN into +-inf, -0.0 into +0.0
// and flushes subnormals: measured). 4-byte elements (Refinement 7) take transpose_tile's 32-bit unpack-to-DEST path
// (the host's per-dtype derivation, `_transpose_compute_format`).
//
// Raw LLK (transpose_init / transpose_tile / tile_regs_* / pack_tile), no kernel_lib helper: the compute helpers have
// no transpose element (eltwise_chain's CopyTile is a plain A2D copy, with no face / within-face transpose flag), so
// this file is the missing block operation, kept to one init per kernel and one CB handshake per block per side. The
// DEST window per acquire is compute_kernel_lib::DEST_AUTO_LIMIT tiles (dest_helpers.hpp: sync mode x accumulation
// width).
//
// Per block of block_tiles slots (the reader's block; a ragged last block transposes only its block_extent tiles), in
// sub-blocks of push_tiles slots (host knob STREAM_PUSH_TILES; = block_tiles: one sub-block):
//   cb_reserve_back(cb_tile_block, block_tiles)
//   per sub-block: cb_wait_front(cb_src_tiles, end of the sub-block) (cumulative: the reader pushes sub-blocks as their
//     reads land); per DEST window: acquire, transpose_tile x n, commit; wait, pack_tile x n (slot index relative to
//     the sub-block: the write pointer moves on each push), release; cb_push_back(cb_tile_block, push_tiles)
//   cb_wait_front(cb_src_tiles, block_tiles); cb_pop_front(cb_src_tiles, block_tiles)
// Push / pop counts are nominal (CB ring-wrap invariant), matching the reader's pushes and the writer's waits.
//
// No per-core runtime args: this core's slot count comes from its logical core index and the common
// [work_split::SPLIT_ARGS, repeat extent] (work_split_common.hpp), the same split the reader and writer follow.
// Compile-time args: [cb_src_tiles, cb_tile_block, block_tiles, push_tiles, cb_sync (0xFF: none)].

#include <stdint.h>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/transpose.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "work_split_common.hpp"
#include "aten_strided_copy_args.hpp"

void kernel_main() {
    namespace ct = aten_strided_copy::transpose_compute_ct;
    constexpr uint32_t cb_src_tiles = get_compile_time_arg_val(ct::CB_IN);       // reader -> compute: pre-transpose
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_OUT);     // compute -> writer: output tiles
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);  // slots per CB handshake
    constexpr uint32_t push_tiles = get_compile_time_arg_val(ct::PUSH_TILES);    // slots per sub-block
    // the transposed-window path (Perf 2) with its writer split: the writer assembles half of each pre-transpose tile
    // and pushes one page of cb_sync after its read barrier; cb::NO_CB = no such writer half
    constexpr uint32_t cb_sync = get_compile_time_arg_val(ct::CB_SYNC);
    constexpr bool sync = cb_sync != aten_strided_copy::cb::NO_CB;
    static_assert(push_tiles >= 1 && block_tiles % push_tiles == 0);
    static_assert(!sync || push_tiles == block_tiles, "the writer half is signalled once per block");
    constexpr uint32_t dest_tiles = compute_kernel_lib::DEST_AUTO_LIMIT;

    // ---- this core's slots: output tiles, or distinct source tiles with a repeat walk (one slot per repeat group
    // touched, as the reader assembles them) ----
    namespace common_rt = aten_strided_copy::transpose_compute_common;  // common runtime-arg slots
    const tt_l1_ptr uint32_t* split =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(common_rt::SPLIT));
    const work_split::CoreShare share = work_split::core_share(split);
    const uint32_t repeat_extent = split[common_rt::REPEAT_EXTENT - common_rt::SPLIT];
    uint32_t num_slots = share.count;
    if (repeat_extent > 1 && share.count != 0) {
        num_slots = (share.first + share.count - 1) / repeat_extent - share.first / repeat_extent + 1;
    }

    compute_kernel_hw_startup(cb_src_tiles, cb_tile_block);
    transpose_init(cb_src_tiles);  // once per kernel: the format is constant

    const uint32_t num_blocks = (num_slots + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = (block_idx == num_blocks - 1) ? num_slots - block_idx * block_tiles : block_tiles;

        // ===== transpose_tile_block =====
        {
            MaybeDeviceZoneScope("cp_reserve");           // pack: the writer has not freed the output slots
            cb_reserve_back(cb_tile_block, block_tiles);  // nominal count
        }
        {
            MaybeDeviceZoneScope("cp_first_wait");  // unpack: starved on the reader's first (sub-)block
            cb_wait_front(cb_src_tiles, push_tiles);
            if constexpr (sync) {
                cb_wait_front(cb_sync, 1);  // the writer's half of the block has landed too
            }
        }
        MaybeDeviceZoneScope("cp_transpose");  // the block's transposes + packs (later sub-block waits included)
        for (uint32_t s0 = 0; s0 < block_tiles; s0 += push_tiles) {
            cb_wait_front(cb_src_tiles, s0 + push_tiles);  // nominal, cumulative
            const uint32_t s_end = block_extent < s0 + push_tiles ? block_extent : s0 + push_tiles;
            for (uint32_t t0 = s0; t0 < s_end; t0 += dest_tiles) {
                const uint32_t n = (s_end - t0) < dest_tiles ? (s_end - t0) : dest_tiles;
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    transpose_tile(cb_src_tiles, t0 + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile<true>(i, cb_tile_block, t0 - s0 + i);
                }
                tile_regs_release();
            }
            cb_push_back(cb_tile_block, push_tiles);
        }
        cb_pop_front(cb_src_tiles, block_tiles);
        if constexpr (sync) {
            cb_pop_front(cb_sync, 1);
        }
    }
}
