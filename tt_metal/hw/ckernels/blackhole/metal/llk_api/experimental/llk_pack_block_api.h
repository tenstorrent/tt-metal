// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "llk_io.h"
#include "llk_outputs.h"
#include "experimental/llk_pack_block.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK PACK BLOCK CONTIGUOUS API
 *
 * Packs multiple tiles from sparse DEST (Tile32x32 slot convention)
 * to dense L1 (contiguous output) in a single call.
 *
 * Usage:
 *   1. llk_pack_init (or equivalent) — sets addr_mods, strides
 *   2. llk_pack_block_contiguous_mop_config — programs REPLAY + MOP
 *      (only when tile dims change, NOT when num_tiles changes)
 *   3. llk_pack_block_contiguous — packs num_tiles tiles in one call
 *      (num_tiles can vary per call with no reconfig needed)
 *************************************************************************/

// Program the REPLAY buffer and MOP for block-contiguous packing.
// Call once (or when tile dimensions change). Does NOT need to be
// called again when only num_tiles changes between pack calls.
// Always inlined, as is llk_pack_block_contiguous: the BFP check then folds for a constant output, and
// the REPLAY recording stays in the caller, where the SFPI compiler's replay optimization sees it. An
// out-of-line copy hides it, and the compiler's own recordings can overwrite it (#58433).
template <bool zero_output = false>
__attribute__((always_inline)) inline void llk_pack_block_contiguous_mop_config(const std::uint32_t output) {
    SAN_HOOK(unsupported());
    const std::uint32_t output_id = get_output_id(output);
    // BFP output closes every tile with Last=1 and advances the L1 destination
    // in the MOP, so the MOP differs from the other formats;
    // llk_pack_block_contiguous selects its path with the same format check.
    if (IS_BFP_FORMAT(get_output_dst_format(output_id))) {
      _llk_pack_block_contiguous_mop_config_<zero_output,
                                             true /* bfp_output */>(
          get_output_face_r_dim(output_id), get_output_num_faces(output_id));
    } else {
      _llk_pack_block_contiguous_mop_config_<zero_output,
                                             false /* bfp_output */>(
          get_output_face_r_dim(output_id), get_output_num_faces(output_id));
    }
}

// Pack num_tiles tiles from sparse DEST to dense L1 in a single call.
// tile_index: starting DEST tile slot (typically 0).
// output: CB identifier.
// num_tiles: number of tiles to pack; the destination tile range must fit within DEST capacity.
template <bool is_fp32_dest_acc_en>
__attribute__((always_inline)) inline void llk_pack_block_contiguous(
    std::uint32_t tile_index, std::uint32_t output, std::uint32_t num_tiles) {
    SAN_HOOK(unsupported());
    LLK_ASSERT(
        (num_tiles >= 1 && ((tile_index + num_tiles - 1) < get_pack_dest_max_tiles<DST_SYNC_MODE>())),
        "num_tiles must be at least 1, and the destination tile range must fit within the packer capacity "
        "for the configured W-stride.");

    std::uint8_t output_id = get_output_id(output);
    std::uint32_t pack_tile_addr =
        get_local_cb_interface(output_id).fifo_wr_ptr + get_local_cb_interface(output_id).fifo_wr_tile_ptr - 1;
    const std::uint32_t page_size =
        get_local_cb_interface(output_id).fifo_page_size;

    // Advance the CB write pointer by num_tiles pages (so subsequent
    // pack calls or cb_push_back see the correct position).
    get_local_cb_interface(output_id).fifo_wr_tile_ptr += page_size * num_tiles;

    // pack_dst_format is a compile-time table, so this branch folds away for a
    // constant output CB.
    if (IS_BFP_FORMAT(get_output_dst_format(output_id))) {
      _llk_pack_block_contiguous_<DST_SYNC_MODE, is_fp32_dest_acc_en,
                                  true /* bfp_output */>(
          tile_index, pack_tile_addr, num_tiles, page_size);
    } else {
      _llk_pack_block_contiguous_<DST_SYNC_MODE, is_fp32_dest_acc_en,
                                  false /* bfp_output */>(
          tile_index, pack_tile_addr, num_tiles, page_size);
    }
}
