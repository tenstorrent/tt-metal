// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK pack: same names and signatures as Blackhole's experimental/2_0/llk_pack_tile.h. Pack0, fixed
// buffer-descriptor id.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"

/**
 * @brief Init for packing: Pack0 descriptor at `l1_base`, packer input format, ReLU (zero) or none, L1 accumulation
 * off, MOP for `num_tiles` tiles.
 * @tparam relu_zero: true = packer ReLU (max(x, 0)), false = none.
 * @param l1_base: Buffer-descriptor base (16B units); tile indices of @ref llk_pack are relative to it.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    PackMode pack_mode = PackMode::Default,
    bool zero_output = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false,
    bool relu_zero = false>
__attribute__((noinline)) void llk_pack_init(const std::uint32_t num_tiles = 1, const std::uint32_t l1_base = 0) {
    static_assert(
        pack_mode == PackMode::Default && !zero_output && !skip_addrmod_config && !skip_packer_strides,
        "Quasar 2.0 llk_pack_init: default pack mode only.");
    static_assert(
        ckernel::experimental::llk_pack_format<DESC.format, is_fp32_dest_acc_en>(),
        "pack (Quasar): unsupported output format (Float16_b, or Float32 at a 32-bit Dest).");
    ckernel::experimental::llk_detail::pack_mode_reset();
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        DESC.shape, l1_base, static_cast<std::uint32_t>(DESC.format));
    constexpr std::uint8_t bfd = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(
        ckernel::experimental::llk_detail::pack_src_format<DESC, is_fp32_dest_acc_en>(),
        relu_zero ? ckernel::ReluConfig::zero() : ckernel::ReluConfig::none());
    _llk_pack_init_(bfd, DESC.shape, num_tiles);  // _llk_pack_hw_configure_ turned L1 accumulation off
    ckernel::experimental::llk_detail::tdma_guard_set_base<ckernel::experimental::llk_detail::PACK0>(l1_base);
}

/** @brief Tilize pack init (Blackhole's two-descriptor form): Quasar packs a tilize like any tile (IN_DESC, pack_mode
 * unused). */
template <
    ckernel::experimental::LLKMemDescriptor OUT_DESC,
    ckernel::experimental::LLKMemDescriptor IN_DESC,
    bool is_fp32_dest_acc_en = false,
    PackMode pack_mode = PackMode::Tilize,
    bool zero_output = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false>
inline void llk_pack_init(const std::uint32_t num_tiles = 1, const std::uint32_t l1_base = 0) {
    static_assert(
        !zero_output && !skip_addrmod_config && !skip_packer_strides, "Quasar 2.0 llk_pack_init: default pack only.");
    llk_pack_init<OUT_DESC, is_fp32_dest_acc_en>(num_tiles, l1_base);
}

/** @brief Quasar inits fix all state they use, so a tilize leaves nothing to undo on the packer. */
template <ckernel::experimental::LLKMemDescriptor OUT_DESC, bool is_fp32_dest_acc_en = false>
inline void llk_pack_tilize_uninit() {}

/** @brief Pack Dest tile `tile_index` to L1 tile `l1_tile` (relative to the init's base). */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    bool out_of_order_output = false,
    PackMode pack_mode = PackMode::Default>
inline void llk_pack(const std::uint32_t tile_index, const std::uint32_t l1_tile) {
    LLK_ASSERT(
        (tile_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "pack: Dest tile exceeds the Dest section");
    ckernel::experimental::llk_detail::tdma_guard_note<ckernel::experimental::llk_detail::PACK0>();
    _llk_pack_(tile_index, l1_tile, DESC.shape);
}

/**
 * @brief No-op pack: one PACR_STRIDE with every row masked and stores off, so nothing is written to L1 and the Dest
 * valid bits stay. It is the packer TDMA op Quasar needs between a reserve_back and a push_back on a buffer that is
 * not packed (TEN-4746). It reads Pack0's buffer descriptor, so a pack init must have run on this thread
 * (compute_kernel_hw_startup's is enough). Zeroes Pack0's tile / face / row counters, as the pack inits do.
 * `bd_base` is the buffer's ring base (debug guard only).
 */
inline void llk_pack_nop(const std::uint32_t bd_base) {
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 1);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0xF);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TT_PACR_STRIDE(0, 0, 0, 0, 0, ckernel::trisc::BFD_ID_PACK0, 0 /*Packer0*/, 0 /*ClrDatValid*/);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0);
    ckernel::experimental::llk_detail::tdma_guard_note_base(bd_base);
}
