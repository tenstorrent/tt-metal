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
    static_assert(
        ckernel::experimental::llk_dest_mode_supported<is_fp32_dest_acc_en>(),
        "pack (Quasar): Dest mode is kernel-wide, is_fp32_dest_acc_en must be DST_ACCUM_MODE");
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        DESC.shape, l1_base, static_cast<std::uint32_t>(DESC.format));
    constexpr std::uint8_t bfd = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(
        ckernel::experimental::llk_detail::pack_src_format<DESC, is_fp32_dest_acc_en>(),
        relu_zero ? ckernel::ReluConfig::zero() : ckernel::ReluConfig::none());
    _llk_pack_init_(bfd, DESC.shape, num_tiles);  // _llk_pack_hw_configure_ turned L1 accumulation off
    ckernel::experimental::llk_detail::tdma_guard_set_base<ckernel::experimental::llk_detail::PACK0>(l1_base);
}

/** @brief Pack Dest tile `tile_index` to L1 tile `l1_tile` (relative to the init's base). */
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    bool out_of_order_output = false,
    PackMode pack_mode = PackMode::Default>
inline void llk_pack(const std::uint32_t tile_index, const std::uint32_t l1_tile) {
    static_assert(
        ckernel::experimental::llk_dest_mode_supported<is_fp32_dest_acc_en>(),
        "pack (Quasar): Dest mode is kernel-wide, is_fp32_dest_acc_en must be DST_ACCUM_MODE");
    LLK_ASSERT(
        (tile_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "pack: Dest tile exceeds the Dest section");
    ckernel::experimental::llk_detail::tdma_guard_note<ckernel::experimental::llk_detail::PACK0>();
    _llk_pack_(tile_index, l1_tile, DESC.shape);
}
