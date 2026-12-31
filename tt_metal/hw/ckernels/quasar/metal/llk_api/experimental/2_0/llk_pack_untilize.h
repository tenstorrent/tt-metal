// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK pack untilize: same names and signatures as Blackhole's experimental/2_0/llk_pack_untilize.h.
// Dest -> row-major L1 (Pack0, fixed buffer-descriptor id).

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_pack_untilize_api.h"

/**
 * @brief Init for untilizing `block_ct_dim`-tile blocks of a `full_ct_dim`-tile-wide row: Pack0 descriptor at
 * `l1_base`, packer formats (L1 accumulation off), ReLU, MOP. No narrow_row / dense / partial rows.
 * Output tiles other than 32x32 (one face row) use the strided pack, with the descriptor in strided mode; Dest holds
 * tiles of the same shape.
 * Output format: Float16_b, an MX format, or Float32 at a 32-bit Dest.
 * @note Use a non-MX output format for tiles other than 32x32: the strided pack cannot write MX (compile-time
 * checked).
 * @note An output tile of one face (one face row, one face column) needs a 16-row face (compile-time checked).
 * @tparam relu_config: packer ReLU as ReluConfig::from_packed takes it (0 = none).
 */
template <
    ckernel::experimental::LLKMemDescriptor OUT_DESC,
    bool is_fp32_dest_acc_en = false,
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool narrow_row = false,
    std::uint32_t row_num_datums = TILE_C_DIM,
    bool dense = false,
    std::uint32_t relu_config = 0>
__attribute__((noinline)) void llk_pack_untilize_init(const std::uint32_t l1_base = 0) {
    static_assert(
        !narrow_row && !dense && row_num_datums == TILE_C_DIM,
        "pack_untilize (Quasar 2.0): narrow_row / dense / partial rows are not supported.");
    static_assert(
        ckernel::experimental::llk_pack_format<OUT_DESC.format, is_fp32_dest_acc_en>(),
        "pack_untilize (Quasar 2.0): output Float16_b, MX, or Float32 at a 32-bit Dest.");
    constexpr bool strided = _llk_pack_untilize_is_strided_(OUT_DESC.shape);
    static_assert(
        !strided || !is_mx_format(OUT_DESC.format),
        "pack_untilize (Quasar 2.0): an MX output needs 32x32 output tiles (the strided pack cannot write MX).");
    static_assert(
        ckernel::experimental::is_32x32(OUT_DESC.shape) || OUT_DESC.shape.num_faces_r_dim == 1,
        "pack_untilize (Quasar 2.0): 32x32 output tiles, or tiles of one face row.");
    static_assert(
        OUT_DESC.shape.total_num_faces() > 1 || OUT_DESC.shape.face_r_dim == FACE_R_DIM,
        "pack_untilize (Quasar 2.0): an output tile of one face needs a 16-row face.");
    static_assert(
        ckernel::experimental::llk_block_fits_dest<is_fp32_dest_acc_en, block_ct_dim>(),
        "pack_untilize: block_ct_dim exceeds the Dest section.");
    namespace qd = ckernel::experimental::llk_detail;
    qd::pack_mode_reset();
    ckernel::trisc::program_bfd<
        ckernel::trisc::BFD_ID_PACK0,
        strided ? ckernel::trisc::L1AccessMode::Strided : ckernel::trisc::L1AccessMode::Continuous>(
        OUT_DESC.shape, l1_base, static_cast<std::uint32_t>(OUT_DESC.format));
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(
        qd::pack_src_format<OUT_DESC, is_fp32_dest_acc_en>(), ckernel::ReluConfig::from_packed(relu_config));
    // _llk_pack_hw_configure_ turned L1 accumulation off
    _llk_pack_untilize_init_<full_ct_dim, block_ct_dim>(ckernel::trisc::BFD_ID_PACK0, OUT_DESC.shape, OUT_DESC.format);
    qd::tdma_guard_set_base<qd::PACK0>(l1_base);
}

/**
 * @brief Untilize `block_rt_dim` rows of `block_ct_dim` Dest tiles to L1. `base_ptr` is the output's first L1 tile
 * index relative to the init's base; row r goes to tile row base_ptr + r * full_ct_dim, column block block_c_index,
 * shifted down by `row_offset` row-major rows.
 */
template <
    ckernel::experimental::LLKMemDescriptor OUT_DESC,
    bool is_fp32_dest_acc_en = false,
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool narrow_row = false,
    std::uint32_t row_num_datums = TILE_C_DIM,
    std::uint32_t tile_dst_ct_offset = 0,
    bool dense = false>
inline void llk_pack_untilize(
    std::uint32_t block_rt_dim,
    std::uint32_t base_ptr,
    const std::uint32_t block_c_index = 0,
    const std::uint32_t tile_dst_rt_offset = 0,
    const std::uint32_t row_offset = 0) {
    namespace qd = ckernel::experimental::llk_detail;
    // L1 rows one tile wide (32 datums): a tile holds tile_rows of them; a row-major tile row is full_ct_dim wide.
    constexpr std::uint32_t tile_rows = OUT_DESC.shape.num_faces_r_dim * OUT_DESC.shape.face_r_dim;
    LLK_ASSERT(
        (block_rt_dim * block_ct_dim + tile_dst_rt_offset + tile_dst_ct_offset <=
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "pack_untilize: block exceeds the Dest section");
    qd::tdma_guard_note<qd::PACK0>();
    for (std::uint32_t r = 0; r < block_rt_dim; ++r) {
        _llk_pack_untilize_(
            r * block_ct_dim + tile_dst_rt_offset + tile_dst_ct_offset,
            (base_ptr + r * full_ct_dim) * tile_rows + row_offset * full_ct_dim + block_c_index * block_ct_dim,
            OUT_DESC.shape);
    }
}

/** @brief Quasar inits fix all state they use, so there is nothing to undo. */
template <ckernel::experimental::LLKMemDescriptor OUT_DESC, bool is_fp32_dest_acc_en = false>
inline void llk_pack_untilize_uninit() {}
