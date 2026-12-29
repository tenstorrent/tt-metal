// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK unpack tilize: same names and signatures as Blackhole's experimental/2_0/llk_unpack_tilize.h.
// Row-major L1 -> SrcA (Unp0, fixed buffer-descriptor id).

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_unpack_tilize_api.h"

/**
 * @brief Init for tilizing `ct_dim` tiles per row group: Unp0 descriptor at `l1_base`, SrcA format, MOP.
 * Float16_b input, full 32x32 tiles only.
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
__attribute__((noinline)) void llk_unpack_tilize_init(const std::uint32_t ct_dim, const std::uint32_t l1_base = 0) {
    static_assert(DESC.format == DataFormat::Float16_b, "tilize (Quasar 2.0): input Float16_b only.");
    static_assert(ckernel::experimental::is_32x32(DESC.shape), "tilize (Quasar 2.0): 32x32 tiles only.");
    namespace qd = ckernel::experimental::llk_detail;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        DESC.shape, l1_base, static_cast<std::uint32_t>(DESC.format));
    _llk_unpack_configure_unary_<p_unpacr::UNP_A>(DESC.format);
    _llk_unpack_tilize_init_<p_unpacr::UNP_A, is_fp32_dest_acc_en>(
        ckernel::trisc::BFD_ID_UNP0, ct_dim, ct_dim, DESC.shape);
    qd::tdma_guard_set_base<qd::UNP0>(l1_base);
}

/**
 * @brief Unpack a block of `block` tiles starting at tile `tile_index` into SrcA. `base_address` is the input's first
 * L1 tile index relative to the init's base; tiles group in rows of `block`, and `tile_index` is the first tile of a
 * row group (a multiple of `block`, asserted by tilize_block).
 */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_tilize_block(
    const std::uint32_t base_address, const std::uint32_t tile_index, const std::uint32_t block) {
    namespace qd = ckernel::experimental::llk_detail;
    // L1 rows one tile wide (32 datums): a tile holds tile_rows of them; the block's row group is block * tile_rows.
    constexpr std::uint32_t tile_rows = DESC.shape.num_faces_r_dim * DESC.shape.face_r_dim;
    qd::tdma_guard_note<qd::UNP0>();
    _llk_unpack_tilize_<p_unpacr::UNP_A>((base_address + tile_index) * tile_rows, block, DESC.shape);
}

/** @brief Quasar inits fix all state they use, so there is nothing to undo. */
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_tilize_uninit() {}
