// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK reduce: same names and signatures as Blackhole's experimental/2_0/llk_reduce.h. Data -> Unp0 and
// scaler -> Unp1 (fixed buffer-descriptor ids; row SUM/AVG swaps the Src registers they land in). The FPU reduce has
// no MIN.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"

#ifdef TRISC_UNPACK
#include "llk_unpack_AB_reduce_api.h"
#include "llk_unpack_reduce_col_tilizeA_strided.h"

/**
 * @brief Init for the reduce unpack: Unp0 (data) / Unp1 (scaler) descriptors at the bases, Src formats, MOP.
 * Data and scaler: any FPU operand format (llk_fpu_operand_format: Float16_b, Float32, MX), each its own.
 */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type,
    ReduceDim dim>
__attribute__((noinline)) void llk_unpack_AB_reduce_init(
    const std::uint32_t l1_base_data = 0, const std::uint32_t l1_base_scaler = 0) {
    static_assert(
        ckernel::experimental::llk_fpu_operand_format<DATA_DESC.format, DST_ACCUM_MODE>() &&
            ckernel::experimental::llk_fpu_operand_format<SCALER_DESC.format, DST_ACCUM_MODE>(),
        "reduce (Quasar 2.0): unsupported data or scaler format; see llk_fpu_operand_format in "
        "experimental/2_0/llk_formats.h.");
    namespace qd = ckernel::experimental::llk_detail;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        DATA_DESC.shape, l1_base_data, static_cast<std::uint32_t>(DATA_DESC.format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        SCALER_DESC.shape, l1_base_scaler, static_cast<std::uint32_t>(SCALER_DESC.format));
    constexpr bool swap = reduce_swaps_operands<type, dim>();
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
        qd::src_format(swap ? SCALER_DESC.format : DATA_DESC.format, DST_ACCUM_MODE),
        qd::src_format(swap ? DATA_DESC.format : SCALER_DESC.format, DST_ACCUM_MODE));
    _llk_unpack_reduce_init_<type, dim>(ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::BFD_ID_UNP1, DATA_DESC.shape);
    qd::tdma_guard_set_base<qd::UNP0>(l1_base_data);
    qd::tdma_guard_set_base<qd::UNP1>(l1_base_scaler);
}

/** @brief Unpack data tile `address_data` and scaler tile `address_scaler` (indices relative to the init's bases). */
template <ckernel::experimental::LLKMemDescriptor DATA_DESC, PoolType type, ReduceDim dim>
inline void llk_unpack_AB_reduce(const std::uint32_t address_data, const std::uint32_t address_scaler) {
    namespace qd = ckernel::experimental::llk_detail;
    qd::tdma_guard_note<qd::UNP0>();
    qd::tdma_guard_note<qd::UNP1>();
    _llk_unpack_reduce_<type, dim>(address_data, address_scaler, DATA_DESC.shape);
}

/**
 * @brief Init for the column reduce with tilize-on-unpack of the data: Unp0 (row-major data, strided descriptor) /
 * Unp1 (scaler) descriptors at the bases, Src formats, and the tilize MOP for rows `ct_dim` tiles wide. Float16_b
 * data and scaler, 32x32 data tiles. The unpacker fills nothing: rows past the data must hold the pool identity.
 */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type>
__attribute__((noinline)) void llk_unpack_reduce_tilize_init(
    const std::uint32_t ct_dim, const std::uint32_t l1_base_data = 0, const std::uint32_t l1_base_scaler = 0) {
    static_assert(
        DATA_DESC.format == DataFormat::Float16_b && SCALER_DESC.format == DataFormat::Float16_b,
        "reduce_tilize (Quasar 2.0): Float16_b data and scaler only.");
    static_assert(ckernel::experimental::is_32x32(DATA_DESC.shape), "reduce_tilize (Quasar 2.0): 32x32 data tiles.");
    namespace qd = ckernel::experimental::llk_detail;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::L1AccessMode::Strided>(
        DATA_DESC.shape, l1_base_data, static_cast<std::uint32_t>(DATA_DESC.format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        SCALER_DESC.shape, l1_base_scaler, static_cast<std::uint32_t>(SCALER_DESC.format));
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
        qd::src_format(DATA_DESC.format, DST_ACCUM_MODE), qd::src_format(SCALER_DESC.format, DST_ACCUM_MODE));
    _llk_unpack_reduce_col_tilizeA_strided_init_<type>(
        ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::BFD_ID_UNP1, ct_dim, DATA_DESC.shape);
    qd::tdma_guard_set_base<qd::UNP0>(l1_base_data);
    qd::tdma_guard_set_base<qd::UNP1>(l1_base_scaler);
}

/**
 * @brief Tilize column tile `tile_index` of the row-major data block whose first tile is `base_tile` (relative to the
 * init's base) into SrcA, and unpack scaler tile `address_scaler` into SrcB.
 */
template <ckernel::experimental::LLKMemDescriptor DATA_DESC>
inline void llk_unpack_reduce_tilize(
    const std::uint32_t base_tile, const std::uint32_t tile_index, const std::uint32_t address_scaler) {
    namespace qd = ckernel::experimental::llk_detail;
    // The strided index counts L1 rows one tile wide (32 datums); a tile holds tile_rows of them.
    constexpr std::uint32_t tile_rows = DATA_DESC.shape.num_faces_r_dim * DATA_DESC.shape.face_r_dim;
    qd::tdma_guard_note<qd::UNP0>();
    qd::tdma_guard_note<qd::UNP1>();
    _llk_unpack_reduce_col_tilizeA_strided_(DATA_DESC.shape, base_tile * tile_rows + tile_index, address_scaler);
}
#endif

#ifdef TRISC_MATH
#include "llk_math_reduce_api.h"

/**
 * @brief Init for the reduce math (ALU formats + MOP); a reduce that moves Dest to Src uses the Dest-side formats.
 * @tparam dense_tiles: place the result in Dest as the tiny output tile instead of a full tile (as legacy).
 */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type,
    ReduceDim dim,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    bool dense_tiles = false>
inline void llk_math_reduce_init() {
    namespace qd = ckernel::experimental::llk_detail;
    constexpr bool swap = reduce_swaps_operands<type, dim>();
    constexpr DataFormat srca = qd::src_format(swap ? SCALER_DESC.format : DATA_DESC.format, is_fp32_dest_acc_en);
    constexpr DataFormat srcb = qd::src_format(swap ? DATA_DESC.format : SCALER_DESC.format, is_fp32_dest_acc_en);
    if constexpr (reduce_moves_dest_to_src<type, dim>()) {
        qd::math_alu_formats<is_fp32_dest_acc_en>(
            ckernel::math::dest_src_format<is_fp32_dest_acc_en>(srca),
            ckernel::math::dest_src_format<is_fp32_dest_acc_en>(srcb));
    } else {
        qd::math_alu_formats<is_fp32_dest_acc_en>(srca, srcb);
    }
    _llk_math_reduce_init_<type, dim, is_fp32_dest_acc_en, math_fidelity, dense_tiles>(srca, srcb, DATA_DESC.shape);
}

/** @brief Reduce the unpacked tile into Dest tile `dst_index`. */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    PoolType type,
    ReduceDim dim,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity>
inline void llk_math_reduce(const std::uint32_t dst_index) {
    llk_math_reduce<type, dim>(dst_index, DATA_DESC.shape);
}
#endif

#ifdef TRISC_PACK
#include "experimental/2_0/llk_pack_tile.h"
#include "llk_pack_reduce_api.h"

/**
 * @brief Reduce pack setup: the one-tile pack to the output at `l1_base_out` (as llk_pack_init), then the packer edge
 * mask for `dim`. The next pack init clears the mask (PackerMode::Reduce).
 */
template <ckernel::experimental::LLKMemDescriptor OUT_DESC, ReduceDim dim>
__attribute__((noinline)) void llk_pack_reduce_mask_config(const std::uint32_t l1_base_out = 0) {
    static_assert(
        ckernel::experimental::llk_pack_format<OUT_DESC.format, DST_ACCUM_MODE>(),
        "reduce (Quasar 2.0): output Float16_b, MX, or Float32 at a 32-bit Dest.");
    namespace qd = ckernel::experimental::llk_detail;
    qd::packer_mode = qd::PackerMode::Default;  // the mask config below rewrites every field a clear would write
    llk_pack_init<OUT_DESC, DST_ACCUM_MODE>(1 /*num_tiles*/, l1_base_out);
    _llk_pack_reduce_mask_config_<dim>(OUT_DESC.shape);
    qd::packer_mode = qd::PackerMode::Reduce;
}

/** @brief Reduce pack teardown: restores the pass-through packer edge mask (PackerMode::Default). */
inline void llk_pack_reduce_uninit() { ckernel::experimental::llk_detail::pack_mode_reset(); }
#endif
