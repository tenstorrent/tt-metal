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

/**
 * @brief Init for the reduce unpack: Unp0 (data) / Unp1 (scaler) descriptors at the bases, Src formats, MOP.
 * Float16_b data and scaler only.
 */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type,
    ReduceDim dim>
__attribute__((noinline)) void llk_unpack_AB_reduce_init(
    const std::uint32_t l1_base_data = 0, const std::uint32_t l1_base_scaler = 0) {
    static_assert(
        DATA_DESC.format == DataFormat::Float16_b && SCALER_DESC.format == DataFormat::Float16_b,
        "reduce (Quasar 2.0): Float16_b data and scaler only.");
    namespace qd = ckernel::experimental::llk_detail;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        DATA_DESC.shape, l1_base_data, static_cast<std::uint32_t>(DATA_DESC.format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        SCALER_DESC.shape, l1_base_scaler, static_cast<std::uint32_t>(SCALER_DESC.format));
    constexpr bool swap = reduce_swaps_operands<type, dim>();
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
        qd::src_format(swap ? SCALER_DESC.format : DATA_DESC.format, DST_ACCUM_MODE),
        qd::src_format(swap ? DATA_DESC.format : SCALER_DESC.format, DST_ACCUM_MODE));
    _llk_unpack_reduce_init_<type, dim>(
        ckernel::trisc::BFD_ID_UNP0,
        ckernel::trisc::BFD_ID_UNP1,
        DATA_DESC.shape,
        ckernel::trisc::NUM_TILES,
        false /*clear_data_src*/,
        SCALER_DESC.format);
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
#endif

#ifdef TRISC_MATH
#include "llk_math_reduce_api.h"

/** @brief Init for the reduce math (ALU formats + MOP); a reduce that moves Dest to Src uses the Dest-side formats. */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    ckernel::experimental::LLKMemDescriptor SCALER_DESC,
    PoolType type,
    ReduceDim dim,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity>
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
    _llk_math_reduce_init_<type, dim, is_fp32_dest_acc_en, math_fidelity>(srca, srcb, DATA_DESC.shape);
}

/** @brief Reduce the unpacked tile into Dest tile `dst_index`. */
template <
    ckernel::experimental::LLKMemDescriptor DATA_DESC,
    PoolType type,
    ReduceDim dim,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity>
inline void llk_math_reduce(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index <
         ckernel::trisc::
             get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>()),
        "reduce: Dest tile exceeds the Dest section");
    _llk_math_reduce_<type, dim>(dst_index, DATA_DESC.shape);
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
        "reduce (Quasar 2.0): output Float16_b, or Float32 at a 32-bit Dest.");
    namespace qd = ckernel::experimental::llk_detail;
    qd::packer_mode = qd::PackerMode::Default;  // the mask config below rewrites every field a clear would write
    llk_pack_init<OUT_DESC, DST_ACCUM_MODE>(1 /*num_tiles*/, l1_base_out);
    _llk_pack_reduce_mask_config_<dim>(OUT_DESC.shape);
    qd::packer_mode = qd::PackerMode::Reduce;
}

/** @brief Reduce pack teardown: restores the pass-through packer edge mask (PackerMode::Default). */
inline void llk_pack_reduce_uninit() { ckernel::experimental::llk_detail::pack_mode_reset(); }
#endif
