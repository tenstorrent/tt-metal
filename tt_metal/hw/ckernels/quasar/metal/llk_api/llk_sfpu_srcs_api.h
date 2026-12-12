// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "ckernel_buf_desc.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "llk_sfpu/ckernel_sfpu_srcs.h"
#include "llk_srcs.h"

// SrcS slices: inputs in the first and (binary) second, result in the third. Unary unpacks one UNPACR2 per tile by the
// auto-loop (one per slice deadlocks the instruction buffer at 16 slices); binary issues per slice (tt-llk #1635).

/** @brief Point the buffer descriptor BFD_ID of the SrcS pipeline at an L1 buffer. */
template <std::uint8_t BFD_ID>
inline void llk_sfpu_srcs_set_l1(
    const DataFormat srcs_format, const std::uint32_t l1_addr_16B, const DataFormat l1_format) {
    // One SrcS slice = ydim rows x XDIM datums, single face (x=16, y=ydim, z=1).
    const std::uint32_t ydim = ckernel::trisc::srcs_dims::ydim(ckernel::trisc::_is_srcs_32bit_mode_(srcs_format));
    const ckernel::TensorShape slice_shape = ckernel::make_tensor_shape(
        static_cast<std::uint8_t>(ydim), static_cast<std::uint8_t>(ckernel::trisc::srcs_dims::XDIM), 1, 1);
    ckernel::trisc::program_bfd<BFD_ID>(slice_shape, l1_addr_16B, static_cast<std::uint32_t>(l1_format));
}

namespace ckernel::sfpu {

template <typename Op>
inline void SfpuSrcsOpCommon<Op>::pack(const std::uint32_t l1_addr_16B, const DataFormat l1_format) {
    llk_sfpu_srcs_set_l1<trisc::BFD_ID_PACK1>(Op::OutLayout::format, l1_addr_16B, l1_format);
}

// Op::init_op() runs after the SFPU init so its state (e.g. the LoadMacro replay) is not reset.
template <typename Op>
inline void SfpuSrcsOpBase<Op, 1>::init() {
    _llk_unpack_configure_unary_<p_unpacr::UNP_S>(Op::Layout::format);
    _llk_pack_hw_configure_<p_pacr::PACK1, false /*EN_32BIT_DEST*/>(Op::OutLayout::format, ReluConfig::none());
    _llk_unpack_srcs_config_for_tile_<1 /*INSTRN_COUNT*/>(Op::Layout::is_32bit);
    _llk_pack_srcs_config_for_tile_<1 /*INSTRN_COUNT*/>(Op::Layout::is_32bit);
    _llk_math_eltwise_sfpu_init_();
    Op::init_op();
}

template <typename Op>
inline void SfpuSrcsOpBase<Op, 1>::init(
    const std::uint32_t l1_in_addr_16B,
    const DataFormat l1_in_format,
    const std::uint32_t l1_out_addr_16B,
    const DataFormat l1_out_format) {
    init();
    unpack(l1_in_addr_16B, l1_in_format);
    Op::pack(l1_out_addr_16B, l1_out_format);
}

template <typename Op>
inline void SfpuSrcsOpBase<Op, 1>::unpack(const std::uint32_t l1_addr_16B, const DataFormat l1_format) {
    llk_sfpu_srcs_set_l1<trisc::BFD_ID_UNP2_SLICE0>(Op::Layout::format, l1_addr_16B, l1_format);
}

template <typename Op>
template <typename... Params>
inline void SfpuSrcsOpBase<Op, 1>::run(const std::uint32_t num_tiles, const Params... params) {
    for (std::uint32_t tile = 0; tile < num_tiles; ++tile) {
        const std::uint32_t l1_tile_idx = tile * Op::Layout::slices;
        _llk_unpack_srcs_<1 /*INSTRN_COUNT*/>(trisc::BFD_ID_UNP2_SLICE0, l1_tile_idx);  // dvalid for SFPU to read

        // Pack before SFPU: the SFPU loop clogs the instruction buffer and hangs if pack comes after.
        _llk_pack_srcs_<1 /*INSTRN_COUNT*/>(trisc::BFD_ID_PACK1, l1_tile_idx);  // dvalid for SFPU to write

        for (int slice = 0; slice < Op::Layout::slices; slice++) {
            Op::calculate(params...);
            if constexpr (!Op::hw_clears_valids) {
                _llk_math_eltwise_sfpu_srcs_clear_vlds_<true /*SRCS_RD_DONE*/, true /*SRCS_WR_DONE*/>();
            }
        }
    }
}

template <typename Op>
inline void SfpuSrcsOpBase<Op, 2>::init() {
    _llk_unpack_configure_unary_<p_unpacr::UNP_S>(Op::Layout::format);
    _llk_pack_hw_configure_<p_pacr::PACK1, false /*EN_32BIT_DEST*/>(Op::OutLayout::format, ReluConfig::none());
    _llk_unpack_srcs_config_<1 /*INSTRN_COUNT*/, 1 /*INSTRN_LOOP_COUNT*/>();
    _llk_unpack_srcs_binary_mop_config_(trisc::BFD_ID_UNP2_SLICE0, trisc::BFD_ID_UNP2_SLICE1);
    _llk_pack_srcs_config_for_tile_<1 /*INSTRN_COUNT*/>(Op::Layout::is_32bit);
    _llk_math_eltwise_sfpu_init_();
    Op::init_op();
}

template <typename Op>
inline void SfpuSrcsOpBase<Op, 2>::init(
    const std::uint32_t l1_in0_addr_16B,
    const std::uint32_t l1_in1_addr_16B,
    const DataFormat l1_in_format,
    const std::uint32_t l1_out_addr_16B,
    const DataFormat l1_out_format) {
    init();
    unpack(l1_in0_addr_16B, l1_in1_addr_16B, l1_in_format);
    Op::pack(l1_out_addr_16B, l1_out_format);
}

template <typename Op>
inline void SfpuSrcsOpBase<Op, 2>::unpack(
    const std::uint32_t l1_in0_addr_16B, const std::uint32_t l1_in1_addr_16B, const DataFormat l1_format) {
    llk_sfpu_srcs_set_l1<trisc::BFD_ID_UNP2_SLICE0>(Op::Layout::format, l1_in0_addr_16B, l1_format);
    llk_sfpu_srcs_set_l1<trisc::BFD_ID_UNP2_SLICE1>(Op::Layout::format, l1_in1_addr_16B, l1_format);
}

template <typename Op>
template <typename... Params>
inline void SfpuSrcsOpBase<Op, 2>::run(const std::uint32_t num_tiles, const Params... params) {
    for (std::uint32_t tile = 0; tile < num_tiles; ++tile) {
        const std::uint32_t l1_tile_idx = tile * Op::Layout::slices;
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_S, l1_tile_idx);

        // Pack before SFPU: the SFPU loop clogs the instruction buffer and hangs if pack comes after.
        _llk_pack_srcs_<1 /*INSTRN_COUNT*/>(trisc::BFD_ID_PACK1, l1_tile_idx);  // dvalid for SFPU to write

        for (int slice = 0; slice < Op::Layout::slices; slice++) {
            _llk_unpack_srcs_binary_();
            Op::calculate(params...);
            if constexpr (!Op::hw_clears_valids) {
                _llk_math_eltwise_sfpu_srcs_clear_vlds_<true /*SRCS_RD_DONE*/, true /*SRCS_WR_DONE*/>();
            }
        }
    }
}

template <typename MATH, sfpi::DataLayout LAYOUT, sfpi::DataLayout DEST_LAYOUT, sfpi::DataLayout OUT_LAYOUT>
template <DstSync DST_SYNC, bool DST_ACCUM, typename... Params>
inline void SfpuSrcsDestOp<MATH, LAYOUT, DEST_LAYOUT, OUT_LAYOUT>::run(
    const std::uint32_t dst_index, const Params... params) {
    constexpr trisc::DstTileShape tile_shape = trisc::DstTileShape::Tile32x32;
    LLK_ASSERT(
        (dst_index < trisc::get_dest_max_tiles<DST_SYNC, DST_ACCUM, tile_shape>()), "dst_index exceeds max dest tiles");
    // The Dest tile is an offset from the lent section's base, so no config is written here: a write issued after
    // the unpack below would wait for it, and it finishes only with the SFPU work.
    const int dest_tile = static_cast<int>(dst_index << (trisc::get_dest_tile_size_log2(tile_shape) - 1));

    _llk_unpack_srcs_<1 /*INSTRN_COUNT*/>(trisc::BFD_ID_UNP2_SLICE0, 0 /*start_l1_tile_idx*/);
    _llk_pack_srcs_<1 /*INSTRN_COUNT*/>(trisc::BFD_ID_PACK1, 0 /*start_l1_tile_idx*/);
#pragma GCC unroll 16
    for (int slice = 0; slice < Layout::slices; slice++) {
        calculate(dest_tile + slice * Layout::ops, params...);
        _llk_math_eltwise_sfpu_srcs_clear_vlds_<true /*SRCS_RD_DONE*/, true /*SRCS_WR_DONE*/>();
    }
}

}  // namespace ckernel::sfpu
