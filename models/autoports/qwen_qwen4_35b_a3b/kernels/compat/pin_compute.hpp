// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute-API compatibility with the tt-metal pinned by tenstorrent/agentic-models (37178622, 17 Nov 2026).
// The model is written against a newer tt-metal (cc489da40e5), whose SFPU binary and column-broadcast calls take a
// VectorMode (VectorMode::R: tile rows 0..15 only). At the pin they take none; this header adds those overloads,
// built from the pin's own LLK primitives. Include it after the compute API headers.
// QMK_PIN_API is 1 at the pin, detected from a header the pin lacks (api/compute/sfpu_row_sum.h, added after it);
// on the newer tt-metal this header adds nothing and the calls resolve to tt-metal's own overloads.
#pragma once
#ifndef QMK_PIN_COMPUTE_HPP  // also guarded by macro: tt/mk/builder.py inlines model-folder headers as text
#define QMK_PIN_COMPUTE_HPP

#if !defined(QMK_PIN_API)
#if __has_include("api/compute/sfpu_row_sum.h")
#define QMK_PIN_API 0
#else
#define QMK_PIN_API 1
#endif
#endif

#if QMK_PIN_API && defined(COMPILE_FOR_TRISC)
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"

namespace ckernel {

template <
    ckernel::DstRoundingMode dst_rounding_mode = ckernel::DstRoundingMode::Default,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void add_binary_tile(uint32_t idst0, uint32_t idst1, uint32_t odst, VectorMode vector_mode) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::ADD, 8, is_fp32_dest_acc_en, dst_rounding_mode),
        idst0,
        idst1,
        odst,
        vector_mode)));
}

template <
    ckernel::DstRoundingMode dst_rounding_mode = ckernel::DstRoundingMode::Default,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sub_binary_tile(uint32_t idst0, uint32_t idst1, uint32_t odst, VectorMode vector_mode) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::SUB, 8, is_fp32_dest_acc_en, dst_rounding_mode),
        idst0,
        idst1,
        odst,
        vector_mode)));
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_binary_tile(uint32_t idst0, uint32_t idst1, uint32_t odst, VectorMode vector_mode) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, 8, is_fp32_dest_acc_en),
        idst0,
        idst1,
        odst,
        vector_mode)));
}

#ifdef TRISC_MATH
namespace sfpu {
// BCAST_COL over tile rows 0..15 only (the newer API's VectorMode::R): the upper half of the pin's full-tile driver
// (_calculate_sfpu_binary_bcast_col_full_tile_). Rows 16..31 are neither read nor written.
template <BinaryOp BINOP>
inline void qmk_bcast_col_rows_0_15(
    std::uint32_t dst_index_data, std::uint32_t dst_index_bcast, std::uint32_t dst_index_out) {
    const std::uint32_t data_base = dst_index_data * DEST_TILE_SIZE_RAW;
    const std::uint32_t bcast_base = dst_index_bcast * DEST_TILE_SIZE_RAW;
    const std::uint32_t out_base = dst_index_out * DEST_TILE_SIZE_RAW;
    for (std::uint32_t band = 0; band < NUM_ROW_BANDS_PER_FACE_HALF; band++) {
        const std::uint32_t band_off = band * ROW_BAND_STRIDE;
        _process_col_bcast_row_band_<BINOP>(
            bcast_base + FACE0_BASE + band_off, FACE0_BASE + band_off, FACE1_BASE + band_off, data_base, out_base);
    }
}
}  // namespace sfpu
#endif

template <ckernel::BinaryOp OP, bool is_fp32_dest_acc_en>
ALWI void qmk_bcast_col_vm(uint32_t dst_data_idx, uint32_t dst_col_vec_idx, VectorMode vector_mode) {
    if (vector_mode == VectorMode::R) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            qmk_bcast_col_rows_0_15,
            (OP),
            dst_data_idx,
            dst_col_vec_idx,
            dst_data_idx,
            VectorMode::None)));
    } else {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            _calculate_sfpu_binary_bcast_full_tile_,
            (OP, ckernel::BroadcastType::COL),
            dst_data_idx,
            dst_col_vec_idx,
            dst_data_idx,
            VectorMode::None)));
    }
}

template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sfpu_sub_bcast_col(uint32_t dst_data_idx, uint32_t dst_col_vec_idx, VectorMode vector_mode) {
    qmk_bcast_col_vm<ckernel::BinaryOp::SUB, is_fp32_dest_acc_en>(dst_data_idx, dst_col_vec_idx, vector_mode);
}
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sfpu_add_bcast_col(uint32_t dst_data_idx, uint32_t dst_col_vec_idx, VectorMode vector_mode) {
    qmk_bcast_col_vm<ckernel::BinaryOp::ADD, is_fp32_dest_acc_en>(dst_data_idx, dst_col_vec_idx, vector_mode);
}
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void sfpu_mul_bcast_col(uint32_t dst_data_idx, uint32_t dst_col_vec_idx, VectorMode vector_mode) {
    qmk_bcast_col_vm<ckernel::BinaryOp::MUL, is_fp32_dest_acc_en>(dst_data_idx, dst_col_vec_idx, vector_mode);
}

}  // namespace ckernel
#endif
#endif  // QMK_PIN_COMPUTE_HPP
