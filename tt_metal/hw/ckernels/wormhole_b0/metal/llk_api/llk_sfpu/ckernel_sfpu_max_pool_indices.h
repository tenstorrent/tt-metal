// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Replay layout recorded by init_max_pool_with_indices. Both layouts record the 9-row network in slots
// [0, max_pool_net9_len); ROW_MAJOR appends the 32-row odd-column fold. The 32-row walk replays sub-ranges:
// the 4-pair fold (SWAP01, SWAP23, SWAP02), the lane-row fold (TRANSP, SWAP02, SWAP13, TRANSP) and the
// odd-column fold (SWAP31, SWAP32).
constexpr std::uint32_t max_pool_net9_len = 7;
constexpr std::uint32_t max_pool_fold3_start = 0;
constexpr std::uint32_t max_pool_fold3_len = 3;
constexpr std::uint32_t max_pool_lane_fold_start = max_pool_fold3_start + max_pool_fold3_len;
constexpr std::uint32_t max_pool_lane_fold_len = 4;
constexpr std::uint32_t max_pool_odd_fold_start = max_pool_lane_fold_start + max_pool_lane_fold_len;
constexpr std::uint32_t max_pool_odd_fold_len = 2;
constexpr std::uint32_t max_pool_row_major_record_len = max_pool_odd_fold_start + max_pool_odd_fold_len;
static_assert(max_pool_odd_fold_start == max_pool_net9_len, "the odd-column fold follows the 9-row network");
static_assert(
    max_pool_row_major_record_len <= ckernel::math::replay_buf_offset,
    "max pool replay slots must stay in the SFPU half of the replay buffer");

/**
 * @brief Calculates column-wise MaxPool of a tile, placing output values into the first row.
 *        Also places the index of the max value into the first row of the indices tile.
 *        Supports {FP32, FP16_B} for values, and {UINT16, INT32, UINT32} for indices, inferred from the Dest mode used.
 *        Can reduce up to 9 rows of a tile.
 * @tparam APPROXIMATION_MODE Whether to use the approximation mode (unused).
 * @tparam is_fp32_dest_acc_en Whether Dest is in 32bit mode (true) or 16bit mode (false).
 * @tparam ITERATIONS The number of iterations to perform (unused).
 * @tparam layout Data layout format, either TILE (default) or ROW_MAJOR.
 * @tparam accumulate Whether to accumulate results for large kernels (default is false).
 * @param values_tile_idx The index of the tile in the Dest register containing the data to be reduced.
 * @param indices_tile_idx The index of the tile in the Dest register containing the indices of the data.
 * @param chunk The chunk index for large kernel accumulation.
 */
template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    DataLayout layout = DataLayout::TILE,
    bool accumulate = false>
inline void _calculate_max_pool_with_indices_(
    const std::uint32_t values_tile_idx,
    const std::uint32_t indices_tile_idx,
    [[maybe_unused]] const std::uint32_t chunk) {
    // size of each tile in Dest is 64 rows
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t values_tile_offset = values_tile_idx * dst_tile_size;
    const std::uint32_t indices_tile_offset = indices_tile_idx * dst_tile_size;
    // each face is 16 rows
    constexpr std::uint32_t face_offset = 16;
    constexpr InstrModLoadStore instr_mod_index =
        is_fp32_dest_acc_en ? InstrModLoadStore::INT32 : InstrModLoadStore::UINT16;

    if constexpr (layout == ckernel::DataLayout::ROW_MAJOR) {
        // ROW MAJOR DATA VERSION OF MPWI
        // DATA IS EXPECTED TO BE IN THE FOLLOWING ORDER IN DEST:
        // Face 0 Row 0
        // Face 1 Row 0
        // Face 0 Row 1
        // Face 1 Row 1
        // Face 0 Row 2
        // Face 1 Row 2
        // Face 0 Row 3
        // Face 1 Row 3
        // Face 0 Row 4
        // Face 1 Row 4
        // Face 0 Row 5
        // Face 1 Row 5
        // Face 0 Row 6
        // Face 1 Row 6
        // Face 0 Row 7
        // Face 1 Row 7
        // Face 0 Row 8
        // Face 1 Row 8

        auto process_columns = [values_tile_offset,
                                indices_tile_offset](const std::uint32_t col_offset) __attribute__((always_inline)) {
            // data
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 0 + col_offset);
            TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 4 + col_offset);
            TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 8 + col_offset);
            TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 12 + col_offset);
            // index
            TT_SFPLOAD(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 0 + col_offset);
            TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 4 + col_offset);
            TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 8 + col_offset);
            TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 12 + col_offset);

            // sort 4 rows
            TTI_REPLAY(0, max_pool_net9_len, 0, 0);

            // data
            TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 16 + col_offset);
            // index
            TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 16 + col_offset);

            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);

            TT_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 0 + col_offset);
            TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 0 + col_offset);
        };

        // F0 + F1 even and odd cols
        constexpr int even_column_offset = 0;
        constexpr int odd_column_offset = 2;
        process_columns(even_column_offset);
        process_columns(odd_column_offset);
    } else {
        static_assert(!accumulate, "accumulate mode is not supported for TILE layout");
        // TILE (ORIGINAL) VERSION OF MPWI
        // F0
        // data
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 0);  // even cols
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 4);
        TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 2);  // odd cols
        TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 6);
        // index
        TT_SFPLOAD(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 0);  // even cols
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 4);
        TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 2);  // odd cols
        TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 6);

        // sort 4 rows
        TTI_REPLAY(0, max_pool_net9_len, 0, 0);

        // data
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 8);   // even cols
        TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 10);  // odd cols
        // index
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 8);   // even cols
        TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 10);  // odd cols

        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);

        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 0);
        TT_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + 2);
        TT_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 0);
        TT_SFPSTORE(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, indices_tile_offset + 2);

        // F1
        // data
        TT_SFPLOAD(
            p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset);  // even cols
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset + 4);
        TT_SFPLOAD(
            p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset + 2);  // odd cols
        TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset + 6);
        // index
        TT_SFPLOAD(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset);  // even cols
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset + 4);
        TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset + 2);  // odd cols
        TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset + 6);

        // sort 4 rows
        TTI_REPLAY(0, max_pool_net9_len, 0, 0);

        // data
        TT_SFPLOAD(
            p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset + 8);  // even cols
        TT_SFPLOAD(
            p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset + 10);  // odd cols
        // index
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset + 8);   // even cols
        TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset + 10);  // odd cols

        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);

        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset);
        TT_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, values_tile_offset + face_offset + 2);
        TT_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset);
        TT_SFPSTORE(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, indices_tile_offset + face_offset + 2);
    }
}

/**
 * @brief Calculates column-wise MaxPool of a tile, placing output values into the first row.
 *        Also places the index of the max value into the first row of the indices tile.
 *        Supports {FP32, FP16_B} for values, and {UINT16, INT32, UINT32} for indices, inferred from the Dest mode used.
 *        Can reduce up to 32 rows of a tile.
 * @tparam APPROXIMATION_MODE Whether to use the approximation mode (unused).
 * @tparam is_fp32_dest_acc_en Whether Dest is in 32bit mode (true) or 16bit mode (false).
 * @tparam ITERATIONS The number of iterations to use for the MaxPool operation (unused).
 * @tparam accumulate Whether to accumulate results for large kernels (default is false).
 * @param values_tile_idx The index of the tile in the Dest register containing the data to be reduced.
 * @param indices_tile_idx The index of the tile in the Dest register containing the indices of the data.
 * @param chunk The chunk index for large kernel accumulation.
 *
 * Note this function is only implemented for ROW_MAJOR data layout, so when _init_max_pool_with_indices_ is called
 * it must be called with layout=DataLayout::ROW_MAJOR.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS, bool accumulate = false>
inline void _calculate_max_pool_with_indices_generic_(
    const std::uint32_t values_tile_idx, const std::uint32_t indices_tile_idx, const std::uint32_t chunk) {
    // size of each tile in Dest is 64 rows
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t values_tile_offset = values_tile_idx * dst_tile_size;
    const std::uint32_t indices_tile_offset = indices_tile_idx * dst_tile_size;
    const std::uint32_t values_accum_tile_offset = (values_tile_idx + 1) * dst_tile_size;
    const std::uint32_t indices_accum_tile_offset = (indices_tile_idx + 1) * dst_tile_size;
    constexpr InstrModLoadStore instr_mod_index =
        is_fp32_dest_acc_en ? InstrModLoadStore::INT32 : InstrModLoadStore::UINT16;

    // ROW MAJOR DATA VERSION OF MPWI
    // DATA IS EXPECTED TO BE IN THE FOLLOWING ORDER IN DEST:
    // Face 0 Row 0
    // Face 1 Row 0
    // Face 0 Row 1
    // Face 1 Row 1
    // .
    // .
    // .
    // Face 0 Row 31
    // Face 1 Row 31
    //
    // Each SFPLOAD of 4 Dest rows holds 2 logical rows (both faces) of one column parity, so the 32 rows of a
    // parity are 16 LREG pairs. The even columns are folded lane-wise into LREG0/LREG4 with the 4-pair fold
    // (SWAP01, SWAP23, SWAP02: 4 pairs -> 1), loading 3 new pairs behind the running max for each further step.
    // The odd columns are then folded into LREG3/LREG7 using only LREG1-3/LREG5-7 (odd-column fold: SWAP31,
    // SWAP32, 2 new pairs per step), so both results share one fold of the 4 lane-rows (row r: F0, F1, row r+1:
    // F0, F1) with the lane-row fold (TRANSP, SWAP02, SWAP13, TRANSP). That leaves the per-face maxima
    // in lane-rows 0/1 of LREG0 (even) and LREG3 (odd), i.e. Dest rows 0/1 of the store. The running max (lower rows)
    // is always the first SWAP operand, which keeps it on positive ties.
    constexpr std::uint32_t even_column_offset = 0;
    constexpr std::uint32_t odd_column_offset = 2;
    const std::uint32_t even_val = values_tile_offset + even_column_offset;
    const std::uint32_t even_idx = indices_tile_offset + even_column_offset;
    const std::uint32_t odd_val = values_tile_offset + odd_column_offset;
    const std::uint32_t odd_idx = indices_tile_offset + odd_column_offset;

    // Even rows 0-7: 4 pairs -> running max in LREG0/LREG4
    TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + 0);   // Row 0 and 1
    TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + 4);   // Row 2 and 3
    TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + 8);   // Row 4 and 5
    TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + 12);  // Row 6 and 7
    TT_SFPLOAD(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, even_idx + 0);
    TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, even_idx + 4);
    TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, even_idx + 8);
    TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, even_idx + 12);
    TTI_REPLAY(max_pool_fold3_start, max_pool_fold3_len, 0, 0);

    // Even rows 8-31: 3 pairs at a time behind the running max
    for (std::uint32_t row_offset = 16; row_offset < dst_tile_size; row_offset += 12) {
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + row_offset + 0);
        TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + row_offset + 4);
        TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val + row_offset + 8);
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, even_idx + row_offset + 0);
        TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, even_idx + row_offset + 4);
        TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, even_idx + row_offset + 8);
        TTI_REPLAY(max_pool_fold3_start, max_pool_fold3_len, 0, 0);
    }

    // Odd rows 0-5: 3 pairs -> running max in LREG3/LREG7
    TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val + 0);
    TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val + 4);
    TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val + 8);
    TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, odd_idx + 0);
    TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, odd_idx + 4);
    TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, odd_idx + 8);
    TTI_REPLAY(max_pool_odd_fold_start, max_pool_odd_fold_len, 0, 0);

    // Odd rows 6-29: 2 pairs at a time behind the running max
    for (std::uint32_t row_offset = 12; row_offset < dst_tile_size - 4; row_offset += 8) {
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val + row_offset + 0);
        TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val + row_offset + 4);
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, odd_idx + row_offset + 0);
        TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, odd_idx + row_offset + 4);
        TTI_REPLAY(max_pool_odd_fold_start, max_pool_odd_fold_len, 0, 0);
    }

    // Odd rows 30-31
    TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val + dst_tile_size - 4);
    TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, odd_idx + dst_tile_size - 4);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);

    // Fold the 4 lane-rows: LREG0/LREG4 (even) and LREG3/LREG7 (odd) lane-rows 0/1 hold Max(R0-31) of face 0 / 1
    TTI_REPLAY(max_pool_lane_fold_start, max_pool_lane_fold_len, 0, 0);

    if constexpr (accumulate) {
        const std::uint32_t even_val_accum = values_accum_tile_offset + even_column_offset;
        const std::uint32_t even_idx_accum = indices_accum_tile_offset + even_column_offset;
        const std::uint32_t odd_val_accum = values_accum_tile_offset + odd_column_offset;
        const std::uint32_t odd_idx_accum = indices_accum_tile_offset + odd_column_offset;
        if (chunk > 0) {  // for all but the first chunk we need to load the previous result from DST 1 and 3 and do
                          // a max with the current result in DST 0 and 2
            TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val_accum);
            TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_3, even_idx_accum);
            TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val_accum);
            TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_3, odd_idx_accum);
            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        }
        // for each chunk we store the running result to DST 1 and 3
        TT_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, even_idx_accum);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val_accum);
        TT_SFPSTORE(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, odd_idx_accum);
        TT_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val_accum);
    }

    // store the final result to DST 0 (data) and DST 2 (indices)
    TT_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_3, even_idx);
    TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, even_val);
    TT_SFPSTORE(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_3, odd_idx);
    TT_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, odd_val);
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    int num_rows,
    int ITERATIONS = 8,
    DataLayout layout = DataLayout::TILE,
    bool accumulate = false>
inline void calculate_max_pool_with_indices(
    uint values_tile_idx, uint indices_tile_idx, [[maybe_unused]] uint unused_tile_idx, uint chunk) {
    if constexpr (num_rows <= 9) {
        _calculate_max_pool_with_indices_<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS, layout, accumulate>(
            values_tile_idx, indices_tile_idx, chunk);
    } else {
        static_assert(num_rows <= 32, "num_rows must be <= 32");
        static_assert(
            layout == DataLayout::ROW_MAJOR, "generic max pool with indices is only implemented for ROW_MAJOR layout");
        _calculate_max_pool_with_indices_generic_<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS, accumulate>(
            values_tile_idx, indices_tile_idx, chunk);
    }
}

template <bool APPROXIMATION_MODE, DataLayout layout = DataLayout::TILE>
inline void init_max_pool_with_indices() {
    // Set bit [2] of the SFPU_CONTROL_REG to enable Destination Index Tracking Mode:
    // LREGs 4-7 will be treated as indices corresponding to the values in LREGs 0-3,
    // and LREGs 4-7 will mirror the movement of the values in LREGs 0-3;
    _sfpu_load_config32_(0xF, 0x0, 0x4);

    if constexpr (layout == ckernel::DataLayout::ROW_MAJOR) {
        // Program replay buffer for row major layout
        TTI_REPLAY(0, max_pool_row_major_record_len, 0, 1);

        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);

        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Odd-column running max of the 32-row path
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    } else {
        // Program replay buffer for tiled layout (original)
        TTI_REPLAY(0, max_pool_net9_len, 0, 1);

        // Values have been loaded such that 4 rows of Dest occupy the 4 lanes of each LREG
        // To sort those 4 rows, we transpose the SFPU LREGs to put elements of 4 rows of each column into separate
        // LREGs of each unit of SFPU
        TTI_SFPTRANSP(0, 0, 0, 0);

        // Sort the 4 rows of Dest, placing the max value into LREG0 (index into LREG4)
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);

        // Transpose the LREGs back
        TTI_SFPTRANSP(0, 0, 0, 0);

        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    }
}

}  // namespace sfpu
}  // namespace ckernel
