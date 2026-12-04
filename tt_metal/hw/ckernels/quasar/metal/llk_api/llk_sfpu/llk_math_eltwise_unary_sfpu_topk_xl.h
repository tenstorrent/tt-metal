// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_sfpu_topk_xl.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

// Quasar Top-K XL wrappers. Every phase runs on the math thread as one SFPU call on the whole sequence
// (VectorMode::None); Quasar has no pack-thread SFPU, so the Blackhole thread-split entry points are not provided.

namespace ckernel {

template <std::uint32_t K>
constexpr std::uint32_t topk_xl_tiles_per_sequence = K == 2048 ? 2 : 1;

// The phase touches Dest tiles [dst_index, dst_index + SPAN).
template <std::uint32_t SPAN>
inline void topk_xl_assert_span(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index + SPAN - 1 <
         trisc::get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, trisc::DstTileShape::Tile32x32>()),
        "topk_xl: the sequence runs past the last Dest tile");
}

// The local sort and rebuild transpose 32-bit Dest faces with MOVD2B/MOVB2D, which need the explicit MOV-ops ALU
// format (Tf32 Src, Dest pinned to Float32) to move the raw words; under the datacopy's default format the hi16 mux
// follows a stale implied Dest format. A later FPU op's init programs its own format back.
inline void topk_xl_configure_alu_for_transposes() {
    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, DST_ACCUM_MODE>(DataFormat::Float32, DataFormat::Float32);
}

/**
 * @brief Base SFPU init for the Top-K XL sort phases.
 *
 * @tparam K: Elements per sequence, values = <512/1024/2048>
 * @tparam fused: Fused or unfused layout
 * @note Programs @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT for the face transposes of the local sort and rebuild.
 *       Call it (or a reinit entry) after any FPU op that reprograms the ALU format, such as a datacopy.
 * @note Each sort phase programs its own ADDR_MOD_6 and SFPU control register, so the layout of a later phase does
 *       not depend on which init ran last.
 */
template <std::uint32_t K, bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_init() {
    SFPU_UNARY_INIT_FN_ARGS(unused, sfpu::init_topk_xl, (sfpu::TopkXlInit::Sort, K, fused), 0u);
    topk_xl_configure_alu_for_transposes();
}

/**
 * @brief Sort the K fused words at dst_index into one bitonic run.
 *
 * @tparam K: Elements per sequence, values = <512/1024/2048>
 * @param dst_index: First Dest tile of the sequence
 * @param ascending: Direction of the final run
 * @param vector_mode: VectorMode::None; the kernel walks the whole sequence itself
 * @note The unpack thread posts one dummy SrcB valid per call, which this call consumes.
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_local_sort(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::LocalSort, K),
        dst_index,
        vector_mode,
        dst_index,
        static_cast<std::uint32_t>(ascending));
}

/**
 * @brief Local sort; with early_exit_K64 each 64-row Dest column is sorted on its own and nothing crosses a column.
 *
 * @tparam K: Elements per sequence, values = <512/1024/2048>; K >= 1024 with early_exit_K64
 * @tparam early_exit_K64: Stop once each column is sorted
 * @note Only the full sort consumes a dummy SrcB valid.
 */
template <std::uint32_t K, bool early_exit_K64>
inline void llk_math_eltwise_unary_sfpu_topk_xl_local_sort_generic(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    if constexpr (early_exit_K64) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_topk_xl,
            (sfpu::TopkXlOp::LocalSortEarlyExit, K),
            dst_index,
            vector_mode,
            dst_index,
            static_cast<std::uint32_t>(ascending));
    } else {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_topk_xl,
            (sfpu::TopkXlOp::LocalSort, K),
            dst_index,
            vector_mode,
            dst_index,
            static_cast<std::uint32_t>(ascending));
    }
}

/**
 * @brief Bitonic-merge the descending run at dst_index with the ascending run one sequence further on.
 *
 * @note The incoming run starts tiles_per_sequence tiles further on (fused) or 2 * tiles_per_sequence (unfused). The
 *       merged top-K replaces the first run; the second run's slots are left dead.
 */
template <std::uint32_t K, bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_merge(
    std::uint32_t dst_index, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<(fused ? 2 : 4) * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::Merge, K, fused),
        dst_index,
        vector_mode,
        dst_index,
        0u);
}

/**
 * @brief Restore a sorted run in direction `ascending` after a merge.
 *
 * @note The unpack thread posts one dummy SrcB valid per call, which this call consumes.
 */
template <std::uint32_t K, bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_rebuild(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<(fused ? 1 : 2) * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::Rebuild, K, fused),
        dst_index,
        vector_mode,
        dst_index,
        static_cast<std::uint32_t>(ascending));
}

/**
 * @brief Sort each 64-row column of a fused K = 1024 tile whose columns are already bitonic.
 *
 * @note Issues no face transpose and consumes no dummy SrcB valid.
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_rebuild_columns(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::RebuildColumns, K),
        dst_index,
        vector_mode,
        dst_index,
        static_cast<std::uint32_t>(ascending));
}

inline void llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_init() { SFPU_UNARY_INIT(unused); }

/**
 * @brief Stamp each element's index into the low 16 bits of its word and key-encode it.
 *
 * @tparam core_id: Id in bits [15:11], values = <0..31>
 * @tparam row_major: Number elements by their offset in the chunk instead of col * 64 + tile * 32 + row
 * @note The low 16 bits of every input word must be zero.
 */
template <std::uint32_t K, std::uint32_t core_id, bool row_major = false>
inline void llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices(std::uint32_t dst_index) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    if constexpr (row_major) {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_topk_xl,
            (sfpu::TopkXlOp::StampRowMajor, K, true, core_id),
            dst_index,
            VectorMode::None,
            dst_index,
            0u);
    } else {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_topk_xl,
            (sfpu::TopkXlOp::Stamp, K, true, core_id),
            dst_index,
            VectorMode::None,
            dst_index,
            0u);
    }
}

// A copy reprograms only the ALU format the transposes depend on: no MOP or ADDR_MOD state of these phases.
template <bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_reinit_mop_after_copy() {
    topk_xl_configure_alu_for_transposes();
}

inline void llk_math_eltwise_unary_sfpu_topk_xl_reinit_unfused_rebuild_after_copy() {
    topk_xl_configure_alu_for_transposes();
}

/**
 * @brief Column-major stamp with a runtime chunk id in bits [15:11].
 *
 * @param chunk_id: Values = <0..31>
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_rt(std::uint32_t dst_index, std::uint32_t chunk_id) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::StampRt, K),
        dst_index,
        VectorMode::None,
        dst_index,
        chunk_id);
}

inline void llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values_init() { SFPU_UNARY_INIT(unused); }

/** @brief Replace every fused word with its decoded `[0 | u16 index]`. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values(std::uint32_t dst_index) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::RemoveMsbValues, K),
        dst_index,
        VectorMode::None,
        dst_index,
        0u);
}

/** @param group_id_bit_shift: Position of group_id in the extended index, values = <0..16> */
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_init(std::uint32_t group_id_bit_shift) {
    SFPU_UNARY_INIT_FN_ARGS(unused, sfpu::init_topk_xl, (sfpu::TopkXlInit::SeparateIndices), group_id_bit_shift);
}

/** @param chunk_base: Index of the chunk's first element, ORed into each decoded index */
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init(std::uint32_t chunk_base) {
    SFPU_UNARY_INIT_FN_ARGS(unused, sfpu::init_topk_xl, (sfpu::TopkXlInit::SeparateIndicesRowMajor), chunk_base);
}

template <std::uint32_t chunk_base_upper16>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init_upper(std::uint32_t chunk_base_low16) {
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init(
        (chunk_base_upper16 << 16) | (chunk_base_low16 & 0xFFFF));
}

template <std::uint32_t chunk_base_upper16, std::uint32_t chunk_base_lower16>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init_static() {
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init(
        (chunk_base_upper16 << 16) | chunk_base_lower16);
}

// Each split programs its own ADDR_MOD_6; kept for call-shape parity.
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_reinit() {}

/** @brief Split fused words into values and `group_id << shift | u16 index` indices one sequence further on. */
template <std::uint32_t K, std::uint32_t group_id>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices(std::uint32_t dst_index) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::SeparateIndices, K, true, group_id),
        dst_index,
        VectorMode::None,
        dst_index,
        0u);
}

/** @brief Split fused words into values and row-major UINT32 indices offset by the chunk base. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major(std::uint32_t dst_index) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::SeparateIndicesRowMajor, K),
        dst_index,
        VectorMode::None,
        dst_index,
        0u);
}

inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global_init() {
    SFPU_UNARY_INIT_FN_ARGS(unused, sfpu::init_topk_xl, (sfpu::TopkXlInit::SeparateIndicesRowMajorGlobal), 0u);
}

/** @brief Split fused words; the global index is chunk_id * K + the row-major position. Rows of <= 32 chunks. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global(std::uint32_t dst_index) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::SeparateIndicesRowMajorGlobal, K),
        dst_index,
        VectorMode::None,
        dst_index,
        0u);
}

/** @param seg_base: Segment base ORed into each global index, a multiple of 32 * K */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global_base(
    std::uint32_t dst_index, std::uint32_t seg_base) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::SeparateIndicesRowMajorGlobalBase, K),
        dst_index,
        VectorMode::None,
        dst_index,
        seg_base);
}

/** @brief Add K to the chunk base in LREG12. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_advance_chunk_base() {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::AdvanceChunkBase, K),
        0 /*dst_index*/,
        VectorMode::None,
        0u /*dst_index*/,
        0u /*arg*/);
}

// The stamp clobbers no state of the sort; the copy before it reprograms the ALU format the transposes depend on.
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_reinit_fused_after_stamp() {
    topk_xl_configure_alu_for_transposes();
}

inline void llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices_init() { SFPU_UNARY_INIT(unused); }

/** @brief Set the index of every exact -inf value of an unfused survivor to 0xFFFFFFFF. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices(
    std::uint32_t dst_index, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::MarkNegInfIndices, K),
        dst_index,
        vector_mode,
        dst_index,
        0u);
}

/** @brief Copy a K = 2048 unfused segment result from Dest tiles dst_index .. +3 to dst_index + 4 .. +7. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_move_segment_result(std::uint32_t dst_index) {
    static_assert(K == 2048, "the segment-result move is a K = 2048 operation");
    topk_xl_assert_span<8>(dst_index);
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_topk_xl,
        (sfpu::TopkXlOp::MoveSegmentResult, K),
        dst_index,
        VectorMode::None,
        dst_index,
        0u);
}

}  // namespace ckernel
