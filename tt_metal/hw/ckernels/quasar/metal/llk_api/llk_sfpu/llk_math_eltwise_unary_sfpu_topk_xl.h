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
    constexpr std::uint32_t dest_tiles =
        trisc::get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, trisc::DstTileShape::Tile32x32>();
    static_assert(SPAN <= dest_tiles, "topk_xl: the phase spans more Dest tiles than this sync mode holds");
    LLK_ASSERT(dst_index <= dest_tiles - SPAN, "topk_xl: the sequence runs past the last Dest tile");
}

// The local sort and rebuild transpose 32-bit Dest faces with MOVD2B/MOVB2D, which need the explicit MOV-ops ALU
// format (Tf32 Src, Dest pinned to Float32) to move the raw words; under the datacopy's default format the hi16 mux
// follows a stale implied Dest format. A later FPU op's init programs its own format back.
inline void topk_xl_configure_alu_for_transposes() {
    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, DST_ACCUM_MODE>(DataFormat::Float32, DataFormat::Float32);
}

// Templated so the check below fires where a phase is instantiated, not in every build that includes this header.
template <typename>
inline constexpr bool topk_xl_dest_is_32bit = DST_ACCUM_MODE;

// Every phase runs once on the whole sequence, so it opens the SFPU at dst_index and calls the phase directly: through
// _llk_math_eltwise_unary_sfpu_params_ it would be called from each face mode's site, which keeps it out of line.
template <typename Phase>
inline __attribute__((always_inline)) void topk_xl_run(
    const std::uint32_t dst_index, const Phase& phase, const VectorMode vector_mode = VectorMode::None) {
    static_assert(
        topk_xl_dest_is_32bit<Phase>, "topk_xl: the fused [bf16 | u16] words and INT32 moves need 32-bit Dest");
    LLK_ASSERT(vector_mode == VectorMode::None, "topk_xl: every phase runs once on the whole sequence");
    _llk_math_eltwise_sfpu_start_(dst_index);
    phase();
    _llk_math_eltwise_sfpu_done_();
}

/**
 * @brief Base SFPU init for the Top-K XL sort phases.
 *
 * @tparam K: Elements per sequence, values = <512/1024/2048>
 * @tparam fused: Fused or unfused layout
 * @note Programs @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT for the face transposes of the local sort and rebuild. Any
 *       FPU init (a datacopy's included) resets it: after a datacopy init, call this or a reinit entry before the
 *       local sort or rebuild; after an FPU init that uses Replay Bank 0 (such as transpose_dest, reduce, matmul, or
 *       binary/broadcast), call this full init.
 * @note When not built with -DDISABLE_SFPLOADMACRO, this unconditionally programs the SFPLOADMACRO templates,
 *       sequences, and control for the selected layout (fused or unfused, any K), records the fused len32 macro body
 *       into Replay Bank 0 when fused (and invalidates it when unfused), and clobbers LREG0. Call this full init after
 *       any other SFPLOADMACRO or Replay Bank 0 user, and re-run another SFPLOADMACRO op's init after this init or
 *       after @ref llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices /
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_rt; the reinit entries cache TopK's last mode and
 *       Replay Bank 0 state and only reprogram on TopK fused/unfused switches.
 */
template <std::uint32_t K, bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_init() {
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024 or 2048");
    llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(sfpu::_topk_xl_init_<fused>);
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
 * @note Its face transposes need @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT, and it relies on the fused SFPLOADMACRO
 *       setup and Bank-0 len32 replay (when not built with -DDISABLE_SFPLOADMACRO): call a fused reinit entry after a
 *       datacopy init or unfused TopK phase, or @ref llk_math_eltwise_unary_sfpu_topk_xl_init<K, true> after any other
 *       SFPLOADMACRO or Replay Bank 0 user.
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_local_sort(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [ascending] { sfpu::_topk_xl_local_sort_<K>(ascending); }, vector_mode);
}

/**
 * @brief Local sort; with early_exit_K64 each 64-row Dest column is sorted on its own and nothing crosses a column.
 *
 * @tparam K: Elements per sequence, values = <512/1024/2048>; K >= 1024 with early_exit_K64
 * @tparam early_exit_K64: Stop once each column is sorted
 * @note Only the full sort consumes a dummy SrcB valid, and only it transposes faces, so only it needs the ALU format
 *       note of @ref llk_math_eltwise_unary_sfpu_topk_xl_local_sort.
 * @note Relies on the fused SFPLOADMACRO setup and Bank-0 len32 replay programmed by
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_init<K, true> (required after any other SFPLOADMACRO or Replay Bank 0
 *       user) or a fused reinit entry after a datacopy init or unfused TopK phase (when not built with
 *       -DDISABLE_SFPLOADMACRO).
 */
template <std::uint32_t K, bool early_exit_K64>
inline void llk_math_eltwise_unary_sfpu_topk_xl_local_sort_generic(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(
        dst_index, [ascending] { sfpu::_topk_xl_local_sort_generic_<K, early_exit_K64>(ascending); }, vector_mode);
}

/**
 * @brief Bitonic-merge the descending run at dst_index with the ascending run one sequence further on.
 *
 * @note The incoming run starts tiles_per_sequence tiles further on (fused) or 2 * tiles_per_sequence (unfused). The
 *       merged top-K replaces the first run; the second run's slots are left dead.
 * @note Relies on the matching fused or unfused SFPLOADMACRO setup programmed by
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_init<K, fused> (required after another SFPLOADMACRO user) or the
 *       matching reinit entry after a TopK layout switch (when not built with -DDISABLE_SFPLOADMACRO).
 */
template <std::uint32_t K, bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_merge(
    std::uint32_t dst_index, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<(fused ? 2 : 4) * topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_xl_merge_<K, fused>(); }, vector_mode);
}

/**
 * @brief Restore a sorted run in direction `ascending` after a merge.
 *
 * @note The unpack thread posts one dummy SrcB valid per call, which this call consumes.
 * @note Its face transposes need @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT, and it relies on the matching fused or
 *       unfused SFPLOADMACRO setup (and Bank-0 len32 replay when fused, when not built with -DDISABLE_SFPLOADMACRO):
 *       call the matching reinit entry after a datacopy init or TopK layout switch, or
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_init<K, fused> after any other SFPLOADMACRO or Replay Bank 0 user.
 */
template <std::uint32_t K, bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_rebuild(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<(fused ? 1 : 2) * topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [ascending] { sfpu::_topk_xl_rebuild_<K, fused>(ascending); }, vector_mode);
}

/**
 * @brief Sort each 64-row column of a fused K = 1024 tile whose columns are already bitonic.
 *
 * @note Issues no face transpose and consumes no dummy SrcB valid.
 * @note Relies on the fused SFPLOADMACRO setup and Bank-0 len32 replay programmed by
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_init<K, true> (required after any other SFPLOADMACRO or Replay Bank 0
 *       user) or a fused reinit entry after a datacopy init or unfused TopK phase (when not built with
 *       -DDISABLE_SFPLOADMACRO).
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_rebuild_columns(
    std::uint32_t dst_index, bool ascending, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [ascending] { sfpu::_topk_xl_rebuild_columns_<K>(ascending); }, vector_mode);
}

/**
 * @brief Common SFPU init before @ref llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices: SFPU config register,
 *        ADDR_MOD_7 and the Dest counters. The stamp programs its own ADDR_MOD_6 and (unless built with
 *        -DDISABLE_SFPLOADMACRO) temporarily reprograms SFPLOADMACRO SEQ0, template 4 (INSTR4), and MACRO_CTRL.
 */
inline void llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_init() { SFPU_UNARY_INIT(unused); }

/**
 * @brief Stamp each element's index into the low 16 bits of its word and key-encode it.
 *
 * @tparam core_id: Id in bits [15:11], values = <0..31>
 * @tparam row_major: Number elements by their offset in the chunk instead of col * 64 + tile * 32 + row
 * @note The low 16 bits of every input word must be zero.
 * @note When not built with -DDISABLE_SFPLOADMACRO, temporarily reprograms SFPLOADMACRO SEQ0, template 4 (INSTR4),
 *       and MACRO_CTRL (restoring only TopK's own SEQ0/INSTR4 if a TopK macro mode is active, not an unrelated op's).
 *       Re-run another SFPLOADMACRO op's init after calling this.
 */
template <std::uint32_t K, std::uint32_t core_id, bool row_major = false>
inline void llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices(std::uint32_t dst_index) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_xl_add_lsb_indices_<K, core_id, row_major>(); });
}

/**
 * @brief Reprogram the merge stages' state after a copy, instead of a full init.
 *
 * @tparam fused: Fused or unfused layout
 * @note Restores @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT for the face transposes after a datacopy init and switches
 *       the cached TopK SFPLOADMACRO setup to fused or unfused if the previous TopK mode differed (clobbering LREG0
 *       when it reprograms), when not built with -DDISABLE_SFPLOADMACRO. After any other SFPLOADMACRO or Replay Bank 0
 *       user (such as transpose_dest, reduce, matmul, or binary/broadcast inits), call
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_init instead.
 */
template <bool fused>
inline void llk_math_eltwise_unary_sfpu_topk_xl_reinit_mop_after_copy() {
    topk_xl_configure_alu_for_transposes();
    sfpu::_topk_xl_reinit_macros_<fused>();
}

/**
 * @brief Unfused counterpart of @ref llk_math_eltwise_unary_sfpu_topk_xl_reinit_mop_after_copy.
 *
 * @note Restores the transpose ALU format after a datacopy init and switches the cached TopK SFPLOADMACRO setup to
 *       unfused if the previous TopK mode differed (clobbering LREG0 when it reprograms). After any other SFPLOADMACRO
 *       or Replay Bank 0 user, call @ref llk_math_eltwise_unary_sfpu_topk_xl_init instead.
 */
inline void llk_math_eltwise_unary_sfpu_topk_xl_reinit_unfused_rebuild_after_copy() {
    topk_xl_configure_alu_for_transposes();
    sfpu::_topk_xl_reinit_macros_<false>();
}

/**
 * @brief Column-major stamp with a runtime chunk id in bits [15:11].
 *
 * @param chunk_id: Values = <0..31>
 * @note When not built with -DDISABLE_SFPLOADMACRO, temporarily reprograms SFPLOADMACRO SEQ0, template 4 (INSTR4),
 *       and MACRO_CTRL (restoring only TopK's own SEQ0/INSTR4 if a TopK macro mode is active, not an unrelated op's).
 *       Re-run another SFPLOADMACRO op's init after calling this.
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_rt(std::uint32_t dst_index, std::uint32_t chunk_id) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [chunk_id] { sfpu::_topk_xl_add_lsb_indices_rt_<K>(chunk_id); });
}

/**
 * @brief Common SFPU init before @ref llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values: SFPU config register,
 *        ADDR_MOD_7 and the Dest counters. The phase programs its own ADDR_MOD_6.
 */
inline void llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values_init() { SFPU_UNARY_INIT(unused); }

/**
 * @brief Replace every fused word with its decoded `[0 | u16 index]`.
 *
 * @note Runs on the math thread, which overwrites the value half in place: call it before handing the section to
 *       pack, and pack the values from an earlier section if they are needed.
 */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values(std::uint32_t dst_index) {
    topk_xl_assert_span<topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_xl_remove_msb_values_<K>(); });
}

/**
 * @brief Hold group_id_bit_shift in LREG12 for @ref llk_math_eltwise_unary_sfpu_topk_xl_separate_indices.
 *
 * @param group_id_bit_shift: Position of group_id in the extended index, values = <0..31>
 */
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_init(std::uint32_t group_id_bit_shift) {
    llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(sfpu::_topk_xl_separate_indices_init_, group_id_bit_shift);
}

/**
 * @brief Hold chunk_base in LREG12 and the row-major decode masks in LREG13 / LREG14 for
 *        @ref llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major.
 *
 * @param chunk_base: Index of the chunk's first element, ORed into each decoded index
 */
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init(std::uint32_t chunk_base) {
    llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(sfpu::_topk_xl_separate_indices_row_major_init_, chunk_base);
}

/**
 * @brief @ref llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init with the upper half of chunk_base
 *        fixed at compile time.
 *
 * @tparam chunk_base_upper16: Bits [31:16] of chunk_base
 * @param chunk_base_low16: Bits [15:0] of chunk_base
 */
template <std::uint32_t chunk_base_upper16>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init_upper(std::uint32_t chunk_base_low16) {
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init(
        (chunk_base_upper16 << 16) | (chunk_base_low16 & 0xFFFF));
}

/**
 * @brief @ref llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init with chunk_base fixed at compile
 *        time.
 *
 * @tparam chunk_base_upper16: Bits [31:16] of chunk_base
 * @tparam chunk_base_lower16: Bits [15:0] of chunk_base
 */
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
    topk_xl_run(dst_index, [] { sfpu::_topk_xl_separate_indices_<K, group_id>(); });
}

/** @brief Split fused words into values and row-major UINT32 indices offset by the chunk base. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major(std::uint32_t dst_index) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_xl_separate_indices_row_major_<K>(); });
}

/**
 * @brief Hold the chunk id field mask in LREG12 and the row-major decode masks in LREG13 / LREG14 for the
 *        separate_indices_row_major_global splits.
 */
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global_init() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(sfpu::_topk_xl_separate_indices_row_major_global_init_);
}

/** @brief Split fused words; the global index is chunk_id * K + the row-major position. Rows of <= 32 chunks. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global(std::uint32_t dst_index) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_xl_separate_indices_row_major_global_<K>(); });
}

/** @param seg_base: Segment base ORed into each global index, a multiple of 32 * K */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global_base(
    std::uint32_t dst_index, std::uint32_t seg_base) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [seg_base] { sfpu::_topk_xl_separate_indices_row_major_global_base_<K>(seg_base); });
}

/** @brief Add K to the chunk base in LREG12. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_advance_chunk_base() {
    // Writes only LREG12; tile 0 just gives it the SFPU start/done bracket of the other phases.
    topk_xl_run(0 /*dst_index*/, [] { sfpu::_topk_xl_separate_indices_row_major_advance_chunk_base_<K>(); });
}

/**
 * @brief Restore fused sort state after a copy + stamp.
 *
 * @note Restores @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT clobbered by the copy and switches the cached TopK
 *       SFPLOADMACRO setup back to fused if the previous TopK mode differed (clobbering LREG0 when it reprograms), so
 *       multi-segment rows that interleave unfused segment merges return to the fused setup. After any other
 *       SFPLOADMACRO or Replay Bank 0 user (such as transpose_dest, reduce, matmul, or binary/broadcast inits), call
 *       @ref llk_math_eltwise_unary_sfpu_topk_xl_init<K, true> instead.
 */
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_reinit_fused_after_stamp() {
    topk_xl_configure_alu_for_transposes();
    sfpu::_topk_xl_reinit_macros_<true>();
}

/**
 * @brief Common SFPU init before @ref llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices: SFPU
 *        config register, ADDR_MOD_7 and the Dest counters. The phase programs its own ADDR_MOD_6.
 */
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices_init() { SFPU_UNARY_INIT(unused); }

/** @brief Set the index of every exact -inf value of an unfused survivor to 0xFFFFFFFF. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices(
    std::uint32_t dst_index, VectorMode vector_mode = VectorMode::None) {
    topk_xl_assert_span<2 * topk_xl_tiles_per_sequence<K>>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_large_indices_mark_neginf_indices_<K>(); }, vector_mode);
}

/** @brief Copy a K = 2048 unfused segment result from Dest tiles dst_index .. +3 to dst_index + 4 .. +7. */
template <std::uint32_t K>
inline void llk_math_eltwise_unary_sfpu_topk_large_indices_move_segment_result(std::uint32_t dst_index) {
    static_assert(K == 2048, "the segment-result move is a K = 2048 operation");
    topk_xl_assert_span<8>(dst_index);
    topk_xl_run(dst_index, [] { sfpu::_topk_large_indices_move_segment_result_(); });
}

}  // namespace ckernel
