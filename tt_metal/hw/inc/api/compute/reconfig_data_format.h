// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common_globals.h"
#include "sanitizer/api.h"
#include "api/compute/src_order.h"

#ifdef TRISC_PACK
#include <type_traits>
#include "llk_pack_common_api.h"
#include "llk_pack_tile_api.h"
#endif

namespace ckernel {

namespace detail {

// Shared implementation for the reconfig_data_format family. The public entry points pick is_tile_dim_reconfig_en
// (false for reconfig_data_format, true for reconfig_full_operand) and skip_int8 (false to re-derive the
// int8/unsigned state from the format, true for the _skip_int8 surface); every format-writing public function funnels
// through these helpers so the primary and _skip_int8 surfaces stay in lockstep.

// p_dim_stride_target is declared only on the unpack thread (via the unpack API header). This helper, and every other
// reference to that type, therefore lives under TRISC_UNPACK and is called only inside UNPACK((...)) -- which expands to
// nothing on the math/pack threads, so the type is never named there (naming it unconditionally breaks the math build).
#ifdef TRISC_UNPACK
constexpr p_dim_stride_target dim_stride_of(bool is_tile_dim_reconfig_en) {
    return is_tile_dim_reconfig_en ? p_dim_stride_target::FACE_ROW_MAJOR : p_dim_stride_target::IGNORE;
}
#endif

template <bool is_tile_dim_reconfig_en, bool skip_int8, bool is_fp32_dest_acc_en>
ALWI void reconfig_df_both(const uint32_t src_a_operand, const uint32_t src_b_operand) {
    UNPACK((llk_unpack_reconfig_data_format<is_fp32_dest_acc_en, dim_stride_of(is_tile_dim_reconfig_en), skip_int8>(
        src_a_operand, src_b_operand)));
    MATH((llk_math_reconfig_data_format<is_fp32_dest_acc_en, skip_int8>(src_a_operand, src_b_operand)));
}

template <bool is_tile_dim_reconfig_en, bool skip_int8, bool is_fp32_dest_acc_en>
ALWI void reconfig_df_both(
    const uint32_t src_a_old_operand,
    const uint32_t src_a_new_operand,
    const uint32_t src_b_old_operand,
    const uint32_t src_b_new_operand) {
    UNPACK((llk_unpack_reconfig_data_format<is_fp32_dest_acc_en, dim_stride_of(is_tile_dim_reconfig_en), skip_int8>(
        src_a_old_operand, src_a_new_operand, src_b_old_operand, src_b_new_operand)));
    MATH((llk_math_reconfig_data_format<is_fp32_dest_acc_en, skip_int8>(
        src_a_old_operand, src_a_new_operand, src_b_old_operand, src_b_new_operand)));
}

template <bool is_tile_dim_reconfig_en, bool skip_int8, bool is_fp32_dest_acc_en>
ALWI void reconfig_df_srca(const uint32_t srca_new_operand) {
    UNPACK(
        (llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, dim_stride_of(is_tile_dim_reconfig_en), skip_int8>(
            srca_new_operand)));
    MATH((llk_math_reconfig_data_format_srca<is_fp32_dest_acc_en, skip_int8>(srca_new_operand)));
}

template <bool is_tile_dim_reconfig_en, bool skip_int8, bool is_fp32_dest_acc_en>
ALWI void reconfig_df_srca(const uint32_t srca_old_operand, const uint32_t srca_new_operand) {
    UNPACK(
        (llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, dim_stride_of(is_tile_dim_reconfig_en), skip_int8>(
            srca_old_operand, srca_new_operand)));
    MATH((llk_math_reconfig_data_format_srca<is_fp32_dest_acc_en, skip_int8>(srca_old_operand, srca_new_operand)));
}

template <bool is_tile_dim_reconfig_en, bool skip_int8, bool is_fp32_dest_acc_en>
ALWI void reconfig_df_srcb(const uint32_t srcb_new_operand) {
    UNPACK(
        (llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, dim_stride_of(is_tile_dim_reconfig_en), skip_int8>(
            srcb_new_operand)));
    MATH((llk_math_reconfig_data_format_srcb<is_fp32_dest_acc_en, skip_int8>(srcb_new_operand)));
}

template <bool is_tile_dim_reconfig_en, bool skip_int8, bool is_fp32_dest_acc_en>
ALWI void reconfig_df_srcb(const uint32_t srcb_old_operand, const uint32_t srcb_new_operand) {
    UNPACK(
        (llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, dim_stride_of(is_tile_dim_reconfig_en), skip_int8>(
            srcb_old_operand, srcb_new_operand)));
    MATH((llk_math_reconfig_data_format_srcb<is_fp32_dest_acc_en, skip_int8>(srcb_old_operand, srcb_new_operand)));
}

// Shape-only helpers (UNPACK-only; no MATH half -- the math-side reconfig has no tile/face geometry). Named
// reconfig_ts_* (not reconfig_tile_shape_*) so they do not collide with the public reconfig_tile_shape* functions,
// mirroring the reconfig_df_* naming. Defined only off Quasar, where tile geometry is programmed at op init, not by
// reconfig -- so the whole geometry surface (reconfig_full_operand / reconfig_tile_shape) is compiled out there.
#ifndef ARCH_QUASAR
ALWI void reconfig_ts_both(const uint32_t src_a_operand, const uint32_t src_b_operand) {
    UNPACK((llk_unpack_reconfig_tile_shape_srca(src_a_operand)));
    UNPACK((llk_unpack_reconfig_tile_shape_srcb(src_b_operand)));
}

ALWI void reconfig_ts_both(
    const uint32_t src_a_old_operand,
    const uint32_t src_a_new_operand,
    const uint32_t src_b_old_operand,
    const uint32_t src_b_new_operand) {
    UNPACK((llk_unpack_reconfig_tile_shape_srca(src_a_old_operand, src_a_new_operand)));
    UNPACK((llk_unpack_reconfig_tile_shape_srcb(src_b_old_operand, src_b_new_operand)));
}

ALWI void reconfig_ts_srca(const uint32_t srca_new_operand) {
    UNPACK((llk_unpack_reconfig_tile_shape_srca(srca_new_operand)));
}

ALWI void reconfig_ts_srca(const uint32_t srca_old_operand, const uint32_t srca_new_operand) {
    UNPACK((llk_unpack_reconfig_tile_shape_srca(srca_old_operand, srca_new_operand)));
}

ALWI void reconfig_ts_srcb(const uint32_t srcb_new_operand) {
    UNPACK((llk_unpack_reconfig_tile_shape_srcb(srcb_new_operand)));
}

ALWI void reconfig_ts_srcb(const uint32_t srcb_old_operand, const uint32_t srcb_new_operand) {
    UNPACK((llk_unpack_reconfig_tile_shape_srcb(srcb_old_operand, srcb_new_operand)));
}
#endif

}  // namespace detail

// The reconfig_data_format family expresses *what* is being reconfigured through three intent-named entry points:
//
//   * reconfig_data_format  -- data format + tile size (tile/face geometry unchanged). The common, cheap case.
//   * reconfig_full_operand -- data format + tile size + tile/face geometry. Use when the new operand's tile or face
//                              shape differs from what is currently programmed.
//   * reconfig_tile_shape   -- tile size + tile/face geometry only, no format. Use when only the tile shape changes.
//
// The two format-writing entry points (reconfig_data_format, reconfig_full_operand) always re-derive the int8/unsigned
// state from the new format (Src{A,B}Unsigned on unpack, INT8_math_enabled on math), so a reconfig across an
// Int8/UInt8/Int32 boundary is handled automatically. reconfig_tile_shape writes neither format nor int8 state. The
// *_skip_int8 surface skips the int8 re-derivation for callers that know no int8 boundary is crossed and want to avoid
// the extra register write.
//
// The two-source overloads take operands in natural (icb0, icb1) order; src_order selects how they map onto SrcA/SrcB
// (SrcOrder::Reverse maps icb0 -> SrcB and icb1 -> SrcA, so matmul can pass its operands unswapped, matching
// compute_kernel_hw_startup). The srcA-only / srcB-only overloads reconfigure a single source and take no SrcOrder.
//
// Conditional (old, new) overloads compare operand descriptors, not hardware state. The old operand is the caller's
// claim about the current source configuration; a different buffer is valid only if its relevant descriptor fields
// are equivalent. A stale claim can skip a required reconfiguration. For compile-time-known operands/descriptors,
// the comparison can fold away. The format guard compares both unpack source and destination formats.
// The new-only overloads do not require knowledge of the old configuration, but still require the correct target
// operand -- including when restoring configuration after a temporary operation.
//
// NOTE(ARCH_QUASAR): On Quasar, buffer descriptors are programmed into the unpack MOP at op init. reconfig_data_format
// only reprograms THCON data formats (gasket), not the MOP. When operands or buffer descriptors change, call the op
// init again for the new operand pair before the next unpack operation. Because tile geometry lives in the MOP,
// reconfig_full_operand and reconfig_tile_shape do not exist on Quasar -- reprogram geometry by re-running the op init.

// ------------------------------------------------------------------------------------------------------------------
// reconfig_data_format -- data format + tile size, tile/face geometry unchanged.
// ------------------------------------------------------------------------------------------------------------------

/**
 * Reconfigures the srcA and srcB unpacker/math data formats for new operands, always re-deriving the int8/unsigned
 * state from the new formats. Operands are passed in natural (icb0, icb1) order; src_order selects how they map onto
 * SrcA/SrcB. Does not reprogram tile/face geometry -- use reconfig_full_operand when the tile shape also changes.
 */
template <SrcOrder src_order = SrcOrder::Regular, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format(const uint32_t icb0_new_operand, const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_df_both<false, false, is_fp32_dest_acc_en>(
        reverse ? icb1_new_operand : icb0_new_operand, reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Conditional variant of reconfig_data_format: reconfigures only the sources whose format differs between the old and
 * new operand. Operands are in natural (icb0, icb1) order and honor src_order as above.
 *
 * NOTE: like all conditional (old, new) reconfig overloads, this re-detects the operands' face geometry and updates it
 * when it differs (long-standing auto-detect behavior). The unconditional overload above never touches geometry.
 */
template <SrcOrder src_order = SrcOrder::Regular, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format(
    const uint32_t icb0_old_operand,
    const uint32_t icb0_new_operand,
    const uint32_t icb1_old_operand,
    const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_df_both<false, false, is_fp32_dest_acc_en>(
        reverse ? icb1_old_operand : icb0_old_operand,
        reverse ? icb1_new_operand : icb0_new_operand,
        reverse ? icb0_old_operand : icb1_old_operand,
        reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Reconfigures the srcA data format for a new operand, always re-deriving the int8/unsigned state from the new format.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srca(const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srca<false, false, is_fp32_dest_acc_en>(srca_new_operand);
}

/**
 * Reconfigures the srcA data format only if the new operand's format differs from the old one. See the conditional
 * geometry note on reconfig_data_format(old, new, ...).
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srca(const uint32_t srca_old_operand, const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srca<false, false, is_fp32_dest_acc_en>(srca_old_operand, srca_new_operand);
}

/**
 * Reconfigures the srcB data format for a new operand, always re-deriving the int8/unsigned state from the new format.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srcb(const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srcb<false, false, is_fp32_dest_acc_en>(srcb_new_operand);
}

/**
 * Reconfigures the srcB data format only if the new operand's format differs from the old one. See the conditional
 * geometry note on reconfig_data_format(old, new, ...).
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srcb(const uint32_t srcb_old_operand, const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srcb<false, false, is_fp32_dest_acc_en>(srcb_old_operand, srcb_new_operand);
}

#ifndef ARCH_QUASAR
// ------------------------------------------------------------------------------------------------------------------
// reconfig_full_operand -- data format + tile size + tile/face geometry. Wormhole/Blackhole only (see NOTE above).
// ------------------------------------------------------------------------------------------------------------------

/**
 * Reconfigures the srcA and srcB unpacker/math data formats AND tile/face geometry for new operands, always
 * re-deriving the int8/unsigned state from the new formats. Use when the new operands' tile or face shape differs from
 * what is currently programmed. Operands are in natural (icb0, icb1) order and honor src_order.
 */
template <SrcOrder src_order = SrcOrder::Regular, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_full_operand(const uint32_t icb0_new_operand, const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_df_both<true, false, is_fp32_dest_acc_en>(
        reverse ? icb1_new_operand : icb0_new_operand, reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Conditional variant of reconfig_full_operand: reconfigures only the sources whose format differs between the old and
 * new operand, reprogramming their tile/face geometry. Operands are in natural (icb0, icb1) order.
 */
template <SrcOrder src_order = SrcOrder::Regular, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_full_operand(
    const uint32_t icb0_old_operand,
    const uint32_t icb0_new_operand,
    const uint32_t icb1_old_operand,
    const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_df_both<true, false, is_fp32_dest_acc_en>(
        reverse ? icb1_old_operand : icb0_old_operand,
        reverse ? icb1_new_operand : icb0_new_operand,
        reverse ? icb0_old_operand : icb1_old_operand,
        reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Reconfigures the srcA data format and tile/face geometry for a new operand, re-deriving the int8/unsigned state.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_full_operand_srca(const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srca<true, false, is_fp32_dest_acc_en>(srca_new_operand);
}

/**
 * Reconfigures the srcA data format and tile/face geometry only if the new operand's format differs from the old one.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_full_operand_srca(const uint32_t srca_old_operand, const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srca<true, false, is_fp32_dest_acc_en>(srca_old_operand, srca_new_operand);
}

/**
 * Reconfigures the srcB data format and tile/face geometry for a new operand, re-deriving the int8/unsigned state.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_full_operand_srcb(const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srcb<true, false, is_fp32_dest_acc_en>(srcb_new_operand);
}

/**
 * Reconfigures the srcB data format and tile/face geometry only if the new operand's format differs from the old one.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_full_operand_srcb(const uint32_t srcb_old_operand, const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srcb<true, false, is_fp32_dest_acc_en>(srcb_old_operand, srcb_new_operand);
}

// ------------------------------------------------------------------------------------------------------------------
// reconfig_tile_shape -- tile size + tile/face geometry only, no format. UNPACK-only. Wormhole/Blackhole only.
// ------------------------------------------------------------------------------------------------------------------

/**
 * Reprograms only the srcA and srcB unpacker tile size and face geometry (x-dim, num_faces) for new operands, leaving
 * the data formats (and int8 state) untouched. Use when only the tile shape changes. Operands are in natural
 * (icb0, icb1) order and honor src_order.
 *
 * @note The format-derived ch1 strides are unchanged (a shape-only change does not alter them). A face_r_dim change
 *       additionally requires re-running the op init (it programs the unpacker ADC X-end); a num_faces-only change is
 *       fully handled here.
 */
template <SrcOrder src_order = SrcOrder::Regular>
ALWI void reconfig_tile_shape(const uint32_t icb0_new_operand, const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_ts_both(
        reverse ? icb1_new_operand : icb0_new_operand, reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Conditional variant of reconfig_tile_shape: reprograms srcA/srcB tile size and face geometry only for the sources
 * whose geometry (or CB) changed between the old and new operand. Operands are in natural (icb0, icb1) order.
 */
template <SrcOrder src_order = SrcOrder::Regular>
ALWI void reconfig_tile_shape(
    const uint32_t icb0_old_operand,
    const uint32_t icb0_new_operand,
    const uint32_t icb1_old_operand,
    const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_ts_both(
        reverse ? icb1_old_operand : icb0_old_operand,
        reverse ? icb1_new_operand : icb0_new_operand,
        reverse ? icb0_old_operand : icb1_old_operand,
        reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Reprograms only the srcA unpacker tile size and face geometry for a new operand, leaving the format untouched.
 */
ALWI void reconfig_tile_shape_srca(const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_ts_srca(srca_new_operand);
}

/**
 * Reprograms the srcA unpacker tile size and face geometry only if the new operand's geometry (or CB) differs.
 */
ALWI void reconfig_tile_shape_srca(const uint32_t srca_old_operand, const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_ts_srca(srca_old_operand, srca_new_operand);
}

/**
 * Reprograms only the srcB unpacker tile size and face geometry for a new operand, leaving the format untouched.
 */
ALWI void reconfig_tile_shape_srcb(const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_ts_srcb(srcb_new_operand);
}

/**
 * Reprograms the srcB unpacker tile size and face geometry only if the new operand's geometry (or CB) differs.
 */
ALWI void reconfig_tile_shape_srcb(const uint32_t srcb_old_operand, const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_ts_srcb(srcb_old_operand, srcb_new_operand);
}
#endif  // !ARCH_QUASAR

// ------------------------------------------------------------------------------------------------------------------
// reconfig_data_format_skip_int8 -- like reconfig_data_format, but skips re-deriving the int8/unsigned state. Use only
// when the caller knows the reconfig never crosses an Int8/UInt8/Int32 boundary and wants to avoid the extra register
// write. Tile/face geometry is left unchanged.
// ------------------------------------------------------------------------------------------------------------------

/**
 * Same as reconfig_data_format, but skips re-deriving the int8/unsigned state. Use only when the caller knows the
 * reconfig never crosses an Int8/UInt8/Int32 boundary and wants to avoid the extra register write.
 */
template <SrcOrder src_order = SrcOrder::Regular, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_skip_int8(const uint32_t icb0_new_operand, const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_df_both<false, true, is_fp32_dest_acc_en>(
        reverse ? icb1_new_operand : icb0_new_operand, reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * Conditional variant of reconfig_data_format_skip_int8: reconfigures only sources whose format differs, without
 * re-deriving the int8/unsigned state.
 */
template <SrcOrder src_order = SrcOrder::Regular, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_skip_int8(
    const uint32_t icb0_old_operand,
    const uint32_t icb0_new_operand,
    const uint32_t icb1_old_operand,
    const uint32_t icb1_new_operand) {
    LLK_SAN_FUNCTION();
    constexpr bool reverse = (src_order == SrcOrder::Reverse);
    detail::reconfig_df_both<false, true, is_fp32_dest_acc_en>(
        reverse ? icb1_old_operand : icb0_old_operand,
        reverse ? icb1_new_operand : icb0_new_operand,
        reverse ? icb0_old_operand : icb1_old_operand,
        reverse ? icb0_new_operand : icb1_new_operand);
}

/**
 * reconfig_data_format_srca without re-deriving the int8/unsigned state. See reconfig_data_format_skip_int8.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srca_skip_int8(const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srca<false, true, is_fp32_dest_acc_en>(srca_new_operand);
}

/**
 * Conditional srcA reconfig without re-deriving the int8/unsigned state. See reconfig_data_format_skip_int8.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srca_skip_int8(const uint32_t srca_old_operand, const uint32_t srca_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srca<false, true, is_fp32_dest_acc_en>(srca_old_operand, srca_new_operand);
}

/**
 * reconfig_data_format_srcb without re-deriving the int8/unsigned state. See reconfig_data_format_skip_int8.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srcb_skip_int8(const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srcb<false, true, is_fp32_dest_acc_en>(srcb_new_operand);
}

/**
 * Conditional srcB reconfig without re-deriving the int8/unsigned state. See reconfig_data_format_skip_int8.
 */
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void reconfig_data_format_srcb_skip_int8(const uint32_t srcb_old_operand, const uint32_t srcb_new_operand) {
    LLK_SAN_FUNCTION();
    detail::reconfig_df_srcb<false, true, is_fp32_dest_acc_en>(srcb_old_operand, srcb_new_operand);
}

// clang-format off
/**
 * Reconfigures the packer output data format by specifying the CB ID of the new operand. This function
 * call performs the reconfiguration regardless of the data format of the old operand. On Blackhole it writes only the packer config
 * fields that the kernel's pack output formats change, and it writes nothing (no drain either) in two cases: every pack output of
 * the kernel has one format pair and face count, or a constant new_cb_id names the output whose configuration is live (the last
 * constant output or one with the same formats and tile geometry, with no other pack config writer since). A kernel that writes
 * packer fields by hand does not get them back from this call in those cases (see pack_reconfig_forget_live).
 *
 * NOTE(ARCH_QUASAR): On Quasar, buffer descriptors are programmed at op init. pack_reconfig_data_format
 * only reprograms THCON IN_DATA_FORMAT (gasket), not the MOP or buffer descriptors. When the pack output
 * operand changes, call pack_init(new_cb_id) before pack_tile.
 *
 * NOTE: Packer reconfiguration functions are used similarly to the initialization function, in a sense
 * that they are called before the call to the packer function that uses the new configuration. It is
 * recommended to call this function right after other op-specific initialization functions.
 *
 * Return value: None
 *
 * | Param Type | Name                    | Description                   | Type     | Valid Range | Required |
 * |------------|-------------------------|-------------------------------|----------|-------------|----------|
 * | Template   | is_tile_dim_reconfig_en | Toggle tile reconfiguration   | bool     | true/false  | False    |
 * | Template   | is_fp32_dest_acc_en     | FP32 dest accumulation mode   | bool     | true/false  | False    |
 * | Function   | new_cb_id               | New data format operand value | uint32_t | Any         | True     |
 */
// clang-format on
template <bool is_tile_dim_reconfig_en = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void pack_reconfig_data_format(const uint32_t new_cb_id) {
    LLK_SAN_FUNCTION();
#ifdef ARCH_QUASAR
    static_assert(
        !is_tile_dim_reconfig_en,
        "Quasar pack reconfig does not support tile-dimension changes; call pack_init instead");
    PACK((llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(new_cb_id)));
#else
    PACK((llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(new_cb_id)));
    if constexpr (is_tile_dim_reconfig_en) {
        PACK((llk_pack_init<PackMode::Default, false /* zero_output */, true /* skip_addrmod_config */>(new_cb_id)));
    }
#endif
}

/**
 * Forgets the live pack output, so the next constant-output pack_reconfig_data_format(cb) to it writes the
 * configuration again. Call it before a pack_reconfig_data_format after code that writes pack config fields by hand. It
 * acts on the live-output skip only: where every pack output of the kernel has one format pair and face count the
 * reconfigure writes nothing, and the fields that the kernel's formats keep the same for every output (the exponent
 * threshold, the Lf8 exponent bit, the DEST accumulation format and the packer strides) are never rewritten by a
 * reconfigure. A kernel that changes any of those by hand puts it back by hand; PCK_DEST_RD_CTRL is written by every
 * reconfigure that is not skipped whole. No op where the pack does not track a live output.
 */
ALWI void pack_reconfig_forget_live() { PACK((llk_pack_live_forget())); }

// clang-format off
/**
 * Reconfigures the packer output data format by specifying the CB IDs of the old and new operands.
 * This function internally calls the reconfiguration function with the new CB ID, but before it does so,
 * it checks if the old and new data formats are different. If they are the same, it does not perform
 * the reconfiguration. This function is useful when you want to ensure that the packer only reconfigures
 * when different data format is wanted, avoiding unnecessary reconfiguration overhead. On Blackhole a call with different data
 * formats reconfigures as pack_reconfig_data_format(new_cb_id) does, including its live-output skip.
 *
 * NOTE(ARCH_QUASAR): See pack_reconfig_data_format(new_cb_id). Call pack_init(new_cb_id) before pack_tile
 * when switching pack output operand.
 *
 * NOTE: Packer reconfiguration functions are used similarly to the initialization function, in a sense
 * that they are called before the call to the packer function that uses the new configuration. It is
 * recommended to call this function right after other op-specific initialization functions.
 *
 * Return value: None
 *
 * | Param Type | Name                    | Description                        | Type     | Valid Range | Required |
 * |------------|-------------------------|------------------------------------|----------|-------------|----------|
 * | Template   | is_tile_dim_reconfig_en | Toggle tile reconfiguration        | bool     | true/false  | False    |
 * | Template   | is_fp32_dest_acc_en     | FP32 dest accumulation mode        | bool     | true/false  | False    |
 * | Function   | old_cb_id               | Previous data format operand value | uint32_t | Any         | True     |
 * | Function   | new_cb_id               | New data format operand value      | uint32_t | Any         | True     |
 */
// clang-format on
template <bool is_tile_dim_reconfig_en = false, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void pack_reconfig_data_format(const uint32_t old_cb_id, const uint32_t new_cb_id) {
    LLK_SAN_FUNCTION();
#ifdef ARCH_QUASAR
    static_assert(
        !is_tile_dim_reconfig_en,
        "Quasar pack reconfig does not support tile-dimension changes; call pack_init instead");
    PACK((llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(old_cb_id, new_cb_id)));
#else
    PACK((llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(old_cb_id, new_cb_id)));
    if constexpr (is_tile_dim_reconfig_en) {
        PACK((llk_pack_init<PackMode::Default, false /* zero_output */, true /* skip_addrmod_config */>(new_cb_id)));
    }
#endif
}

#if defined(TRISC_PACK)
// The output as the front end sees it: its id for a constant, PACK_RECONFIG_CB_NONE for one known only at run time.
constexpr std::uint32_t PACK_RECONFIG_CB_NONE = 0xFFFFFFFF;

template <typename T>
constexpr std::uint32_t pack_reconfig_cb_id(const T& cb) {
    if constexpr (std::is_convertible_v<T, std::uint32_t>) {
        return static_cast<std::uint32_t>(cb);
    } else {
        return PACK_RECONFIG_CB_NONE;
    }
}

// pack_reconfig_data_format(cb) with the output's id taken by the front end: a constant output reconfigures with
// immediates (llk_pack_reconfig_data_format_ct), any other calls pack_reconfig_data_format(new_cb).
template <std::uint32_t cb_id, std::size_t mark = 0, typename T>
ALWI void pack_reconfig_data_format_cb(const T& new_cb) {
    if constexpr (cb_id != PACK_RECONFIG_CB_NONE) {
        LLK_SAN_FUNCTION();
        PACK((llk_pack_reconfig_data_format_ct<DST_ACCUM_MODE, cb_id>()));
    } else {
        pack_reconfig_data_format(new_cb);
    }
}

// pack_reconfig_data_format(old_cb, new_cb) with both ids taken by the front end: a constant new output checks the
// output formats and reconfigures with immediates (llk_pack_reconfig_data_format_ct2), any other calls
// pack_reconfig_data_format(old_cb, new_cb).
template <std::uint32_t old_id, std::uint32_t new_id, std::size_t mark = 0, typename A, typename B>
ALWI void pack_reconfig_data_format_cb2(const A& old_cb, const B& new_cb) {
    if constexpr (new_id != PACK_RECONFIG_CB_NONE && old_id != PACK_RECONFIG_CB_NONE) {
        LLK_SAN_FUNCTION();
        PACK((llk_pack_reconfig_data_format_ct2<DST_ACCUM_MODE, old_id, new_id>()));
    } else if constexpr (new_id != PACK_RECONFIG_CB_NONE && std::is_convertible_v<A, std::uint32_t>) {
        LLK_SAN_FUNCTION();
        PACK((llk_pack_reconfig_data_format_ct2<DST_ACCUM_MODE, new_id>(static_cast<std::uint32_t>(old_cb))));
    } else {
        pack_reconfig_data_format(old_cb, new_cb);
    }
}
#endif

}  // namespace ckernel

// Not in a kernel that includes the id-free (2.0) compute API (experimental/2_0/internal/no_call_site_macros.h).
#if defined(ARCH_BLACKHOLE) && defined(TRISC_PACK) && !defined(CKERNEL_NO_CALL_SITE_MACROS)
// Lets pack_reconfig_data_format(cb) and (old_cb, new_cb) calls with a constant output reach the immediate
// reconfigure; other arities pass through.
#define PACK_RECONFIG_NARGS_(a1, a2, a3, a4, n, ...) n
#define PACK_RECONFIG_NARGS(...) PACK_RECONFIG_NARGS_(__VA_ARGS__, 4, 3, 2, 1, 0)
#define PACK_RECONFIG_CAT_(a, b) a##b
#define PACK_RECONFIG_CAT(a, b) PACK_RECONFIG_CAT_(a, b)
#define PACK_RECONFIG_ID(cb)                                                                                      \
    (__builtin_constant_p(::ckernel::pack_reconfig_cb_id(cb)) ? ::ckernel::pack_reconfig_cb_id(cb)               \
                                                               : ::ckernel::PACK_RECONFIG_CB_NONE)
// The second template argument marks the output of each reconfigure for the pack (llk_pack_live_one_format): 256 + its
// id, 256 + 0xFF for a run-time one. A qualified call still expands to a name.
#define PACK_RECONFIG_MARK(cb)                                                  \
    (0 * sizeof(::ckernel::packer::llk_pack_out_set<                            \
                ::ckernel::packer::LLK_PACK_MARK_BASE +                                            \
                    (PACK_RECONFIG_ID(cb) == ::ckernel::PACK_RECONFIG_CB_NONE                      \
                         ? ::ckernel::packer::LLK_PACK_MARK_RUNTIME                                \
                         : static_cast<int>(PACK_RECONFIG_ID(cb)))>))
#define PACK_RECONFIG_CALL_1(cb) pack_reconfig_data_format_cb<PACK_RECONFIG_ID(cb), PACK_RECONFIG_MARK(cb)>(cb)
#define PACK_RECONFIG_CALL_2(old_cb, new_cb)                                                                       \
    pack_reconfig_data_format_cb2<PACK_RECONFIG_ID(old_cb), PACK_RECONFIG_ID(new_cb), PACK_RECONFIG_MARK(new_cb)>( \
        old_cb, new_cb)
#define PACK_RECONFIG_CALL_3(...) pack_reconfig_data_format(__VA_ARGS__)
#define PACK_RECONFIG_CALL_4(...) pack_reconfig_data_format(__VA_ARGS__)
#define pack_reconfig_data_format(...) PACK_RECONFIG_CAT(PACK_RECONFIG_CALL_, PACK_RECONFIG_NARGS(__VA_ARGS__))(__VA_ARGS__)
#endif
