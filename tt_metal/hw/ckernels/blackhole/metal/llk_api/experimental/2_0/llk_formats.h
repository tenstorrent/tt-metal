// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole 2.0 operand legality. Quasar has the same predicates (same names) in its own llk_formats.h, so the
// arch-agnostic compute headers (api/compute/experimental/2_0/*.h) check one predicate per rule. Rules that only
// restrict Quasar are static_asserts in Quasar's per-op LLK files instead. Constexpr only: included on every TRISC.

#include <cstdint>

#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "data_format_derive.h"  // infer_unpack_dst_format (register-format rebias)

namespace ckernel {
namespace experimental {

// clang-format off
/**
 * (internal) One tile's L1 size in 16-byte words, the size the host gives a tile of this format (tt::tile_size).
 * Blackhole uses it as the per-tile stride for absolute tile addressing (base + t*stride). The id-free stand-in for
 * the CB's fifo_page_size, which the shipping factories set to one tile's size. Geometry-exact for both branches, so
 * partial / tiny tiles stride correctly:
 *   * Block floats (Bfp8/Bfp4/Bfp2): a tile is [packed mantissas | shared-exponent section], scaled by
 *     geometry to match tt_metal Tile::get_tile_size -- mantissa bytes scale with storage width (Bfp8
 *     1 B/datum, Bfp4 1/2, Bfp2 1/4), exponent section is round_up(face_r_dim * total_num_faces, 16).
 *     (GET_L1_HEADERLESS_TILE_SIZE assumes a full 32x32 tile and is unsafe for a partial BFP tile.)
 *   * Linear formats (Float32/Float16/int): the geometry-exact datum-count size (SCALE_DATUM_SIZE >> 4).
 *
 * | Param Type | Name   | Description                       | Type        | Valid Range | Required |
 * |------------|--------|-----------------------------------|-------------|-------------|----------|
 * | Function   | format | Buffer L1 data format             | DataFormat  | N/A         | True     |
 * | Function   | shape  | Tile geometry                     | TensorShape | N/A         | True     |
 */
// clang-format on
constexpr std::uint32_t tile_stride_words(DataFormat format, TensorShape shape) {
    // The size macros are the legacy numeric-format path; convert the typed format once here.
    const std::uint32_t fmt = static_cast<std::uint32_t>(format);
    if (!IS_BFP_FORMAT(fmt)) {
        return SCALE_DATUM_SIZE(fmt, shape.total_tensor_size()) >> 4;
    }
    // Block-float tile size, generalized from Tile::get_tile_size to the tile geometry (partial BFP support).
    const std::uint32_t datums = shape.total_tensor_size();
    // Shared-exponent section: one exponent byte per face row across all faces, padded to the L1 word.
    // (== tt_metal round_up(face_shape[0] * num_faces, L1_ALIGNMENT).)
    const std::uint32_t exp_bytes =
        (static_cast<std::uint32_t>(shape.face_r_dim) * shape.total_num_faces() + 15u) & ~15u;
    std::uint32_t mantissa_bytes = datums;  // Bfp8/Bfp8_b: 1 byte per datum
    switch (masked_data_format(fmt)) {
        case to_underlying(DataFormat::Bfp4):
        case to_underlying(DataFormat::Bfp4_b): mantissa_bytes = datums >> 1; break;  // 4-bit mantissas
        case to_underlying(DataFormat::Bfp2):
        case to_underlying(DataFormat::Bfp2_b): mantissa_bytes = datums >> 2; break;  // 2-bit mantissas
        default: break;                                                               // Bfp8 / Bfp8_b
    }
    return round_up_l1_words(mantissa_bytes + exp_bytes);
}

/**
 * (internal) True iff the operand's REGISTER format (after fp32-dest-acc rebias) is 32-bit and must take
 * the unpack-to-dest A2D path. Called by llk_src_path_format and llk_direct_path_format below (and, through the
 * former, by llk_transpose_supported), so the same infer+is_32bit check is spelled once.
 */
template <DataFormat Format, bool is_fp32_dest_acc_en>
constexpr bool is_unpack_to_dest() {
    return is_32bit_format(ckernel::infer_unpack_dst_format(Format, is_fp32_dest_acc_en));
}

/**
 * (internal) True iff `f` is a block-float format (Bfp8/Bfp4/Bfp2, a- and b-exponent families).
 * The BH compute datapath only handles FULL-height (32-row) block-float tiles; partial-height block floats
 * are rejected at the copy/pack surfaces (silent-garbage otherwise). Typed wrapper over IS_BFP_FORMAT.
 */
constexpr bool is_block_float_format(DataFormat f) { return IS_BFP_FORMAT(static_cast<std::uint32_t>(f)); }

// Src path (unpack to SrcA): SrcA is 19 bits wide, so a 32-bit register format (Float32 at fp32 Dest, Int32,
// UInt32) cannot take it.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_src_path_format() {
    return !is_unpack_to_dest<F, is_fp32_dest_acc_en>();
}

// Direct path (unpack straight into Dest): the LLK unpacks to Dest only for a 32-bit register format.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_direct_path_format() {
    return is_unpack_to_dest<F, is_fp32_dest_acc_en>();
}

// 2.0 transpose_init / transpose_tile / transpose_block (the unpacker transposes on the way into SrcA): any Src-path
// format, with or without the transpose of faces, 1 or 4 faces per tile (num_faces is not looked at).
template <DataFormat F, bool is_fp32_dest_acc_en, bool transpose_of_faces = true, std::uint32_t num_faces = 4>
constexpr bool llk_transpose_supported() {
    return llk_src_path_format<F, is_fp32_dest_acc_en>();
}

// Dest-only transpose (transpose_dest_*): the 16-bit LLK form always swaps the faces too, so the in-face-only form
// (transpose_of_faces false) exists only at a 32-bit Dest.
template <bool transpose_of_faces, bool is_fp32_dest_acc_en>
constexpr bool llk_transpose_dest_supported() {
    return transpose_of_faces || is_fp32_dest_acc_en;
}

// Tile shapes the datapath handles for format F: sub-32-row (partial-height) block-float tiles produce garbage.
template <DataFormat F, TensorShape S>
constexpr bool llk_tile_supported() {
    return !(is_block_float_format(F) && is_partial_height(S));
}

// A block of `ntiles` Dest tiles fits one Dest section.
template <bool is_fp32_dest_acc_en, std::uint32_t ntiles>
constexpr bool llk_block_fits_dest() {
    return ntiles <= get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, DstTileShape::Tile32x32>();
}

// Data / scaler L1 formats of a reduce that swaps its Src registers (row SUM / AVG): the Src formats are programmed
// once at compute_kernel_hw_startup and not re-derived for the swap, so both operands need one format.
template <DataFormat DF, DataFormat SF>
constexpr bool llk_reduce_swap_formats() {
    return DF == SF;
}

// Matmul in0 / in1 tile-shape pair and output block the LLK supports.
template <TensorShape S0, TensorShape S1, std::uint32_t ct_dim, std::uint32_t rt_dim, std::uint32_t kt_dim>
constexpr bool llk_matmul_supported() {
    return true;
}

}  // namespace experimental
}  // namespace ckernel
