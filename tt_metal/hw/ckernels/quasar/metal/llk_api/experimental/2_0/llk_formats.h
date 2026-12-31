// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 operand legality and register-format derivation. The predicates Blackhole shares (same names, its own
// llk_formats.h) are checked by the arch-agnostic compute headers (api/compute/experimental/2_0/*.h); the
// Quasar-only ones (input / pack / FPU operand formats, matmul shapes) are static_asserts in the Quasar
// per-op LLK files. Constexpr only: included on every TRISC.
//
// Register formats are the L1 format (no Quasar format-derivation table exists on device yet), so 2.0 operands are
// Float16_b, plus Float32 where it never enters SrcA/SrcB: unpack-to-dest copy and pack, at a 32-bit Dest. With a
// 32-bit Dest the packer reads Float32. FPU operands and the pack also take MX formats (Src and
// Dest hold Float16_b for them). Float16 is not supported: with one 16-bit float format, a 16-bit Dest always
// holds the output format the packer reads.

#include <cstdint>

#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "ckernel_trisc_common.h"

namespace ckernel {
namespace experimental {

// clang-format off
/**
 * (internal) One tile's L1 size in 16-byte words, the size the host gives a tile of this format (tt::tile_size).
 * Quasar uses it to turn a DataflowBuffer entry cursor into a tile index (an entry may hold several tiles). Linear
 * formats are datums x storage width; Mx formats are [one scale byte per 32-element block, padded to 16 B | elements
 * at the storage width]. 0 only for the Src-register-only formats (never in L1).
 *
 * | Param Type | Name   | Description                       | Type        | Valid Range | Required |
 * |------------|--------|-----------------------------------|-------------|-------------|----------|
 * | Function   | format | Buffer L1 data format             | DataFormat  | N/A         | True     |
 * | Function   | shape  | Tile geometry                     | TensorShape | N/A         | True     |
 */
// clang-format on
constexpr std::uint32_t tile_stride_words(DataFormat format, TensorShape shape) {
    const std::uint32_t n = shape.total_tensor_size();
    const std::uint32_t mx_scale_bytes = round_up_l1_words(n / 32u) * 16u;
    switch (format) {
        case DataFormat::Float32:
        case DataFormat::Tf32:
        case DataFormat::Int32: return round_up_l1_words(n * 4u);
        case DataFormat::Float16:
        case DataFormat::Float16_b:
        case DataFormat::Int16:
        case DataFormat::UInt16: return round_up_l1_words(n * 2u);
        case DataFormat::Fp8R:
        case DataFormat::Fp8P:
        case DataFormat::Int8:
        case DataFormat::UInt8: return round_up_l1_words(n);
        case DataFormat::Int4:
        case DataFormat::UInt4: return round_up_l1_words(n / 2u);
        case DataFormat::MxFp8R:
        case DataFormat::MxFp8P:
        case DataFormat::MxFp6R:
        case DataFormat::MxFp6P:
        case DataFormat::MxInt8: return round_up_l1_words(mx_scale_bytes + n);
        case DataFormat::MxFp4:
        case DataFormat::MxInt4: return round_up_l1_words(mx_scale_bytes + n / 2u);
        case DataFormat::MxInt2: return round_up_l1_words(mx_scale_bytes + n / 4u);
        default: return 0u;
    }
}

// Src path (unpack to SrcA, then an FPU datacopy): Float16_b only.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_src_path_format() {
    return F == DataFormat::Float16_b;
}

// Direct path (unpack straight into Dest): wired for Float32 at a 32-bit Dest (all 32 bits land in Dest).
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_direct_path_format() {
    return is_fp32_dest_acc_en && F == DataFormat::Float32;
}

// 2.0 transpose_init / transpose_tile / transpose_block: a Src-path format on a four-face tile, faces and within
// faces together (the unpacker has only that transpose; transpose_of_faces = false or a one-face tile stops the build).
template <DataFormat F, bool is_fp32_dest_acc_en, bool transpose_of_faces = true, std::uint32_t num_faces = 4>
constexpr bool llk_transpose_supported() {
    return transpose_of_faces && num_faces == 4 && llk_src_path_format<F, is_fp32_dest_acc_en>();
}

// Dest-only transpose (transpose_dest_*): both forms at either Dest width.
template <bool transpose_of_faces, bool is_fp32_dest_acc_en>
constexpr bool llk_transpose_dest_supported() {
    return true;
}

// Tile shapes: every legal tile shape (each op's LLK init checks its own limits, e.g. 32x32 only).
template <DataFormat F, TensorShape S>
constexpr bool llk_tile_supported() {
    return true;
}

// Kernel input formats (hw_startup): Float16_b, or Float32 at a 32-bit Dest.
// FPU operand (SrcA/SrcB) L1 formats: Float16_b, Float32, and the MX formats MxFp8R / MxFp8P / MxInt8 / MxFp6R /
// MxFp6P / MxFp4 / MxInt4 / MxInt2 (Quasar has no Bfp8_b).
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_fpu_operand_format() {
    return F == DataFormat::Float16_b || F == DataFormat::Float32 || F == DataFormat::MxFp8R ||
           F == DataFormat::MxFp8P || F == DataFormat::MxInt8 || F == DataFormat::MxFp6R || F == DataFormat::MxFp6P ||
           F == DataFormat::MxFp4 || F == DataFormat::MxInt4 || F == DataFormat::MxInt2;
}

// Kernel input formats (hw_startup): any FPU operand format. Which op takes which is checked by that op.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_input_format() {
    return llk_fpu_operand_format<F, is_fp32_dest_acc_en>();
}

// Pack output formats: Float16_b, an MX format, or Float32 at a 32-bit Dest.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_pack_format() {
    return F == DataFormat::Float16_b || is_mx_format(F) || (is_fp32_dest_acc_en && F == DataFormat::Float32);
}

// A block of `ntiles` Dest tiles fits one Dest section.
template <bool is_fp32_dest_acc_en, std::uint32_t ntiles>
constexpr bool llk_block_fits_dest() {
    return ntiles <= trisc::get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, trisc::DstTileShape::Tile32x32>();
}

// Data / scaler L1 formats of a reduce that swaps its Src registers (row SUM / AVG): any pair, the reduce init
// programs each Src register with the format of the operand that lands in it.
template <DataFormat DF, DataFormat SF>
constexpr bool llk_reduce_swap_formats() {
    return true;
}

// Matmul in0 / in1 tile-shape pair and output block the LLK supports.
template <TensorShape S0, TensorShape S1, std::uint32_t ct_dim, std::uint32_t rt_dim, std::uint32_t kt_dim>
constexpr bool llk_matmul_supported() {
    return ckernel::validate_matmul_tensor_shapes_(S0, S1) && (rt_dim <= ct_dim || kt_dim < 256);
}

namespace llk_detail {
/** @brief SrcA/SrcB register format an FPU operand's L1 format unpacks to (the host format table's rule): Float32
 * narrows to Tf32 at a 32-bit Dest, else to Float16_b; MX block floats expand to Float16_b. */
constexpr DataFormat src_format(const DataFormat f, const bool en_32bit_dest) {
    if (f == DataFormat::Float32) {
        return en_32bit_dest ? DataFormat::Tf32 : DataFormat::Float16_b;
    }
    return is_mx_format(f) ? DataFormat::Float16_b : f;
}

/** @brief Src register format of a matmul operand: the doubled MxFp4 format when both operands are MxFp4 (the matmul
 * then runs the LLK's 2x MOP; only where the architecture variant has that format), else @ref src_format. */
constexpr DataFormat matmul_src_format(const DataFormat f, const DataFormat other, const bool en_32bit_dest) {
    return (trisc::HAS_MXFP4_2X_SRC_FORMAT && f == DataFormat::MxFp4 && other == DataFormat::MxFp4)
               ? DataFormat::MxFp4_2x_B
               : src_format(f, en_32bit_dest);
}

/** @brief Packer input (Dest) format: Float32 with a 32-bit Dest, else the L1 format (Float16_b for an MX output:
 * the packer converts). */
template <LLKMemDescriptor D, bool EN_32BIT_DEST>
constexpr DataFormat pack_src_format() {
    if (EN_32BIT_DEST) {
        return DataFormat::Float32;
    }
    return is_mx_format(D.format) ? DataFormat::Float16_b : D.format;
}
}  // namespace llk_detail

}  // namespace experimental
}  // namespace ckernel
