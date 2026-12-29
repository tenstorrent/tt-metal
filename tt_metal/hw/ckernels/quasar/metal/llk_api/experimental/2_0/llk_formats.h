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
// 32-bit Dest the packer reads Float32. Float16 is not supported: with one 16-bit float format, a 16-bit Dest always
// holds the output format the packer reads.

#include <cstdint>

#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "ckernel_trisc_common.h"

namespace ckernel {
namespace experimental {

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

// Tile shapes: every legal tile shape (each op's LLK init checks its own limits, e.g. 32x32 only).
template <DataFormat F, TensorShape S>
constexpr bool llk_tile_supported() {
    return true;
}

// Kernel input formats (hw_startup): Float16_b, or Float32 at a 32-bit Dest.
// FPU operand (SrcA/SrcB) L1 formats: Float16_b, Float32, and the 8-bit MX formats (Quasar has no Bfp8_b).
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_fpu_operand_format() {
    return F == DataFormat::Float16_b || F == DataFormat::Float32 || F == DataFormat::MxFp8R ||
           F == DataFormat::MxFp8P || F == DataFormat::MxInt8;
}

// Kernel input formats (hw_startup): any FPU operand format. Which op takes which is checked by that op.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_input_format() {
    return llk_fpu_operand_format<F, is_fp32_dest_acc_en>();
}

// Pack output formats: Float16_b, or Float32 at a 32-bit Dest.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_pack_format() {
    return F == DataFormat::Float16_b || (is_fp32_dest_acc_en && F == DataFormat::Float32);
}

// A block of `ntiles` Dest tiles fits one Dest section.
template <bool is_fp32_dest_acc_en, std::uint32_t ntiles>
constexpr bool llk_block_fits_dest() {
    return ntiles <= trisc::get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, trisc::DstTileShape::Tile32x32>();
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

/** @brief Packer input (Dest) format: Float32 with a 32-bit Dest, else the L1 format. */
template <LLKMemDescriptor D, bool EN_32BIT_DEST>
constexpr DataFormat pack_src_format() {
    return EN_32BIT_DEST ? DataFormat::Float32 : D.format;
}
}  // namespace llk_detail

}  // namespace experimental
}  // namespace ckernel
