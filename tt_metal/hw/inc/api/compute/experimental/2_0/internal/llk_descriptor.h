// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "tensor_shape.h"                // ckernel::TensorShape + geometry helpers
#include "api/compute/common_globals.h"  // DataFormat enum + ckernel_defs macros (IS_BFP_FORMAT, SCALE_DATUM_SIZE, ...)

// =====================================================================================================
// INTERNAL (NOT user-facing). The compile-time descriptor + per-tile stride math consumed by the LLK layer
// AND the compute-op layer. Kernel authors never touch this header -- they use LLKOperand (llk_operand.h).
//
//   * LLKMemDescriptor -- the compile-time "sticky note" the LLK ops consume as an NTTP (buffer L1 data
//     format + tile geometry). Passed as a non-type template parameter (-ftt-nttp) so the per-format
//     switches / register writes / asserts fold and DCE away.
//   * tile_stride_words -- one tile's L1 size (in 16-byte words). It depends on the architecture's formats, so it
//     is defined in each architecture's experimental/2_0/llk_formats.h.
//
// The register-side format is NOT carried (derived inside the LLK from `format`); there is NO CB id and NO
// knowledge of the source (CB / DataflowBuffer / Scratchpad / LocalTensorAccessor).
// =====================================================================================================

namespace ckernel {
namespace experimental {

/**
 * (internal) The compile-time descriptor the LLK APIs accept as an NTTP: buffer L1 format + tile geometry.
 * `format` is what the unpacker reads / the packer writes; `shape` is the tile geometry (derive num_faces /
 * tile dims via the TensorShape helpers).
 */
struct LLKMemDescriptor {
    DataFormat format;  // buffer L1 format (what the unpacker reads / the packer writes)
    TensorShape shape;  // tile geometry; derive num_faces / tile dims via TensorShape helpers
};

// Round up to the 16-byte L1 word granularity (matches tt_metal's L1_ALIGNMENT on Blackhole).
constexpr std::uint32_t round_up_l1_words(std::uint32_t bytes) { return (bytes + 15u) >> 4; }

// NOTE (matmul partial_face): the id-free matmul computes partial_face inline at its two call sites, NOT via
// a shared helper, because UNPACK and MATH use DIFFERENT thresholds:
//   * MATH  (llk_math_matmul.h):       partial_face = (shape.total_row_dim() < FACE_R_DIM).
//   * UNPACK (llk_unpack_AB_matmul.h): partial_face = (shape.total_row_dim() < TILE_R_DIM), matching the
//     host-side Tile::partial_face (tile height < TILE_HEIGHT) via get_operand_partial_face().
// A one-face-high operand (total_row_dim() == 16) is thus partial-face to the unpacker (16 < 32) but
// full-face to the math (16 == FACE_R_DIM, not <). Matmul per-tile L1 size is tile_stride_words.

// -----------------------------------------------------------------------------------------------------
// Compile-time contract helpers. With no CB id, the legality the CB descriptor used to guarantee is
// re-established as static_asserts on the operand geometry NTTPs, firing at the user's call site.
// -----------------------------------------------------------------------------------------------------

/**
 * (internal) True iff the tile shape is one the HW can address: face_r_dim in {1,2,4,8,16}, face_c_dim == 16
 * (always 16 in hardware), the face grid within HW limits (num_faces_r_dim / num_faces_c_dim each in {1,2},
 * i.e. MAX_NUM_FACES_R_DIM / MAX_NUM_FACES_C_DIM), and total faces in {1,2,4}. Superset of the canonical
 * runtime validator ckernel::validate_tensor_shape_tile_dependent_ops_ (tensor_shape.h), including its rule that
 * more than one face row needs full 16-row faces; it adds the per-axis
 * face-grid bound the runtime validator omits, so shapes like {16,16,4,1} / {16,16,1,4} (a 64x16 / 16x64 tile
 * that exceeds the 32x32 limit yet has total_num_faces()==4) are rejected here rather than silently addressed.
 * constexpr so it is usable in the compute-op static_asserts. `s`: the tile geometry to check.
 */
constexpr bool is_legal_tile_shape(TensorShape s) {
    const bool grid =
        (s.num_faces_r_dim == 1 || s.num_faces_r_dim == 2) && (s.num_faces_c_dim == 1 || s.num_faces_c_dim == 2);
    const std::uint8_t nf = s.total_num_faces();
    return is_valid_face_r_dim(s.face_r_dim) && (s.face_c_dim == 16) && grid && (nf == 1 || nf == 2 || nf == 4) &&
           (s.num_faces_r_dim == 1 || s.face_r_dim == 16);
}

// Full 32x32 tile (tilize / untilize: tiny tiles need the strided buffer descriptor, not wired up yet).
constexpr bool is_32x32(TensorShape s) {
    return is_legal_tile_shape(s) && s.total_num_faces() == 4 && s.face_r_dim == 16;
}

/**
 * (internal) True iff `f` is a 32-bit data format: Float32, Int32, or UInt32 on an architecture that has it
 * (is_uint32_format is false where the DataFormat enum has no UInt32). One definition for every architecture; what
 * follows from it (which unpack path such a format takes) differs per architecture, see each llk_formats.h.
 */
constexpr bool is_32bit_format(DataFormat f) {
    return f == DataFormat::Float32 || f == DataFormat::Int32 || is_uint32_format(f);
}

/**
 * (internal) True iff the tile has fewer than 32 rows (partial tile height). For block-float formats a
 * partial-height tile does not flow correctly through the BH compute datapath; use with is_block_float_format
 * to reject that combination at compile time.
 */
constexpr bool is_partial_height(TensorShape s) { return s.total_row_dim() < TILE_R_DIM; }

}  // namespace experimental
}  // namespace ckernel
