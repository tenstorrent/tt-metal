// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "experimental/2_0/llk_formats.h"  // per-arch operand legality (llk_*_format)

#ifdef TRISC_MATH
#include "experimental/2_0/llk_math_unary_datacopy.h"
#endif

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_A.h"
#endif

// =====================================================================================================
// Id-free (2.0) transpose: transposes one input tile into DST through SrcA (the unpacker transposes faces and
// within each face, then an FPU A2D datacopy; 8-bit integer formats use the int-FPU reconstruct). Takes a single
// input LLKOperand (format + tile geometry as NTTPs). Legal formats come from the arch's llk_transpose_supported.
//
// Dest-only transpose (both architectures): transpose_dest_init / transpose_dest_tile transpose a tile that already
// sits in Dest, in place, at the kernel's Dest width (DST_ACCUM_MODE). It is the route for a format the unpacker
// transpose does not take (the arch's llk_transpose_supported is false): unpack to Dest under one borrow, then
// transpose there:
//   copy_direct_to_dest_init(src);
//   experimental::tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
//   copy_direct_to_dest_block<ct_dim, rt_dim>(src, start_itile, start_idst);
//   experimental::tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
//   transpose_dest_init();
//   transpose_dest_tile(idst);  // per Dest tile
// and for a tile any math op left in Dest (the legacy transpose_wh_dest), e.g. after copy_src_to_dest_block.
// =====================================================================================================

namespace ckernel {
namespace experimental {

namespace detail {

// Legality: the arch's llk_transpose_supported names the formats, the forms and the face counts its unpacker
// transposes on the way into SrcA. Only 16-row faces, 1 or 4 per tile (Quasar: 4), are transposed.
template <DataFormat Format, TensorShape Shape, bool transpose_of_faces = true>
constexpr void transpose_check() {
    static_assert(
        Shape.face_r_dim == 16 && Shape.face_c_dim == 16 &&
            (Shape.total_num_faces() == 1 || Shape.total_num_faces() == 4),
        "transpose: the unpacker transposes only 16x16 faces, 1 or 4 per tile (32x32 or 16x16 tiles).");
    static_assert(
        llk_transpose_supported<Format, DST_ACCUM_MODE, transpose_of_faces, Shape.total_num_faces()>(),
        "transpose: this format, transpose_of_faces = false, or a 16x16 tile is not supported on this architecture "
        "(see llk_transpose_supported in its llk_formats.h). For a format that unpacks straight to Dest: "
        "copy_direct_to_dest_block under one experimental::tile_regs_borrow, then transpose_dest_tile.");
}

}  // namespace detail

// clang-format off
/**
 * Init for transpose_tile / transpose_block: the unpacker transposes faces and within each face into SrcA, then an
 * FPU A2D datacopy moves the tile into DST. 8-bit integer formats (Int8/UInt8) take the int-FPU (ELWADD) A2D
 * reconstruct. Takes an LLKOperand whose data format + tile geometry are NTTPs (deduced from the argument).
 * compute_kernel_hw_startup must already have run once.
 *
 * Any format the arch's llk_transpose_supported accepts (see its llk_formats.h). Any other format is rejected at
 * compile time; one that unpacks straight to Dest goes there instead (copy_direct_to_dest_block under one
 * experimental::tile_regs_borrow) and is transposed with transpose_dest_tile (see the file header). 32x32 or 16x16
 * tiles only (16-row faces, 1 or 4 faces); Quasar: 32x32 only.
 *
 * transpose_of_faces = false: every 16x16 face is transposed in place and the faces keep their positions (the legacy
 * copy_init(cb, transpose = 0, transpose_within_16x16_face = true)); transpose_tile / transpose_block then run that
 * form until the next init of unpacker A. Rejected at compile time where llk_transpose_supported does not take it.
 *
 * | Param Type | Name                | Description                                                  | Type        | Valid Range                  | Required |
 * |------------|---------------------|--------------------------------------------------------------|-------------|------------------------------|----------|
 * | Template   | transpose_of_faces  | Also swap the faces (the full tile transpose)                | bool        | {true, false}                | False    |
 * | Template   | Format              | Buffer L1 data format (deduced from the LLKOperand argument) | DataFormat  | llk_transpose_supported      | True     |
 * | Template   | Shape               | Tile geometry (deduced from the LLKOperand argument)         | TensorShape | 32x32, 16x16 (Quasar: 32x32) | True     |
 * | Function   | src                 | The source L1 operand (format + shape + base address)        | LLKOperand  | N/A                          | True     |
 */
// clang-format on
template <bool transpose_of_faces = true, DataFormat Format, TensorShape Shape>
ALWI void transpose_init(LLKOperand<Format, Shape> src) {
    detail::transpose_check<Format, Shape, transpose_of_faces>();
    // Low-nibble compare intentionally matches both signed Int8 (14) and unsigned UInt8 (30 -> low nibble
    // 0xE): both 8-bit integer formats need the int-FPU (ELWADD) A2D reconstruct path.
    constexpr bool is_8bit_int =
        (static_cast<std::uint8_t>(Format) & 0xf) == static_cast<std::uint8_t>(DataFormat::Int8);
    UNPACK((llk_unpack_A_init<
            LLKOperand<Format, Shape>::descriptor,
            DST_ACCUM_MODE,
            BroadcastType::NONE,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE>(
        transpose_of_faces, true /*within_face_16x16_transpose*/, src.l1_address)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<Format, Shape>::descriptor,
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          is_8bit_int /*is_int_fpu_en*/>()));
}

// clang-format off
/**
 * Performs a 32x32 transpose *B[w,h] = A[h,w]* on tile `itile` of the L1 region described by the LLKOperand,
 * through SrcA, and writes the result to DST[idst]. DST must be in the acquired state (tile_regs_acquire). Pair
 * with transpose_init. Blocking; compute engine only.
 *
 * | Param Type | Name                | Description                                                   | Type        | Valid Range                                    | Required |
 * |------------|---------------------|---------------------------------------------------------------|-------------|------------------------------------------------|----------|
 * | Template   | Format              | Buffer L1 data format (deduced from the LLKOperand argument)  | DataFormat  | llk_transpose_supported                        | True     |
 * | Template   | Shape               | Tile geometry (deduced from the LLKOperand argument)          | TensorShape | 32x32, 16x16 (Quasar: 32x32)                   | True     |
 * | Function   | src                 | The source L1 operand (format + shape + base address)        | LLKOperand  | N/A                                            | True     |
 * | Function   | itile               | Index of the tile A within `src`, relative to its base address| uint32_t    | N/A                                            | True     |
 * | Function   | idst                | Index of the tile in DST REG for the result B                 | uint32_t    | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void transpose_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t idst) {
    detail::transpose_check<Format, Shape>();
    UNPACK((
        llk_unpack_A<LLKOperand<Format, Shape>::descriptor, DST_ACCUM_MODE, BroadcastType::NONE, false /*acc_to_dest*/>(
            detail::tile_address(src, itile))));
    MATH((llk_math_eltwise_unary_datacopy<
          LLKOperand<Format, Shape>::descriptor,
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE>(idst)));
}

// clang-format off
/**
 * ct_dim x rt_dim block: tile start_itile + i of `src` is transposed into DST slot start_idst + i. Loop form of
 * transpose_tile. Requires transpose_init and an acquired DST. No tails: the block divides the full dim, so every
 * block op covers the same tile count.
 *
 * | Param Type | Name                | Description                                                       | Type       | Valid Range                          | Required |
 * |------------|---------------------|-------------------------------------------------------------------|------------|--------------------------------------|----------|
 * | Template   | ct_dim / rt_dim     | Block columns / rows (tiles)                                      | uint32_t   | ct_dim * rt_dim <= acquired DST size | True     |
 * | Function   | src                 | The source L1 operand (format + shape + base address)             | LLKOperand | llk_transpose_supported              | True     |
 * | Function   | start_itile         | Index of the first tile A within `src`, relative to its base addr | uint32_t   | N/A                                  | True     |
 * | Function   | start_idst          | Index of the first destination tile in DST REG                    | uint32_t   | N/A                                  | False    |
 */
// clang-format on
template <std::uint32_t ct_dim, std::uint32_t rt_dim, DataFormat Format, TensorShape Shape>
ALWI void transpose_block(LLKOperand<Format, Shape> src, std::uint32_t start_itile, std::uint32_t start_idst = 0) {
    LLK_ASSERT(detail::contiguous(src), "transpose_block: contiguous src only");
    for (std::uint32_t i = 0; i < ct_dim * rt_dim; ++i) {
        transpose_tile(src, start_itile + i, start_idst + i);
    }
}

// clang-format off
/**
 * Init for transpose_dest_tile: the in-place 32x32 transpose of a tile that already sits in DST, put there by
 * copy_direct_to_dest_tile / _block (the formats transpose_init rejects) or by any math op (the legacy
 * transpose_wh_dest_init_short). It takes no operand: the data width is the kernel's DST width (DST_ACCUM_MODE), and
 * at either width the moves' formats are fixed (a 16-bit DST holds Float16_b for every format the kernel start-up
 * accepts on Quasar; Blackhole's moves take no format). Int32 / UInt32 data therefore needs a 32-bit DST. It programs
 * math only, so run it after the copies of the section (the copy init is not disturbed on Quasar; on Blackhole
 * re-run the copy init before the next copy). The next math op's init ends it.
 *
 * transpose_of_faces = false: every 16x16 face is transposed in place and the faces keep their positions. Blackhole
 * has that form only at a 32-bit DST (checked at compile time).
 *
 * | Param Type | Name                | Description                                    | Type | Valid Range   | Required |
 * |------------|---------------------|------------------------------------------------|------|---------------|----------|
 * | Template   | transpose_of_faces  | Also swap the faces (the full tile transpose)  | bool | {true, false} | False    |
 */
// clang-format on
template <bool transpose_of_faces = true>
ALWI void transpose_dest_init() {
    static_assert(
        (llk_transpose_dest_supported<transpose_of_faces, DST_ACCUM_MODE>()),
        "transpose_dest: this architecture has no in-face-only transpose (transpose_of_faces = false) at this DST "
        "width; see llk_transpose_dest_supported in llk_formats.h.");
    MATH((llk_math_transpose_dest_init<transpose_of_faces, DST_ACCUM_MODE>()));
}

// clang-format off
/**
 * Performs a 32x32 in-place transpose *B[w,h] = A[h,w]* of DST tile `idst`, at the kernel's DST width. Pair with
 * transpose_dest_init (same transpose_of_faces). The tile must already be in DST and MATH must own DST: after a
 * direct copy, call it after the experimental::tile_regs_return that ends the copies' loan, not inside it.
 * Blocking; compute engine only.
 *
 * | Param Type | Name                | Description                                    | Type     | Valid Range                                    | Required |
 * |------------|---------------------|------------------------------------------------|----------|------------------------------------------------|----------|
 * | Template   | transpose_of_faces  | Also swap the faces (the full tile transpose)  | bool     | {true, false}                                  | False    |
 * | Function   | idst                | Index of the tile in DST REG to transpose      | uint32_t | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <bool transpose_of_faces = true>
ALWI void transpose_dest_tile(std::uint32_t idst) {
    UNPACK((llk_unpack_set_srcb_dummy_valid()));
    MATH((llk_math_transpose_dest<transpose_of_faces, DST_ACCUM_MODE>(idst)));
}

}  // namespace experimental
}  // namespace ckernel
