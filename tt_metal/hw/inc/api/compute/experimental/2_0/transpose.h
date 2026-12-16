// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"

#ifdef TRISC_MATH
#include "experimental/2_0/llk_math_unary_datacopy.h"
#endif

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_A.h"
#endif

// =====================================================================================================
// Id-free (2.0) transpose: transposes one input tile into DST through SrcA (the unpacker transposes faces and
// within each face, then an FPU A2D datacopy; 8-bit integer formats use the int-FPU reconstruct). Takes a single
// input LLKOperand (format + tile geometry as NTTPs). Blackhole only.
//
// A 32-bit register format (Float32 at fp32 Dest, Int32, UInt32) does not fit the 19-bit SrcA. For it, unpack to
// Dest under one borrow, then transpose in Dest with the legacy Dest-only op (api/compute/transpose_dest.h):
//   tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
//   copy_direct_to_dest_block<ct_dim, rt_dim>(src, start_itile, start_idst);
//   tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
//   transpose_dest_init<true /*is_32bit*/, true /*transpose_of_faces*/>();
//   transpose_dest<true, true>(idst);  // per Dest tile
// =====================================================================================================

namespace ckernel {
namespace experimental {

namespace detail {

// Legality, from the BH LLK: SrcA is 19 bits wide, so a 32-bit register format (Float32 at fp32 Dest, Int32, UInt32)
// cannot take this path. The unpacker transposes only 16-row faces, 1 or 4 per tile (_llk_unpack_A_init_).
template <bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
constexpr void transpose_check() {
    static_assert(
        Shape.face_r_dim == 16 && Shape.face_c_dim == 16 &&
            (Shape.total_num_faces() == 1 || Shape.total_num_faces() == 4),
        "transpose: the unpacker transposes only 16x16 faces, 1 or 4 per tile (32x32 or 16x16 tiles).");
    static_assert(
        !is_unpack_to_dest<Format, is_fp32_dest_acc_en>(),
        "transpose: a 32-bit register format (Float32 at fp32 Dest, Int32, UInt32) does not fit the 19-bit SrcA; "
        "use copy_direct_to_dest_block under one tile_regs_borrow, then transpose_dest "
        "(api/compute/transpose_dest.h).");
}

}  // namespace detail

// clang-format off
/**
 * Init for transpose_tile / transpose_block: the unpacker transposes faces and within each face into SrcA, then an
 * FPU A2D datacopy moves the tile into DST. 8-bit integer formats (Int8/UInt8) take the int-FPU (ELWADD) A2D
 * reconstruct. Takes an LLKOperand whose data format + tile geometry are NTTPs (deduced from the argument).
 * compute_kernel_hw_startup must already have run once.
 *
 * Any format whose register format is not 32-bit. A 32-bit register format (Float32 at fp32 Dest, Int32, UInt32)
 * does not fit the 19-bit SrcA and is rejected at compile time: use copy_direct_to_dest_block under one
 * tile_regs_borrow, then transpose_dest (see the file header). 32x32 or 16x16 tiles only (16-row faces, 1 or 4
 * faces).
 *
 * | Param Type | Name                | Description                                                  | Type        | Valid Range                | Required |
 * |------------|---------------------|--------------------------------------------------------------|-------------|----------------------------|----------|
 * | Template   | is_fp32_dest_acc_en | Whether DEST is in fp32 accumulation mode                    | bool        | N/A                        | False    |
 * | Template   | Format              | Buffer L1 data format (deduced from the LLKOperand argument) | DataFormat  | Register format not 32-bit | True     |
 * | Template   | Shape               | Tile geometry (deduced from the LLKOperand argument)         | TensorShape | 32x32, 16x16               | True     |
 * | Function   | src                 | The source L1 operand (format + shape; address unused here)  | LLKOperand  | N/A                        | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void transpose_init(LLKOperand<Format, Shape> /*src*/) {
    detail::transpose_check<is_fp32_dest_acc_en, Format, Shape>();
    // Low-nibble compare intentionally matches both signed Int8 (14) and unsigned UInt8 (30 -> low nibble
    // 0xE): both 8-bit integer formats need the int-FPU (ELWADD) A2D reconstruct path.
    constexpr bool is_8bit_int =
        (static_cast<std::uint8_t>(Format) & 0xf) == static_cast<std::uint8_t>(DataFormat::Int8);
    UNPACK((llk_unpack_A_init<
            LLKOperand<Format, Shape>::descriptor,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE>(true /*transpose_of_faces*/, true /*within_face_16x16_transpose*/)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<Format, Shape>::descriptor,
          DataCopyType::A2D,
          is_fp32_dest_acc_en,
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
 * | Template   | is_fp32_dest_acc_en | Whether DEST is in fp32 accumulation mode                     | bool        | N/A                                            | False    |
 * | Template   | Format              | Buffer L1 data format (deduced from the LLKOperand argument)  | DataFormat  | Register format not 32-bit                     | True     |
 * | Template   | Shape               | Tile geometry (deduced from the LLKOperand argument)          | TensorShape | 32x32, 16x16                                   | True     |
 * | Function   | src                 | The source L1 operand (format + shape + base address)         | LLKOperand  | N/A                                            | True     |
 * | Function   | itile               | Index of the tile A within `src`, relative to its base address| uint32_t    | N/A                                            | True     |
 * | Function   | idst                | Index of the tile in DST REG for the result B                 | uint32_t    | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void transpose_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t idst) {
    detail::transpose_check<is_fp32_dest_acc_en, Format, Shape>();
    UNPACK((llk_unpack_A<
            LLKOperand<Format, Shape>::descriptor,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false /*acc_to_dest*/>(detail::tile_address(src, itile))));
    MATH((llk_math_eltwise_unary_datacopy<
          LLKOperand<Format, Shape>::descriptor,
          DataCopyType::A2D,
          is_fp32_dest_acc_en,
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
 * | Template   | is_fp32_dest_acc_en | Whether DEST is in fp32 accumulation mode                         | bool       | N/A                                  | False    |
 * | Function   | src                 | The source L1 operand (format + shape + base address)             | LLKOperand | Register format not 32-bit           | True     |
 * | Function   | start_itile         | Index of the first tile A within `src`, relative to its base addr | uint32_t   | N/A                                  | True     |
 * | Function   | start_idst          | Index of the first destination tile in DST REG                    | uint32_t   | N/A                                  | False    |
 */
// clang-format on
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat Format,
    TensorShape Shape>
ALWI void transpose_block(LLKOperand<Format, Shape> src, std::uint32_t start_itile, std::uint32_t start_idst = 0) {
    for (std::uint32_t i = 0; i < ct_dim * rt_dim; ++i) {
        transpose_tile<is_fp32_dest_acc_en>(src, start_itile + i, start_idst + i);
    }
}

}  // namespace experimental
}  // namespace ckernel
