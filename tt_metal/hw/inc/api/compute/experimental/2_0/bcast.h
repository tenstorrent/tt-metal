// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "api/compute/experimental/2_0/eltwise_binary.h"  // detail::binary_init / binary_tile
#include "experimental/2_0/llk_formats.h"                 // per-arch operand legality (llk_*_format)

#ifdef TRISC_MATH
#include "experimental/2_0/llk_math_unary_datacopy.h"
#endif

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_A.h"
#endif

// =====================================================================================================
// Id-free (2.0) unary broadcast: unpacks one L1 tile (with the requested broadcast mode) and datacopies it into
// DST through a Src register (unary_bcast_init / unary_bcast_tile). ROW / COL / SCALAR leave the tile in SrcB (B2D);
// NONE is a pass-through through SrcA (A2D). 16/19-bit register formats only. A 32-bit unary broadcast is not in 2.0
// yet: it needs a Dest-only broadcast (unary_bcast_dest_*) to run after copy_direct_to_dest_block under one borrow,
// and Blackhole has no Dest-only broadcast LLK yet (its in-Dest broadcast is part of the unpack-to-Dest datacopy).
// Quasar: the Src path is ROW / COL / SCALAR through SrcB, full 32x32 tiles, Float16_b / MX and
// Float32 at a 16-bit Dest (SrcB would narrow it to Tf32 at a 32-bit Dest); no unpack-to-Dest broadcast. Each init
// programs its buffer descriptor at the operand's base; re-init when another op ran in between (Quasar rule).
// =====================================================================================================

namespace ckernel {
namespace experimental {

// clang-format off
/**
 * Paired init for unary_bcast_tile: the broadcast goes through a Src register (SrcB for ROW / COL / SCALAR, SrcA for
 * the NONE pass-through). 16/19-bit register formats only; a 32-bit register format is rejected at compile time (no
 * 32-bit unary broadcast in 2.0 yet). compute_kernel_hw_startup must already have run.
 * exact_col_bcast and keep_zero_sign are the legacy unary_bcast_init parameters of the same names (legacy's
 * is_fp32_dest_acc_en comes from the kernel's Dest mode here):
 * - exact_col_bcast: COL keeps -0.0 and NaN in a 16-bit Dest (a slower move instead of an add with zero).
 * - keep_zero_sign = false: -0.0 and subnormals land in Dest as +0.0, for SFPU ops that mishandle them.
 * Quasar: both are accepted and have no effect, as in the legacy Quasar unary_bcast_init.
 *
 * | Param Type | Name                | Description                                                  | Type          | Valid Range | Required |
 * |------------|---------------------|--------------------------------------------------------------|---------------|-------------|----------|
 * | Template   | bcast_type          | Broadcast mode (NONE pass-through / ROW / COL / SCALAR)      | BroadcastType | N/A         | True     |
 * | Template   | exact_col_bcast     | COL only: keep -0.0 and NaN in a 16-bit Dest                 | bool          | true/false  | False (default false) |
 * | Template   | keep_zero_sign      | false: -0.0 and subnormals land in Dest as +0.0              | bool          | true/false  | False (default true)  |
 * | Function   | src                 | The source L1 operand (format + shape; address unused here)  | LLKOperand    | N/A         | True     |
 */
// clang-format on
template <
    BroadcastType bcast_type,
    bool exact_col_bcast = false,
    bool keep_zero_sign = true,
    DataFormat Format,
    TensorShape Shape>
ALWI void unary_bcast_init(LLKOperand<Format, Shape> src) {
    static_assert(
        !exact_col_bcast || bcast_type == BroadcastType::COL,
        "unary_bcast_init: exact_col_bcast applies only to COL broadcast");
    static_assert(keep_zero_sign || !exact_col_bcast, "unary_bcast_init: exact_col_bcast keeps -0.0");
    static_assert(
        is_legal_tile_shape(Shape),
        "unary_bcast init: illegal tile shape (face_r_dim must be 1/2/4/8/16, total faces 1/2/4).");
    static_assert(
        !llk_direct_path_format<Format, DST_ACCUM_MODE>(),
        "unary_bcast: a 32-bit register format does not fit the Src registers (no 32-bit unary broadcast "
        "in 2.0 yet).");
    constexpr DataCopyType dcopy = bcast_type == BroadcastType::NONE ? DataCopyType::A2D : DataCopyType::B2D;
    UNPACK((llk_unpack_A_init<
            LLKOperand<Format, Shape>::descriptor,
            DST_ACCUM_MODE,
            bcast_type,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE>(0, 0, src.l1_address)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<Format, Shape>::descriptor,
          dcopy,
          DST_ACCUM_MODE,
          bcast_type,
          false /*is_int_fpu_en*/,
          PackMode::Default,
          false /*acc_to_dest*/,
          exact_col_bcast>()));
    if constexpr (bcast_type != BroadcastType::COL || exact_col_bcast || !keep_zero_sign) {
        // Program the Src zero-flag policy, as copy_init does: with keep_zero_sign the copy keeps bf16 -0.0, without
        // it -0.0 becomes +0.0. Skipped only for the default COL broadcast (an add with zero) with keep_zero_sign.
        MATH((llk_math_eltwise_unary_datacopy_zero_flag_init<
              LLKOperand<Format, Shape>::descriptor,
              DST_ACCUM_MODE,
              keep_zero_sign>()));
    }
}

// clang-format off
/**
 * Id-free unary broadcast through a Src register: unpacks tile in_tile_index of src (applying the broadcast mode) and
 * datacopies it into DST[dst_tile_index]. DST must be acquired. Pair with unary_bcast_init. Same arguments as the
 * legacy unary_bcast(icb, in_tile_index, dst_tile_index), with the operand in place of the CB id.
 *
 * | Param Type | Name                | Description                                     | Type          | Valid Range                                    | Required |
 * |------------|---------------------|-------------------------------------------------|---------------|------------------------------------------------|----------|
 * | Template   | bcast_type          | Broadcast mode (as at init)                     | BroadcastType | N/A                                            | True     |
 * | Function   | src                 | The source L1 operand (format + shape + address) | LLKOperand   | N/A                                            | True     |
 * | Function   | in_tile_index       | Tile of src to broadcast, counted from src      | uint32_t      | Must be less than the size of src              | True     |
 * | Function   | dst_tile_index      | Tile index in DST for the result                | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType bcast_type, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_tile(LLKOperand<Format, Shape> src, std::uint32_t in_tile_index, std::uint32_t dst_tile_index) {
    constexpr DataCopyType dcopy = bcast_type == BroadcastType::NONE ? DataCopyType::A2D : DataCopyType::B2D;
    if constexpr (bcast_type == BroadcastType::NONE) {
        LLK_CHECK_INIT_BASE(UNPACK, UNP0, src);
    } else {  // Quasar unpacks a broadcast operand through Unp1 (to SrcB)
        LLK_CHECK_INIT_BASE(UNPACK, UNP1, src);
    }
    UNPACK((llk_unpack_A<
            LLKOperand<Format, Shape>::descriptor,
            DST_ACCUM_MODE,
            bcast_type,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE>(detail::tile_address(src, in_tile_index), dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<LLKOperand<Format, Shape>::descriptor, dcopy, DST_ACCUM_MODE, bcast_type>(
        dst_tile_index)));
}

// =====================================================================================================
// Id-free (2.0) binary broadcast (any_tiles_bcast<EltwiseBinaryType, BroadcastType>): C = A [op]
// broadcast(B), where B is a single tile broadcast across A per BroadcastType (ROW / COL / SCALAR). Takes
// one LLKOperand per input instead of CB ids: Format + Shape are compile-time NTTPs, l1_address the only
// runtime state. Format-free at the op level (src/dst register formats are programmed once at
// compute_kernel_hw_startup); geometry (for MATH + the AB-unpack init) comes from operand A.
//
// The ROW path additionally needs operand B's L1 format (forwarded to the unpacker); COL / SCALAR ignore
// it. BroadcastType::NONE (plain binary) belongs to experimental::add/sub/mul_tiles in eltwise_binary.h.
// =====================================================================================================

// clang-format off
/**
 * Binary broadcast: C = A [tBcastOp] broadcast(B) for one tile pair, writing DST[idst]. B is broadcast
 * across A per tBcastDim (COL: B's row 0; ROW: B's col 0; SCALAR: B[0,0]). Pair with bcast_init; DST must
 * be acquired. itile0/itile1 index within A/B; geometry comes from operand A. The ROW path forwards
 * operand B's L1 format to the unpacker.
 *
 * | Param Type | Name            | Description                                              | Type              | Valid Range | Required |
 * |------------|-----------------|--------------------------------------------------------|-------------------|-------------|----------|
 * | Template   | tBcastOp        | The binary op (ELWADD / ELWSUB / ELWMUL)               | EltwiseBinaryType | N/A         | True     |
 * | Template   | tBcastDim       | The broadcast dim (ROW / COL / SCALAR)                 | BroadcastType     | N/A         | True     |
 * | Template   | AFormat/AShape  | Operand A L1 format + geometry (deduced)               | DataFormat/TensorShape | N/A    | True     |
 * | Template   | BFormat/BShape  | Operand B L1 format + geometry (deduced)               | DataFormat/TensorShape | N/A    | True     |
 * | Function   | a / b           | Input operands (A -> SrcA, broadcast B -> SrcB)        | LLKOperand        | N/A         | True     |
 * | Function   | itile0 / itile1 | Tile indices within A / B                              | uint32_t          | N/A         | True     |
 * | Function   | idst            | DST register index for the result                     | uint32_t          | Must be less than the acquired size of DST REG | True     |
 * | Function   | bcast_row_idx   | ROW broadcast: which row of B's tile to broadcast     | uint32_t          | N/A         | False    |
 */
// clang-format on
template <
    EltwiseBinaryType tBcastOp,
    BroadcastType tBcastDim,
    DataFormat AFormat,
    TensorShape AShape,
    DataFormat BFormat,
    TensorShape BShape>
ALWI void any_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    static_assert(tBcastDim != BroadcastType::NONE, "any_tiles_bcast: use add/sub/mul_tiles for BroadcastType::NONE.");
    // bcast_row_idx selects which row of B's tile the ROW broadcast reads (Quasar: row 0 only); ignored by COL /
    // SCALAR.
    detail::binary_tile<tBcastOp, tBcastDim>(a, b, itile0, itile1, idst, bcast_row_idx);
}

// clang-format off
/**
 * Paired init for any_tiles_bcast with both operands (the portable form). Re-init when another op ran in between (Quasar rule).
 * Blackhole programs operand A at init and reads only B's L1 format, and only when A is Float32 (it picks the pair's Src format); Quasar programs both operands' buffer descriptors.
 *
 * | Param Type | Name      | Description                              | Type              | Valid Range | Required |
 * |------------|-----------|------------------------------------------|-------------------|-------------|----------|
 * | Template   | tBcastOp  | The binary op (ELWADD / ELWSUB / ELWMUL) | EltwiseBinaryType | N/A         | True     |
 * | Template   | tBcastDim | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType     | not NONE    | True     |
 * | Function   | a         | Operand A (drives geometry)              | LLKOperand        | N/A         | True     |
 * | Function   | b         | Operand B (Blackhole: its format only)   | LLKOperand        | N/A         | True     |
 */
// clang-format on
template <
    EltwiseBinaryType tBcastOp,
    BroadcastType tBcastDim,
    DataFormat AFormat,
    TensorShape AShape,
    DataFormat BFormat,
    TensorShape BShape>
ALWI void bcast_init(LLKOperand<AFormat, AShape> a, LLKOperand<BFormat, BShape> b) {
    static_assert(tBcastDim != BroadcastType::NONE, "bcast_init: use add/sub/mul_init for BroadcastType::NONE.");
    detail::binary_init<tBcastOp, tBcastDim>(a, b, false);
}

}  // namespace experimental
}  // namespace ckernel

// Broadcast shorthands.
namespace ckernel {
namespace experimental {

// clang-format off
/**
 * Id-free broadcast add: C = A + broadcast(B). Shorthand for any_tiles_bcast<ELWADD, tBcastDim>. See
 * any_tiles_bcast for the full parameter table and broadcast semantics.
 *
 * | Param Type | Name           | Description                              | Type          | Valid Range | Required |
 * |------------|----------------|------------------------------------------|---------------|-------------|----------|
 * | Template   | tBcastDim      | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType | N/A         | True     |
 * | Function   | a / b          | Input operands                           | LLKOperand    | N/A         | True     |
 * | Function   | itile0 / itile1| Tile indices within A / B                | uint32_t      | N/A         | True     |
 * | Function   | idst           | DST register index for the result        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType tBcastDim, DataFormat AFormat, TensorShape AShape, DataFormat BFormat, TensorShape BShape>
ALWI void add_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWADD, tBcastDim>(a, b, itile0, itile1, idst, bcast_row_idx);
}

// clang-format off
/**
 * Id-free broadcast sub: C = A - broadcast(B). Shorthand for any_tiles_bcast<ELWSUB, tBcastDim>. See
 * any_tiles_bcast for the full parameter table and broadcast semantics.
 *
 * | Param Type | Name           | Description                              | Type          | Valid Range | Required |
 * |------------|----------------|------------------------------------------|---------------|-------------|----------|
 * | Template   | tBcastDim      | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType | N/A         | True     |
 * | Function   | a / b          | Input operands                           | LLKOperand    | N/A         | True     |
 * | Function   | itile0 / itile1| Tile indices within A / B                | uint32_t      | N/A         | True     |
 * | Function   | idst           | DST register index for the result        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType tBcastDim, DataFormat AFormat, TensorShape AShape, DataFormat BFormat, TensorShape BShape>
ALWI void sub_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWSUB, tBcastDim>(a, b, itile0, itile1, idst, bcast_row_idx);
}

// clang-format off
/**
 * Id-free broadcast mul: C = A * broadcast(B). Shorthand for any_tiles_bcast<ELWMUL, tBcastDim>. See
 * any_tiles_bcast for the full parameter table and broadcast semantics. The most common broadcast use.
 *
 * | Param Type | Name           | Description                              | Type          | Valid Range | Required |
 * |------------|----------------|------------------------------------------|---------------|-------------|----------|
 * | Template   | tBcastDim      | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType | N/A         | True     |
 * | Function   | a / b          | Input operands                           | LLKOperand    | N/A         | True     |
 * | Function   | itile0 / itile1| Tile indices within A / B                | uint32_t      | N/A         | True     |
 * | Function   | idst           | DST register index for the result        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType tBcastDim, DataFormat AFormat, TensorShape AShape, DataFormat BFormat, TensorShape BShape>
ALWI void mul_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWMUL, tBcastDim>(a, b, itile0, itile1, idst, bcast_row_idx);
}

}  // namespace experimental
}  // namespace ckernel
