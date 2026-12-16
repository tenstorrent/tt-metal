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
// DST. Two APIs, the caller picks the path:
//   * unary_bcast_src_to_dest_*: through a Src register. ROW / COL / SCALAR leave the tile in SrcB (B2D);
//     NONE is a pass-through through SrcA (A2D). 16/19-bit register formats only.
//   * unary_bcast_direct_to_dest_*: unpack straight to DST (A2D). 32-bit register formats only (Float32 at fp32
//     Dest, Int32, UInt32), which do not fit the 19-bit Src registers.
// Quasar: the Src path is ROW / COL / SCALAR through SrcB, full 32x32 tiles, Float16_b / MxFp8R / MxFp8P / MxInt8 and
// Float32 at a 16-bit Dest (SrcB would narrow it to Tf32 at a 32-bit Dest); no unpack-to-Dest broadcast. Each init
// programs its buffer descriptor at the operand's base; re-init when another op ran in between (Quasar rule).
// =====================================================================================================

namespace ckernel {
namespace experimental {

namespace detail {
// Shared body of the two unary broadcast paths; `direct` = unpack-to-Dest.
template <bool direct, BroadcastType bcast_type, bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_init(LLKOperand<Format, Shape> src) {
    static_assert(
        is_legal_tile_shape(Shape),
        "unary_bcast init: illegal tile shape (face_r_dim must be 1/2/4/8/16, total faces 1/2/4).");
    static_assert(
        direct || (llk_fpu_operand_format<Format, is_fp32_dest_acc_en>() &&
                   !llk_direct_path_format<Format, is_fp32_dest_acc_en>()),
        "unary_bcast_src_to_dest: a 32-bit register format does not fit the Src registers; use "
        "unary_bcast_direct_to_dest_*.");
    static_assert(
        !direct || llk_direct_path_format<Format, is_fp32_dest_acc_en>(),
        "unary_bcast_direct_to_dest: unpack-to-Dest takes only a 32-bit register format (Float32 at fp32 Dest, "
        "Int32, UInt32); use unary_bcast_src_to_dest_*.");
    static_assert(
        llk_dest_mode_supported<is_fp32_dest_acc_en>(), "unary_bcast init: Dest mode is kernel-wide (DST_ACCUM_MODE)");
    constexpr DataCopyType dcopy =
        (direct || bcast_type == BroadcastType::NONE) ? DataCopyType::A2D : DataCopyType::B2D;
    UNPACK((llk_unpack_A_init<
            LLKOperand<Format, Shape>::descriptor,
            is_fp32_dest_acc_en,
            bcast_type,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE,
            direct>(0, 0, src.l1_address)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<Format, Shape>::descriptor,
          dcopy,
          is_fp32_dest_acc_en,
          bcast_type>()));
    if constexpr (dcopy == DataCopyType::B2D && bcast_type != BroadcastType::COL) {
        // Same Src zero-flag policy as copy_init; otherwise MOVB2D flushes bf16 -0.0 to +0.0.
        MATH((llk_math_eltwise_unary_datacopy_zero_flag_init<
              LLKOperand<Format, Shape>::descriptor,
              is_fp32_dest_acc_en>()));
    }
}

template <bool direct, BroadcastType bcast_type, bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_tile(LLKOperand<Format, Shape> src, std::uint32_t dst_tile_index) {
    constexpr DataCopyType dcopy =
        (direct || bcast_type == BroadcastType::NONE) ? DataCopyType::A2D : DataCopyType::B2D;
    UNPACK((llk_unpack_A<
            LLKOperand<Format, Shape>::descriptor,
            is_fp32_dest_acc_en,
            bcast_type,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE,
            direct>(tile_address(src, 0), dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<
          LLKOperand<Format, Shape>::descriptor,
          dcopy,
          is_fp32_dest_acc_en,
          bcast_type,
          direct>(dst_tile_index)));
}
}  // namespace detail

// clang-format off
/**
 * Paired init for unary_bcast_src_to_dest_tile: the broadcast goes through a Src register (SrcB for ROW / COL /
 * SCALAR, SrcA for the NONE pass-through). 16/19-bit register formats only; a 32-bit register format is rejected
 * at compile time: use unary_bcast_direct_to_dest_init. compute_kernel_hw_startup must already have run.
 *
 * | Param Type | Name                | Description                                                  | Type          | Valid Range | Required |
 * |------------|---------------------|--------------------------------------------------------------|---------------|-------------|----------|
 * | Template   | bcast_type          | Broadcast mode (NONE pass-through / ROW / COL / SCALAR)      | BroadcastType | N/A         | True     |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                                    | bool          | N/A         | False    |
 * | Function   | src                 | The source L1 operand (format + shape; address unused here)  | LLKOperand    | N/A         | True     |
 */
// clang-format on
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_src_to_dest_init(LLKOperand<Format, Shape> src) {
    detail::unary_bcast_init<false, bcast_type, is_fp32_dest_acc_en>(src);
}

// clang-format off
/**
 * Paired init for unary_bcast_direct_to_dest_tile: the tile is unpacked straight to DST (A2D). Blackhole only.
 * 32-bit register formats only (Float32 at fp32 Dest, Int32, UInt32); anything else is rejected at compile time:
 * use unary_bcast_src_to_dest_init. compute_kernel_hw_startup must already have run.
 *
 * | Param Type | Name                | Description                                                  | Type          | Valid Range | Required |
 * |------------|---------------------|--------------------------------------------------------------|---------------|-------------|----------|
 * | Template   | bcast_type          | Broadcast mode (NONE pass-through / ROW / COL / SCALAR)      | BroadcastType | N/A         | True     |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                                    | bool          | N/A         | False    |
 * | Function   | src                 | The source L1 operand (format + shape; address unused here)  | LLKOperand    | N/A         | True     |
 */
// clang-format on
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_direct_to_dest_init(LLKOperand<Format, Shape> src) {
    detail::unary_bcast_init<true, bcast_type, is_fp32_dest_acc_en>(src);
}

// clang-format off
/**
 * Id-free unary broadcast through a Src register: unpacks one tile from src (applying the broadcast mode) and
 * datacopies it into DST[dst_tile_index]. DST must be acquired. Pair with unary_bcast_src_to_dest_init.
 *
 * | Param Type | Name                | Description                                     | Type          | Valid Range                                    | Required |
 * |------------|---------------------|-------------------------------------------------|---------------|------------------------------------------------|----------|
 * | Template   | bcast_type          | Broadcast mode (as at init)                     | BroadcastType | N/A                                            | True     |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                       | bool          | N/A                                            | False    |
 * | Function   | src                 | The source L1 operand (format + shape + address) | LLKOperand   | N/A                                            | True     |
 * | Function   | dst_tile_index      | Tile index in DST for the result                | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_src_to_dest_tile(LLKOperand<Format, Shape> src, std::uint32_t dst_tile_index) {
    detail::unary_bcast_tile<false, bcast_type, is_fp32_dest_acc_en>(src, dst_tile_index);
}

// clang-format off
/**
 * Id-free unary broadcast unpacked straight to DST: unpacks one tile from src (applying the broadcast mode) into
 * DST[dst_tile_index]. Blackhole only. DST must be acquired. Pair with unary_bcast_direct_to_dest_init.
 *
 * | Param Type | Name                | Description                                     | Type          | Valid Range                                    | Required |
 * |------------|---------------------|-------------------------------------------------|---------------|------------------------------------------------|----------|
 * | Template   | bcast_type          | Broadcast mode (as at init)                     | BroadcastType | N/A                                            | True     |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                       | bool          | N/A                                            | False    |
 * | Function   | src                 | The source L1 operand (format + shape + address) | LLKOperand   | N/A                                            | True     |
 * | Function   | dst_tile_index      | Tile index in DST for the result                | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <BroadcastType bcast_type, bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void unary_bcast_direct_to_dest_tile(LLKOperand<Format, Shape> src, std::uint32_t dst_tile_index) {
    detail::unary_bcast_tile<true, bcast_type, is_fp32_dest_acc_en>(src, dst_tile_index);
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

#ifndef ARCH_QUASAR  // Blackhole only: Quasar needs operand B at init.
// clang-format off
/**
 * Paired init for any_tiles_bcast (generic op/dim). Configures MATH + the AB unpacker; call before
 * any_tiles_bcast. compute_kernel_hw_startup(a, b, out) must already have run. Geometry comes from operand
 * A (A.shape == B.shape assumed for the non-broadcast dims).
 *
 * | Param Type | Name      | Description                                                  | Type              | Valid Range | Required |
 * |------------|-----------|--------------------------------------------------------------|-------------------|-------------|----------|
 * | Template   | tBcastOp  | The binary op (ELWADD / ELWSUB / ELWMUL)                     | EltwiseBinaryType | N/A         | True     |
 * | Template   | tBcastDim | The broadcast dim (ROW / COL / SCALAR)                       | BroadcastType     | N/A         | True     |
 * | Template   | AFormat   | Operand A L1 data format (deduced from the LLKOperand)       | DataFormat        | N/A         | True     |
 * | Template   | AShape    | Operand A tile geometry (deduced from the LLKOperand)        | TensorShape       | N/A         | True     |
 * | Function   | a         | Operand A (drives geometry; address unused here)            | LLKOperand        | N/A         | True     |
 */
// clang-format on
template <EltwiseBinaryType tBcastOp, BroadcastType tBcastDim, DataFormat AFormat, TensorShape AShape>
ALWI void bcast_init(LLKOperand<AFormat, AShape> a) {
    static_assert(tBcastDim != BroadcastType::NONE, "bcast_init: use add/sub/mul_init for BroadcastType::NONE.");
    detail::binary_init<tBcastOp, tBcastDim>(a, a, false);
}
#endif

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
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                          | bool              | N/A         | False    |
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
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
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
    detail::binary_tile<tBcastOp, tBcastDim, is_fp32_dest_acc_en>(a, b, itile0, itile1, idst, bcast_row_idx);
}

// clang-format off
/**
 * Paired init for any_tiles_bcast with both operands (the portable form). Blackhole needs only operand A at init (B is
 * ignored); Quasar programs both operands' buffer descriptors. Re-init when another op ran in between (Quasar rule).
 *
 * | Param Type | Name      | Description                              | Type              | Valid Range | Required |
 * |------------|-----------|------------------------------------------|-------------------|-------------|----------|
 * | Template   | tBcastOp  | The binary op (ELWADD / ELWSUB / ELWMUL) | EltwiseBinaryType | N/A         | True     |
 * | Template   | tBcastDim | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType     | not NONE    | True     |
 * | Function   | a         | Operand A (drives geometry)              | LLKOperand        | N/A         | True     |
 * | Function   | b         | Operand B (unused on Blackhole)          | LLKOperand        | N/A         | True     |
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
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode           | bool          | N/A         | False    |
 * | Function   | a / b          | Input operands                           | LLKOperand    | N/A         | True     |
 * | Function   | itile0 / itile1| Tile indices within A / B                | uint32_t      | N/A         | True     |
 * | Function   | idst           | DST register index for the result        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <
    BroadcastType tBcastDim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat AFormat,
    TensorShape AShape,
    DataFormat BFormat,
    TensorShape BShape>
ALWI void add_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWADD, tBcastDim, is_fp32_dest_acc_en>(
        a, b, itile0, itile1, idst, bcast_row_idx);
}

// clang-format off
/**
 * Id-free broadcast sub: C = A - broadcast(B). Shorthand for any_tiles_bcast<ELWSUB, tBcastDim>. See
 * any_tiles_bcast for the full parameter table and broadcast semantics.
 *
 * | Param Type | Name           | Description                              | Type          | Valid Range | Required |
 * |------------|----------------|------------------------------------------|---------------|-------------|----------|
 * | Template   | tBcastDim      | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType | N/A         | True     |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode           | bool          | N/A         | False    |
 * | Function   | a / b          | Input operands                           | LLKOperand    | N/A         | True     |
 * | Function   | itile0 / itile1| Tile indices within A / B                | uint32_t      | N/A         | True     |
 * | Function   | idst           | DST register index for the result        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <
    BroadcastType tBcastDim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat AFormat,
    TensorShape AShape,
    DataFormat BFormat,
    TensorShape BShape>
ALWI void sub_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWSUB, tBcastDim, is_fp32_dest_acc_en>(
        a, b, itile0, itile1, idst, bcast_row_idx);
}

// clang-format off
/**
 * Id-free broadcast mul: C = A * broadcast(B). Shorthand for any_tiles_bcast<ELWMUL, tBcastDim>. See
 * any_tiles_bcast for the full parameter table and broadcast semantics. The most common broadcast use.
 *
 * | Param Type | Name           | Description                              | Type          | Valid Range | Required |
 * |------------|----------------|------------------------------------------|---------------|-------------|----------|
 * | Template   | tBcastDim      | The broadcast dim (ROW / COL / SCALAR)   | BroadcastType | N/A         | True     |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode           | bool          | N/A         | False    |
 * | Function   | a / b          | Input operands                           | LLKOperand    | N/A         | True     |
 * | Function   | itile0 / itile1| Tile indices within A / B                | uint32_t      | N/A         | True     |
 * | Function   | idst           | DST register index for the result        | uint32_t      | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <
    BroadcastType tBcastDim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat AFormat,
    TensorShape AShape,
    DataFormat BFormat,
    TensorShape BShape>
ALWI void mul_tiles_bcast(
    LLKOperand<AFormat, AShape> a,
    LLKOperand<BFormat, BShape> b,
    std::uint32_t itile0,
    std::uint32_t itile1,
    std::uint32_t idst,
    std::uint32_t bcast_row_idx = 0) {
    any_tiles_bcast<EltwiseBinaryType::ELWMUL, tBcastDim, is_fp32_dest_acc_en>(
        a, b, itile0, itile1, idst, bcast_row_idx);
}

}  // namespace experimental
}  // namespace ckernel
