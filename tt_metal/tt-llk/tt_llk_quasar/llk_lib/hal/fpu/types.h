// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../rwc/types.h"
#include "../utils/helpers.h"
#include "../utils/register_geometry.h"

namespace hal::fpu
{

/** @brief Maximum supported counter-addressed `Dest` row offset (`0..1023`, 16-bit Dest register geometry). */
inline constexpr std::uint32_t DEST_ROW_MAX = hal::register_geometry::DEST_ROWS_16B - 1u;

/** @brief Maximum standard source-bank (`SrcA` / `SrcB`) row offset (`0..63`). */
inline constexpr std::uint32_t SRC_ROW_MAX = hal::register_geometry::SRC_BANK_ROWS - 1u;

/** @brief Bit shift converting logical row offsets to direct-indexed (`*DI`) four-row units (`row >> 2`). */
inline constexpr std::uint32_t DI_ROW_SHIFT = 2u;

/** @brief Logical row granularity for direct-indexed (`*DI`) immediate offsets (`4` rows). */
inline constexpr std::uint32_t DI_ROW_GRANULARITY = 1u << DI_ROW_SHIFT;

/** @brief Maximum logical `SrcA`/`SrcB` row offset for `*DI` instructions (`0..60`, step 4). */
inline constexpr std::uint32_t DI_SRC_ROW_MAX = 0x0fu << DI_ROW_SHIFT;

/** @brief Maximum logical `Dest` row offset for `*DI` instructions (`0..1020`, step 4). */
inline constexpr std::uint32_t DI_DEST_ROW_MAX = 0xffu << DI_ROW_SHIFT;

/** @brief Rows processed per full-bandwidth FPU issue (`8` on base Quasar, `4` on 4-row variants). */
inline constexpr std::uint32_t FPU_MATH_ROWS = hal::register_geometry::FPU_MATH_ROWS;

/** @brief Select the arithmetic performed by @ref Eltwise and @ref EltwiseDi (`ELWADD`, `ELWSUB`, `ELWMUL` and `*DI`). */
enum class EltwiseOperation : std::uint8_t
{
    Add      = 0u,
    Subtract = 1u,
    Multiply = 2u,
};

/**
 * @brief Select `SrcB` operand replication for @ref Eltwise and @ref EltwiseDi (`instr_mod19[1:0]` / `ins_mod[1:0]`).
 *
 * - `None`: no broadcast.
 * - `Column0`: replicate column 0 of each consumed `SrcB` row across all 16 columns.
 * - `Row`: replicate the selected `SrcB` row across all consumed rows.
 * - `Scalar`: replicate column 0 of the selected `SrcB` row across the entire block.
 */
enum class Broadcast : std::uint8_t
{
    None    = 0u,
    Column0 = 1u,
    Row     = 2u,
    Scalar  = 3u,
};

/** @brief Select whether @ref Eltwise / @ref EltwiseDi results overwrite `Dest` or accumulate onto existing `Dest` values. */
enum class DestWriteMode : std::uint8_t
{
    Overwrite  = 0u,
    Accumulate = 1u,
};

/**
 * @brief Select execution mode for @ref Matmul and @ref MatmulDi (`instr_mod19` / `ins_mod`).
 *
 * - `FullBandwidth`: compute `FPU_MATH_ROWS` rows (`8` on base Quasar, `4` on 4-row variants).
 * - `OneFourthBandwidth`: compute 1 row selected by the low 3 bits of the effective `Dest` address.
 * - `Sparse`: 1:4 structured sparsity (requires paired `SrcB` metadata).
 */
enum class MatmulMode : std::uint8_t
{
    FullBandwidth      = 0u,
    OneFourthBandwidth = 1u,
    Sparse             = 2u,
};

/** @brief Select the pooling reduction for @ref Pool (`GAPOOL` for `Sum`, `GMPOOL` for `Maximum`). */
enum class PoolFunction : std::uint8_t
{
    Sum     = 0u,
    Maximum = 1u,
};

/** @brief Select primitive shape for @ref Pool (`instr_mod19`: `0` = single-row 1x16, `1` = 16x16 face). */
enum class PoolMode : std::uint8_t
{
    SingleRow = 0u,
    Face16x16 = 1u,
};

/**
 * @brief Select horizontal `SrcB` row shift fill behavior for @ref ShiftSrcB (`SHIFTXB.rot_shift`).
 *
 * - `Rotate`: rotational shift (datum 0 shifts out and feeds into datum 15).
 * - `ZeroFill`: non-rotational shift (datum 0 shifts out and 0 feeds into datum 15).
 */
enum class ShiftMode : std::uint8_t
{
    Rotate   = 0u,
    ZeroFill = 1u,
};

namespace detail
{

inline constexpr EltwiseOperation UNSET_ELTWISE_OPERATION = static_cast<EltwiseOperation>(0xffu);
inline constexpr PoolFunction UNSET_POOL_FUNCTION         = static_cast<PoolFunction>(0xffu);
inline constexpr hal::rwc::AddrModId UNSET_ADDR_MOD       = static_cast<hal::rwc::AddrModId>(0xffu);

inline constexpr std::uint32_t DI_ROW_ALIGN_MASK = DI_ROW_GRANULARITY - 1u;

constexpr bool is_valid(const EltwiseOperation op)
{
    return op == EltwiseOperation::Add || op == EltwiseOperation::Subtract || op == EltwiseOperation::Multiply;
}

constexpr bool is_valid(const Broadcast broadcast)
{
    return hal::to_underlying(broadcast) <= hal::to_underlying(Broadcast::Scalar);
}

constexpr bool is_valid(const DestWriteMode mode)
{
    return mode == DestWriteMode::Overwrite || mode == DestWriteMode::Accumulate;
}

constexpr bool is_valid(const MatmulMode mode)
{
    return mode == MatmulMode::FullBandwidth || mode == MatmulMode::OneFourthBandwidth || mode == MatmulMode::Sparse;
}

constexpr bool is_valid(const PoolFunction function)
{
    return function == PoolFunction::Sum || function == PoolFunction::Maximum;
}

constexpr bool is_valid(const PoolMode mode)
{
    return mode == PoolMode::SingleRow || mode == PoolMode::Face16x16;
}

constexpr bool is_valid(const ShiftMode mode)
{
    return mode == ShiftMode::Rotate || mode == ShiftMode::ZeroFill;
}

constexpr bool is_di_aligned(const std::uint32_t row_offset)
{
    return (row_offset & DI_ROW_ALIGN_MASK) == 0u;
}

template <hal::rwc::AddrModId Mod>
constexpr void check_addr_mod()
{
    static_assert(hal::rwc::detail::is_valid(Mod), "FPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]");
}

template <hal::rwc::ClearDvalid Clear>
constexpr void check_clear_dvalid()
{
    static_assert(hal::rwc::detail::is_valid(Clear), "FPU clear_dvalid must be None, SrcA, SrcB, or Both");
}

template <EltwiseOperation Op, Broadcast Bcast, DestWriteMode Write>
constexpr void check_eltwise_options()
{
    static_assert(is_valid(Op), "FPU eltwise operation must be Add, Subtract, or Multiply");
    static_assert(is_valid(Bcast), "FPU eltwise broadcast must be None, Column0, Row, or Scalar");
    static_assert(is_valid(Write), "FPU eltwise dest_write must be Overwrite or Accumulate");
}

template <auto Descriptor>
constexpr void check_counter_operands()
{
    check_addr_mod<Descriptor.address_modifier>();
    static_assert(Descriptor.dest_row_offset <= DEST_ROW_MAX, "FPU dest_row_offset must be in [0, 1023]");
    check_clear_dvalid<Descriptor.clear_dvalid>();
}

template <auto Descriptor>
constexpr void check_di_operands()
{
    check_addr_mod<Descriptor.address_modifier>();
    if constexpr (Descriptor.src_a_row_offset > DI_SRC_ROW_MAX)
    {
        static_assert(Descriptor.src_a_row_offset <= DI_SRC_ROW_MAX, "FPU direct-indexed src_a_row_offset must be in [0, 60]");
    }
    else
    {
        static_assert(is_di_aligned(Descriptor.src_a_row_offset), "FPU direct-indexed src_a_row_offset must be a multiple of 4 rows");
    }
    if constexpr (Descriptor.src_b_row_offset > DI_SRC_ROW_MAX)
    {
        static_assert(Descriptor.src_b_row_offset <= DI_SRC_ROW_MAX, "FPU direct-indexed src_b_row_offset must be in [0, 60]");
    }
    else
    {
        static_assert(is_di_aligned(Descriptor.src_b_row_offset), "FPU direct-indexed src_b_row_offset must be a multiple of 4 rows");
    }
    if constexpr (Descriptor.dest_row_offset > DI_DEST_ROW_MAX)
    {
        static_assert(Descriptor.dest_row_offset <= DI_DEST_ROW_MAX, "FPU direct-indexed dest_row_offset must be in [0, 1020]");
    }
    else
    {
        static_assert(is_di_aligned(Descriptor.dest_row_offset), "FPU direct-indexed dest_row_offset must be a multiple of 4 rows");
    }
    check_clear_dvalid<Descriptor.clear_dvalid>();
}

} // namespace detail

} // namespace hal::fpu
