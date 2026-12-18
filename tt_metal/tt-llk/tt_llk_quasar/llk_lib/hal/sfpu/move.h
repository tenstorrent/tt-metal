// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "types.h"

namespace hal::sfpu
{

/** @brief Select the operation of @ref Move (`SFPMOV.InstrMod`). */
enum class MoveMode : std::uint8_t
{
    Copy         = 0u,
    Negate       = 1u, ///< Copy with the sign bit inverted.
    CopyAllLanes = 2u, ///< Copy in every lane, ignoring the lane enable (CC) state.
};

/** @brief Describe one register move (`SFPMOV`); provide `.dest` and `.source` explicitly. */
struct Move
{
    LReg dest     = detail::UNSET_LREG;
    Source source = {};
    MoveMode mode = MoveMode::Copy;
};

/**
 * @brief Identify a register of the read-only SFPU status view (`RS[0..15]`).
 *
 * The values match @ref ConfigRegister for the registers both views share.
 */
enum class StatusRegister : std::uint8_t
{
    MacroInstruction4 = 0u,
    MacroInstruction5 = 1u,
    MacroInstruction6 = 2u,
    MacroInstruction7 = 3u,
    MacroSequence0    = 4u,
    MacroSequence1    = 5u,
    MacroSequence2    = 6u,
    MacroSequence3    = 7u,
    MacroControl      = 8u,
    Prng              = 9u, ///< Per-lane PRNG state; reading it advances the PRNG one step.
    Control           = 15u,
};

/** @brief Describe one status-register read into an LReg (`SFPMOV` from the status view); provide both fields explicitly. */
struct ReadStatus
{
    LReg dest             = detail::UNSET_LREG;
    StatusRegister source = static_cast<StatusRegister>(0xffu);
};

/**
 * @brief Select the operation of @ref Shift2 (`SFPSHFT2.InstrMod`).
 *
 * The first five modes permute whole registers; "local" moves stay within a lane's `LREG0..3`, "global"
 * moves cross to the neighbouring SFPU column, and take 2 cycles. The last two are the bitwise shifts
 * of @ref Shift, provided in the Round unit so a LOADMACRO sequence can pair them with a Simple-unit instruction.
 *
 * - `LocalParallelShift`: `L0 = L1; L1 = L2; L2 = L3; L3 = 0`.
 * - `LocalSerialShift`: as above, but `L3` takes `L0` of the next row (0 in the last row).
 * - `GlobalRotateWithLocalShift`: as above, but `L3` takes `source` of the previous column (wrapping).
 * - `GlobalRotate`: `dest` takes `source` of the previous column (wrapping).
 * - `GlobalShift`: `dest` takes `source` of the previous column (0 in column 0).
 * - `BitShiftByRegister`: `dest` shifts logically by `source` (left if positive, right if negative).
 * - `BitShiftByImmediate`: `dest` shifts logically by `immediate`.
 */
enum class Shift2Mode : std::uint8_t
{
    LocalParallelShift         = 0u,
    LocalSerialShift           = 1u,
    GlobalRotateWithLocalShift = 2u,
    GlobalRotate               = 3u,
    GlobalShift                = 4u,
    BitShiftByRegister         = 5u,
    BitShiftByImmediate        = 6u,
};

/**
 * @brief Describe one Round-unit permute or shift (`SFPSHFT2`); provide `.mode` explicitly.
 *
 * Set only the fields the mode uses: `.dest` for `GlobalRotate` onward, `.source` for
 * `GlobalRotateWithLocalShift` through `BitShiftByRegister`, and `.immediate` in `[-2048, 2047]` for
 * `BitShiftByImmediate`.
 *
 * @note Quasar A0 erratum: when an `SFPSHFT2` `GlobalRotateWithLocalShift`, `GlobalRotate` or
 *       `GlobalShift` reads as `source` the result of a 2-cycle instruction (such as any MAD-unit
 *       instruction) issued directly before it, issue another instruction, such as
 *       `hal::nop::vector()`, in between.
 */
struct Shift2
{
    Shift2Mode mode        = static_cast<Shift2Mode>(0xffu);
    LReg dest              = detail::UNSET_LREG;
    Source source          = {};
    std::int32_t immediate = 0;
};

namespace detail
{

inline constexpr std::uint32_t MOVE_FROM_STATUS = 8u;

constexpr bool is_valid(const MoveMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(MoveMode::CopyAllLanes);
}

constexpr bool is_valid(const StatusRegister reg)
{
    return hal::to_underlying(reg) <= hal::to_underlying(StatusRegister::Prng) || reg == StatusRegister::Control;
}

constexpr bool is_valid(const Shift2Mode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(Shift2Mode::BitShiftByImmediate);
}

constexpr bool uses_dest(const Shift2Mode mode)
{
    return hal::to_underlying(mode) >= hal::to_underlying(Shift2Mode::GlobalRotate);
}

constexpr bool uses_source(const Shift2Mode mode)
{
    return hal::to_underlying(mode) >= hal::to_underlying(Shift2Mode::GlobalRotateWithLocalShift) &&
           hal::to_underlying(mode) <= hal::to_underlying(Shift2Mode::BitShiftByRegister);
}

constexpr std::uint32_t encode(const Move desc)
{
    return TT_OP_SFPMOV(desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.mode));
}

constexpr std::uint32_t encode(const ReadStatus desc)
{
    return TT_OP_SFPMOV(hal::to_underlying(desc.source), hal::to_underlying(desc.dest), MOVE_FROM_STATUS);
}

constexpr std::uint32_t encode(const Shift2 desc)
{
    const std::uint32_t dest = desc.dest == UNSET_LREG ? 0u : hal::to_underlying(desc.dest);
    return TT_OP_SFPSHFT2(signed_imm12(desc.immediate), index_or_zero(desc.source), dest, hal::to_underlying(desc.mode));
}

} // namespace detail

namespace operation
{

/** @brief Encode a register move (`SFPMOV`). */
template <Move Descriptor>
[[nodiscard]] constexpr hal::Operation move()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU Move mode must be Copy, Negate, or CopyAllLanes");
    detail::check_dest<Descriptor.dest>();
    detail::check_source<Descriptor.source>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a status-register read (`SFPMOV` from the status view). */
template <ReadStatus Descriptor>
[[nodiscard]] constexpr hal::Operation read_status()
{
    detail::check_dest<Descriptor.dest>();
    static_assert(detail::is_valid(Descriptor.source), "SFPU ReadStatus source must be a StatusRegister enumerator; set it explicitly");
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a Round-unit permute or shift (`SFPSHFT2`). */
template <Shift2 Descriptor>
[[nodiscard]] constexpr hal::Operation shift2()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU Shift2 mode must be a Shift2Mode enumerator; set it explicitly");
    if constexpr (detail::is_valid(Descriptor.mode))
    {
        if constexpr (detail::uses_dest(Descriptor.mode))
        {
            detail::check_dest<Descriptor.dest>();
        }
        else
        {
            static_assert(Descriptor.dest == detail::UNSET_LREG, "SFPU Shift2 local shifts always move L0..L3; leave dest unset");
        }
        if constexpr (detail::uses_source(Descriptor.mode))
        {
            detail::check_source<Descriptor.source>();
        }
        else
        {
            detail::check_unused_source<Descriptor.source>();
        }
        if constexpr (Descriptor.mode == Shift2Mode::BitShiftByImmediate)
        {
            detail::check_signed_imm12<Descriptor.immediate>();
        }
        else
        {
            detail::check_unused_immediate<Descriptor.immediate>();
        }
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/**
 * @brief Encode a cross-lane transpose (`SFPTRANSP`).
 *
 * Within each SFPU slice the four rows and `LREG0..3` form a 4x4 grid that is transposed, as do the
 * rows and `LREG4..7`: an enabled lane in row `r` loads `LREG[c]` from `LREG[r]` of row `c`.
 */
[[nodiscard]] constexpr hal::Operation transpose()
{
    return hal::detail::make_operation(TT_OP_SFPTRANSP);
}

} // namespace operation

/** @brief Issue one register move immediately (`SFPMOV`). */
template <Move Descriptor>
inline __attribute__((always_inline)) void move()
{
    hal::detail::run_immediate<operation::move<Descriptor>()>();
}

/** @brief Issue one status-register read immediately (`SFPMOV` from the status view). */
template <ReadStatus Descriptor>
inline __attribute__((always_inline)) void read_status()
{
    hal::detail::run_immediate<operation::read_status<Descriptor>()>();
}

/** @brief Issue one Round-unit permute or shift immediately (`SFPSHFT2`). */
template <Shift2 Descriptor>
inline __attribute__((always_inline)) void shift2()
{
    hal::detail::run_immediate<operation::shift2<Descriptor>()>();
}

/** @brief Issue one cross-lane transpose immediately (`SFPTRANSP`). */
inline __attribute__((always_inline)) void transpose()
{
    hal::detail::run_immediate<operation::transpose()>();
}

} // namespace hal::sfpu
