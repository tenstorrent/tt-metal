// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "tt_t6_trisc_map.h"
#include "utils/gpr.h"
#include "utils/helpers.h"
#include "utils/memory_ordering.h"
#include "utils/operation.h"
#include "utils/validate.h"

/**
 * @brief Quasar Scalar Unit (ThCon): GPR immediate loads, routed packer signal capture,
 *        local-register and indirect L1 transfers, arithmetic, bitwise, shift, comparison,
 *        and RISC MMIO GPR access.
 *
 * @note Scalar-unit instructions execute asynchronously from the RISC. In particular, @ref load_local
 *       (LOADREG) and @ref load_l1 (LOADIND) release the instruction queue once the memory request
 *       is issued while the read data returns to the destination GPR later:
 *       - Precede a following scalar instruction consuming a loaded GPR with
 *         @ref hal::sync::wait::stall<StallTarget::Scalar, StallCondition::ScalarIdle>().
 *       - Precede a WRCFG reading a scalar-written GPR (e.g. @ref hal::cfg::write from a GPR) with
 *         @ref hal::sync::wait::stall<StallTarget::Cfg, StallCondition::ScalarIdle>().
 *       - Drain the Scalar unit (e.g. @ref hal::sync::wait::unit_idle<BusyUnit::Scalar>()) before
 *         reading scalar-written GPRs through RISC MMIO or observing scalar stores from the RISC.
 */
namespace hal::scalar
{

/**
 * @brief Select whether an MMIO GPR store waits for completion.
 *
 * Under default TTSync tracking (@ref hal::sync::Track::All), hardware tracks MMIO GPR accesses
 * automatically. Request @ref Wait when GPR tracking is disabled (@ref hal::sync::Track::Cfg or
 * @ref hal::sync::Track::None) and a following Tensix instruction consumes the stored GPR.
 */
enum class Completion : std::uint8_t
{
    Deferred,
    Wait
};

/** @brief Select the unsigned 32-bit comparison performed by @ref compare. */
enum class Compare : std::uint8_t
{
    GreaterThan = 0,
    LessThan    = 1,
    Equal       = 2
};

/**
 * @brief Select the routed packer exponent statistic written by @ref set_signal (SETGPR).
 *
 * @note Usage contract: issue PACR, wait for the packer to become idle via
 *       @ref hal::sync::wait::stall<StallTarget::Scalar, StallCondition::Packer0Idle>() (or
 *       Packer1Idle) before calling @ref set_signal so the capture does not race the packer, then
 *       clear the statistic by pulsing @ref hal::cfg::FmtCtrl::ResetPacker0ExpStats or
 *       @ref hal::cfg::FmtCtrl::ResetPacker1ExpStats (via RMWCIB so unrelated fields in the word
 *       are not affected). Captured exponents always use an 8-bit bias and are unpredictable if
 *       the packed data contains Inf or NaN.
 * @note Supported signal/width matrix (each 8-bit exponent is zero-extended into bits [7:0]):
 *       - @ref SignalWidth::Bits128 captures all four signals (writes four consecutive GPRs starting
 *         at a 4-word-aligned destination, zeroing Dst+1..Dst+3).
 *       - @ref SignalWidth::Bits32 captures Packer 0 signals only (writes one GPR).
 *       - 16-bit half-word capture (on @ref hal::GprHalf) captures @ref Signal::Packer0MaxExp only
 *         (preserving the other half of the GPR).
 */
enum class Signal : std::uint8_t
{
    Packer0MaxExp = 0,
    Packer0MinExp = 1,
    Packer1MaxExp = 2,
    Packer1MinExp = 3
};

/**
 * @brief Select the destination width written by word-GPR @ref set_signal (SETGPR Payload_SigSelSize).
 *
 * @note Encoding 0 (16-bit) is selected implicitly by the @ref hal::GprHalf overload of @ref set_signal
 *       (which only accepts @ref Signal::Packer0MaxExp) rather than exposed here, because a 32-bit
 *       @ref hal::Gpr destination cannot name a low or high half-word.
 */
enum class SignalWidth : std::uint8_t
{
    Bits32  = 1,
    Bits128 = 2
};

/**
 * @brief Select the transfer size for indirect L1 loads and stores (LOADIND / STOREIND SizeSel).
 *
 * @note Hardware transfer semantics:
 *       - @ref Bits128 transfers 16 bytes across four consecutive GPRs from a 4-word-aligned data
 *         GPR (Data..Data+3); the effective L1 address is 16-byte aligned.
 *       - @ref Bits32 transfers one 32-bit GPR at a 4-byte-aligned L1 address.
 *       - @ref Bits16 transfers the low 16 bits of the data GPR at a 2-byte-aligned L1 address.
 *         LOADIND preserves bits [31:16] of the destination GPR (no zero-extension).
 *       - @ref Bits8 transfers the low 8 bits of the data GPR at any L1 byte address.
 *         LOADIND preserves bits [31:8] of the destination GPR (no zero-extension).
 */
enum class TransferWidth : std::uint8_t
{
    Bits128 = 0,
    Bits32  = 1,
    Bits16  = 2,
    Bits8   = 3
};

/**
 * @brief Select the issue-time byte auto-increment applied to the 16-bit offset half-GPR
 *        by indirect L1 loads and stores (LOADIND / STOREIND AutoIncSpec).
 *
 * @note Applied when the instruction issues (before LOADIND read data returns), with unsigned
 *       16-bit wraparound.
 */
enum class AutoIncrement : std::uint8_t
{
    None    = 0,
    Bytes2  = 1,
    Bytes4  = 2,
    Bytes16 = 3
};

/** @brief Select no byte offset (OffsetIndex = 0, AutoIncrement::None) for indirect L1 transfers. */
struct NoOffset
{
    static constexpr std::uint32_t word  = 0u;
    static constexpr bool high           = false;
    static constexpr std::uint32_t index = 0u;
    static constexpr AutoIncrement inc   = AutoIncrement::None;
};

/**
 * @brief Compile-time 16-bit byte-offset half-GPR and issue-time auto-increment operand for
 *        @ref load_l1 and @ref store_l1 (construct via @ref offset or @ref auto_inc).
 */
template <std::uint32_t Word, bool High, AutoIncrement Inc>
struct ByteOffset
{
    static constexpr std::uint32_t word  = Word;
    static constexpr bool high           = High;
    static constexpr std::uint32_t index = hal::GprHalf<Word, High>::index;
    static constexpr AutoIncrement inc   = Inc;

    static_assert(
        index != 0u,
        "Indirect L1 byte offset cannot use hal::gpr_low<0>() (hardware hardcodes OffsetIndex 0 to literal 0); omit the offset operand for zero offset");
    static_assert(hal::to_underlying(Inc) <= hal::to_underlying(AutoIncrement::Bytes16), "Scalar-unit auto-increment must be None, Bytes2, Bytes4, or Bytes16");
};

/** @brief Construct a non-incrementing 16-bit byte-offset operand for @ref load_l1 / @ref store_l1. */
template <std::uint32_t Word, bool High>
[[nodiscard]] inline constexpr ByteOffset<Word, High, AutoIncrement::None> offset(const hal::GprHalf<Word, High>) noexcept
{
    return {};
}

/** @brief Construct an issue-time auto-incrementing 16-bit byte-offset operand for @ref load_l1 / @ref store_l1. */
template <AutoIncrement Inc, std::uint32_t Word, bool High>
[[nodiscard]] inline constexpr ByteOffset<Word, High, Inc> auto_inc(const hal::GprHalf<Word, High>) noexcept
{
    static_assert(Inc != AutoIncrement::None, "auto_inc() requires a non-zero AutoIncrement (Bytes2, Bytes4, or Bytes16); use offset() for no increment");
    return {};
}

/** @brief Explicit unsigned immediate RHS operand for binary scalar-unit ALU operations. */
struct Immediate
{
    std::uint32_t value;

    explicit constexpr Immediate(const std::uint32_t immediate) noexcept : value(immediate)
    {
    }
};

/**
 * @brief Wrap an unsigned immediate for binary scalar-unit ALU operations.
 *
 * Requiring an explicit wrapper prevents legacy integer GPR indices from compiling silently as
 * immediate values.
 */
[[nodiscard]] inline constexpr Immediate imm(const std::uint32_t value) noexcept
{
    return Immediate(value);
}

namespace detail
{

inline constexpr std::uint32_t ImmediateMaxValue = 63u;
inline constexpr std::uint32_t ShiftMaxValue     = 31u;
inline constexpr std::uint32_t HalfGprMaxValue   = 0xffffu;

inline constexpr std::uint32_t SetGprImmediatePayloadSize = 0u;
inline constexpr std::uint32_t SetGprImmediateMode        = 0u;
inline constexpr std::uint32_t SetGprSignalMode           = 1u;
inline constexpr std::uint32_t SetGprSignalBits16         = 0u;

// LOADREG and STOREREG address LOCAL_REGS_BASE + 4 * RegAddr across the local-register aperture
// [LOCAL_REGS_BASE, TILE_COUNTERS_BASE) (debug/mailbox regs, PIC, TRISC0..3 LDM, L1 client regs,
// and tile-counter mirror). Higher TRISC MMIO regions lie outside this aperture.
inline constexpr std::uint32_t LocalRegisterBase      = LOCAL_REGS_BASE;
inline constexpr std::uint32_t LocalRegisterEnd       = TILE_COUNTERS_BASE;
inline constexpr std::uint32_t LocalRegisterWordShift = 2u;
inline constexpr std::uint32_t LocalRegisterIndexMask = (1u << 18u) - 1u;
static_assert(
    ((LocalRegisterEnd - LocalRegisterBase) >> LocalRegisterWordShift) <= (LocalRegisterIndexMask + 1u),
    "Local-register aperture exceeds the 18-bit LOADREG/STOREREG word-index field");

inline constexpr std::uint32_t StoreIndMemSelLocal = 0u;
inline constexpr std::uint32_t StoreIndMemSelL1    = 1u;

constexpr bool is_valid(const Completion completion)
{
    return completion == Completion::Deferred || completion == Completion::Wait;
}

constexpr bool is_valid(const Compare predicate)
{
    return predicate == Compare::GreaterThan || predicate == Compare::LessThan || predicate == Compare::Equal;
}

constexpr bool is_valid(const Signal signal)
{
    return hal::to_underlying(signal) <= hal::to_underlying(Signal::Packer1MinExp);
}

constexpr bool is_valid(const SignalWidth width)
{
    return width == SignalWidth::Bits32 || width == SignalWidth::Bits128;
}

constexpr bool is_valid(const TransferWidth width)
{
    return hal::to_underlying(width) <= hal::to_underlying(TransferWidth::Bits8);
}

constexpr bool is_valid_local_register(const std::uint32_t address)
{
    return address >= LocalRegisterBase && address < LocalRegisterEnd && (address & 0x3u) == 0u;
}

constexpr std::uint32_t local_register_word_index(const std::uint32_t address)
{
    return ((address - LocalRegisterBase) >> LocalRegisterWordShift) & LocalRegisterIndexMask;
}

template <typename T>
inline constexpr bool is_offset_operand_v = false;

template <>
inline constexpr bool is_offset_operand_v<NoOffset> = true;

template <std::uint32_t Word, bool High, AutoIncrement Inc>
inline constexpr bool is_offset_operand_v<ByteOffset<Word, High, Inc>> = true;

template <TransferWidth W, typename Offset>
constexpr bool validate_l1_operands()
{
    static_assert(is_valid(W), "Scalar-unit transfer width must be Bits128, Bits32, Bits16, or Bits8");
    static_assert(
        is_offset_operand_v<Offset>, "Scalar-unit L1 offset operand must be omitted, hal::scalar::offset(gpr_half), or hal::scalar::auto_inc<Inc>(gpr_half)");
    return is_offset_operand_v<Offset>;
}

constexpr bool is_supported(const Signal signal, const SignalWidth width)
{
    switch (width)
    {
        case SignalWidth::Bits32:
            return signal == Signal::Packer0MaxExp || signal == Signal::Packer0MinExp;
        case SignalWidth::Bits128:
            return is_valid(signal);
    }
    return false;
}

enum class Op : std::uint8_t
{
    Add,
    Subtract,
    MultiplyLowU16,
    BitAnd,
    BitOr,
    BitXor,
    ShiftLeft,
    ShiftRight,
    CompareGreaterThan,
    CompareLessThan,
    CompareEqual
};

struct Encoding
{
    std::uint32_t base_word;
    std::uint32_t max_immediate;
};

inline constexpr Encoding AluEncodings[] = {
    {TT_OP_ADDGPR(0u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_SUBGPR(0u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_MULGPR(0u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_BITWOPGPR(0u, 0u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_BITWOPGPR(0u, 1u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_BITWOPGPR(0u, 2u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_SHIFTGPR(0u, 0u, 0u, 0u, 0u), ShiftMaxValue},
    {TT_OP_SHIFTGPR(0u, 1u, 0u, 0u, 0u), ShiftMaxValue},
    {TT_OP_CMPGPR(0u, 0u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_CMPGPR(0u, 1u, 0u, 0u, 0u), ImmediateMaxValue},
    {TT_OP_CMPGPR(0u, 2u, 0u, 0u, 0u), ImmediateMaxValue},
};

constexpr Op compare_op(const Compare predicate)
{
    return static_cast<Op>(hal::to_underlying(Op::CompareGreaterThan) + hal::to_underlying(predicate));
}

template <typename T>
struct RhsTraits
{
    static constexpr bool valid = false;
};

template <std::uint32_t Index>
struct RhsTraits<hal::Gpr<Index>>
{
    static constexpr bool valid        = true;
    static constexpr bool is_immediate = false;

    static constexpr std::uint32_t value(const hal::Gpr<Index>) noexcept
    {
        return Index;
    }
};

template <>
struct RhsTraits<Immediate>
{
    static constexpr bool valid        = true;
    static constexpr bool is_immediate = true;

    static constexpr std::uint32_t value(const Immediate operand) noexcept
    {
        return operand.value;
    }
};

template <Op O, std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation binary(const hal::Gpr<Dst>, const hal::Gpr<Lhs>, const Rhs rhs)
{
    static_assert(RhsTraits<Rhs>::valid, "Scalar-unit RHS operand must be hal::gpr<Index>() or hal::scalar::imm(value)");
    if constexpr (RhsTraits<Rhs>::valid)
    {
        constexpr Encoding encoding      = AluEncodings[hal::to_underlying(O)];
        constexpr std::uint32_t is_const = RhsTraits<Rhs>::is_immediate ? 1u : 0u;
        const std::uint32_t rhs_value    = RhsTraits<Rhs>::value(rhs);
        if constexpr (RhsTraits<Rhs>::is_immediate)
        {
            hal::detail::require(rhs_value <= encoding.max_immediate, "Scalar-unit immediate out of range");
        }
        constexpr std::uint32_t fixed = encoding.base_word + (TT_OP_ADDGPR(is_const, Dst, 0u, Lhs) - TT_OP_ADDGPR(0u, 0u, 0u, 0u));
        return hal::detail::make_operation(fixed + (rhs_value << 6u));
    }
    else
    {
        return hal::detail::make_operation(0u);
    }
}

} // namespace detail

/**
 * @brief Encode immediate-mode SETGPR for one 16-bit half-word GPR slot without issuing it.
 *
 * @param destination Half-word GPR slot (use @ref hal::gpr_low or @ref hal::gpr_high).
 * @param value 16-bit immediate in [0, 0xffff].
 */
template <std::uint32_t Word, bool High>
inline constexpr __attribute__((always_inline)) hal::Operation set_operation(const hal::GprHalf<Word, High>, const std::uint32_t value)
{
    hal::detail::require(value <= detail::HalfGprMaxValue, "GPR half value must fit in 16 bits");
    constexpr std::uint32_t half_index = hal::GprHalf<Word, High>::index;
    // In immediate mode (SetSignalsMode == 0), hardware reads the full 16-bit immediate from bits
    // [23:8], so passing the 16-bit value through Payload_SigSel with Payload_SigSelSize == 0
    // intentionally places bits [15:14] into [23:22].
    return hal::detail::make_operation(TT_OP_SETGPR(detail::SetGprImmediatePayloadSize, value, detail::SetGprImmediateMode, half_index));
}

/**
 * @brief Set one 16-bit half-word GPR slot through Tensix (SETGPR), preserving the other half.
 *
 * @param destination Half-word GPR slot (use @ref hal::gpr_low or @ref hal::gpr_high).
 * @param value 16-bit immediate in [0, 0xffff].
 */
template <std::uint32_t Word, bool High>
inline __attribute__((always_inline)) void set(const hal::GprHalf<Word, High> destination, const std::uint32_t value)
{
    hal::run(set_operation(destination, value));
}

/** @brief Set all 32 bits of a GPR through Tensix (two SETGPR instructions: low half then high half). */
template <std::uint32_t Dst>
inline __attribute__((always_inline)) void set(const hal::Gpr<Dst>, const std::uint32_t value)
{
    set(hal::gpr_low<Dst>(), value & detail::HalfGprMaxValue);
    set(hal::gpr_high<Dst>(), value >> 16u);
}

/**
 * @brief Encode 16-bit signal-mode SETGPR writing a routed packer statistic into a half-word GPR.
 *
 * @tparam S Routed packer exponent signal source; only @ref Signal::Packer0MaxExp is supported at 16 bits.
 * @see Signal for usage contract and supported width matrix.
 */
template <Signal S, std::uint32_t Word, bool High>
inline constexpr __attribute__((always_inline)) hal::Operation set_signal_operation(const hal::GprHalf<Word, High>)
{
    static_assert(detail::is_valid(S), "Scalar-unit signal source must be Packer0/1 MaxExp or MinExp");
    static_assert(
        !detail::is_valid(S) || S == Signal::Packer0MaxExp,
        "16-bit SETGPR signal capture only supports Signal::Packer0MaxExp; use Bits32 or Bits128 on hal::Gpr");
    constexpr std::uint32_t half_index = hal::GprHalf<Word, High>::index;
    return hal::detail::make_operation(TT_OP_SETGPR(detail::SetGprSignalBits16, hal::to_underlying(S), detail::SetGprSignalMode, half_index));
}

/**
 * @brief Encode 32-bit or 128-bit signal-mode SETGPR writing a routed packer statistic into GPRs.
 *
 * @tparam S Routed packer exponent signal source.
 * @tparam W Transfer width: @ref SignalWidth::Bits32 (one GPR, Packer 0 only) or
 *           @ref SignalWidth::Bits128 (four consecutive GPRs from a 4-word-aligned destination,
 *           zeroing Dst+1..Dst+3; all four signals).
 * @see Signal for usage contract and supported width matrix.
 */
template <Signal S, SignalWidth W, std::uint32_t Dst>
inline constexpr __attribute__((always_inline)) hal::Operation set_signal_operation(const hal::Gpr<Dst>)
{
    static_assert(detail::is_valid(S), "Scalar-unit signal source must be Packer0/1 MaxExp or MinExp");
    static_assert(detail::is_valid(W), "Scalar-unit signal width must be Bits32 or Bits128");
    static_assert(
        !detail::is_valid(S) || W != SignalWidth::Bits32 || detail::is_supported(S, W),
        "32-bit SETGPR signal capture only supports Packer0 signals; use SignalWidth::Bits128 for Packer1");
    if constexpr (W == SignalWidth::Bits128)
    {
        static_assert((Dst & 0x3u) == 0u, "128-bit SETGPR signal write destination must be four-word aligned");
    }
    return hal::detail::make_operation(TT_OP_SETGPR(hal::to_underlying(W), hal::to_underlying(S), detail::SetGprSignalMode, Dst * 2u));
}

/**
 * @brief Capture a routed packer statistic into a 16-bit half-word GPR (SETGPR signal mode).
 *
 * @tparam S Routed packer exponent signal source; only @ref Signal::Packer0MaxExp is supported at 16 bits.
 * @see Signal for usage contract and supported width matrix.
 */
template <Signal S, std::uint32_t Word, bool High>
inline __attribute__((always_inline)) void set_signal(const hal::GprHalf<Word, High> destination)
{
    hal::run(set_signal_operation<S>(destination));
}

/**
 * @brief Capture a routed packer statistic into a 32-bit or 128-bit GPR destination (SETGPR signal mode).
 *
 * @tparam S Routed packer exponent signal source.
 * @tparam W Transfer width (@ref SignalWidth::Bits32 or @ref SignalWidth::Bits128).
 * @see Signal for usage contract and supported width matrix.
 */
template <Signal S, SignalWidth W, std::uint32_t Dst>
inline __attribute__((always_inline)) void set_signal(const hal::Gpr<Dst> destination)
{
    hal::run(set_signal_operation<S, W>(destination));
}

/** @brief Encode ADDGPR (GPR or 6-bit unsigned @ref imm [0, 63] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation add_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::Add>(destination, lhs, rhs);
}

/** @brief Add lhs and rhs (GPR or 6-bit @ref imm [0, 63]) with unsigned 32-bit wraparound (ADDGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void add(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(add_operation(destination, lhs, rhs));
}

/** @brief Encode SUBGPR (GPR or 6-bit unsigned @ref imm [0, 63] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation subtract_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::Subtract>(destination, lhs, rhs);
}

/** @brief Subtract rhs (GPR or 6-bit @ref imm [0, 63]) from lhs with unsigned 32-bit wraparound (SUBGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void subtract(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(subtract_operation(destination, lhs, rhs));
}

/** @brief Encode MULGPR (GPR or 6-bit unsigned @ref imm [0, 63] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation multiply_low_u16_operation(
    const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::MultiplyLowU16>(destination, lhs, rhs);
}

/** @brief Multiply the low 16 unsigned bits of lhs and rhs (GPR or 6-bit @ref imm [0, 63]) into 32 bits (MULGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void multiply_low_u16(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(multiply_low_u16_operation(destination, lhs, rhs));
}

/** @brief Encode bitwise-AND BITWOPGPR (GPR or 6-bit @ref imm [0, 63] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation bit_and_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::BitAnd>(destination, lhs, rhs);
}

/** @brief Compute 32-bit bitwise AND of lhs and rhs (GPR or zero-extended 6-bit @ref imm [0, 63]) (BITWOPGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void bit_and(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(bit_and_operation(destination, lhs, rhs));
}

/** @brief Encode bitwise-OR BITWOPGPR (GPR or 6-bit @ref imm [0, 63] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation bit_or_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::BitOr>(destination, lhs, rhs);
}

/** @brief Compute 32-bit bitwise OR of lhs and rhs (GPR or zero-extended 6-bit @ref imm [0, 63]) (BITWOPGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void bit_or(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(bit_or_operation(destination, lhs, rhs));
}

/** @brief Encode bitwise-XOR BITWOPGPR (GPR or 6-bit @ref imm [0, 63] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation bit_xor_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::BitXor>(destination, lhs, rhs);
}

/** @brief Compute 32-bit bitwise XOR of lhs and rhs (GPR or zero-extended 6-bit @ref imm [0, 63]) (BITWOPGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void bit_xor(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(bit_xor_operation(destination, lhs, rhs));
}

/** @brief Encode logical left SHIFTGPR (GPR or 5-bit @ref imm [0, 31] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation shift_left_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::ShiftLeft>(destination, lhs, rhs);
}

/** @brief Logically shift lhs left by the low 5 bits of rhs (GPR or 5-bit @ref imm [0, 31]) (SHIFTGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void shift_left(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(shift_left_operation(destination, lhs, rhs));
}

/** @brief Encode logical right SHIFTGPR (GPR or 5-bit @ref imm [0, 31] rhs) without issuing it. */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation shift_right_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    return detail::binary<detail::Op::ShiftRight>(destination, lhs, rhs);
}

/** @brief Logically shift lhs right by the low 5 bits of rhs (GPR or 5-bit @ref imm [0, 31]) (SHIFTGPR). */
template <std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void shift_right(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(shift_right_operation(destination, lhs, rhs));
}

/** @brief Encode unsigned 32-bit CMPGPR (GPR or 6-bit @ref imm [0, 63] rhs) without issuing it. */
template <Compare Predicate, std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline constexpr __attribute__((always_inline)) hal::Operation compare_operation(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    static_assert(detail::is_valid(Predicate), "Scalar-unit comparison must be GreaterThan, LessThan, or Equal");
    if constexpr (detail::is_valid(Predicate))
    {
        return detail::binary<detail::compare_op(Predicate)>(destination, lhs, rhs);
    }
    else
    {
        return hal::detail::make_operation(0u);
    }
}

/** @brief Compare unsigned 32-bit lhs with rhs (GPR or 6-bit @ref imm [0, 63]) and write 0 or 1 (CMPGPR). */
template <Compare Predicate, std::uint32_t Dst, std::uint32_t Lhs, typename Rhs>
inline __attribute__((always_inline)) void compare(const hal::Gpr<Dst> destination, const hal::Gpr<Lhs> lhs, const Rhs rhs)
{
    hal::run(compare_operation<Predicate>(destination, lhs, rhs));
}

/**
 * @brief Encode LOADREG reading a 32-bit local register into a GPR without issuing it.
 *
 * @param destination Destination 32-bit GPR.
 * @param address Word-aligned byte address in [LOCAL_REGS_BASE, TILE_COUNTERS_BASE) (debug/mailbox
 *                regs, PIC, TRISC0..3 LDM, L1 client regs, tile-counter mirror).
 * @note Completes asynchronously after issue; stall on @ref hal::sync::StallCondition::ScalarIdle
 *       before reading @p destination from a subsequent scalar instruction or WRCFG, or drain the
 *       Scalar unit before reading through RISC MMIO.
 */
template <std::uint32_t Dst>
inline constexpr __attribute__((always_inline)) hal::Operation load_local_operation(const hal::Gpr<Dst>, const std::uint32_t address)
{
    hal::detail::require(
        detail::is_valid_local_register(address), "LOADREG address must be a word-aligned local register in [LOCAL_REGS_BASE, TILE_COUNTERS_BASE)");
    return hal::detail::make_operation(TT_OP_LOADREG(Dst, detail::local_register_word_index(address)));
}

/** @brief Issue LOADREG (@see load_local_operation). */
template <std::uint32_t Dst>
inline __attribute__((always_inline)) void load_local(const hal::Gpr<Dst> destination, const std::uint32_t address)
{
    hal::run(load_local_operation(destination, address));
}

/**
 * @brief Encode STOREREG writing a GPR to a 32-bit local register without issuing it.
 *
 * @param source Source 32-bit GPR.
 * @param address Word-aligned byte address in [LOCAL_REGS_BASE, TILE_COUNTERS_BASE).
 */
template <std::uint32_t Src>
inline constexpr __attribute__((always_inline)) hal::Operation store_local_operation(const hal::Gpr<Src>, const std::uint32_t address)
{
    hal::detail::require(
        detail::is_valid_local_register(address), "STOREREG address must be a word-aligned local register in [LOCAL_REGS_BASE, TILE_COUNTERS_BASE)");
    return hal::detail::make_operation(TT_OP_STOREREG(Src, detail::local_register_word_index(address)));
}

/** @brief Issue STOREREG (@see store_local_operation). */
template <std::uint32_t Src>
inline __attribute__((always_inline)) void store_local(const hal::Gpr<Src> source, const std::uint32_t address)
{
    hal::run(store_local_operation(source, address));
}

/**
 * @brief Encode 32-bit zero-offset indirect local-register store (STOREIND, MemSel = 0) without issuing it.
 *
 * @param source Source 32-bit GPR holding the value to store.
 * @param address GPR holding a word-aligned 32-bit byte address in [LOCAL_REGS_BASE, TILE_COUNTERS_BASE).
 * @note Only 32-bit zero-offset indirect writes are supported for the local-register aperture.
 */
template <std::uint32_t Src, std::uint32_t Addr>
inline constexpr __attribute__((always_inline)) hal::Operation store_local_indirect_operation(const hal::Gpr<Src>, const hal::Gpr<Addr>)
{
    return hal::detail::make_operation(
        TT_OP_STOREIND(hal::to_underlying(TransferWidth::Bits32), detail::StoreIndMemSelLocal, NoOffset::index, hal::to_underlying(NoOffset::inc), Src, Addr));
}

/** @brief Issue 32-bit indirect local-register STOREIND (@see store_local_indirect_operation). */
template <std::uint32_t Src, std::uint32_t Addr>
inline __attribute__((always_inline)) void store_local_indirect(const hal::Gpr<Src> source, const hal::Gpr<Addr> address)
{
    hal::run(store_local_indirect_operation(source, address));
}

/**
 * @brief Encode indirect L1 load (LOADIND) without issuing it.
 *
 * @tparam W Transfer width (@ref TransferWidth); @ref TransferWidth::Bits128 requires 4-word
 *           alignment on @p destination.
 * @param destination Destination GPR (or 4-word-aligned base GPR for @ref TransferWidth::Bits128).
 * @param base_16B GPR holding the L1 base address in 16-byte units (byte_addr >> 4); effective
 *                 L1 byte addresses must stay within the 4 MB L1 aperture and be aligned to @p W.
 * @param byte_offset Optional byte-offset operand: omit for zero offset, @ref offset(gpr_half), or
 *                    @ref auto_inc<Inc>(gpr_half).
 * @note Completes asynchronously after issue; stall on @ref hal::sync::StallCondition::ScalarIdle
 *       before reading @p destination from a subsequent scalar instruction or WRCFG, or drain the
 *       Scalar unit before reading through RISC MMIO.
 */
template <TransferWidth W, std::uint32_t Dst, std::uint32_t Addr, typename Offset = NoOffset>
inline constexpr __attribute__((always_inline)) hal::Operation load_l1_operation(const hal::Gpr<Dst>, const hal::Gpr<Addr>, const Offset = {})
{
    if constexpr (detail::validate_l1_operands<W, Offset>())
    {
        if constexpr (W == TransferWidth::Bits128)
        {
            static_assert((Dst & 0x3u) == 0u, "128-bit LOADIND destination GPR must be four-word aligned");
        }
        if constexpr (Offset::inc != AutoIncrement::None)
        {
            constexpr std::uint32_t dst_words = (W == TransferWidth::Bits128) ? 4u : 1u;
            constexpr bool dst_preserves_high = (W == TransferWidth::Bits16 || W == TransferWidth::Bits8);
            constexpr bool overlaps           = (Offset::word >= Dst && Offset::word < Dst + dst_words) && !(dst_preserves_high && Offset::high);
            static_assert(!overlaps, "LOADIND destination GPR overlaps auto-incremented offset GPR (async load return overwrites the increment)");
        }
        return hal::detail::make_operation(TT_OP_LOADIND(hal::to_underlying(W), Offset::index, hal::to_underlying(Offset::inc), Dst, Addr));
    }
    else
    {
        return hal::detail::make_operation(0u);
    }
}

/** @brief Issue indirect L1 LOADIND (@see load_l1_operation). */
template <TransferWidth W, std::uint32_t Dst, std::uint32_t Addr, typename Offset = NoOffset>
inline __attribute__((always_inline)) void load_l1(const hal::Gpr<Dst> destination, const hal::Gpr<Addr> base_16B, const Offset byte_offset = {})
{
    hal::run(load_l1_operation<W>(destination, base_16B, byte_offset));
}

/**
 * @brief Encode indirect L1 store (STOREIND, MemSel = 1) without issuing it.
 *
 * @tparam W Transfer width (@ref TransferWidth); @ref TransferWidth::Bits128 requires 4-word
 *           alignment on @p source.
 * @param source Source GPR (or 4-word-aligned base GPR for @ref TransferWidth::Bits128).
 * @param base_16B GPR holding the L1 base address in 16-byte units (byte_addr >> 4); effective
 *                 L1 byte addresses must stay within the 4 MB L1 aperture and be aligned to @p W.
 * @param byte_offset Optional byte-offset operand: omit for zero offset, @ref offset(gpr_half), or
 *                    @ref auto_inc<Inc>(gpr_half).
 */
template <TransferWidth W, std::uint32_t Src, std::uint32_t Addr, typename Offset = NoOffset>
inline constexpr __attribute__((always_inline)) hal::Operation store_l1_operation(const hal::Gpr<Src>, const hal::Gpr<Addr>, const Offset = {})
{
    if constexpr (detail::validate_l1_operands<W, Offset>())
    {
        if constexpr (W == TransferWidth::Bits128)
        {
            static_assert((Src & 0x3u) == 0u, "128-bit STOREIND source GPR must be four-word aligned");
        }
        return hal::detail::make_operation(
            TT_OP_STOREIND(hal::to_underlying(W), detail::StoreIndMemSelL1, Offset::index, hal::to_underlying(Offset::inc), Src, Addr));
    }
    else
    {
        return hal::detail::make_operation(0u);
    }
}

/** @brief Issue indirect L1 STOREIND (@see store_l1_operation). */
template <TransferWidth W, std::uint32_t Src, std::uint32_t Addr, typename Offset = NoOffset>
inline __attribute__((always_inline)) void store_l1(const hal::Gpr<Src> source, const hal::Gpr<Addr> base_16B, const Offset byte_offset = {})
{
    hal::run(store_l1_operation<W>(source, base_16B, byte_offset));
}

/**
 * @brief RISC MMIO access to this TRISC's 64-entry GPR window (REGFILE_BASE).
 */
namespace mmio
{

/**
 * @brief Write a 32-bit value to a GPR through RISC MMIO.
 *
 * @tparam C Completion policy; defaults to @ref Completion::Deferred. Use @ref Completion::Wait
 *           when TTSync GPR tracking is disabled and a following Tensix op reads the GPR.
 */
template <Completion C = Completion::Deferred, std::uint32_t Index>
inline __attribute__((always_inline)) void set(const hal::Gpr<Index>, const std::uint32_t value)
{
    static_assert(detail::is_valid(C), "Scalar-unit completion must be Deferred or Wait");
    if constexpr (C == Completion::Wait)
    {
        hal::detail::store_blocking(&ckernel::regfile[Index], value);
    }
    else
    {
        ckernel::regfile[Index] = value;
    }
}

/**
 * @brief Read a 32-bit GPR through RISC MMIO.
 *
 * @note TTSync orders instruction issue, not Scalar-unit writeback; drain the Scalar unit (e.g.
 *       @ref hal::sync::wait::unit_idle<BusyUnit::Scalar>() or @ref hal::sync::wait::thread_idle())
 *       before reading a GPR written by a preceding Tensix instruction in every tracking mode.
 */
template <std::uint32_t Index>
[[nodiscard]] inline __attribute__((always_inline)) std::uint32_t read(const hal::Gpr<Index>)
{
    return ckernel::regfile[Index];
}

} // namespace mmio

} // namespace hal::scalar
