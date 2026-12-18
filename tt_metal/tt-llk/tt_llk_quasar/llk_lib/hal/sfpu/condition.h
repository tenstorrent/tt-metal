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

/** @brief Select what @ref EnableCc does to the per-lane CC Enable flag (`SFPENCC.InstrMod[1:0]`, `Imm12[0]`). */
enum class CcEnable : std::uint8_t
{
    Keep    = 0u, ///< Leave CC Enable unchanged.
    Toggle  = 1u, ///< Invert CC Enable.
    Disable = 2u, ///< Clear CC Enable: every lane is active.
    Enable  = 3u, ///< Set CC Enable: a lane is active only while its CC Result is 1.
};

/** @brief Select the per-lane CC Result written by @ref EnableCc (`SFPENCC.Imm12[1]`). */
enum class CcResult : std::uint8_t
{
    Clear = 0u,
    Set   = 1u,
};

/**
 * @brief Describe one direct write of the predication state (`SFPENCC`).
 *
 * Writes CC Enable per `enable` and always writes CC Result per `result`, on every lane regardless
 * of the current predication state. Provide `.enable` explicitly.
 */
struct EnableCc
{
    CcEnable enable = static_cast<CcEnable>(0xffu);
    CcResult result = CcResult::Set;
};

/**
 * @brief Select the test @ref SetCc applies to produce the CC Result (`SFPSETCC.InstrMod`).
 *
 * - `Negative` / `NonNegative`: the sign bit of the source is set / clear.
 * - `NonZero` / `Zero`: the source is nonzero / zero in the selected @ref NumberFormat.
 * - `Immediate`: use `SetCc::value`.
 * - `Invert`: invert the current CC Result.
 */
enum class CcCondition : std::uint8_t
{
    Negative    = 0u,
    Immediate   = 1u,
    NonZero     = 2u,
    NonNegative = 4u,
    Zero        = 6u,
    Invert      = 8u,
};

/**
 * @brief Describe one CC Result update from an LReg test, an immediate, or an inversion (`SFPSETCC`).
 *
 * Provide `.condition` explicitly. The register tests need `.source`; `Immediate` and `Invert` do not
 * take one. `format` only affects `Zero` / `NonZero`: `Fp32` ignores the sign bit, so `-0.0` is zero.
 *
 * @note Executes only on active lanes, and writes CC Result 0 on a lane whose CC Enable is clear.
 * @note The `Fp32` zero test is a bit test: a subnormal is not zero.
 */
struct SetCc
{
    CcCondition condition = static_cast<CcCondition>(0xffu);
    Source source         = {};
    NumberFormat format   = NumberFormat::Int32;
    bool value            = false;
};

/**
 * @brief Select how @ref PushCc combines the current CC Result with the CC Stack (`SFPPUSHC.InstrMod`).
 *
 * `Push` adds a new entry holding the current CC state. Every other mode replaces the result of the
 * top entry, where `Top` is its old result and `Cc` the current CC Result:
 * `ReplaceTop` = `Cc`, `ReplaceTopInverted` = `!Cc`, `And` = `Top && Cc`, `Or` = `Top || Cc`,
 * `AndNotCc` = `Top && !Cc`, `OrNotCc` = `Top || !Cc`, `NotTopAnd` = `!Top && Cc`,
 * `NotTopOr` = `!Top || Cc`, `Nor` = `!Top && !Cc`, `Nand` = `!Top || !Cc`, `Xor`, `Xnor`.
 * `InvertBoth` stores `!Cc` and also inverts the current CC Result. `ForceTrue` / `ForceFalse` store
 * an enabled entry with result 1 / 0.
 */
enum class CcPushMode : std::uint8_t
{
    Push               = 0x0u,
    ReplaceTop         = 0x1u,
    ReplaceTopInverted = 0x2u,
    And                = 0x3u,
    Or                 = 0x4u,
    AndNotCc           = 0x5u,
    OrNotCc            = 0x6u,
    NotTopAnd          = 0x7u,
    NotTopOr           = 0x8u,
    Nor                = 0x9u,
    Nand               = 0xau,
    Xor                = 0xbu,
    Xnor               = 0xcu,
    InvertBoth         = 0xdu,
    ForceTrue          = 0xeu,
    ForceFalse         = 0xfu,
};

/** @brief Describe one CC Stack push or top-of-stack update (`SFPPUSHC`); executes on every lane. */
struct PushCc
{
    CcPushMode mode = CcPushMode::Push;
};

/**
 * @brief Select how @ref PopCc combines the top of the CC Stack into the CC state (`SFPPOPC.InstrMod`).
 *
 * `Pop` removes the top entry and restores CC Enable and CC Result from it. Every other mode keeps
 * the entry. `Peek` / `PeekInverted` copy its enable and its result / inverted result. The combine
 * modes keep CC Enable and write CC Result from `Top` (the entry's result) and `Cc` (the current
 * result): `And` = `Top && Cc`, `Or` = `Top || Cc`, `NotTopAnd` = `!Top && Cc`,
 * `NotTopOr` = `!Top || Cc`, `AndNotCc` = `Top && !Cc`, `OrNotCc` = `Top || !Cc`,
 * `Nor` = `!Top && !Cc`, `Nand` = `!Top || !Cc`, `Xor`, `Xnor`. `Disable` clears CC Enable and
 * Result; `ForceTrue` / `ForceFalse` set CC Enable with result 1 / 0.
 */
enum class CcPopMode : std::uint8_t
{
    Pop          = 0x0u,
    Peek         = 0x1u,
    PeekInverted = 0x2u,
    And          = 0x3u,
    Or           = 0x4u,
    NotTopAnd    = 0x5u,
    NotTopOr     = 0x6u,
    AndNotCc     = 0x7u,
    OrNotCc      = 0x8u,
    Nor          = 0x9u,
    Nand         = 0xau,
    Xor          = 0xbu,
    Xnor         = 0xcu,
    Disable      = 0xdu,
    ForceTrue    = 0xeu,
    ForceFalse   = 0xfu,
};

/** @brief Describe one CC Stack pop or top-of-stack read (`SFPPOPC`); executes on every lane. */
struct PopCc
{
    CcPopMode mode = CcPopMode::Pop;
};

namespace detail
{

inline constexpr std::uint32_t ENCC_RESULT_FROM_IMMEDIATE = 1u << 3;
inline constexpr std::uint32_t ENCC_ENABLE_FROM_IMMEDIATE = 2u;
inline constexpr std::uint32_t ENCC_RESULT_SHIFT          = 1u;
inline constexpr std::uint32_t SETCC_FP32_SHIFT           = 11u;

constexpr bool is_valid(const CcEnable enable)
{
    return hal::to_underlying(enable) <= hal::to_underlying(CcEnable::Enable);
}

constexpr bool is_valid(const CcResult result)
{
    return result == CcResult::Clear || result == CcResult::Set;
}

constexpr bool is_valid(const CcCondition condition)
{
    return condition == CcCondition::Negative || condition == CcCondition::Immediate || condition == CcCondition::NonZero ||
           condition == CcCondition::NonNegative || condition == CcCondition::Zero || condition == CcCondition::Invert;
}

constexpr bool reads_source(const CcCondition condition)
{
    return condition != CcCondition::Immediate && condition != CcCondition::Invert;
}

constexpr bool is_valid(const CcPushMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(CcPushMode::ForceFalse);
}

constexpr bool is_valid(const CcPopMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(CcPopMode::ForceFalse);
}

// The result always comes from Imm12[1], so one encoding covers Set and Clear. The enable comes from
// Imm12[0] for Enable and Disable, and from the keep/toggle select otherwise.
constexpr std::uint32_t encode(const EnableCc desc)
{
    const bool from_immediate     = desc.enable == CcEnable::Enable || desc.enable == CcEnable::Disable;
    const std::uint32_t enable    = desc.enable == CcEnable::Enable ? 1u : 0u;
    const std::uint32_t select    = from_immediate ? ENCC_ENABLE_FROM_IMMEDIATE : hal::to_underlying(desc.enable);
    const std::uint32_t immediate = (static_cast<std::uint32_t>(hal::to_underlying(desc.result)) << ENCC_RESULT_SHIFT) | enable;
    return TT_OP_SFPENCC(immediate, ENCC_RESULT_FROM_IMMEDIATE | select);
}

constexpr std::uint32_t encode(const SetCc desc)
{
    const std::uint32_t immediate = (static_cast<std::uint32_t>(hal::to_underlying(desc.format)) << SETCC_FP32_SHIFT) | static_cast<std::uint32_t>(desc.value);
    return TT_OP_SFPSETCC(immediate, index_or_zero(desc.source), hal::to_underlying(desc.condition));
}

} // namespace detail

namespace operation
{

/** @brief Encode a direct write of the predication state (`SFPENCC`). */
template <EnableCc Descriptor>
[[nodiscard]] constexpr hal::Operation enable_cc()
{
    static_assert(detail::is_valid(Descriptor.enable), "SFPU EnableCc enable must be Keep, Toggle, Disable, or Enable; set it explicitly");
    static_assert(detail::is_valid(Descriptor.result), "SFPU EnableCc result must be Clear or Set");
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a CC Result update (`SFPSETCC`). */
template <SetCc Descriptor>
[[nodiscard]] constexpr hal::Operation set_cc()
{
    static_assert(
        detail::is_valid(Descriptor.condition), "SFPU SetCc condition must be Negative, Immediate, NonZero, NonNegative, Zero, or Invert; set it explicitly");
    detail::check_number_format<Descriptor.format>();
    if constexpr (detail::is_valid(Descriptor.condition))
    {
        if constexpr (detail::reads_source(Descriptor.condition))
        {
            detail::check_source<Descriptor.source>();
        }
        else
        {
            detail::check_unused_source<Descriptor.source>();
        }
        static_assert(!Descriptor.value || Descriptor.condition == CcCondition::Immediate, "SFPU SetCc value is only used by CcCondition::Immediate");
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/**
 * @brief Encode a CC Result complement for the `else` arm of a predicated block (`SFPCOMPC`).
 *
 * Inverts CC Result on lanes whose enclosing CC Stack entry is active (or that have no entry), and
 * clears it on the others, so a nested `else` stays inside its outer condition. A lane whose CC
 * Enable is clear also has its CC Result cleared.
 */
[[nodiscard]] constexpr hal::Operation complement_cc()
{
    return hal::detail::make_operation(TT_OP_SFPCOMPC);
}

/** @brief Encode a CC Stack push or top-of-stack update (`SFPPUSHC`). */
template <PushCc Descriptor = PushCc {}>
[[nodiscard]] constexpr hal::Operation push_cc()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU PushCc mode must be a CcPushMode enumerator");
    return hal::detail::make_operation(TT_OP_SFPPUSHC(hal::to_underlying(Descriptor.mode)));
}

/** @brief Encode a CC Stack pop or top-of-stack read (`SFPPOPC`). */
template <PopCc Descriptor = PopCc {}>
[[nodiscard]] constexpr hal::Operation pop_cc()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU PopCc mode must be a CcPopMode enumerator");
    return hal::detail::make_operation(TT_OP_SFPPOPC(hal::to_underlying(Descriptor.mode)));
}

} // namespace operation

/** @brief Issue one direct write of the predication state immediately (`SFPENCC`). */
template <EnableCc Descriptor>
inline __attribute__((always_inline)) void enable_cc()
{
    hal::detail::run_immediate<operation::enable_cc<Descriptor>()>();
}

/** @brief Issue one CC Result update immediately (`SFPSETCC`). */
template <SetCc Descriptor>
inline __attribute__((always_inline)) void set_cc()
{
    hal::detail::run_immediate<operation::set_cc<Descriptor>()>();
}

/** @brief Issue one CC Result complement immediately (`SFPCOMPC`). */
inline __attribute__((always_inline)) void complement_cc()
{
    hal::detail::run_immediate<operation::complement_cc()>();
}

/** @brief Issue one CC Stack push or top-of-stack update immediately (`SFPPUSHC`). */
template <PushCc Descriptor = PushCc {}>
inline __attribute__((always_inline)) void push_cc()
{
    hal::detail::run_immediate<operation::push_cc<Descriptor>()>();
}

/** @brief Issue one CC Stack pop or top-of-stack read immediately (`SFPPOPC`). */
template <PopCc Descriptor = PopCc {}>
inline __attribute__((always_inline)) void pop_cc()
{
    hal::detail::run_immediate<operation::pop_cc<Descriptor>()>();
}

} // namespace hal::sfpu
