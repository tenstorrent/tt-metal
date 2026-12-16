// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "../utils/validate.h"
#include "ckernel_ops.h"
#include "types.h"

/**
 * @brief Explicit single-instruction Quasar RWC encoders (`SETRWC`, `INCRWC`) for runtime and constant use.
 *
 * For compile-time multi-counter instruction fusion, see `hal/rwc/planner.h` (@ref hal::rwc::Counters).
 *
 * @note `SETRWC` and `INCRWC` execute on instruction issue (`INSTISSUE`). `ClearDvalid`
 *       unconditionally clears source data-valid and releases the bank (like `CLEARDVALID`,
 *       overriding per-thread `hal::cfg::ClrDvalid[thread]` disable bits). The 2-bit `Fidelity`
 *       counter adds onto `hal::cfg::FidelityBase[thread].Phase`.
 * @note `SfpuSp` has no carriage-return mode (`SETRWC` sets `x_counter = value` and clears
 *       `x_cr = 0`), and cannot share a `SETRWC` with `Dest` `Save` (`C_TO_CR_MODE`).
 */
namespace hal::rwc
{

namespace detail
{

inline constexpr std::uint32_t SRCA_BIT     = 1u << 0;
inline constexpr std::uint32_t SRCB_BIT     = 1u << 1;
inline constexpr std::uint32_t DEST_BIT     = 1u << 2;
inline constexpr std::uint32_t FIDELITY_BIT = 1u << 3;
inline constexpr std::uint32_t SFPU_SP_BIT  = 1u << 4;

inline constexpr std::uint32_t CR_A_BIT = 1u << 0;
inline constexpr std::uint32_t CR_B_BIT = 1u << 1;
inline constexpr std::uint32_t CR_D_BIT = 1u << 2;

// On Quasar SETRWC, Dest C_TO_CR_MODE (rwc_cr[3]) must be paired with CR_D (rwc_cr[2]) so hardware
// selects rwc_val[11:0] rather than the low 8 instruction bits. Invalid when sfpu_sp is also set.
inline constexpr std::uint32_t DEST_SAVE_CR_BITS = 0xcu;

} // namespace detail

/** @brief Optional `Fidelity` update (`Clear` only). */
struct FidelityUpdate
{
    bool clear = false;

    constexpr FidelityUpdate() = default;

    constexpr __attribute__((always_inline)) FidelityUpdate(Clear) : clear(true)
    {
    }
};

/** @brief Per-counter mode for `SrcA` / `SrcB` in a single `SETRWC`. */
enum class SetMode : std::uint8_t
{
    None      = 0u,
    Set       = 1u, ///< `X = X_Cr = value` (`Clear` when `value == 0`).
    AdvanceCr = 2u, ///< `X = X_Cr = (X_Cr + value) mod 1024` (`Rewind` when `value == 0`).
};

/** @brief Per-counter mode for `Dest` in a single `SETRWC`. */
enum class DestSetMode : std::uint8_t
{
    None      = 0u,
    Set       = 1u, ///< `Dest = Dest_Cr = value`.
    AdvanceCr = 2u, ///< `Dest = Dest_Cr = (Dest_Cr + value) mod 1024`.
    Save      = 3u, ///< `Dest = Dest_Cr = (Dest + value) mod 1024` (incompatible with `sfpu_sp`).
};

namespace detail
{

constexpr bool is_valid(const SetMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(SetMode::AdvanceCr);
}

constexpr bool is_valid(const DestSetMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(DestSetMode::Save);
}

} // namespace detail

/** @brief Explicit single `SETRWC` instruction sharing one 10-bit @ref value (`0..1023`). */
struct SetRwc
{
    std::uint32_t value      = 0u;
    SetMode src_a            = SetMode::None;
    SetMode src_b            = SetMode::None;
    DestSetMode dest         = DestSetMode::None;
    FidelityUpdate fidelity  = {};    ///< Clear fidelity phase to 0 (ignores @ref value).
    bool sfpu_sp             = false; ///< When true, sets `SfpuSp = value` and `SfpuSp_Cr = 0` (incompatible with `Dest` `Save`).
    ClearDvalid clear_dvalid = ClearDvalid::None;

    /** @brief Encode this `SETRWC` instruction without issuing it. */
    [[nodiscard]] constexpr __attribute__((always_inline)) hal::Operation operation() const
    {
        hal::detail::require(detail::is_valid(clear_dvalid), "SETRWC ClearDvalid must be None, SrcA, SrcB, or Both");
        hal::detail::require(detail::is_valid(src_a), "SETRWC src_a SetMode must be None, Set, or AdvanceCr");
        hal::detail::require(detail::is_valid(src_b), "SETRWC src_b SetMode must be None, Set, or AdvanceCr");
        hal::detail::require(detail::is_valid(dest), "SETRWC dest DestSetMode must be None, Set, AdvanceCr, or Save");
        hal::detail::require(value <= SETRWC_VAL_MAX, "SETRWC value must fit in 10 bits (<= 1023)");
        hal::detail::require(!(dest == DestSetMode::Save && sfpu_sp), "SETRWC Dest Save (C_TO_CR_MODE) cannot be combined with sfpu_sp");

        const std::uint32_t numeric_mask = (src_a != SetMode::None ? detail::SRCA_BIT : 0u) | (src_b != SetMode::None ? detail::SRCB_BIT : 0u) |
                                           (dest != DestSetMode::None ? detail::DEST_BIT : 0u) | (sfpu_sp ? detail::SFPU_SP_BIT : 0u);
        const std::uint32_t mask = numeric_mask | (fidelity.clear ? detail::FIDELITY_BIT : 0u);
        hal::detail::require(mask != 0u || clear_dvalid != ClearDvalid::None, "SetRwc must update at least one counter or clear a source bank");
        hal::detail::require(numeric_mask != 0u || value == 0u, "SETRWC non-zero value requires SrcA, SrcB, Dest, or SfpuSp");

        const std::uint32_t cr = (src_a == SetMode::AdvanceCr ? detail::CR_A_BIT : 0u) | (src_b == SetMode::AdvanceCr ? detail::CR_B_BIT : 0u) |
                                 (dest == DestSetMode::AdvanceCr ? detail::CR_D_BIT : (dest == DestSetMode::Save ? detail::DEST_SAVE_CR_BITS : 0u));
        return hal::detail::make_operation(TT_OP_SETRWC(hal::to_underlying(clear_dvalid), cr, value, mask));
    }
};

/** @brief One counter's transition in an explicit `INCRWC` (`Step`, `AdvanceCr`, or `Rewind`). */
class IncStep
{
public:
    constexpr IncStep() = default;

    constexpr __attribute__((always_inline)) IncStep(const Step s) : value_(s.value), cr_(false), active_(true)
    {
    }

    constexpr __attribute__((always_inline)) IncStep(const AdvanceCr s) : value_(s.value), cr_(true), active_(true)
    {
    }

    constexpr __attribute__((always_inline)) IncStep(Rewind) : value_(0u), cr_(true), active_(true)
    {
    }

private:
    std::uint32_t value_ = 0u;
    bool cr_             = false;
    bool active_         = false;

    friend struct IncRwc;
};

/**
 * @brief Explicit single `INCRWC` instruction with independent 5/5/8-bit increments.
 *
 * @note An empty `IncRwc {}` is rejected, while explicit `Step(0)` (constant or runtime) is
 *       permitted as a valid hardware no-op so dynamic strides that evaluate to 0 never trap.
 */
struct IncRwc
{
    IncStep src_a = {}; ///< 5-bit `SrcA` step / CR advance (`0..31`).
    IncStep src_b = {}; ///< 5-bit `SrcB` step / CR advance (`0..31`).
    IncStep dest  = {}; ///< 8-bit `Dest` step / CR advance (`0..255`).

    /** @brief Encode this `INCRWC` instruction without issuing it. */
    [[nodiscard]] constexpr __attribute__((always_inline)) hal::Operation operation() const
    {
        hal::detail::require(src_a.active_ || src_b.active_ || dest.active_, "IncRwc must update at least one counter");
        hal::detail::require(src_a.value_ <= INCRWC_SRC_MAX, "INCRWC src_a value must fit in 5 bits (<= 31)");
        hal::detail::require(src_b.value_ <= INCRWC_SRC_MAX, "INCRWC src_b value must fit in 5 bits (<= 31)");
        hal::detail::require(dest.value_ <= INCRWC_DEST_MAX, "INCRWC dest value must fit in 8 bits (<= 255)");

        const std::uint32_t cr = (src_a.cr_ ? detail::CR_A_BIT : 0u) | (src_b.cr_ ? detail::CR_B_BIT : 0u) | (dest.cr_ ? detail::CR_D_BIT : 0u);
        return hal::detail::make_operation(TT_OP_INCRWC(cr, src_a.value_, src_b.value_, dest.value_));
    }
};

/** @brief Issue one explicit `SETRWC` instruction (runtime or compile-time @ref SetRwc::value). */
inline __attribute__((always_inline)) void set(const SetRwc op)
{
    hal::run(op.operation());
}

/** @brief Issue one explicit `INCRWC` instruction (runtime or compile-time steps). */
inline __attribute__((always_inline)) void set(const IncRwc op)
{
    hal::run(op.operation());
}

} // namespace hal::rwc
