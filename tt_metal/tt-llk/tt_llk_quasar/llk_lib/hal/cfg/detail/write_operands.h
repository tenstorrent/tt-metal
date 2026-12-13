// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Write operands, compile-time type checks, and field encoding.

#include <cstdint>
#include <type_traits>

#include "../../utils/gpr.h"
#include "../access_types.h"
#include "../field.h"
#include "register_layout.h"
#include "word_anchor.h"
#include "word_meta.h"

namespace hal::cfg
{

/**
 * @brief One field assignment, not yet written to hardware.
 *
 * Use @ref set to construct one. Assignments from different descriptor classes
 * can be combined when their fields occupy the same physical CFG word.
 *
 * @tparam F: Destination field, no wider than 32 bits.
 */
template <Field F>
class FieldAssignment
{
public:
    static_assert(F.width <= CfgWordBits, "field wider than 32b cannot be assigned through a single value");
    static_assert(F.shamt + F.width <= CfgWordBits, "field crosses a CFG word boundary");

    static constexpr std::uint32_t addr  = F.addr32(); ///< Destination CFG word address.
    static constexpr std::uint32_t shift = F.shamt;    ///< Left shift that positions the field value in the word.
    static constexpr std::uint32_t mask  = F.mask();   ///< Destination bits occupied by the field.

    std::uint32_t value; ///< Unshifted field value, validated when the write consumes this operand.
};

/**
 * @brief One destination-bound whole-word GPR transfer (WRCFG).
 *
 * Use @ref from_gpr to construct one. Unlike a field assignment, this operation
 * replaces one or four complete CFG words and gets its own entry in the write plan.
 *
 * @tparam F: CFG field identifying the first destination word; must start at bit zero.
 * @tparam GprIndex: Compile-time GPR index.
 * @tparam Size: GprTransferSize::Bits32 or GprTransferSize::Bits128.
 * @tparam Comp: Explicit Completion::Deferred or Completion::Wait ordering policy.
 */
template <Field F, std::uint32_t GprIndex, GprTransferSize Size, Completion Comp, std::uint32_t WordOffset = 0u>
class GprWrite
{
public:
    static_assert(detail::is_whole_word_anchor(F), "GPR-backed CFG writes require a whole-word anchor starting at bit 0");

    static constexpr std::uint32_t words = Size == GprTransferSize::Bits128 ? 4u : 1u; ///< Number of complete destination words.
    static constexpr std::uint32_t addr  = F.addr32() + WordOffset;                    ///< First destination CFG word address.

    static_assert(WordOffset + words <= detail::anchor_word_limit(F), "GPR write extends past its anchor field");
    static_assert(addr < detail::CfgWordCount, "CFG write destination lies outside Quasar CFG space");
    static_assert(words <= detail::CfgWordCount - addr, "GPR write crosses the end of Quasar CFG space");

    hal::Gpr<GprIndex> source; ///< Source GPR identity. Its alignment is checked at emission.
};

} // namespace hal::cfg

namespace hal::cfg::detail
{

/** @brief Recognize field-assignment operands. */
template <typename T>
inline constexpr bool is_field_assignment_v = false;

template <Field F>
inline constexpr bool is_field_assignment_v<FieldAssignment<F>> = true;

/** @brief Recognize GPR-to-CFG transfer operands. */
template <typename T>
inline constexpr bool is_gpr_write_v = false;

template <Field F, std::uint32_t GprIndex, GprTransferSize Size, Completion Comp, std::uint32_t WordOffset>
inline constexpr bool is_gpr_write_v<GprWrite<F, GprIndex, Size, Comp, WordOffset>> = true;

/** @brief Accept field assignments and GPR transfers as operands of a grouped CFG write. */
template <typename T>
inline constexpr bool is_write_operation_v = is_field_assignment_v<T> || is_gpr_write_v<T>;

/**
 * @brief Position a field value and mask it when it could affect a higher field in the same group.
 *
 * @tparam GroupMask: Union of destination bits for the field's group.
 * @tparam Assignment: FieldAssignment type.
 * @param assignment: Operand carrying the unshifted field value.
 * @return Positioned value, masked to Assignment::mask when the group contains higher bits.
 */
template <std::uint32_t GroupMask, typename Assignment>
inline constexpr std::uint32_t encode(const Assignment& assignment)
{
    constexpr std::uint32_t through_field = Assignment::mask | (Assignment::mask - 1u);
    const std::uint32_t shifted           = assignment.value << Assignment::shift;
    if constexpr ((GroupMask & ~through_field) != 0u)
    {
        return shifted & Assignment::mask;
    }
    return shifted;
}

} // namespace hal::cfg::detail
