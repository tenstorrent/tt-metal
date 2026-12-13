// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "llk_assert.h"

namespace hal::detail
{

/**
 * @brief Report a violated runtime requirement through LLK_ASSERT.
 *
 * Not constexpr: LLK_ASSERT may expand to asm, which C++17 forbids in a constexpr body.
 * Cold keeps the assertion out of line, so the valid path falls through without a taken branch.
 *
 * @param message: Description of the violated constraint.
 */
__attribute__((cold, always_inline)) inline void fail_assert([[maybe_unused]] const char* message)
{
    LLK_ASSERT(false, message);
}

/** @brief Reject a compile-time-known invalid operand even in non-constexpr calls with asserts disabled. */
__attribute__((error("HAL requirement violated by a compile-time constant"))) void fail_compile_time(const char* message);

/**
 * @brief Validate a condition at compile time when possible, or via LLK_ASSERT at runtime.
 *
 * Constant evaluation always rejects a violated condition and surfaces the message in the
 * compiler's constexpr expansion trace. Non-constexpr calls reject violations best-effort via
 * @ref fail_compile_time when the optimizer folds @p valid to a compile-time constant (typically
 * at -O1 and above; -O0 and non-folded loop values are not caught at compile time).
 *
 * @param valid: Condition required by the operand or instruction encoding.
 * @param message: Description of the violated constraint.
 * @note With LLK assertions disabled the runtime check is omitted; callers must still satisfy the condition.
 */
inline constexpr __attribute__((always_inline)) void require(const bool valid, const char* message)
{
    if (__builtin_is_constant_evaluated())
    {
        if (!valid)
        {
            __builtin_trap();
        }
        return;
    }
    // Query __builtin_constant_p(valid) before branching on valid so GCC's value-range
    // propagation inside `if (!valid)` does not treat a runtime argument as constant false.
    if (__builtin_constant_p(valid))
    {
        if (!valid)
        {
            fail_compile_time(message);
        }
        return;
    }
    if (!valid)
    {
        fail_assert(message);
    }
}

} // namespace hal::detail
