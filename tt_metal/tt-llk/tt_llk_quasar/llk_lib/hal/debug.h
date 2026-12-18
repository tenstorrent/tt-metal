// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_ops.h"
#include "utils/operation.h"

namespace hal::debug
{

namespace operation
{
/**
 * @brief Encode a core-wide Tensix debug halt instruction (HALT).
 *
 * When issued, HALT pulses the issuing thread's hardware halt interrupt bit and latches
 * core-wide halt state across all four TRISC threads in the Tensix core, freezing normal
 * instruction issue until halt state is cleared or the core is reset.
 *
 * @note Not a normal per-thread kernel exit; intended for debug breakpoints/traps.
 * @note Like NOP, HALT is not stalled by the TTSync retire queue and bypasses unit-specific
 *       STALLWAIT/SEMWAIT masks; only @ref hal::sync::StallTarget::All stalls it.
 */
constexpr hal::Operation halt()
{
    return hal::detail::make_operation(TT_OP_HALT);
}
} // namespace operation

/**
 * @brief Halt the Tensix core and raise the calling thread's halt interrupt (HALT).
 *
 * Freezes normal instruction issue across all four TRISC threads in the Tensix core until
 * halt state is cleared or the core is reset.
 *
 * @note Not stalled by the TTSync retire queue or unit-specific STALLWAIT/SEMWAIT masks;
 *       only @ref hal::sync::StallTarget::All stalls it.
 */
inline __attribute__((always_inline)) void halt()
{
    hal::detail::run_immediate<operation::halt()>();
}

} // namespace hal::debug
