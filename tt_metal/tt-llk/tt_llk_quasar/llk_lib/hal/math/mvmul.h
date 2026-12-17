// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../rwc/addr_mod.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"

namespace hal::math
{

namespace operation
{
/** @brief Encode the counter-addressed MVMUL used by matmul, with no instruction modifier or Dest offset. */
template <rwc::AddrModId Slot, rwc::ClearDvalid Clear = rwc::ClearDvalid::None>
constexpr hal::Operation mvmul()
{
    static_assert(rwc::detail::is_valid(Slot), "MVMUL address modifier must be in [0, 7]");
    static_assert(rwc::detail::is_valid(Clear), "MVMUL clear must select None, SrcA, SrcB or Both");
    return hal::detail::make_operation(TT_OP_MVMUL(hal::to_underlying(Clear), 0u, hal::to_underlying(Slot), 0u));
}

} // namespace operation

/** @brief Issue a counter-addressed MVMUL immediately. */
template <rwc::AddrModId Slot, rwc::ClearDvalid Clear = rwc::ClearDvalid::None>
inline __attribute__((always_inline)) void mvmul()
{
    hal::detail::run_immediate<operation::mvmul<Slot, Clear>()>();
}

} // namespace hal::math
