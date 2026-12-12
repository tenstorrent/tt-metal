// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: instruction words llk-lib encodes itself (ckernel's TT_OP_* encoders) where the typed HAL has no
// descriptor llk-lib uses yet (ADC/RWC settings, ZEROACC, MOVA2D, ELWADD, PACR, SETDMAREG, WRCFG). They reach
// the instruction buffer through the HAL's own issue path, so the compiler's visibility table sees them.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_ops.h"
#include "hal/utils/operation.h"

namespace llk::platform
{

template <std::uint32_t Word>
inline __attribute__((always_inline)) void issue()
{
    hal::detail::run_immediate<Word>();
}

inline __attribute__((always_inline)) void issue(const std::uint32_t word)
{
    hal::run(hal::detail::make_operation(word));
}

} // namespace llk::platform
