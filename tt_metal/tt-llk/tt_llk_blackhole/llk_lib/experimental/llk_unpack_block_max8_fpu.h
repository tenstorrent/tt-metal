// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/sync.h"
#include "hal/unpack.h"

namespace ckernel
{

/**
 * @brief Publish SrcA cleared to negative infinity and SrcB cleared to 1.0 for one FPU block-max call.
 *
 * SrcB row 0 is the GMPOOL scaler (1.0 leaves scores unchanged); SrcA rows 8..15
 * are the negative-infinity padding that turns the 16-row GMPOOL into a max of eight.
 * No L1 data is read.
 *
 * @note Call once per @ref _llk_math_block_max8_fpu_ call, after any unpack that
 *       the math thread consumes before it.
 * @note Unpackers A and B must be configured to write Float16_b, which
 *       @ref _llk_math_block_max8_fpu_ requires.
 */
template <typename = void>
inline void _llk_unpack_block_max8_fpu_()
{
    namespace sync = hal::sync;
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::Unpacker0Idle | sync::StallCondition::Unpacker1Idle>();
    hal::unpack::Unpacker0
        .clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::NegativeInfinity, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
    // Clr_to1_fmt_Ctrl does not change the value; the clear writes one in the unpacker's configured format.
    hal::unpack::experimental::clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::One, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>(
        hal::unpack::Unpacker1);
}

} // namespace ckernel
