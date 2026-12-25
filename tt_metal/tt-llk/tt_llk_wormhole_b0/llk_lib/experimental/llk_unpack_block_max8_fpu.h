// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"

namespace ckernel
{

/**
 * @brief Publish SrcA cleared to negative infinity, and SrcB, for one FPU block-max call.
 *
 * SrcA rows 8..15 are the negative-infinity padding that turns the 16-row GMPOOL into a max of eight.
 * Wormhole cannot clear SrcB to 1.0, so the math thread writes the GMPOOL scaler into SrcB row 0.
 * No L1 data is read.
 *
 * @note Call once per @ref _llk_math_block_max8_fpu_ or @ref _llk_math_block_max8_fpu_out_of_place_ call,
 *       after any unpack that the math thread consumes before it.
 * @note Unpackers A and B must be configured to write Float16_b, which the math side requires.
 * @note Unpacker 0's last UNPACR must not have written DST: handing SrcA over is then undefined on Wormhole.
 */
inline void _llk_unpack_block_max8_fpu_()
{
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK);
    // Without WaitLikeUnpacr the clear waits for the Matrix Unit's bank, so it can't race a math ZEROSRC (ISA UNPACR_NOP).
    TTI_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_NEGINFSRC);
    TTI_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_SET_DVALID);
    // The hand-over does not wait, so a clear that waits for the bank goes first.
    TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_ZEROSRC);
    TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_SET_DVALID);
}

} // namespace ckernel
