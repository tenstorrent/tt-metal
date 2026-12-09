// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "llk_lib/platform/issue.h"

// Moves the HAL has no descriptor for (hal/move.h has no Transfer<Dst, SrcA>): MOVD2A, used by eltwise binary with
// an operand in Dest (llk_lib/eltwise_binary.h, llk2.ext.dest_operand). Ported from tt-llk's move_d2a_fixed_face
// (cmath_common.h), which 1.0's *_reuse_dest_tiles<DEST_TO_SRCA> runs once per face.
namespace llk::platform
{

/**
 * @brief MOVD2A, four rows: Dest rows DestRow..DestRow+3 (plus the math Dest offset and the Dest row counter) to SrcA
 *        rows SrcARow..SrcARow+3 (plus the SrcA row counter) of the Matrix Unit's current SrcA bank, then the counters
 *        move by address modifier AddrMod. The values are converted to the bank's SrcA format (implied format on
 *        Blackhole): FP32 / BF16 Dest to TF32 or BF16 (truncated), FP16 passed through (ISA: MOVD2A.md).
 *
 * @note Both rows must be multiples of four (the four-row form). MOVD2A does not wait for the bank to be the Matrix
 *       Unit's: the caller waits for SrcA valid first (move_dest_to_srca_wait).
 */
template <std::uint32_t SrcARow, std::uint32_t DestRow, std::uint32_t AddrMod>
inline __attribute__((always_inline)) void move_dest_to_srca_four_rows()
{
    static_assert(SrcARow % 4 == 0 && DestRow % 4 == 0 && SrcARow < 64 && DestRow < 1024, "four aligned rows");
    static_assert(AddrMod < 8, "Blackhole has 8 address modifier slots (MOVD2A's AddrMod is 3 bits)");
    issue<TT_OP_MOVD2A(0 /*UseDst32bLo*/, SrcARow, AddrMod, ckernel::p_movd2a::MOV_4_ROWS, DestRow)>();
}

/**
 * @brief Before MOVD2A: hold math until the Matrix Unit is idle and the SrcA bank it reads is valid (the unpacker
 *        handed it over), as tt-llk's move_d2a_fixed_face does (ISA: MOVD2A.md, "Instruction scheduling").
 */
inline __attribute__((always_inline)) void move_dest_to_srca_wait()
{
    hal::sync::wait::stall<hal::sync::StallTarget::Math, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SrcAValid>();
}

} // namespace llk::platform
