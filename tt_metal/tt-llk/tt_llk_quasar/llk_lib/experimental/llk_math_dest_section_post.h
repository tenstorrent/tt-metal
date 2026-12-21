// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"

/*************************************************************************
 * LLK MATH: A DEST SECTION HANDED OVER WITHOUT ITS BASE
 *************************************************************************/

// _llk_math_dest_section_done_ hands a Dest section to the pack thread and moves the math thread's Dest section base to
// the other half: a post behind a wait for the math unit, and a store to a configuration register, which the thread's
// queue drains for. A thread that points its instructions at a section itself (the Dest counter runs over the whole
// of Dest) needs only the post, and takes the next section with _llk_math_wait_for_dest_available_ as before.

/**
 * @brief Hands the finished Dest section to the pack thread, as @ref _llk_math_dest_section_done_ does, and leaves the
 * Dest section base where it is.
 *
 * @tparam DRAIN: true = the post waits for the math unit to have run this thread's instructions issued before it, so
 *         the section's last results are written when the pack thread learns of it; false = the caller orders that
 *         itself: the post stands behind an instruction that a wait for the math unit holds, or behind enough later
 *         FPU instructions of this thread for the last result to be written.
 * @note Pair with @ref _llk_math_wait_for_dest_available_ ahead of the first instruction on the next section, and with
 *       @ref _llk_packer_wait_for_math_done_ and @ref _llk_pack_dest_semaphore_section_done_ on the pack thread (T2),
 *       which moves the packer from half to half of Dest: the sections are the halves in turn, from the first.
 */
template <bool DRAIN>
inline void _llk_math_dest_section_post_()
{
    if constexpr (DRAIN)
    {
        TTI_STALLWAIT(ckernel::p_stall::STALL_SYNC, ckernel::p_stall::NOTHING, ckernel::p_stall::WAIT_SFPU, ckernel::p_stall::MATH);
    }
    TTI_SEMPOST(0 /*sem_bank_sel*/, ckernel::trisc::semaphore::t6_sem(ckernel::trisc::semaphore::MATH_PACK));
}
