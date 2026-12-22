// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Low-level Blackhole Tensix synchronization and half-DEST clear primitives for Ozaki matmul
// pipelined A-slicing (2-half DEST ping-pong) and pack-thread GELU overlap.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_structs.h"

namespace ckernel
{

/**
 * @brief Clear one half of the DEST register file while preserving the opposite half.
 * @tparam is_fp32_dest_acc_en: True when DEST is configured for 32-bit FP32 accumulation (4 tiles/half).
 * @param half: DEST half index to clear (0 -> DEST[0..3], 1 -> DEST[4..7] in FP32 DEST mode).
 * @note Called on TRISC_MATH. Valid only under DstSync::SyncFull so both halves belong to the same
 *       sync section and clearing one half does not clobber a concurrent packer bank.
 */
template <bool is_fp32_dest_acc_en>
inline void _llk_math_ozaki_clear_dest_half_(const std::uint32_t half)
{
    TT_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0 /*clear_zero_flags*/, ADDR_MOD_1, half);
}

/**
 * @brief Stall the MATH pipe until all in-flight SFPU instructions have drained.
 * @note Called on TRISC_MATH after SFPU writes to DEST before issuing dependent FPU/MATH operations.
 */
inline void _llk_math_ozaki_wait_sfpu_()
{
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

/**
 * @brief Stall both MATH and CFG pipes until all in-flight SFPU instructions have drained.
 * @note Called on TRISC_MATH before reconfiguring unpack/math data formats or address modifiers
 *       after an SFPU phase.
 */
inline void _llk_math_ozaki_wait_sfpu_cfg_()
{
    TTI_STALLWAIT(p_stall::STALL_MATH | p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

/**
 * @brief Stall the packer TDMA pipe until all in-flight pack-thread SFPU instructions have drained.
 * @note Called on TRISC_PACK after pack-thread SFPU GELU completes before packing tiles from DEST to L1.
 */
inline void _llk_pack_ozaki_wait_sfpu_tdma_()
{
    TTI_STALLWAIT(p_stall::STALL_TDMA, p_stall::WAIT_SFPU);
}

/**
 * @brief Initialize hardware semaphore @p SEM_ID to value 0 with upper bound @p max_val.
 * @tparam SEM_ID: Tensix hardware semaphore index (e.g., semaphore::UNPACK_MATH_DONE or semaphore::PACK_DONE).
 * @param max_val: Maximum count enforced by the hardware semaphore; once the count reaches @p max_val,
 *                 subsequent STALL_ON_MAX waits (such as @ref _llk_math_ozaki_sem_wait_not_full_) stall
 *                 until the consumer decrements the semaphore.
 * @note Called once during kernel startup on TRISC_MATH before any Ozaki producer/consumer handoffs on @p SEM_ID.
 */
template <std::uint32_t SEM_ID>
inline void _llk_ozaki_sem_init_(const std::uint32_t max_val)
{
    t6_semaphore_init(SEM_ID, 0 /*min_value*/, max_val);
}

/**
 * @brief Stall TRISC_MATH (MATH, SFPU, and SYNC pipes) while semaphore @p SEM_ID is at its max count.
 * @tparam SEM_ID: Tensix hardware semaphore index tracking in-flight DEST halves handed to TRISC_PACK.
 * @note Called on TRISC_MATH before writing a DEST half. Pairs with @ref _llk_pack_ozaki_sem_get_ on TRISC_PACK.
 */
template <std::uint32_t SEM_ID>
inline void _llk_math_ozaki_sem_wait_not_full_()
{
    TTI_SEMWAIT(p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(SEM_ID), p_stall::STALL_ON_MAX);
}

/**
 * @brief Increment semaphore @p SEM_ID from TRISC_MATH once MATH (and optionally SFPU) finishes a DEST half.
 * @tparam SEM_ID: Tensix hardware semaphore index.
 * @tparam WAIT_SFPU: When true, stalls the post until in-flight SFPU writes complete in addition to MATH.
 * @note Called on TRISC_MATH. Pairs with @ref _llk_pack_ozaki_sem_wait_tdma_ (or
 *       @ref _llk_pack_ozaki_sem_wait_sfpu_) and @ref _llk_pack_ozaki_sem_get_ on TRISC_PACK.
 */
template <std::uint32_t SEM_ID, bool WAIT_SFPU>
inline void _llk_math_ozaki_sem_post_()
{
    if constexpr (WAIT_SFPU)
    {
        t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(SEM_ID);
    }
    else
    {
        t6_semaphore_post<p_stall::MATH>(SEM_ID);
    }
}

/**
 * @brief Wait on TRISC_UNPACK until semaphore @p SEM_ID is non-zero, then decrement it.
 * @tparam SEM_ID: Tensix hardware semaphore index signaling packed L1 slices ready for unpack.
 * @note Called on TRISC_UNPACK before unpacking a freshly packed A slice from L1.
 *       Pairs with @ref _llk_pack_ozaki_sem_post_ on TRISC_PACK.
 */
template <std::uint32_t SEM_ID>
inline void _llk_unpack_ozaki_sem_acquire_()
{
    TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC, semaphore::t6_sem(SEM_ID), p_stall::STALL_ON_ZERO);
    t6_semaphore_get<p_stall::NONE>(SEM_ID);
}

/**
 * @brief Stall TRISC_PACK (TDMA, THCON, and SYNC pipes) until semaphore @p SEM_ID is non-zero.
 * @tparam SEM_ID: Tensix hardware semaphore index posted by TRISC_MATH.
 * @note Called on TRISC_PACK before packing a DEST half produced by TRISC_MATH.
 *       Pairs with @ref _llk_math_ozaki_sem_post_ on TRISC_MATH and @ref _llk_pack_ozaki_sem_get_ on TRISC_PACK.
 */
template <std::uint32_t SEM_ID>
inline void _llk_pack_ozaki_sem_wait_tdma_()
{
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_THCON | p_stall::STALL_SYNC, semaphore::t6_sem(SEM_ID), p_stall::STALL_ON_ZERO);
}

/**
 * @brief Stall TRISC_PACK (SFPU and SYNC pipes) until semaphore @p SEM_ID is non-zero.
 * @tparam SEM_ID: Tensix hardware semaphore index posted by TRISC_MATH.
 * @note Called on TRISC_PACK before running pack-thread SFPU GELU on a DEST half produced by TRISC_MATH.
 *       Pairs with @ref _llk_math_ozaki_sem_post_ on TRISC_MATH and @ref _llk_pack_ozaki_sem_get_ on TRISC_PACK.
 */
template <std::uint32_t SEM_ID>
inline void _llk_pack_ozaki_sem_wait_sfpu_()
{
    TTI_SEMWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(SEM_ID), p_stall::STALL_ON_ZERO);
}

/**
 * @brief Increment semaphore @p SEM_ID from TRISC_PACK once all preceding PACK writes to L1 complete.
 * @tparam SEM_ID: Tensix hardware semaphore index notifying TRISC_UNPACK that packed L1 data is visible.
 * @note Called on TRISC_PACK. Pairs with @ref _llk_unpack_ozaki_sem_acquire_ on TRISC_UNPACK.
 */
template <std::uint32_t SEM_ID>
inline void _llk_pack_ozaki_sem_post_()
{
    t6_semaphore_post<p_stall::PACK>(SEM_ID);
}

/**
 * @brief Decrement semaphore @p SEM_ID from TRISC_PACK once all preceding PACK operations finish using the DEST half.
 * @tparam SEM_ID: Tensix hardware semaphore index releasing a DEST half back to TRISC_MATH.
 * @note Called on TRISC_PACK. Pairs with @ref _llk_math_ozaki_sem_post_ and
 *       @ref _llk_math_ozaki_sem_wait_not_full_ on TRISC_MATH.
 */
template <std::uint32_t SEM_ID>
inline void _llk_pack_ozaki_sem_get_()
{
    t6_semaphore_get<p_stall::PACK>(SEM_ID);
}

} // namespace ckernel
