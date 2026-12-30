// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/cfg.h"
#include "hal/sync.h"
#include "llk_assert.h"

using namespace ckernel;

namespace fp32_dest_acc
{
constexpr std::uint32_t UNPACK_READY = 0x46504101; // 'FPA' | 0x01
constexpr std::uint32_t PACK_READY   = 0x46504102; // 'FPA' | 0x02
constexpr std::uint32_t MATH_DONE    = 0x46504110; // 'FPA' | 0x10
} // namespace fp32_dest_acc

/**
 * @brief Coordinate a mid-kernel FP32 dest-acc reconfiguration across Unpack, Math, and Pack.
 *
 * Dest-acc CFG is MATH-owned. thread_idle drains each thread's Tensix FIFO (including FPU / SFPU /
 * packer); the mailbox then holds RISC so no new work is issued until MATH has written dest-acc:
 *   1. UNPACK/PACK drain, signal MATH, and wait.
 *   2. MATH drains, waits for both, programs ALU_ACC_CTRL and PCK_DEST_RD_CTRL, drains until
 *      those writes have retired, and only then releases UNPACK/PACK. The release is a RISC store,
 *      so the drain -- not a stall mask -- is what orders it behind the writes.
 *   3. UNPACK/PACK need no stall of their own: the drain in step 2 returns only once the writes
 *      have landed, so they are in effect before either thread is released.
 *
 * @tparam thread_id: TRISC thread compiling this specialization, values = <UnpackThreadId/MathThreadId/PackThreadId>
 * @param enable: True to enable FP32 dest accumulation, false to disable. MATH programs the CFG; every
 *        thread records it for LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES, so all three must pass the same value.
 * @note All three TRISC threads must call their specialization together. Not supported on Quasar.
 */
template <ThreadId thread_id>
inline void _llk_set_fp32_dest_acc_(const bool enable)
{
    static_assert(IS_TRISC_THREAD<thread_id>, "_llk_set_fp32_dest_acc_ requires a TRISC thread");

    hal::sync::wait::thread_idle();
    LLK_ASSERT_BLOCK(llk_assert_fp32_dest_acc_en = enable);

    if constexpr (thread_id == ThreadId::UnpackThreadId)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(fp32_dest_acc::UNPACK_READY);
        const std::uint32_t math_done = hal::sync::mailbox::read<hal::sync::Riscv::Math>();
        LLK_ASSERT(math_done == fp32_dest_acc::MATH_DONE, "Unexpected dest-acc message from math thread.");
    }
    else if constexpr (thread_id == ThreadId::PackThreadId)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(fp32_dest_acc::PACK_READY);
        const std::uint32_t math_done = hal::sync::mailbox::read<hal::sync::Riscv::Math>();
        LLK_ASSERT(math_done == fp32_dest_acc::MATH_DONE, "Unexpected dest-acc message from math thread.");
    }
    else
    {
        const std::uint32_t unpack_ready = hal::sync::mailbox::read<hal::sync::Riscv::Unpack>();
        const std::uint32_t pack_ready   = hal::sync::mailbox::read<hal::sync::Riscv::Pack>();
        LLK_ASSERT(unpack_ready == fp32_dest_acc::UNPACK_READY, "Unexpected dest-acc message from unpack thread.");
        LLK_ASSERT(pack_ready == fp32_dest_acc::PACK_READY, "Unexpected dest-acc message from pack thread.");

        namespace cfg = hal::cfg;
        // Fp32_enabled and SFPU_Fp32_enabled share ALU_ACC_CTRL byte 3, so one write sets both.
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::AluAccCtrl::Fp32_enabled, cfg::Sec::S0>(enable), cfg::set<cfg::AluAccCtrl::SFPU_Fp32_enabled, cfg::Sec::S0>(enable));
        cfg::write<cfg::Access::TensixCfgUnit, cfg::PckDestRdCtrl::Read_32b_data, cfg::Sec::S0>(enable);

        // The releases below are RISC stores, which the Wait Gate does not gate. Drain so the
        // config writes have retired before either thread is let go.
        hal::sync::wait::thread_idle();

        hal::sync::mailbox::write<hal::sync::Riscv::Unpack>(fp32_dest_acc::MATH_DONE);
        hal::sync::mailbox::write<hal::sync::Riscv::Pack>(fp32_dest_acc::MATH_DONE);
    }
}
