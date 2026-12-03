// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "hal/cfg.h"
#include "hal/nop.h"
#include "hal/sync.h"
#include "llk_assert.h"

namespace ckernel
{

constexpr std::uint32_t HW_CLEANUP_CANONICAL_TILE_SIZE_BYTES = 2048;
constexpr std::uint32_t HW_CLEANUP_CANONICAL_TILE_SIZE_16B   = HW_CLEANUP_CANONICAL_TILE_SIZE_BYTES / 16;

namespace hw_cleanup
{

// Software-only mailbox payloads. Cleanup uses T0/T1/T2 mailboxes and does not
// borrow a Tensix protocol semaphore.
//
// Protocol (Math coordinates; Config RAM is thread-shared so configure is
// serialized T0 → T1 → T2). CFG_STATE_ID itself is per-thread, so bank flips do
// not need a separate lock:
//
//   Unpack/Pack: drain → READY → wait CONFIGURE → <caller configures> →
//                drain → CONFIGURED → wait DONE
//   Math:        drain → wait both READY → grant Unpack and wait CONFIGURED →
//                <caller configures> → grant Pack and wait CONFIGURED → DONE
constexpr std::uint32_t UNPACK_READY      = 0x434C4E01;
constexpr std::uint32_t PACK_READY        = 0x434C4E02;
constexpr std::uint32_t UNPACK_CONFIGURE  = 0x434C4E21;
constexpr std::uint32_t UNPACK_CONFIGURED = 0x434C4E22;
constexpr std::uint32_t PACK_CONFIGURE    = 0x434C4E31;
constexpr std::uint32_t PACK_CONFIGURED   = 0x434C4E32;
constexpr std::uint32_t CLEANUP_DONE      = 0x434C4E40;

inline void select_cfg_state(const std::uint32_t state_id)
{
    LLK_ASSERT(state_id <= 1, "Blackhole cleanup configuration state must be zero or one.");

    // No drain is needed after the flip: the state ID is a thread-private register that the thread's
    // following configuration instructions see in program order, and RISC configuration accesses
    // select their bank by address.
    if (cfg_state_id != state_id)
    {
        cfg_state_id = 1 - cfg_state_id;
        hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::CfgStateId::StateID, hal::cfg::Sec::S0>(cfg_state_id);
        hal::nop::thread();
        hal::nop::thread();
    }
}

/**
 * Enter cleanup and wait until this thread owns the configure turn.
 *
 * @note Drain every operation-owned message from the incoming mailboxes before calling this.
 * @note On return the pipelines are drained and Unpack/Pack may configure; Math has already
 *       waited for Unpack to finish configuring.
 */
template <ThreadId thread_id>
inline void start()
{
    static_assert(IS_TRISC_THREAD<thread_id>, "Hardware cleanup requires a TRISC thread.");

    // Waits for the thread to go idle, which includes any MOP still being expanded; a separate
    // mop_expander_idle() adds nothing. The drain must precede the mailbox write below, a RISC store that
    // no Tensix-side wait can order: tensix_sync().
    hal::sync::wait::thread_idle();

    if constexpr (thread_id == ThreadId::UnpackThreadId)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(UNPACK_READY);
        const std::uint32_t configure = hal::sync::mailbox::read<hal::sync::Riscv::Math>();
        LLK_ASSERT(configure == UNPACK_CONFIGURE, "Unexpected unpack cleanup configuration grant.");
    }
    else if constexpr (thread_id == ThreadId::PackThreadId)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(PACK_READY);
        const std::uint32_t configure = hal::sync::mailbox::read<hal::sync::Riscv::Math>();
        LLK_ASSERT(configure == PACK_CONFIGURE, "Unexpected pack cleanup configuration grant.");
    }
    else
    {
        const std::uint32_t unpack_ready = hal::sync::mailbox::read<hal::sync::Riscv::Unpack>();
        const std::uint32_t pack_ready   = hal::sync::mailbox::read<hal::sync::Riscv::Pack>();
        LLK_ASSERT(unpack_ready == UNPACK_READY, "Unexpected cleanup message from unpack thread.");
        LLK_ASSERT(pack_ready == PACK_READY, "Unexpected cleanup message from pack thread.");

        // Unpack configures while Math blocks on CONFIGURED.
        hal::sync::mailbox::write<hal::sync::Riscv::Unpack>(UNPACK_CONFIGURE);
        const std::uint32_t configured = hal::sync::mailbox::read<hal::sync::Riscv::Unpack>();
        LLK_ASSERT(configured == UNPACK_CONFIGURED, "Unexpected unpack cleanup configuration completion.");
    }
}

/**
 * Leave the configure turn and wait until every TRISC has finished cleanup.
 *
 * @note Finish this thread's configuration (including any mop/tensix side effects) before
 *       calling this.
 * @note On return cfg bank 0 is selected, and no thread returns before all three have
 *       configured.
 */
template <ThreadId thread_id>
inline void finish()
{
    static_assert(IS_TRISC_THREAD<thread_id>, "Hardware cleanup requires a TRISC thread.");
    LLK_ASSERT(cfg_state_id == 0, "Blackhole cleanup must exit with configuration state zero selected.");

    // Do not hand off while buffered MOP / Tensix config work could overlap the
    // next owner (or the caller's return into the next MicroOp). thread_idle() waits for
    // the thread to go idle, MOPs still being expanded included: tensix_sync().
    hal::sync::wait::thread_idle();

    if constexpr (thread_id == ThreadId::UnpackThreadId)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(UNPACK_CONFIGURED);
        const std::uint32_t done = hal::sync::mailbox::read<hal::sync::Riscv::Math>();
        LLK_ASSERT(done == CLEANUP_DONE, "Unexpected unpack cleanup completion.");
    }
    else if constexpr (thread_id == ThreadId::PackThreadId)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Math>(PACK_CONFIGURED);
        const std::uint32_t done = hal::sync::mailbox::read<hal::sync::Riscv::Math>();
        LLK_ASSERT(done == CLEANUP_DONE, "Unexpected pack cleanup completion.");
    }
    else
    {
        // Pack configures while Math blocks on CONFIGURED.
        hal::sync::mailbox::write<hal::sync::Riscv::Pack>(PACK_CONFIGURE);
        const std::uint32_t configured = hal::sync::mailbox::read<hal::sync::Riscv::Pack>();
        LLK_ASSERT(configured == PACK_CONFIGURED, "Unexpected pack cleanup configuration completion.");

        hal::sync::mailbox::write<hal::sync::Riscv::Unpack>(CLEANUP_DONE);
        hal::sync::mailbox::write<hal::sync::Riscv::Pack>(CLEANUP_DONE);
    }
}

} // namespace hw_cleanup

} // namespace ckernel
