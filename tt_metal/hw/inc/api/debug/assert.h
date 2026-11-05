// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "internal/debug/assert_common.h"
#include "internal/debug/watcher_common.h"
#include "internal/hw_thread.h"
#if defined(ARCH_QUASAR)
#include "internal/tt-2xx/quasar/error_handling.h"

#if defined(COMPILE_FOR_DM)
#include "internal/tt-2xx/quasar/cache.h"
#elif defined(COMPILE_FOR_TRISC)
#include "tensix.h"
#endif
#endif

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT) && !defined(FORCE_WATCHER_OFF)

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM) && !defined(NOC_API_V1)
// Defined at the end of internal/tt-2xx/quasar/noc_nonblocking_api.h, which includes this header.
inline bool watcher_assert_claim_at_l1(uint32_t claim_l1_addr);
#endif

//  - for Quasar, multiple DMs and TRISCs share assert_status; only the first to assert records its
//    metadata, after claiming the record's claim word at L1. TRISCs claim it with amoswap. DM caches
//    are not coherent with TRISCs, so DMs claim it with a NoC CAS and write the record uncached.
inline void assert_and_hang(uint32_t line_num, debug_assert_type_t assert_type) {
    // Write the line number into the memory mailbox for host to read.
    debug_assert_msg_t tt_l1_ptr* v = GET_MAILBOX_ADDRESS_DEV(watcher.assert_status);
#if defined(ARCH_QUASAR)
    // TODO: Remove this check once mailbox is accessed via cached memory (see dm.cc UNCACHED_MEM_MAILBOX_BASE)
    // The record's address in L1 without the uncached alias, which the NoC cannot take.
    uintptr_t l1_addr = reinterpret_cast<uintptr_t>(v);
    if (l1_addr >= MEM_L1_UNCACHED_BASE) {
        l1_addr -= MEM_L1_UNCACHED_OFFSET;
    }
#if defined(COMPILE_FOR_DM) && !defined(NOC_API_V1)
    // Written through the uncached alias, so the record reaches L1 without a flush.
    v = reinterpret_cast<debug_assert_msg_t*>(l1_addr + MEM_L1_UNCACHED_OFFSET);
    const bool claimed =
        watcher_assert_claim_at_l1(static_cast<uint32_t>(l1_addr + offsetof(debug_assert_msg_t, claim)));
    if (claimed) {
        // The CAS wrote 1; the host checks for DEBUG_ASSERT_CLAIMED.
        v->claim = DEBUG_ASSERT_CLAIMED;
    }
#else
    v = reinterpret_cast<debug_assert_msg_t*>(l1_addr);
    const bool claimed = __atomic_exchange_n(&v->claim, DEBUG_ASSERT_CLAIMED, __ATOMIC_ACQ_REL) == 0;
#endif
    if (claimed)
#else
    if (v->tripped == DebugAssertOK)
#endif
    {
        v->line_num = line_num;
#if defined(ARCH_QUASAR) && (defined(COMPILE_FOR_DM) || defined(COMPILE_FOR_TRISC))
        v->which = internal_::read_hw_thread_idx();
#else
        v->which = internal_::get_hw_thread_idx();
#endif
        if (assert_type == DebugAssertHwFault) {  // only valid on Quasar
#ifndef COMPILE_FOR_TRISC
            uint64_t mcause;
            uint64_t mtval;
            uint64_t mepc;
            asm volatile("csrr %0, mepc" : "=r"(mepc));
            asm volatile("csrr %0, mcause" : "=r"(mcause));
            asm volatile("csrr %0, mtval" : "=r"(mtval));
            v->line_num = mepc;  // mepc is the instruction address that caused the fault
            v->hw_fault_info = mtval << 32 | (mcause & 0xffffffff);  // mtval is the faulting address or instruction
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
            // line_num truncates mepc to 16 bits. Leave the full trap state in a fixed ring slot per DM
            // hart (slot = hart * 8 + k: tag, mepc lo/hi, mcause, mtval, mstatus, mie|mip<<16, sp) so
            // the 8 DM harts cannot collide; the host dumps them as raw ring-buffer words.
            {
                uint64_t mstatus, mie, mip, mhartid, sp;
                asm volatile("csrr %0, mstatus" : "=r"(mstatus));
                asm volatile("csrr %0, mie" : "=r"(mie));
                asm volatile("csrr %0, mip" : "=r"(mip));
                asm volatile("csrr %0, mhartid" : "=r"(mhartid));
                asm volatile("mv %0, sp" : "=r"(sp));
                uint32_t hart = internal_::read_hw_thread_idx();
                auto* wrapper = GET_MAILBOX_ADDRESS_DEV(watcher.debug_ring_buf);
                auto* rb = reinterpret_cast<debug_mpsc_ring_buf_msg_quasar_t tt_l1_ptr*>(wrapper->data);
                constexpr uint32_t mask = DEBUG_RING_BUFFER_MPSC_ELEMENTS_QUASAR - 1;
                uint32_t base = (hart & 0xF) * 8;
                const uint32_t words[8] = {
                    0xFA000000u | (static_cast<uint32_t>(mhartid & 0xff) << 8) | (hart & 0xff),
                    static_cast<uint32_t>(mepc),
                    static_cast<uint32_t>(mepc >> 32),
                    static_cast<uint32_t>(mcause),
                    static_cast<uint32_t>(mtval),
                    static_cast<uint32_t>(mstatus),
                    static_cast<uint32_t>(mie & 0xffff) | (static_cast<uint32_t>(mip & 0xffff) << 16),
                    static_cast<uint32_t>(sp)};
                for (uint32_t k = 0; k < 8; ++k) {
                    rb->slots[(base + k) & mask].data = words[k];
                    rb->slots[(base + k) & mask].write_id = hart + 1;
                }
            }
#endif
#elif defined(ARCH_QUASAR) && defined(COMPILE_FOR_TRISC)
            // Layout constants and block IDs both come from error_handling.h, shared with the
            // host decoder so the two can't drift.
            //
            // Grab the register once. It's volatile, so a read per field is extra MMIO and can
            // end up mixing fields from different samples if another error shows up.
            uint32_t error_reg = RISC_PIC_BRISC_EX_REG_BASE(internal_::get_trisc_id())[HW_ERROR_INTERRUPT_INDEX];
            uint32_t neo_id = (error_reg >> kQuasarErrNeoShift) & kQuasarErrNeoMask;
            uint32_t block_id = (error_reg >> kQuasarErrBlockShift) & kQuasarErrBlockMask;
            v->hw_fault_info =
                (static_cast<uint64_t>(RISCV_DEBUG_REGS->ERR_DATA) << 32) | static_cast<uint64_t>(error_reg);
            // Only the per-TRISC blocks name a thread. The illegal-instruction ones count
            // backwards, so subtract. Everything else is Neo-level, put those on TRISC 0.
            uint32_t trisc_id = 0;
            if (block_id <= static_cast<uint32_t>(TriscErrors::ERROR_TRISC3)) {
                trisc_id = block_id;
            } else if (
                block_id >= static_cast<uint32_t>(TriscErrors::ILLEGAL_INSTRUCTION_TRISC3) &&
                block_id <= static_cast<uint32_t>(TriscErrors::ILLEGAL_INSTRUCTION_TRISC0)) {
                trisc_id = static_cast<uint32_t>(TriscErrors::ILLEGAL_INSTRUCTION_TRISC0) - block_id;
            }
            v->which = neo_id * NUM_TRISC_CORES + trisc_id + NUM_DM_CORES;
#endif
        }
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM) && !defined(NOC_API_V1)
        // The host acts on tripped, so the other fields must reach L1 first.
        asm volatile("fence" ::: "memory");
#endif
        v->tripped = assert_type;
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM) && defined(NOC_API_V1)
        // Flush the cache range covering debug_assert_msg_t to L1 so host sees all fields via NOC; may span multiple cache lines
        flush_l2_cache_range(reinterpret_cast<uintptr_t>(v), sizeof(debug_assert_msg_t));
#endif
    }

    // Hang, or in the case of erisc, early exit. A Keraunos CCE (Quasar) has no base firmware to exit to, and
    // disable_erisc_app() would store to its reset vector, so it hangs.
#if defined(COMPILE_FOR_ERISC) && !defined(ARCH_QUASAR)
    // Update launch msg to show that we've exited. This is required so that the next run doesn't think there's a kernel
    // still running and try to make it exit.
    volatile tt_l1_ptr go_msg_t* go_message_ptr = GET_MAILBOX_ADDRESS_DEV(go_messages[0].slot[0]);
    go_message_ptr->signal = RUN_MSG_DONE;

    // This exits to base FW
    internal_::disable_erisc_app();
    // Subordinates do not have an erisc exit
#if (defined(COMPILE_FOR_AERISC) && (PHYSICAL_AERISC_ID == 0)) || !defined(ARCH_BLACKHOLE)
    erisc_exit();
#endif
#endif

    while (1) {
        ;
    }
}

#endif  // WATCHER_ENABLED
