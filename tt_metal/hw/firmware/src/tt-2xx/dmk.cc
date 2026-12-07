// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "risc_common.h"
#include "tensix.h"
#include "tensix_types.h"
#include "noc.h"
#include "noc_overlay_parameters.h"
#include "stream_io_map.h"
#include "noc_nonblocking_api.h"
#include "internal/firmware_common.h"
#include "internal/hw_thread.h"
#include "hostdev/dev_msgs.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "internal/profiler/noc_debugging_profiler.hpp"  // RECORD_DFB_REGION_CLEAR
#include "internal/profiler/riscv_pmc.hpp"
#include "internal/debug/stack_usage.h"
#include "internal/tt-2xx/quasar/semaphore_cached_pool.h"
#include <kernel_includes.hpp>
#include "api/kernel_thread_globals.h"
#if !defined(COMPILE_FOR_DISPATCH_ENGINE)
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_finish.h"
#endif
#if defined ALIGN_LOCAL_CBS_TO_REMOTE_CBS
#include "api/remote_circular_buffer.h"
#endif

// Per-processor kernel thread info for Quasar (set from kernel_config before kernel runs)
thread_local std::uint32_t num_sw_threads __attribute__((used));
thread_local std::uint32_t my_thread_id __attribute__((used));
thread_local std::uint32_t my_barrier_id __attribute__((used));

extern "C" [[gnu::section(".start")]]
std::uint32_t _start() {
    // Enable GPREL optimizations.
    // asm("0: .reloc 0b, R_RISCV_NONE, __global_pointer$");
#if defined(DEBUG_NULL_KERNELS) && !defined(DISPATCH_KERNEL)
    mark_stack_usage();
    wait_for_go_message();
#ifdef KERNEL_RUN_TIME
    std::uint64_t end_time = get_timestamp() + KERNEL_RUN_TIME;
    while (get_timestamp() < end_time);
#endif
#else
    // Raw read: hw_thread_idx has not been filled yet, and do_thread_crt1() below zeroes the .tbss
    // it lives in, so caching it any earlier would just be discarded.
    std::uint32_t hartid = internal_::read_hw_thread_idx();

    // Obtain launch message from mailbox and derive thread 0 (lowest hartid with same kernel).
    std::uint32_t launch_idx = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
    launch_msg_t tt_l1_ptr* launch_msg = &(*GET_MAILBOX_ADDRESS_DEV(launch))[launch_idx];
    std::uint32_t my_kt = launch_msg->kernel_config.kernel_text_offset[hartid];
    std::uint32_t thread_0_hartid = hartid;
    if (launch_msg->kernel_config.enables & (1u << hartid)) {
        for (std::uint32_t j = 2; j < MaxDMProcessorsPerCoreType; j++) {
            if ((launch_msg->kernel_config.enables & (1u << j)) &&
                launch_msg->kernel_config.kernel_text_offset[j] == my_kt) {
                thread_0_hartid = j;
                break;
            }
        }
    }

    extern std::uint32_t __tdata_lma[];
    extern std::uint32_t __ldm_tdata_start[];
    extern std::uint32_t __ldm_tdata_end[];

    // Materialize __tdata_lma's address exactly once. The two references below (do_crt1 in the
    // thread-0 branch and do_thread_crt1) otherwise emit two R_RISCV_HI20 relocations for
    // __tdata_lma. On Quasar the XIP relocation pass (ElfFile::Impl::XIPify) pairs HI20<->LO12
    // heuristically (each LO12 to the nearest preceding HI20); when the second HI20 lands in a loop
    // tail with its LO12 reached via a back-edge it is left orphaned, throwing "R_RISCV_HI20
    // relocation ... has no matching R_RISCV_LO12". The asm barrier makes the pointer opaque so the
    // compiler keeps a single materialization (one HI20) and reuses the register/spill instead of
    // re-emitting a lui/addi pair.
    // See tenstorrent/tt-metal#67154.
    std::uint32_t* tdata_lma = __tdata_lma;
    asm volatile("" : "+r"(tdata_lma));

    if (hartid == thread_0_hartid) {
        do_crt1(&tdata_lma[__ldm_tdata_end - __ldm_tdata_start]);
        (*GET_MAILBOX_ADDRESS_DEV(shared_globals_ready))[hartid] = SHARED_GLOBALS_READY_GO;
    }

    do_thread_crt1(tdata_lma);
    // .tbss has been zeroed: cache this thread's hw index.
    internal_::init_hw_thread_idx();

    // Wait until first thread in the group has set its slot to GO.
    while ((*GET_MAILBOX_ADDRESS_DEV(shared_globals_ready))[thread_0_hartid] != SHARED_GLOBALS_READY_GO) {
    }

#ifdef ALIGN_LOCAL_CBS_TO_REMOTE_CBS
    ALIGN_LOCAL_CBS_TO_REMOTE_CBS
#endif
    wait_for_go_message();

    // Setup after the go signal so the previous kernel has completed.
    num_sw_threads = launch_msg->kernel_config.num_sw_threads[hartid];
    my_thread_id = launch_msg->kernel_config.kernel_thread_id[hartid];
    // Barrier slot for this kernel. thread_0_hartid is the lowest hart running this same kernel
    // text, so every thread of a kernel derives the same slot and two co-resident kernels derive
    // different ones, keeping their sync_threads() rendezvous separate.
    my_barrier_id = thread_0_hartid;

    // Paint stack after all thread_local writes and CRT init are done.
    mark_stack_usage();

    {
        DeviceZoneScopedMainChildN("DM-KERNEL");
        EARLY_RETURN_FOR_DEBUG

        // Seed the pool rows of the kernel's DM_LOCAL_CACHED semaphores once per program, and
        // restore them on the way out. No-op when the kernel binds none.
        sem_internal::init_dm_local_cached<static_cast<ProgrammableCoreType>(PROGRAMMABLE_CORE_TYPE)>(
            sem_internal::kCachedSemaphores);
        WAYPOINT("K");
        RiscvPmcBegin();
        kernel_main();
        RiscvPmcEnd();
        WAYPOINT("KD");
        sem_internal::finish_dm_local_cached(sem_internal::kCachedSemaphores);
        // Unregister all the DFB L1 extents this RISC declared in the DFB ctor. Done here rather than in the dtor so
        // DFBs stays trivially copyable.
        RECORD_DFB_REGION_CLEAR();
#if !defined(COMPILE_FOR_DISPATCH_ENGINE)
        // Finish every DFB this DM is bound to before it reports done
        dfb_dm_kernel_exit(hartid, &(*GET_MAILBOX_ADDRESS_DEV(subordinate_sync.map))[hartid - 1]);
#if !defined(NOC_API_V1)
        // Plain reads and writes reuse the transaction id left on this DM's command buffers, and firmware sets it to 0
        // only at boot. Put back 0, or the next kernel's plain traffic counts toward this kernel's ids. The v1 command
        // buffers are shared by every DM, so DM0 resets those once all DMs are done.
        noc_async_read_set_trid(0 /*trid*/);
        noc_async_write_set_trid(0 /*trid*/);
#endif
#endif
        if constexpr (NOC_MODE == DM_DEDICATED_NOC) {
            WAYPOINT("NKFW");
            // TODO enable once NOC is ready
            // Assert that no noc transactions are outstanding, to ensure that all reads and writes have landed and the
            // NOC interface is in a known idle state for the next kernel. Dispatch kernels don't increment noc counters
            // so we only include this for non-dispatch kernels
            // ASSERT(ncrisc_noc_reads_flushed(NOC_INDEX), DebugAssertNCriscNOCReadsFlushedTripped);
            // ASSERT(ncrisc_noc_nonposted_writes_sent(NOC_INDEX), DebugAssertNCriscNOCNonpostedWritesSentTripped);
            // ASSERT(ncrisc_noc_nonposted_atomics_flushed(NOC_INDEX),
            // DebugAssertNCriscNOCNonpostedAtomicsFlushedTripped);
            // ASSERT(ncrisc_noc_posted_writes_sent(NOC_INDEX), DebugAssertNCriscNOCPostedWritesSentTripped);
            WAYPOINT("NKFD");
        }
    }
    EARLY_RETURN_FOR_DEBUG_EXIT;
#endif
    return measure_stack_usage();
}
