// SPDX-FileCopyrightText: © 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "ckernel.h"
#ifndef ARCH_QUASAR
#include "ckernel_globals.h" // Only for WH/BH
#include "llk_assert.h"
// Necessary for ckernel variables
#include "ckernel_helper.h" // Only for WH/BH
#endif
#include "boot.h"
#if defined(ARCH_BLACKHOLE) && defined(LLK_TRISC_UNPACK)
#include "llk_unpack_boot.h"
#endif
#include "counters.h"
#include "profiler.h"

#if defined(ARCH_QUASAR) && (defined(LLK_TRISC_MATH) || defined(LLK_TRISC_ISOLATE_SFPU))
#include "ckernel_gpr_map.h"
#endif

#ifdef LLK_PROFILER

namespace llk_profiler
{
buffer_ptr_t buffer                = reinterpret_cast<buffer_ptr_t>(BUFFERS_START);
epoch_ptr_t epoch_ptr              = reinterpret_cast<epoch_ptr_t>(EPOCH_ADDR);
std::uint32_t write_idx            = 0;
std::uint32_t reserved_words_count = 0;

} // namespace llk_profiler

#endif

// Mailbox addresses
#ifdef COVERAGE
extern "C"
{
    extern void gcov_dump(void);
}
constexpr std::uint32_t mailboxes_start = 0x6DFB8;
#else
constexpr std::uint32_t mailboxes_start = 0x1FFB8;
#endif

#if defined(LLK_TRISC_UNPACK)
constexpr std::uint32_t mailbox_offset = 0;
#elif defined(LLK_TRISC_MATH)
constexpr std::uint32_t mailbox_offset = sizeof(std::uint32_t);
#elif defined(LLK_TRISC_PACK)
constexpr std::uint32_t mailbox_offset = 2 * sizeof(std::uint32_t);
#elif defined(LLK_TRISC_ISOLATE_SFPU)
constexpr std::uint32_t mailbox_offset = 3 * sizeof(std::uint32_t);
#else
#error "No TRISC define set"
#endif

void copy_runtimes_from_L1(struct RuntimeParams* temp_args)
{
    extern const volatile struct RuntimeParams __runtime_args_start[];
    ckernel::memcpy_blocking(temp_args, __runtime_args_start, sizeof(struct RuntimeParams));
}

int main(void)
{
#if defined(ARCH_QUASAR)
    // Enable TTSync (as tt-metal's trisck.cc does)
    ckernel::set_ttsync_enables<ckernel::TRACK_ALL>(ckernel::TRISC_ID);
    // Raise the memory-access timeout from the 65536-cycle reset value: a long wait (big MOP, long unpack) would otherwise
    // fire it, the queued stores and Tensix pushes are dropped and the kernel computes with missing instructions. Match
    // trisck.cc's intent with the full range (#63869).
    constexpr std::uint16_t CSR_TIMEOUT_COUNT = 0xBD0;
    ckernel::csr_write<CSR_TIMEOUT_COUNT, false /*fence*/>(0xFFFFFFFFu);
#endif
    [[maybe_unused]] mailbox_t mailbox = reinterpret_cast<volatile std::uint32_t*>(mailboxes_start + mailbox_offset);
#if defined(LLK_TRISC_UNPACK) && defined(LLK_BOOT_MODE_TRISC)
    mailbox_t mailbox_base = reinterpret_cast<volatile std::uint32_t*>(mailboxes_start);
    *(mailbox_base)        = ckernel::RESET_VAL;
    *(mailbox_base + 1)    = ckernel::RESET_VAL;
    *(mailbox_base + 2)    = ckernel::RESET_VAL;
#ifdef ARCH_QUASAR
    *(mailbox_base + 3) = ckernel::RESET_VAL;
    for (std::uint32_t slot = 0; slot < llk_barrier::NUM_THREADS; ++slot)
    {
        host_signal::write(slot, ckernel::RESET_VAL);
    }
#endif
    device_setup();
#if defined(ARCH_QUASAR)
    // No BRISC on Quasar: unpack resets the barrier and scrubs the debug features while the others are held in reset.
    llk_barrier::reset_semaphores();
    llk_perf::clear_debug_features();
#endif
    clear_trisc_soft_reset(); // Release the rest of the triscs
#endif

    struct RuntimeParams temp_args;
    copy_runtimes_from_L1(&temp_args);

#if defined(ARCH_QUASAR) && (defined(LLK_TRISC_MATH) || defined(LLK_TRISC_ISOLATE_SFPU))
    // rand keeps its seed and launch counter in these two GPRs across kernel launches.
    std::fill(ckernel::regfile, ckernel::regfile + ckernel::p_gpr_math::RNG_SEED, 0);
    std::fill(ckernel::regfile + ckernel::p_gpr_math::RNG_LAUNCH_COUNTER + 1, ckernel::regfile + 64, 0);
#else
    std::fill(ckernel::regfile, ckernel::regfile + 64, 0);
#endif

#ifndef ARCH_QUASAR
    ckernel::reset_cfg_state_id();
    ckernel::reset_dest_offset_id();
#endif
#if defined(ARCH_BLACKHOLE) && defined(LLK_TRISC_UNPACK)
    _llk_unpack_boot_warm_up_srcb_unpacker_(); // as tt-metal's trisc.cc does at boot
#endif

#if defined(LLK_PROFILER)
    // Counters on only, empty otherwise (counters.h): copy the launch word here, before the kernel, and read the
    // last zone of a single thread run type after it (read_last_zone).
    llk_perf::load_counted_zones();
    llk_profiler::reset();
    llk_profiler::sync_threads();
#endif

    {
        ZONE_SCOPED("KERNEL")

        ckernel::fence_compiler();

        run_kernel(temp_args);

        ckernel::fence_compiler();

        ckernel::tensix_sync();
    }

    llk_perf::read_last_zone();

#if (defined(ARCH_WORMHOLE) || defined(ARCH_BLACKHOLE)) && !(defined(TT_METAL_TTSIM) && defined(COVERAGE))
    ckernel::store_blocking(mailbox, ckernel::KERNEL_COMPLETE); // landed before BRISC can reset this core (_start)
#elif defined(ARCH_WORMHOLE) || defined(ARCH_BLACKHOLE)
    // ttsim BRISC resets this core once the mailbox reads complete: _start publishes it after the coverage dump
#else
    *mailbox = ckernel::KERNEL_COMPLETE; // kept in L1 too: ttsim's only signal, and what trisc_hangs and llk_triage.py read
    asm volatile("fence" ::: "memory"); // the L1 results land before the flag the host polls
    host_signal::write(mailbox_offset / sizeof(std::uint32_t), ckernel::KERNEL_COMPLETE);
#endif
}

extern "C" __attribute__((section(".init"), naked, noreturn, no_profile_instrument_function)) std::uint32_t _start()
{
    do_crt0();

    main();

#ifdef COVERAGE
    gcov_dump();
#endif

#if (defined(ARCH_WORMHOLE) || defined(ARCH_BLACKHOLE)) && defined(TT_METAL_TTSIM) && defined(COVERAGE)
    ckernel::store_blocking(reinterpret_cast<mailbox_t>(mailboxes_start + mailbox_offset), ckernel::KERNEL_COMPLETE);
#endif

#if (defined(ARCH_WORMHOLE) || defined(ARCH_BLACKHOLE)) && !defined(TT_METAL_TTSIM) // BRISC waits on L1 on ttsim
    // Park on this TRISC's own PC buffer, which nothing fills: that ends BRISC's wait on it (brisc.cpp), and BRISC then
    // puts the core back in soft reset.
    (void)ckernel::load_blocking(&ckernel::pc_buf_base[0]);
#endif

    for (;;)
    {
    } // Loop forever
}
