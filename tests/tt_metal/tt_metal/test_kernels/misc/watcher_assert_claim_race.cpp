// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A DM and a TRISC claim the same zeroed word each round, as the watcher assert does, with the delay before the
// claim varied between them. The TRISC's delay sweeps wide enough that the DM's slower NoC CAS sometimes lands
// first. The DM counts rounds in which both or neither won, and how often each side won.
// arg scratch: 256 B of 64 B aligned L1, zeroed by the host. On return its first words are {rounds both won,
// rounds none won, rounds run, rounds the DM won, rounds the TRISC won}. arg iterations: number of rounds.

#include <cstdint>

#include "experimental/kernel_args.h"
#if defined(COMPILE_FOR_DM)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/common.h"
#endif

namespace {

// Each word the two sides share is on its own 64 B line. The claim word sits 4 B into its 16 B word, as the assert
// record's claim does.
enum : uint32_t { claim_idx = 1, go_idx = 16, done_idx = 32, trisc_won_idx = 48 };

void spin(uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        asm volatile("nop");
    }
}

}  // namespace

void kernel_main() {
    const uint32_t scratch = get_arg(args::scratch);
    const uint32_t iterations = get_arg(args::iterations);
#if defined(COMPILE_FOR_DM)
    volatile uint32_t* s = reinterpret_cast<volatile uint32_t*>(scratch + MEM_L1_UNCACHED_BASE);
    uint32_t both = 0, none = 0, dm_wins = 0, trisc_wins = 0;
    for (uint32_t i = 1; i <= iterations; i++) {
        s[claim_idx] = 0;
        // Reading the word back makes the store land before the TRISC's claim or the NoC CAS reads it.
        (void)s[claim_idx];
        asm volatile("fence" ::: "memory");
        s[go_idx] = i;
        spin((i & 1) ? (i >> 1) % 32 : 0);
        const bool dm_won = watcher_assert_claim_at_l1(scratch + claim_idx * sizeof(uint32_t));
        while (s[done_idx] != i);
        const bool trisc_won = s[trisc_won_idx] != 0;
        both += dm_won && trisc_won;
        none += !dm_won && !trisc_won;
        dm_wins += dm_won;
        trisc_wins += trisc_won;
    }
    // The TRISC is done with the scratch words.
    s[0] = both;
    s[1] = none;
    s[2] = iterations;
    s[3] = dm_wins;
    s[4] = trisc_wins;
#elif defined(TRISC_UNPACK)
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t i = 1; i <= iterations; i++) {
        while (s[go_idx] != i) {
            invalidate_l1_cache();
        }
        spin((i & 1) ? 0 : i);
        s[trisc_won_idx] = __atomic_exchange_n(&s[claim_idx], DEBUG_ASSERT_CLAIMED, __ATOMIC_ACQ_REL) == 0;
        asm volatile("fence" ::: "memory");
        s[done_idx] = i;
    }
#endif
}
