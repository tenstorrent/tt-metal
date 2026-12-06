// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// OrderingStress receiver. Watches every source in src_mask (layout in yukon_test_stress_common.hpp) and checks, while
// the data is still arriving:
//   (a) order: a source's writes land in sequence order. Slots are scanned from the highest sequence number down, so
//       a later write seen to have started (earlier in time) proves every earlier write had fully landed; any earlier
//       slot then found incomplete is a violation.
//   (b) atomics: once the source's semaphore reads a, all of its first a * atomic_every writes have landed (the
//       semaphore is read before the slots are checked).
//   Corruption: a word that is neither 0 (not landed) nor the expected value.
// Then it reports done to the coordinator's done counter, which the host polls before raising router teardown.
//
// Runtime args: buf_base, sem_base, src_mask, coord_noc_x, coord_noc_y, done_l1, result_l1.
// Result (words at result_l1): [0] 1 = all sources complete, 2 = gave up (no progress), [1] order violations,
// [2] early atomics, [3] corrupt slots, [4] first problem (kind << 24 | src << 16 | seq), [5] passes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "yukon_test_stress_common.hpp"

using namespace yukon_stress;

constexpr uint32_t num_writes = get_arg(args::num_writes);
constexpr uint32_t atomic_every = get_arg(args::atomic_every);
constexpr uint32_t kGiveUpPasses = 1000000;
static_assert(num_writes <= kMaxWrites);

namespace {

template <typename T>
volatile T* uncached(uint32_t l1_addr) {
    return reinterpret_cast<volatile T*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

enum Kind : uint32_t { kOrder = 1, kEarlyAtomic = 2, kCorrupt = 3 };

struct Checker {
    uint32_t buf_base;
    volatile uint32_t* result;

    volatile uint32_t* slot(uint32_t src, uint32_t s) const {
        return uncached<uint32_t>(buf_base + (src * num_writes + s) * kStressSlotBytes);
    }
    bool started(uint32_t src, uint32_t s) const {
        volatile uint32_t* w = slot(src, s);
        return w[0] != 0 || w[stress_size(s) / sizeof(uint32_t) - 1] != 0;
    }
    // 1 = complete, 0 = not yet (only zero words missing), -1 = corrupt.
    int complete(uint32_t src, uint32_t s) const {
        volatile uint32_t* w = slot(src, s);
        int state = 1;
        for (uint32_t i = 0; i < stress_size(s) / sizeof(uint32_t); i++) {
            const uint32_t v = w[i];
            if (v != stress_word(src, s, i)) {
                if (v != 0) {
                    return -1;
                }
                state = 0;
            }
        }
        return state;
    }
    void report(Kind kind, uint32_t src, uint32_t s) {
        result[kind] = result[kind] + 1;
        if (result[4] == 0) {
            result[4] = (kind << 24) | (src << 16) | s;
        }
    }
};

}  // namespace

void kernel_main() {
    const uint32_t buf_base = get_arg_val<uint32_t>(0);
    const uint32_t sem_base = get_arg_val<uint32_t>(1);
    const uint32_t src_mask = get_arg_val<uint32_t>(2);
    const uint32_t coord_x = get_arg_val<uint32_t>(3);
    const uint32_t coord_y = get_arg_val<uint32_t>(4);
    const uint32_t done_l1 = get_arg_val<uint32_t>(5);
    const uint32_t result_l1 = get_arg_val<uint32_t>(6);

    volatile uint32_t* result = uncached<uint32_t>(result_l1);
    for (uint32_t k = 0; k < 6; k++) {
        result[k] = 0;
    }
    Checker c{buf_base, result};

    uint64_t verified[kMaxSources] = {};   // bit s: slot s checked complete (or reported corrupt)
    uint32_t done_upto[kMaxSources] = {};  // every slot below is verified
    uint32_t last_sem[kMaxSources] = {};
    uint32_t pending = src_mask;
    uint32_t idle_passes = 0;
    uint32_t passes = 0;
    while (pending != 0 && idle_passes < kGiveUpPasses) {
        bool progress = false;
        for (uint32_t m = pending; m != 0; m &= m - 1) {
            const uint32_t src = __builtin_ctz(m);
            const uint32_t sem = *uncached<uint32_t>(sem_base + src * kSemStride);
            const uint32_t must_have = sem * atomic_every;  // writes that landed before the semaphore moved
            if (sem != last_sem[src]) {
                last_sem[src] = sem;
                progress = true;
            }
            bool later_started = false;
            for (uint32_t s = num_writes; s-- > done_upto[src];) {
                const uint64_t bit = uint64_t(1) << s;
                if (verified[src] & bit) {
                    later_started = true;
                    continue;
                }
                if (later_started || s == done_upto[src] || s < must_have) {
                    const int state = c.complete(src, s);
                    if (state != 0) {
                        if (state < 0) {
                            c.report(kCorrupt, src, s);
                        }
                        verified[src] |= bit;
                        later_started = true;
                        progress = true;
                        continue;
                    }
                    if (later_started) {
                        c.report(kOrder, src, s);
                    }
                    if (s < must_have) {
                        c.report(kEarlyAtomic, src, s);
                    }
                }
                later_started = later_started || c.started(src, s);
            }
            while (done_upto[src] < num_writes && ((verified[src] >> done_upto[src]) & 1u)) {
                done_upto[src]++;
            }
            if (done_upto[src] == num_writes && sem == num_writes / atomic_every) {
                pending &= ~(1u << src);
            }
        }
        passes++;
        idle_passes = progress ? 0 : idle_passes + 1;
    }
    result[5] = passes;
    result[0] = pending == 0 ? 1 : 2;

    noc_semaphore_inc(get_noc_addr(coord_x, coord_y, done_l1), 1);
    noc_async_atomic_barrier();
}
