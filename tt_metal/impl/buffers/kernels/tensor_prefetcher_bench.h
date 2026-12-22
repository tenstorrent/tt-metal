// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Benchmarking only: what TT_METAL_TENSOR_PREFETCHER_BENCH compiles into the dispatch-engine Tensor prefetcher
// kernels. Each NAME[=VALUE] item of the variable becomes the define TENSOR_PREFETCHER_BENCH_<NAME>:
//   MICRO              at kernel start, before serving requests, the reader and the pusher time their core's cache
//                      and NoC ops and check what stays coherent (tensor_prefetcher_bench.hpp lists the results)
//   PROFILE            the reader and the pusher count where their cycles go, published as each tensor finishes
//   FAKE_DRAM=1        the reader reads each run from a worker's L1 (FAKE_SRC_X/Y/ADDR, set by the host) instead of
//                      DRAM, with the same transaction ids and run sizes, so DRAM bandwidth does not set the pace
//   FAKE_DRAM=2        the reader reads 64 B per run and leaves the rest of the stage bytes as they are, so neither
//                      DRAM nor the NoC's read bandwidth sets the pace
// The host's mode word (tensor_prefetcher_bench.hpp, kModeOffset) turns PROFILE's counting and FAKE_DRAM off at run
// time.
//   MAX_RUN_BYTES=N    the most bytes one read or write moves (TensorStream::kMaxRunBytes)
//   TRACE              the reader and the pusher record their events with the cycle of each, for the host to line up
//                      (tensor_prefetcher_bench.hpp, kTraceEvents); not with MICRO
//   TRACE=2            TRACE, with the steps inside each pusher pass as events too
//   TRACE_RING         (with TRACE) each kernel keeps its newest events instead, and dumps them with its state when
//                      the host asks (tensor_prefetcher_bench.hpp, kDumpRequestOffset): for a delivery that stalls
//   TRACE=3            TRACE=2, with the steps inside each write's issue as events too (OLD_PUSHER)
//   OLD_PUSHER         the pusher with the bench hooks: the PR's as it was before its write counts were deferred and
//                      a run's last packet went out early (LEAN_MASK=12 switches both on). The pusher built without
//                      this item is the PR's own, which has no hooks, so PROFILE, TRACE and MICRO need it for the
//                      pusher's part
//   WRAP_PUSHER        the pusher whose runs carry on from the share's start, with the bench hooks
//   LEAN               (OLD_PUSHER) every LEAN_MASK change
//   LEAN_MASK=N        (OLD_PUSHER) the changes to a pass N has the bit of: 1 a pass asks whether the oldest run has
//                      left before it calls anything to credit it; 2 an idle pass reads the terminate word once in 64;
//                      4 a write's packets are counted in a word of the kernel's own, and added to the NoC write
//                      counters when the pusher stops issuing; 8 a run's last packet goes out as soon as the run is
//                      booked, and sets only the registers that differ from the rest of the run's
//   TAIL_EARLY         (OLD_PUSHER) a run's last packet goes out as soon as the run is booked, not a pass later
//   TIGHT_WAIT         (OLD_PUSHER) a pass with nothing to credit or write waits on just the counts and the id that
//                      can change that, rather than making whole passes
//   NO_SCRATCH         MICRO leaves out the cluster_ctrl scratch registers (craq-sim does not model them)
//   READER_PASSES=N    the most reader passes in flight, at most the reader's transaction ids
//   PUSHER_RUNS=N      the most pusher runs in flight, at most the pusher's transaction ids
// The host also defines TENSOR_PREFETCHER_BENCH_AREA, the L1 address of the area results go to. None of these is
// defined in production, and then this header only provides no-op profile hooks.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#ifdef ARCH_QUASAR
#include "internal/tt-2xx/quasar/cache.h"
#include "internal/tt-2xx/quasar/overlay/llk_intf_api.hpp"
#endif
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_fifo_device.h"
#include "tt_metal/impl/buffers/tensor_prefetcher_bench.hpp"

namespace tensor_prefetcher::bench {

namespace tb = tt::tt_metal::tensor_prefetcher_bench;

#ifdef TENSOR_PREFETCHER_BENCH_PROFILE
inline constexpr bool kProfile = true;
#else
inline constexpr bool kProfile = false;
#endif

FORCE_INLINE uint64_t cycles() {
    uint64_t c;
    asm volatile("rdcycle %0" : "=r"(c));
    return c;
}

FORCE_INLINE uint64_t instructions_retired() {
    uint64_t n;
    asm volatile("rdinstret %0" : "=r"(n));
    return n;
}

// The host's mode word as this kernel last read it (refresh_mode). Always 0 in a build without the bench area, so
// what it switches compiles out there.
#ifdef TENSOR_PREFETCHER_BENCH_AREA
inline uint32_t mode = 0;
#else
inline constexpr uint32_t mode = 0;
#endif
// Reads the host's mode word, as a tensor starts. No-op in a build without the bench area.
FORCE_INLINE void refresh_mode() {
#ifdef TENSOR_PREFETCHER_BENCH_AREA
    mode = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        TENSOR_PREFETCHER_BENCH_AREA + tb::kModeOffset + MEM_L1_UNCACHED_BASE);
#endif
}
FORCE_INLINE bool profiling() { return kProfile && (mode & tb::kModeNoProfile) == 0; }

// The hardware event counters 3-6 (tb::kPmcOffset). The CSR numbers have to be immediates, hence the switch.
#if defined(TENSOR_PREFETCHER_BENCH_AREA) && defined(TENSOR_PREFETCHER_BENCH_PROFILE) && defined(ARCH_QUASAR)
inline constexpr bool kPmc = true;
// Whether the host asked for any counter as the current tensor started (refresh_pmc).
inline bool pmc_on = false;
FORCE_INLINE uint64_t read_pmc(uint32_t k) {
    uint64_t v = 0;
    switch (k) {
        case 0: asm volatile("csrr %0, mhpmcounter3" : "=r"(v)); break;
        case 1: asm volatile("csrr %0, mhpmcounter4" : "=r"(v)); break;
        case 2: asm volatile("csrr %0, mhpmcounter5" : "=r"(v)); break;
        default: asm volatile("csrr %0, mhpmcounter6" : "=r"(v)); break;
    }
    return v;
}
// Programs the counters with the host's selectors, as a tensor starts. Touches no CSR unless one is asked for.
FORCE_INLINE void refresh_pmc() {
    volatile tt_l1_ptr uint32_t* sel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        TENSOR_PREFETCHER_BENCH_AREA + tb::kPmcOffset + MEM_L1_UNCACHED_BASE);
    const uint64_t s0 = sel[0], s1 = sel[1], s2 = sel[2], s3 = sel[3];
    pmc_on = (s0 | s1 | s2 | s3) != 0;
    if (pmc_on) {
        asm volatile("csrw mhpmevent3, %0" ::"r"(s0));
        asm volatile("csrw mhpmevent4, %0" ::"r"(s1));
        asm volatile("csrw mhpmevent5, %0" ::"r"(s2));
        asm volatile("csrw mhpmevent6, %0" ::"r"(s3));
    }
}
#else
inline constexpr bool kPmc = false;
inline constexpr bool pmc_on = false;
FORCE_INLINE uint64_t read_pmc(uint32_t) { return 0; }
FORCE_INLINE void refresh_pmc() {}
#endif

// Profile counters of one kernel, published to the bench area at `kOffset`. No-ops unless PROFILE is defined, and
// while the mode word turns counting off.
template <uint32_t kOffset, uint32_t kWords>
class Profile {
public:
    FORCE_INLINE void add(uint32_t counter, uint32_t n = 1) {
        if constexpr (kProfile) {
            if (profiling()) {
                counts_[counter] += n;
            }
        }
    }
    FORCE_INLINE uint32_t now() const {
        if constexpr (kProfile) {
            return profiling() ? static_cast<uint32_t>(cycles()) : 0;
        } else {
            return 0;
        }
    }
    // Instructions this core has retired, for counting with add_since_instret; 0 unless the host asked for the
    // hardware counters (pmc_on), as a simulator may not have the CSR.
    FORCE_INLINE uint32_t instret() const {
        if constexpr (kPmc) {
            return profiling() && pmc_on ? static_cast<uint32_t>(instructions_retired()) : 0;
        } else {
            return 0;
        }
    }
    FORCE_INLINE void add_since_instret(uint32_t counter, uint32_t start) {
        if constexpr (kPmc) {
            if (profiling() && pmc_on) {
                counts_[counter] += instret() - start;
            }
        }
    }
    // The hardware counters' values, for add_since_pmc; zeros while not counting them.
    struct PmcStart {
        uint32_t v[tb::kNumPmc];
    };
    FORCE_INLINE PmcStart pmc() const {
        PmcStart s{};
        if constexpr (kPmc) {
            if (profiling() && pmc_on) {
                for (uint32_t k = 0; k < tb::kNumPmc; ++k) {
                    s.v[k] = static_cast<uint32_t>(read_pmc(k));
                }
            }
        }
        return s;
    }
    // Adds each hardware counter's count since `start` (from pmc()) to `first_counter` + its index.
    FORCE_INLINE void add_since_pmc(uint32_t first_counter, const PmcStart& start) {
        if constexpr (kPmc) {
            if (profiling() && pmc_on) {
                for (uint32_t k = 0; k < tb::kNumPmc; ++k) {
                    counts_[first_counter + k] += static_cast<uint32_t>(read_pmc(k)) - start.v[k];
                }
            }
        }
    }
    // Adds the cycles since `start` (from now()) to `counter`.
    FORCE_INLINE void add_since(uint32_t counter, uint32_t start) {
        if constexpr (kProfile) {
            if (profiling()) {
                counts_[counter] += now() - start;
            }
        }
    }
    FORCE_INLINE void publish() const {
#ifdef TENSOR_PREFETCHER_BENCH_AREA
        if constexpr (kProfile) {
            volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                TENSOR_PREFETCHER_BENCH_AREA + kOffset + MEM_L1_UNCACHED_BASE);
            for (uint32_t i = 0; i < kWords; ++i) {
                out[i] = counts_[i];
            }
        }
#endif
    }

private:
    uint32_t counts_[kProfile ? kWords : 1] = {};
};

inline Profile<tb::kPusherProfileOffset, tb::kNumPusherProfile> pusher_profile;
inline Profile<tb::kReaderProfileOffset, tb::kNumReaderProfile> reader_profile;

#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && defined(TENSOR_PREFETCHER_BENCH_AREA)
#if defined(TENSOR_PREFETCHER_BENCH_MICRO)
#error "TRACE records into the lines MICRO uses as scratch"
#endif
inline constexpr bool kTrace = true;
#else
inline constexpr bool kTrace = false;
#endif

// One kernel's event trace (tensor_prefetcher_bench.hpp, kTraceEvents). No-ops unless TRACE is defined.
template <uint32_t kStageOffset, uint32_t kOutOffset, uint32_t kCountOffset>
class Trace {
public:
    FORCE_INLINE void log(
        [[maybe_unused]] uint32_t event, [[maybe_unused]] uint32_t receiver = 0, [[maybe_unused]] uint32_t n = 0) {
#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && defined(TENSOR_PREFETCHER_BENCH_AREA)
#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
        reinterpret_cast<uint32_t*>(TENSOR_PREFETCHER_BENCH_AREA + kStageOffset)[seen_++ % tb::kTraceEvents] =
            tb::trace_word(static_cast<uint32_t>(cycles()), event, receiver, n);
#else
        // Unsigned: an event before the skipped ones wraps past kTraceEvents.
        const uint32_t k = seen_++ - skip_;
        if (k < tb::kTraceEvents) {
            reinterpret_cast<uint32_t*>(TENSOR_PREFETCHER_BENCH_AREA + kStageOffset)[k] =
                tb::trace_word(static_cast<uint32_t>(cycles()), event, receiver, n);
        }
#endif
#endif
    }
    // As a tensor starts: takes up a recording the host has armed since the last one.
    FORCE_INLINE void arm() {
#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && defined(TENSOR_PREFETCHER_BENCH_AREA) && \
    !defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
        volatile tt_l1_ptr uint32_t* control = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            TENSOR_PREFETCHER_BENCH_AREA + tb::kTraceControlOffset + MEM_L1_UNCACHED_BASE);
        const uint32_t generation = control[0];
        if (generation != generation_) {
            generation_ = generation;
            skip_ = control[1];
            seen_ = 0;
        }
#endif
    }
    // As a request finishes: copies the recorded events out for the host.
    [[gnu::cold, gnu::noinline]] void publish() const {
#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && defined(TENSOR_PREFETCHER_BENCH_AREA)
        const uint32_t* stage = reinterpret_cast<const uint32_t*>(TENSOR_PREFETCHER_BENCH_AREA + kStageOffset);
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            TENSOR_PREFETCHER_BENCH_AREA + kOutOffset + MEM_L1_UNCACHED_BASE);
#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
        // The newest events, oldest first.
        const uint32_t count = seen_ < tb::kTraceEvents ? seen_ : tb::kTraceEvents;
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = stage[(seen_ - count + i) % tb::kTraceEvents];
        }
#else
        uint32_t count = seen_ > skip_ ? seen_ - skip_ : 0;
        count = count < tb::kTraceEvents ? count : tb::kTraceEvents;
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = stage[i];
        }
#endif
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            TENSOR_PREFETCHER_BENCH_AREA + kCountOffset + MEM_L1_UNCACHED_BASE) = count;
#endif
    }

private:
#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && defined(TENSOR_PREFETCHER_BENCH_AREA)
    uint32_t seen_ = 0;
    // Nothing is recorded until the host arms a recording.
    uint32_t skip_ = 0xFFFFFFFF - tb::kTraceEvents;
    uint32_t generation_ = 0;
#endif
};

// Whether the pusher records the steps inside each pass (TRACE=2 and up), and those inside each write's issue
// (TRACE=3). The "+ 0" lets a bare TRACE compile.
#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && (TENSOR_PREFETCHER_BENCH_TRACE + 0) >= 2
inline constexpr bool kTraceSteps = true;
#else
inline constexpr bool kTraceSteps = false;
#endif
#if defined(TENSOR_PREFETCHER_BENCH_TRACE) && (TENSOR_PREFETCHER_BENCH_TRACE + 0) >= 3
inline constexpr bool kTraceIssue = true;
#else
inline constexpr bool kTraceIssue = false;
#endif

// The LEAN changes the pusher makes (LEAN: all of them; LEAN_MASK: those it has the bit of).
#if defined(TENSOR_PREFETCHER_BENCH_LEAN_MASK)
inline constexpr uint32_t kLeanMask = TENSOR_PREFETCHER_BENCH_LEAN_MASK;
#elif defined(TENSOR_PREFETCHER_BENCH_LEAN)
inline constexpr uint32_t kLeanMask = 0xF;
#else
inline constexpr uint32_t kLeanMask = 0;
#endif
inline constexpr bool kLeanCredit = (kLeanMask & 1) != 0;
inline constexpr bool kLeanIdle = (kLeanMask & 2) != 0;
inline constexpr bool kLeanCounters = (kLeanMask & 4) != 0;
inline constexpr bool kLeanTail = (kLeanMask & 8) != 0;

inline Trace<tb::kPusherTraceStageOffset, tb::kPusherTraceOffset, tb::kPusherTraceCountOffset> pusher_trace;
inline Trace<tb::kReaderTraceStageOffset, tb::kReaderTraceOffset, tb::kReaderTraceCountOffset> reader_trace;

#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
#if !defined(TENSOR_PREFETCHER_BENCH_TRACE) || !defined(TENSOR_PREFETCHER_BENCH_AREA)
#error "TRACE_RING changes what TRACE records"
#endif
// What the kernel sets as it starts: its dump offset in the area, and the function that copies its events out and
// fills in its state words (tb::kDumpWords - tb::kDumpStateWord of them).
inline uint32_t dump_offset = 0;
inline void (*fill_dump)(uint32_t* state) = nullptr;
inline uint32_t dump_words[tb::kDumpWords];
// Answers the host's dump request (tensor_prefetcher_fifo_device.h polls for one). Not inline: a kernel is one
// translation unit.
[[gnu::cold, gnu::noinline]] void answer_dump_request(uint32_t request) {
    if (fill_dump == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < tb::kDumpWords; ++i) {
        dump_words[i] = 0;
    }
    dump_words[1] = where;
    dump_words[2] = static_cast<uint32_t>(cycles());
    fill_dump(dump_words + tb::kDumpStateWord);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        TENSOR_PREFETCHER_BENCH_AREA + dump_offset + MEM_L1_UNCACHED_BASE);
    for (uint32_t i = 1; i < tb::kDumpWords; ++i) {
        out[i] = dump_words[i];
    }
    out[0] = request;
}
#endif

#if defined(TENSOR_PREFETCHER_BENCH_MICRO) && defined(TENSOR_PREFETCHER_BENCH_AREA) && defined(ARCH_QUASAR)

inline constexpr uint32_t kArea = TENSOR_PREFETCHER_BENCH_AREA;
inline constexpr uint32_t N = tb::kMicroIters;
// Bounded polls, so a check that never sees its value reports instead of hanging the kernel.
inline constexpr uint32_t kMaxPolls = N * 1000;

FORCE_INLINE volatile tt_l1_ptr uint32_t* cached(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* uncached(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + MEM_L1_UNCACHED_BASE);
}
// Scratch line `n` of the area: the pusher's are 0-31, the reader's 32-63, the shared ones 64-95.
FORCE_INLINE constexpr uint32_t line(uint32_t n) { return kArea + tb::kScratchOffset + n * 64; }
FORCE_INLINE constexpr uint32_t flag(uint32_t n) { return kArea + tb::kFlagsOffset + n * 64; }
static_assert(tb::kScratchOffset + 96 * 64 <= tb::kAreaBytes);
static_assert(tb::kFlagsOffset + 8 * 64 <= tb::kScratchOffset);

// Flags, each written by one side through the uncached alias.
inline constexpr uint32_t kPusherStep = 0;
inline constexpr uint32_t kReaderStep = 1;
// Shared lines.
inline constexpr uint32_t kPingLine = 64;   // the pusher writes it
inline constexpr uint32_t kPongLine = 65;   // the reader writes it
inline constexpr uint32_t kPeerLine = 66;   // the pusher stores to it cached, the reader loads it cached
inline constexpr uint32_t kPeerLine2 = 67;  // the pusher stores to it cached, the reader loads it uncached
inline constexpr uint32_t kPeerLine3 = 68;  // the reader caches it, the pusher stores to it uncached
// The uncached ping-pong's lines: never on a line either side caches, whose write-back would land on them.
inline constexpr uint32_t kUncachedPingLine = 69;
inline constexpr uint32_t kUncachedPongLine = 70;

// Tile counters the bench takes: none of the DE's kernels or firmware uses tile counters. The DE has the same 4 x 16
// counters at the same addresses as a Tensix cluster (the RTL's generated dispatch-engine register map).
inline constexpr uint64_t kTcIf = overlay::LLK_INTERFACE_3;
inline constexpr uint64_t kTcOwn = 13;
inline constexpr uint64_t kTcPing = 14;  // the pusher posts it, the reader acks it
inline constexpr uint64_t kTcPong = 15;  // the reader posts it, the pusher acks it
// cluster_ctrl scratch registers 30 and 31. tt-metal's headers carry a Tensix cluster's cluster_ctrl, whose scratch
// block starts elsewhere; the dispatch engine's (RTL, generated dispatch-engine register map) runs from 0x0300_0080
// to 0x0300_00FC.
inline constexpr uint32_t kScratchPing = 0x030000F8;  // the pusher writes it
inline constexpr uint32_t kScratchPong = 0x030000FC;  // the reader writes it
FORCE_INLINE volatile uint32_t* reg(uint32_t addr) { return reinterpret_cast<volatile uint32_t*>(addr); }
FORCE_INLINE void reset_counter(uint64_t c) {
    overlay::fast_llk_intf_reset(kTcIf, c);
    overlay::fast_llk_intf_set_capacity(kTcIf, c, 0xFFFF);
}
// Waits until a scratch register reads `value`; false if it did not within kMaxPolls * 100 polls.
FORCE_INLINE bool wait_reg(uint32_t addr, uint32_t value) {
    for (uint32_t p = 0; p < kMaxPolls * 100; ++p) {
        if (*reg(addr) == value) {
            return true;
        }
    }
    return false;
}
// Waits until a tile counter holds at least one; false if it did not within kMaxPolls * 100 polls.
FORCE_INLINE bool wait_counter(uint64_t c) {
    for (uint32_t p = 0; p < kMaxPolls * 100; ++p) {
        if (overlay::fast_llk_intf_get_occupancy(kTcIf, c) != 0) {
            return true;
        }
    }
    return false;
}

template <typename Op>
FORCE_INLINE uint32_t timed(uint32_t iters, Op&& op) {
    const uint64_t t0 = cycles();
    for (uint32_t i = 0; i < iters; ++i) {
        op(i);
    }
    return static_cast<uint32_t>(cycles() - t0);
}

// Cycles of `iters` calls of `op`, each timed alone between two clock reads, with `setup` run untimed before each.
template <typename Setup, typename Op>
FORCE_INLINE uint32_t sampled(uint32_t iters, Setup&& setup, Op&& op) {
    uint64_t total = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        setup(i);
        const uint64_t t0 = cycles();
        op(i);
        total += cycles() - t0;
    }
    return static_cast<uint32_t>(total);
}

// Waits until the uncached word at `addr` reaches `value`; false if it did not within kMaxPolls * 100 polls.
FORCE_INLINE bool wait_uncached(uint32_t addr, uint32_t value) {
    for (uint32_t p = 0; p < kMaxPolls * 100; ++p) {
        if (*uncached(addr) == value) {
            return true;
        }
    }
    return false;
}

// Word 0 is the magic the host polls for, so it goes last, after the rest have reached L1.
FORCE_INLINE void publish_micro(uint32_t offset, const uint32_t* r, uint32_t words) {
    volatile tt_l1_ptr uint32_t* out = uncached(kArea + offset);
    for (uint32_t i = 1; i < words; ++i) {
        out[i] = r[i];
    }
    asm volatile("fence" ::: "memory");
    out[0] = r[0];
}

// An instruction that reads `v`, so the core waits for the load that produced it: a load is not waited for until its
// value is used, and a cycle count read right after it would not include it.
FORCE_INLINE void wait_for_value(uint32_t v) { asm volatile("add zero, zero, %0" ::"r"(v)); }

// A NoC write of `bytes` from `src` to `dst` in this core's own L1, tagged `trid`.
FORCE_INLINE void loopback_write(const Noc& noc, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t trid) {
    UnicastEndpoint endpoint;
    noc.async_write<NocOptions::TXN_ID>(
        endpoint,
        endpoint,
        bytes,
        {.addr = src},
        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst},
        NocOptVals{.trid = trid});
}

// The pusher's half: its own ops, then the ping-pong with the reader. Runs on the pusher's core before it serves
// requests; nothing else of the Tensor prefetcher uses the bench area or the stage ring yet.
inline void run_pusher_micro() {
    uint32_t r[tb::kNumPusherMicro] = {};
    volatile uint32_t sink = 0;
    r[tb::kPusherIters] = N;
    {
        const uint64_t t0 = cycles();
        const uint64_t t1 = cycles();
        r[tb::kRdcycle] = static_cast<uint32_t>(t1 - t0);
    }
    r[tb::kEmptyLoop] = timed(N, [](uint32_t) { asm volatile("" ::: "memory"); });

    // A word holding its own address, so each load's address is the last load's value.
    *uncached(line(0)) = line(0);
    uint32_t p = *cached(line(0));
    r[tb::kCachedLoadChain] = timed(N, [&](uint32_t) { p = *cached(p); });
    r[tb::kCachedStore] = timed(N, [&](uint32_t i) { *cached(line(1)) = i; });
    *uncached(line(2)) = line(2) + MEM_L1_UNCACHED_BASE;
    uint32_t q = line(2) + MEM_L1_UNCACHED_BASE;
    r[tb::kUncachedLoadChain] = timed(N, [&](uint32_t) { q = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q); });
    r[tb::kUncachedStore] = timed(N, [&](uint32_t i) { *uncached(line(3)) = i; });
    r[tb::kUncachedStoreLoad] = timed(N, [&](uint32_t i) {
        *uncached(line(3)) = i;
        sink = *uncached(line(3));
    });
    r[tb::kFence] = timed(N, [](uint32_t) { asm volatile("fence" ::: "memory"); });
    r[tb::kL1FlushDirty] = timed(N, [&](uint32_t i) {
        *cached(line(4)) = i;
        flush_l1_dcache(line(4));
    });
    r[tb::kL1FlushClean] = timed(N, [&](uint32_t) { flush_l1_dcache(line(4)); });
    sink = *cached(line(5));
    r[tb::kL1Invalidate] = timed(N, [&](uint32_t) { invalidate_l1_dcache(line(5)); });
    r[tb::kL2FlushDirty] = timed(N, [&](uint32_t i) {
        *cached(line(4)) = i;
        flush_l2_cache_line(line(4));
    });
    r[tb::kL2FlushClean] = timed(N, [&](uint32_t) { flush_l2_cache_line(line(4)); });
    r[tb::kL2Invalidate] = timed(N, [&](uint32_t) { invalidate_l2_cache_line(line(5)); });
    r[tb::kL2InvalidateAsync] = timed(N, [&](uint32_t) { invalidate_l2_cache_line_async(line(5)); });
    asm volatile("fence" ::: "memory");
    sink = *cached(line(6));
    r[tb::kL2HitLoad] = timed(N, [&](uint32_t) {
        invalidate_l1_dcache(line(6));
        sink = *cached(line(6));
    });
    r[tb::kTl1Load] = timed(N, [&](uint32_t) {
        invalidate_l2_cache_line(line(6));
        invalidate_l1_dcache(line(6));
        sink = *cached(line(6));
    });

    const uint32_t trid = kTrids[0];
    r[tb::kWriteTridSentQuery] =
        timed(N, [&](uint32_t) { sink = sink + ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, trid); });
    r[tb::kReadTridFlushedQuery] =
        timed(N, [&](uint32_t) { sink = sink + ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid); });

    // Posted atomics, as a pipe credit is, to this core's own L1; then wait for them all to land.
    *uncached(line(7)) = 0;
    const uint64_t atomic_dst = get_noc_addr(line(7));
    r[tb::kAtomicIssue] = timed(N, [&](uint32_t) {
        noc_fast_atomic_increment<noc_mode>(
            noc_index,
            write_at_cmd_buf,
            atomic_dst,
            NOC_UNICAST_WRITE_VC,
            1,
            31 /*wrap*/,
            false /*linked*/,
            true /*posted*/,
            MEM_NOC_ATOMIC_RET_VAL_ADDR);
    });
    wait_uncached(line(7), N);

    Noc noc;
    const NocOptVals opts{.trid = trid};
    r[tb::kWrite64Issue] = timed(N, [&](uint32_t) { loopback_write(noc, line(8), line(9), 64, trid); });
    noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    // 16 KiB writes between the first two 16 KiB of the stage ring, which nothing uses before the first request.
    r[tb::kWrite16KIssue] =
        timed(N / 4, [&](uint32_t) { loopback_write(noc, stage_ring_base, stage_ring_base + 16384, 16384, trid); });
    noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    r[tb::kWrite64SentLatency] = timed(N, [&](uint32_t) {
        loopback_write(noc, line(8), line(9), 64, trid);
        while (!ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, trid)) {
        }
    });
    noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    r[tb::kWrite64AckLatency] = timed(N, [&](uint32_t) {
        loopback_write(noc, line(8), line(9), 64, trid);
        noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    });
    r[tb::kWrite16KAckLatency] = timed(N / 4, [&](uint32_t) {
        loopback_write(noc, stage_ring_base, stage_ring_base + 16384, 16384, trid);
        noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    });
    {
        const auto nothing = [](uint32_t) {};
        r[tb::kEmptySample] = sampled(N, nothing, nothing);
        *uncached(line(12)) = 1;
        *uncached(line(13)) = 2;
        r[tb::kUncachedLoadPair] = timed(N, [&](uint32_t) {
            const uint32_t a = *uncached(line(12));
            const uint32_t b = *uncached(line(13));
            wait_for_value(a + b);
        });
        *uncached(line(14)) = 1;
        *uncached(line(15)) = 8192;
        const uint32_t one = *uncached(line(14));
        const uint32_t footprint = *uncached(line(15));
        uint32_t v = 7;
        r[tb::kRemuwChain] = timed(N, [&](uint32_t i) { v = (v + i) % one; });
        r[tb::kDivuwChain] = timed(N, [&](uint32_t i) { v = (v + 0x100000 + i) / footprint; });
        sink = v;
        r[tb::kPacketTagsPair] = timed(N, [](uint32_t) {
            noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/true);
            noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/false);
        });
        const auto idle = [&](uint32_t) {
            while (!ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, trid)) {
            }
        };
        const auto write_8k = [&](uint32_t) {
            loopback_write(noc, stage_ring_base, stage_ring_base + 65536, 8192, trid);
        };
        const auto tagged_8k = [&](uint32_t i) {
            noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/true);
            write_8k(i);
            noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/false);
        };
        const auto after_64k = [&](uint32_t i) {
            idle(i);
            loopback_write(noc, stage_ring_base, stage_ring_base + 65536, 65536, trid);
        };
        r[tb::kWrite8KIssueIdle] = sampled(N, idle, write_8k);
        r[tb::kTaggedWrite8KIssueIdle] = sampled(N, idle, tagged_8k);
        r[tb::kWrite8KIssueAfter64K] = sampled(N / 4, after_64k, write_8k);
        r[tb::kTaggedWrite8KAfter64K] = sampled(N / 4, after_64k, tagged_8k);
        r[tb::kAtomicIssueAfter64K] = sampled(N / 4, after_64k, [&](uint32_t) {
            noc_fast_atomic_increment<noc_mode>(
                noc_index,
                write_at_cmd_buf,
                atomic_dst,
                NOC_UNICAST_WRITE_VC,
                1,
                31 /*wrap*/,
                false /*linked*/,
                true /*posted*/,
                MEM_NOC_ATOMIC_RET_VAL_ADDR);
        });
        idle(0);
        r[tb::kWrite64KSentLatency] = timed(N / 4, [&](uint32_t i) {
            loopback_write(noc, stage_ring_base, stage_ring_base + 65536, 65536, trid);
            idle(i);
        });
        noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    }
    noc_async_read_set_trid(trid);
    r[tb::kRead64Latency] = timed(N, [&](uint32_t) {
        noc_async_read(get_noc_addr(line(10)), line(11), 64);
        noc_async_read_barrier_with_trid(trid);
    });
    noc_async_read_set_trid(0);

    // Ping-pong with the reader: wait for it to finish its own checks, then N round trips through cached words on
    // separate lines with no flush, then the same through the uncached alias.
    *uncached(flag(kPusherStep)) = 1;
    wait_uncached(flag(kReaderStep), 1);
    {
        bool ok = true;
        const uint64_t t0 = cycles();
        for (uint32_t k = 1; k <= N && ok; ++k) {
            *cached(line(kPingLine)) = k;
            uint32_t polls = 0;
            while (*cached(line(kPongLine)) != k && ++polls < kMaxPolls) {
            }
            ok = polls < kMaxPolls;
        }
        r[tb::kPingPongCached] = static_cast<uint32_t>(cycles() - t0);
        r[tb::kPingPongCachedOk] = ok ? 1 : 0;
    }
    *uncached(flag(kPusherStep)) = 2;
    wait_uncached(flag(kReaderStep), 2);
    {
        bool ok = true;
        const uint64_t t0 = cycles();
        for (uint32_t k = 1; k <= N && ok; ++k) {
            *uncached(line(kUncachedPingLine)) = k;
            ok = wait_uncached(line(kUncachedPongLine), k);
        }
        r[tb::kPingPongUncached] = static_cast<uint32_t>(cycles() - t0);
        r[tb::kPingPongUncachedOk] = ok ? 1 : 0;
    }
    // A coherence-miss load per round: the pusher stores through its cache, the reader times one cached load of the
    // line once an uncached flag says the store is done.
    for (uint32_t k = 1; k <= N; ++k) {
        *cached(line(kPeerLine)) = 1000 + k;
        *cached(line(kPeerLine2)) = 2000 + k;
        asm volatile("fence" ::: "memory");
        *uncached(flag(kPusherStep)) = 100 + k;
        wait_uncached(flag(kReaderStep), 100 + k);
    }
    // The reader has cached kPeerLine3; the pusher stores to it through the uncached alias.
    for (uint32_t k = 1; k <= N; ++k) {
        wait_uncached(flag(kReaderStep), 200 + k);
        *uncached(line(kPeerLine3)) = 3000 + k;
        asm volatile("fence" ::: "memory");
        *uncached(flag(kPusherStep)) = 200 + k;
    }
    // Tile counters and scratch registers. Occupancies stay far below 1 << 16, so `x >> 16` is 0 but makes each
    // read's address depend on the last read's value.
    reset_counter(kTcOwn);
    uint64_t x = 0;
    r[tb::kTcReadChain] =
        timed(N, [&](uint32_t) { x = overlay::fast_llk_intf_get_occupancy(kTcIf, kTcOwn + (x >> 16)); });
    r[tb::kTcPost] = timed(N, [&](uint32_t) { overlay::fast_llk_intf_inc_posted(kTcIf, kTcOwn, 1); });
    r[tb::kTcPostRead] = timed(N, [&](uint32_t) {
        overlay::fast_llk_intf_inc_posted(kTcIf, kTcOwn, 1);
        x = overlay::fast_llk_intf_get_occupancy(kTcIf, kTcOwn);
    });
    r[tb::kTcMmioReadChain] =
        timed(N, [&](uint32_t) { x = overlay::llk_intf_get_occupancy(kTcIf, kTcOwn + (x >> 16)); });
    r[tb::kTcMmioPost] = timed(N, [&](uint32_t) { overlay::llk_intf_inc_posted(kTcIf, kTcOwn, 1); });
    sink = static_cast<uint32_t>(x);
#ifndef TENSOR_PREFETCHER_BENCH_NO_SCRATCH
    *reg(kScratchPing) = 0;
    *reg(kScratchPong) = 0;
    uint32_t s = 0;
    r[tb::kScratchReadChain] = timed(N, [&](uint32_t) { s = *reg(kScratchPing + s); });
    r[tb::kScratchStore] = timed(N, [&](uint32_t) { *reg(kScratchPing) = 0; });
#endif
    reset_counter(kTcOwn);
    reset_counter(kTcPing);
    reset_counter(kTcPong);
    *uncached(flag(kPusherStep)) = 300;
    wait_uncached(flag(kReaderStep), 300);
    {
        bool ok = true;
        const uint64_t t0 = cycles();
        for (uint32_t k = 1; k <= N && ok; ++k) {
            overlay::fast_llk_intf_inc_posted(kTcIf, kTcPing, 1);
            ok = wait_counter(kTcPong);
            overlay::fast_llk_intf_inc_acked(kTcIf, kTcPong, 1);
        }
        r[tb::kPingPongTc] = static_cast<uint32_t>(cycles() - t0);
        r[tb::kPingPongTcOk] = ok ? 1 : 0;
    }
    *uncached(flag(kPusherStep)) = 301;
    wait_uncached(flag(kReaderStep), 301);
#ifndef TENSOR_PREFETCHER_BENCH_NO_SCRATCH
    {
        bool ok = true;
        const uint64_t t0 = cycles();
        for (uint32_t k = 1; k <= N && ok; ++k) {
            *reg(kScratchPing) = k;
            ok = wait_reg(kScratchPong, k);
        }
        r[tb::kPingPongScratch] = static_cast<uint32_t>(cycles() - t0);
        r[tb::kPingPongScratchOk] = ok ? 1 : 0;
    }
#endif
    *uncached(flag(kPusherStep)) = 302;
    wait_uncached(flag(kReaderStep), 302);
    reset_counter(kTcPing);
    reset_counter(kTcPong);
#ifndef TENSOR_PREFETCHER_BENCH_NO_SCRATCH
    *reg(kScratchPing) = 0;
    *reg(kScratchPong) = 0;
#endif
    r[tb::kPusherMagic] = tb::kMicroMagic;
    publish_micro(tb::kPusherMicroOffset, r, tb::kNumPusherMicro);
    // Leave nothing of the bench in this core's caches for the kernel proper.
    flush_l1_dcache(0);
}

// The reader's half: how a NoC write and a NoC read meet this core's caches, then the other side of the pusher's
// ping-pong and coherence rounds.
inline void run_reader_micro() {
    uint32_t r[tb::kNumReaderMicro] = {};
    volatile uint32_t sink = 0;
    r[tb::kReaderIters] = N;
    // Let the pusher time its own ops undisturbed first.
    wait_uncached(flag(kPusherStep), 1);

    const uint32_t trid = kTrids[0];
    Noc noc;
    const NocOptVals opts{.trid = trid};
    constexpr uint32_t kOld = 0xA0A0A0A0;
    constexpr uint32_t kNew = 0xB1B1B1B1;
    // Line 32 holds the NoC writes' source value.
    *uncached(line(32)) = kNew;
    *uncached(line(32) + 4) = kNew;
    // For each check: TL1 holds kOld, this core caches it, then the NoC writes kNew over it.
    auto cache_then_noc_write = [&](uint32_t l) {
        *uncached(line(l)) = kOld;
        sink = *cached(line(l));
        loopback_write(noc, line(32), line(l), 4, trid);
        noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    };
    cache_then_noc_write(33);
    r[tb::kNocWriteCachedStale] = *cached(line(33)) == kOld ? 1 : 0;
    cache_then_noc_write(34);
    invalidate_l1_dcache(line(34));
    r[tb::kNocWriteAfterL1InvNew] = *cached(line(34)) == kNew ? 1 : 0;
    cache_then_noc_write(35);
    invalidate_l2_cache_line(line(35));
    r[tb::kNocWriteAfterL2InvNew] = *cached(line(35)) == kNew ? 1 : 0;
    cache_then_noc_write(36);
    invalidate_l2_cache_line(line(36));
    invalidate_l1_dcache(line(36));
    r[tb::kNocWriteAfterBothInvNew] = *cached(line(36)) == kNew ? 1 : 0;
    cache_then_noc_write(41);
    flush_l1_dcache(line(41));
    flush_l2_cache_line(line(41));
    r[tb::kNocWriteAfterFlushNew] = *cached(line(41)) == kNew ? 1 : 0;
    // Polling a cached word that the NoC writes: does the poll ever see it without an invalidate?
    {
        *uncached(line(37)) = kOld;
        sink = *cached(line(37));
        loopback_write(noc, line(32), line(37), 4, trid);
        uint32_t polls = 0;
        while (*cached(line(37)) != kNew && ++polls < kMaxPolls) {
        }
        r[tb::kCachedPollSeesNocWrite] = polls < kMaxPolls ? 1 : 0;
        noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    }

    // NoC reads of a line dirty in this core's cache, into an uncached-read destination.
    noc_async_read_set_trid(trid);
    auto noc_read_word = [&](uint32_t l) {
        *uncached(line(39)) = 0;
        noc_async_read(get_noc_addr(line(l)), line(39), 64);
        noc_async_read_barrier_with_trid(trid);
        return *uncached(line(39));
    };
    *uncached(line(38)) = kOld;
    sink = *cached(line(38));
    *cached(line(38)) = kNew;
    r[tb::kNocReadOfDirtyNew] = noc_read_word(38) == kNew ? 1 : 0;
    flush_l1_dcache(line(38));
    r[tb::kNocReadAfterL1FlushNew] = noc_read_word(38) == kNew ? 1 : 0;
    flush_l2_cache_line(line(38));
    r[tb::kNocReadAfterL2FlushNew] = noc_read_word(38) == kNew ? 1 : 0;
    noc_async_read_set_trid(0);

    // A line with one word this core stores through its cache and another the NoC writes.
    *uncached(line(40)) = kOld;
    *uncached(line(40) + 4) = kOld;
    sink = *cached(line(40));
    *cached(line(40)) = kNew;
    loopback_write(noc, line(32) + 4, line(40) + 4, 4, trid);
    noc.async_write_barrier<NocOptions::TXN_ID>(opts);
    flush_l1_dcache(line(40));
    flush_l2_cache_line(line(40));
    r[tb::kSharedLineNocWordLost] = *uncached(line(40) + 4) == kOld ? 1 : 0;

    // The pusher's ping-pong rounds.
    *uncached(flag(kReaderStep)) = 1;
    wait_uncached(flag(kPusherStep), 1);
    for (uint32_t k = 1; k <= N; ++k) {
        uint32_t polls = 0;
        while (*cached(line(kPingLine)) != k && ++polls < kMaxPolls) {
        }
        if (polls == kMaxPolls) {
            break;
        }
        *cached(line(kPongLine)) = k;
    }
    wait_uncached(flag(kPusherStep), 2);
    *uncached(flag(kReaderStep)) = 2;
    for (uint32_t k = 1; k <= N; ++k) {
        if (!wait_uncached(line(kUncachedPingLine), k)) {
            break;
        }
        *uncached(line(kUncachedPongLine)) = k;
    }
    // Coherence-miss loads.
    for (uint32_t k = 1; k <= N; ++k) {
        wait_uncached(flag(kPusherStep), 100 + k);
        uint64_t t0 = cycles();
        const uint32_t v = *cached(line(kPeerLine));
        wait_for_value(v);
        uint64_t t1 = cycles();
        r[tb::kCoherentLoad] += static_cast<uint32_t>(t1 - t0);
        r[tb::kCoherentLoadStale] += v != 1000 + k ? 1 : 0;
        t0 = cycles();
        const uint32_t u = *uncached(line(kPeerLine2));
        wait_for_value(u);
        t1 = cycles();
        r[tb::kUncachedLoadOfPeer] += static_cast<uint32_t>(t1 - t0);
        r[tb::kUncachedLoadOfPeerStale] += u != 2000 + k ? 1 : 0;
        *uncached(flag(kReaderStep)) = 100 + k;
    }
    // This core caches kPeerLine3, then the pusher stores to it uncached.
    for (uint32_t k = 1; k <= N; ++k) {
        sink = *cached(line(kPeerLine3));
        *uncached(flag(kReaderStep)) = 200 + k;
        wait_uncached(flag(kPusherStep), 200 + k);
        r[tb::kCachedLoadAfterPeerUncachedStoreStale] += *cached(line(kPeerLine3)) != 3000 + k ? 1 : 0;
    }
    // The pusher's tile-counter and scratch-register ping-pongs.
    wait_uncached(flag(kPusherStep), 300);
    *uncached(flag(kReaderStep)) = 300;
    for (uint32_t k = 1; k <= N; ++k) {
        if (!wait_counter(kTcPing)) {
            break;
        }
        overlay::fast_llk_intf_inc_acked(kTcIf, kTcPing, 1);
        overlay::fast_llk_intf_inc_posted(kTcIf, kTcPong, 1);
    }
    wait_uncached(flag(kPusherStep), 301);
    *uncached(flag(kReaderStep)) = 301;
#ifndef TENSOR_PREFETCHER_BENCH_NO_SCRATCH
    for (uint32_t k = 1; k <= N; ++k) {
        if (!wait_reg(kScratchPing, k)) {
            break;
        }
        *reg(kScratchPong) = k;
    }
#endif
    wait_uncached(flag(kPusherStep), 302);
    *uncached(flag(kReaderStep)) = 302;
    r[tb::kReaderMagic] = tb::kMicroMagic;
    publish_micro(tb::kReaderMicroOffset, r, tb::kNumReaderMicro);
    // The checks left stale lines in this core's caches on purpose; drop them before the kernel proper.
    flush_l1_dcache(0);
    for (uint32_t l = 32; l < 96; ++l) {
        invalidate_l2_cache_line(line(l));
    }
}

#endif  // TENSOR_PREFETCHER_BENCH_MICRO && TENSOR_PREFETCHER_BENCH_AREA && ARCH_QUASAR

}  // namespace tensor_prefetcher::bench
