// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RISC-V AMOs (Zaamo) on cached words of the hart's own TL1. Flags and the status line go through
// the uncached alias, except kModeOrdering's flag and ack words, which are cached AMO targets. No iDMA or ITN write
// targets this TL1 while they are stored: a hart's uncached store or AMO into TL1 can be corrupted when an iDMA or ITN
// write to the same TL1 arrives at the same time. Sub-word AMOs and amocas are not in the toolchain (no Zabha, no
// Zacas). LR/SC is also absent from the target since sfpi 8.5.0, so no mode issues it.

#include "cce_amo_ops_abi.h"
#include "cce_test_common.h"
#include "risc_common.h"

#if !defined(__riscv_zaamo)
#error "cce_amo_ops needs Zaamo"
#endif

namespace abi = cce_amo_ops_abi;
using cce_test::arg_u64;
using cce_test::cached_tl1_words;
using cce_test::own_tl1_words;
using cce_test::peer_tl1_word;
using cce_test::poll_bounded;
using cce_test::WaitDeadline;

static inline __attribute__((always_inline)) uint32_t amoadd_w(volatile uint32_t* word, uint32_t value) {
    uint32_t previous;
    asm volatile("amoadd.w %0, %2, (%1)" : "=r"(previous) : "r"(word), "r"(value) : "memory");
    return previous;
}

static void release_swap_w(uintptr_t address, uint32_t value) {
    asm volatile("amoswap.w.rl zero, %1, (%0)" ::"r"(address), "r"(value) : "memory");
}

static uint32_t flag_line(uint32_t flag_offset, uint32_t index) { return flag_offset + index * abi::kLineBytes; }

// Waits until the first `count` flag lines from `first_index` all read 1; `seen` counts those that did.
static bool wait_for_flags(
    uint32_t flag_offset, uint32_t first_index, uint32_t count, uint64_t budget_cycles, uint32_t& seen) {
    uint32_t wait_cycles = 0;
    return poll_bounded(
        [flag_offset, first_index, count, &seen] {
            seen = 0;
            for (uint32_t index = first_index; index < first_index + count; ++index) {
                seen += *own_tl1_words(flag_line(flag_offset, index)) == 1 ? 1 : 0;
            }
            return seen == count;
        },
        budget_cycles,
        wait_cycles);
}

static uint64_t low_bits(bool doubleword, uint64_t value) { return doubleword ? value : value & 0xFFFFFFFFull; }

#define AMO_CASE(op, mnemonic)                                                                           \
    case abi::op:                                                                                        \
        asm volatile(mnemonic " %0, %2, (%1)" : "=r"(previous) : "r"(address), "r"(operand) : "memory"); \
        break;

// One AMO of kOpAmo*; returns the old value (.w: its low 32 bits).
static uint64_t amo(uint32_t op, uintptr_t address, uint64_t operand) {
    uint64_t previous = 0;
    switch (op) {
        AMO_CASE(kOpAmoSwapW, "amoswap.w")
        AMO_CASE(kOpAmoAddW, "amoadd.w")
        AMO_CASE(kOpAmoXorW, "amoxor.w")
        AMO_CASE(kOpAmoAndW, "amoand.w")
        AMO_CASE(kOpAmoOrW, "amoor.w")
        AMO_CASE(kOpAmoMinW, "amomin.w")
        AMO_CASE(kOpAmoMaxW, "amomax.w")
        AMO_CASE(kOpAmoMinuW, "amominu.w")
        AMO_CASE(kOpAmoMaxuW, "amomaxu.w")
        AMO_CASE(kOpAmoSwapD, "amoswap.d")
        AMO_CASE(kOpAmoAddD, "amoadd.d")
        AMO_CASE(kOpAmoXorD, "amoxor.d")
        AMO_CASE(kOpAmoAndD, "amoand.d")
        AMO_CASE(kOpAmoOrD, "amoor.d")
        AMO_CASE(kOpAmoMinD, "amomin.d")
        AMO_CASE(kOpAmoMaxD, "amomax.d")
        AMO_CASE(kOpAmoMinuD, "amominu.d")
        AMO_CASE(kOpAmoMaxuD, "amomaxu.d")
        AMO_CASE(kOpAmoAddWAq, "amoadd.w.aq")
        AMO_CASE(kOpAmoAddWRl, "amoadd.w.rl")
        AMO_CASE(kOpAmoAddWAqRl, "amoadd.w.aqrl")
        AMO_CASE(kOpAmoAddDAqRl, "amoadd.d.aqrl")
        default: break;
    }
    return low_bits(abi::is_doubleword_op(op), previous);
}

#undef AMO_CASE

static bool is_amo_op(uint32_t op) { return op <= abi::kOpAmoMaxuD || (op >= abi::kOpAmoAddWAq && op < abi::kNumOps); }

struct LockStats {
    uint32_t acquire_spins = 0;
    uint32_t max_acquire_spins = 0;
    uint32_t lock_breaches = 0;

    void record_spins(uint32_t spins) {
        acquire_spins += spins;
        if (spins > max_acquire_spins) {
            max_acquire_spins = spins;
        }
    }
};

static void release_lock(volatile uint32_t* lock, bool swap_release) {
    if (swap_release) {
        release_swap_w(reinterpret_cast<uintptr_t>(lock), 0);
    } else {
        __atomic_store_n(lock, 0u, __ATOMIC_RELEASE);
    }
}

// A single atomic add would hide a broken lock. Keep the read and write separate.
template <typename T>
static bool lock_add(
    volatile T* word,
    volatile uint32_t* lock,
    bool amo_only,
    uint64_t value,
    const WaitDeadline& deadline,
    uint64_t& previous,
    LockStats& stats) {
    uint32_t spins = 0;
    while (!deadline.expired()) {
        if (__atomic_exchange_n(lock, 1u, __ATOMIC_ACQUIRE) == 0) {
            const T read = amo_only ? __atomic_fetch_add(word, 0, __ATOMIC_RELAXED) : *word;
            const T displaced = __atomic_exchange_n(word, static_cast<T>(read + value), __ATOMIC_RELAXED);
            release_lock(lock, amo_only);
            previous = read;
            stats.lock_breaches += displaced != read;
            stats.record_spins(spins);
            return true;
        }
        ++spins;
    }
    stats.record_spins(spins);
    return false;
}

static bool increment(
    uint32_t op,
    uintptr_t address,
    volatile uint32_t* lock,
    uint64_t value,
    const WaitDeadline& deadline,
    uint64_t& previous,
    LockStats& stats) {
    if (op == abi::kOpAmoAddW || op == abi::kOpAmoAddD) {
        previous = amo(op, address, value);
        return true;
    }
    const bool amo_only = op == abi::kOpLockAmoAddW || op == abi::kOpLockAmoAddD;
    if (abi::is_doubleword_op(op)) {
        return lock_add(cached_tl1_words<uint64_t>(address), lock, amo_only, value, deadline, previous, stats);
    }
    return lock_add(cached_tl1_words(address), lock, amo_only, value, deadline, previous, stats);
}

static bool flags_reach(uint32_t flag_offset, uint32_t first_index, uint32_t count, uint32_t value, uint32_t& seen) {
    seen = 0;
    for (uint32_t index = first_index; index < first_index + count; ++index) {
        seen += *own_tl1_words(flag_line(flag_offset, index)) >= value ? 1 : 0;
    }
    return seen == count;
}

static bool wait_until(
    uint32_t flag_offset,
    uint32_t first_index,
    uint32_t count,
    uint32_t value,
    const WaitDeadline& deadline,
    uint32_t& seen) {
    return cce_test::wait_until(deadline, [flag_offset, first_index, count, value, &seen] {
        return flags_reach(flag_offset, first_index, count, value, seen);
    });
}

// Generation `generation` of the ready-flag barrier; returns whether every participant reached it.
static bool barrier(
    uint32_t flag_offset,
    uint32_t participant,
    uint32_t num_participants,
    uint32_t generation,
    const WaitDeadline& deadline,
    uint32_t& seen) {
    *own_tl1_words(flag_line(flag_offset, participant)) = generation;
    return wait_until(flag_offset, 0, num_participants, generation, deadline, seen);
}

static void discard_line(uint32_t line) {
    invalidate_l2_cache_line(line);
    invalidate_l1_dcache(line);
}

static void flush_line(uint32_t line) {
    flush_l1_dcache(line);
    flush_l2_cache_line(line);
}

static void read_line_cached(uint32_t line) {
    for (uint32_t word = 0; word < abi::kLineBytes / sizeof(uint32_t); ++word) {
        (void)cached_tl1_words(line)[word];
    }
}

struct Args {
    uint32_t mode = 0;
    uint32_t status_offset = 0;
    uint64_t budget_cycles = 0;
    uint32_t target_offset = 0;
    uint32_t count = 0;
    uint32_t value = 0;
    uint32_t flag_offset = 0;
    uint32_t num_participants = 0;
    uint32_t participant = 0;
    uint32_t result_offset = 0;
    uint32_t table_offset = 0;
    uint32_t num_points = 0;
    uint32_t operation = 0;
    uint32_t stride_bytes = 0;
    uint32_t leg = 0;
    uint32_t seed = 0;
    uint32_t peer_cce = 0;
};

struct Status {
    uint32_t code = abi::kCodeDone;
    uint32_t words[abi::kStatusWords] = {};

    void fail(uint32_t failure) {
        if (code == abi::kCodeDone) {
            code = failure;
        }
    }
};

static bool aligned(uint32_t offset) { return offset % abi::kLineBytes == 0; }

// [offset, offset + num_bytes) is a nonempty, 64 B aligned region of the test area.
static bool region_valid(uint32_t offset, uint64_t num_bytes) {
    return offset != 0 && aligned(offset) && offset >= cce_test::kTestAreaBegin && num_bytes != 0 &&
           static_cast<uint64_t>(offset) + num_bytes <= cce_test::kTestAreaEnd;
}

static uint64_t lines(uint64_t num_lines) { return num_lines * abi::kLineBytes; }

static bool flags_valid(const Args& args) { return region_valid(args.flag_offset, lines(2 * abi::kMaxParticipants)); }

static bool participants_valid(const Args& args) {
    return args.num_participants != 0 && args.num_participants <= abi::kMaxParticipants &&
           args.participant < args.num_participants && flags_valid(args);
}

static bool args_valid(const Args& args) {
    if (args.mode >= abi::kNumModes || args.budget_cycles == 0) {
        return false;
    }
    const bool count_valid = args.count != 0 && args.count <= abi::kMaxCount;
    const uint64_t num_points = args.num_points;
    const uint64_t num_participants = args.num_participants;
    switch (args.mode) {
        case abi::kModeTwoHartIncrement:
            return count_valid && participants_valid(args) && region_valid(args.target_offset, lines(3));
        case abi::kModeAcquireRound:
            return count_valid && args.count <= abi::kAcquireRounds && args.leg <= abi::kLegSwapRelease &&
                   participants_valid(args) && region_valid(args.target_offset, lines(1));
        case abi::kModeOpMatrix:
            return args.num_participants == 1 && args.participant == 0 && args.num_points != 0 &&
                   args.num_points <= abi::kMaxOpEntries && region_valid(args.target_offset, lines(num_points)) &&
                   region_valid(args.table_offset, num_points * abi::kOpEntryWords * sizeof(uint32_t));
        case abi::kModeSweep:
            return participants_valid(args) && args.num_points != 0 && args.num_points <= abi::kMaxSweepPoints &&
                   abi::is_increment_op(args.operation) &&
                   (!abi::is_lock_op(args.operation) || args.stride_bytes == 0) &&
                   args.stride_bytes % (abi::is_doubleword_op(args.operation) ? 8 : 4) == 0 &&
                   static_cast<uint64_t>(args.stride_bytes) * num_participants <= abi::kSweepPointBytes &&
                   region_valid(args.target_offset, num_points * abi::kSweepPointBytes) &&
                   region_valid(args.table_offset, num_points * abi::kSweepEntryWords * sizeof(uint32_t)) &&
                   region_valid(args.result_offset, num_participants * num_points * abi::kSweepResultBytes);
        case abi::kModeLineState:
            return args.leg <= abi::kLegInvalidateAfterWrite && region_valid(args.target_offset, lines(2));
        case abi::kModeOrdering:
            return count_valid && participants_valid(args) && args.num_participants == 2 &&
                   args.leg <= abi::kLegReleaseOnly && region_valid(args.target_offset, lines(3));
        case abi::kModeNeighbourWrite:
            return count_valid && participants_valid(args) && region_valid(args.target_offset, lines(1));
        case abi::kModeStorm:
        case abi::kModeSoak:
            return count_valid && participants_valid(args) && args.leg <= abi::kLegDisjoint &&
                   region_valid(
                       args.target_offset,
                       (args.leg == abi::kLegDisjoint ? num_participants : 1) * abi::kStormSetBytes) &&
                   region_valid(args.result_offset, lines(num_participants));
        case abi::kModeItnWriter:
        case abi::kModeItnReceiver: return flags_valid(args) && region_valid(args.target_offset, lines(1));
        default: return false;
    }
}

static void run_two_hart_increment(const Args& args, Status& status) {
    volatile uint32_t* amo_word = cached_tl1_words(args.target_offset);
    volatile uint32_t* lock_add_word = cached_tl1_words(args.target_offset + abi::kLineBytes);
    volatile uint32_t* lock = cached_tl1_words(args.target_offset + 2 * abi::kLineBytes);
    // The host wrote the initial words to TL1; drop any copy an earlier launch left cached.
    cce_test::invalidate_l1_lines(args.target_offset, 3 * abi::kLineBytes);
    if (args.participant == 0) {
        invalidate_l2_cache_range(args.target_offset, 3 * abi::kLineBytes);
    }
    *own_tl1_words(flag_line(args.flag_offset, args.participant)) = 1;
    if (!wait_for_flags(
            args.flag_offset, 0, args.num_participants, args.budget_cycles, status.words[abi::kStatusPeersSeen])) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    // Started after the ready wait, so launch skew cannot use up the lock budget.
    const WaitDeadline deadline(args.budget_cycles);
    const uint64_t start = get_timestamp();
    for (uint32_t iteration = 0; iteration < args.count; ++iteration) {
        status.words[abi::kStatusAmoReturnSum] += amoadd_w(amo_word, args.value);
    }
    LockStats stats;
    for (uint32_t iteration = 0; iteration < args.count; ++iteration) {
        uint64_t previous = 0;
        if (!lock_add(lock_add_word, lock, true, args.value, deadline, previous, stats)) {
            status.fail(abi::kCodeBudgetExpired);
            break;
        }
        status.words[abi::kStatusLockReturnSum] += static_cast<uint32_t>(previous);
    }
    status.words[abi::kStatusAcquireSpins] = stats.acquire_spins;
    status.words[abi::kStatusMaxAcquireSpins] = stats.max_acquire_spins;
    status.words[abi::kStatusMismatches] = stats.lock_breaches;
    status.words[abi::kStatusCycles] = static_cast<uint32_t>(get_timestamp() - start);
    flush_l1_dcache(0);
    asm volatile("fence rw, w" ::: "memory");
    *own_tl1_words(flag_line(args.flag_offset, abi::kMaxParticipants + args.participant)) = 1;
    if (args.participant == 0) {
        if (!wait_for_flags(
                args.flag_offset,
                abi::kMaxParticipants,
                args.num_participants,
                args.budget_cycles,
                status.words[abi::kStatusPeersSeen])) {
            status.fail(abi::kCodePeerTimeout);
        }
        asm volatile("fence r, rw" ::: "memory");
        status.words[abi::kStatusAmoFinal] = amoadd_w(amo_word, 0);
        status.words[abi::kStatusLockFinal] = amoadd_w(lock_add_word, 0);
        flush_l1_dcache(0);
        flush_l2_cache_range(args.target_offset, 3 * abi::kLineBytes);
    }
}

static void run_op_matrix(const Args& args, const WaitDeadline& deadline, Status& status) {
    const uint32_t num_bytes = args.num_points * abi::kLineBytes;
    cce_test::invalidate_l1_lines(args.target_offset, num_bytes);
    invalidate_l2_cache_range(args.target_offset, num_bytes);
    const uint64_t start = get_timestamp();
    for (uint32_t entry = 0; entry < args.num_points; ++entry) {
        if (deadline.expired()) {
            status.fail(abi::kCodeBudgetExpired);
            break;
        }
        volatile uint32_t* words = own_tl1_words(args.table_offset + entry * abi::kOpEntryWords * sizeof(uint32_t));
        const uint32_t op = words[abi::kOpEntryOperation];
        const uint64_t operand =
            (static_cast<uint64_t>(words[abi::kOpEntryOperandHi]) << 32) | words[abi::kOpEntryOperandLo];
        const uintptr_t address = args.target_offset + entry * abi::kLineBytes;
        uint64_t previous = 0;
        LockStats stats;
        if (is_amo_op(op)) {
            previous = amo(op, address, operand);
        } else if (abi::is_lock_op(op)) {
            volatile uint32_t* lock = cached_tl1_words(address + abi::kOpLockOffset);
            if (!increment(op, address, lock, operand, deadline, previous, stats)) {
                status.fail(abi::kCodeBudgetExpired);
            }
        } else {
            status.fail(abi::kCodeBadArgs);
            continue;
        }
        words[abi::kOpEntryReturnedLo] = static_cast<uint32_t>(previous);
        words[abi::kOpEntryReturnedHi] = static_cast<uint32_t>(previous >> 32);
        words[abi::kOpEntryLockBreaches] = stats.lock_breaches;
    }
    status.words[abi::kStatusCycles] = static_cast<uint32_t>(get_timestamp() - start);
    flush_l1_dcache(0);
    flush_l2_cache_range(args.target_offset, num_bytes);
}

// Sets this participant's done flag, then participant 0 waits for every done flag and flushes `num_bytes` from L2.
static void finish_participants(const Args& args, uint32_t num_bytes, const WaitDeadline& deadline, Status& status) {
    flush_l1_dcache(0);
    *own_tl1_words(flag_line(args.flag_offset, abi::kMaxParticipants + args.participant)) = 1;
    if (args.participant == 0) {
        if (!wait_until(
                args.flag_offset,
                abi::kMaxParticipants,
                args.num_participants,
                1,
                deadline,
                status.words[abi::kStatusPeersSeen])) {
            status.fail(abi::kCodePeerTimeout);
        }
        asm volatile("fence r, rw" ::: "memory");
        flush_l2_cache_range(args.target_offset, num_bytes);
    }
}

// Drops every copy of `num_bytes` from the target before the first barrier, so each participant reads the host's
// initial values.
static void discard_participant_range(const Args& args, uint32_t num_bytes) {
    cce_test::invalidate_l1_lines(args.target_offset, num_bytes);
    if (args.participant == 0) {
        invalidate_l2_cache_range(args.target_offset, num_bytes);
    }
}

static void run_acquire_round(const Args& args, const WaitDeadline& deadline, Status& status) {
    discard_participant_range(args, abi::kLineBytes);
    volatile uint32_t* lock = cached_tl1_words(args.target_offset);
    uint32_t generation = 0;
    const auto synchronize = [&] {
        return barrier(
            args.flag_offset,
            args.participant,
            args.num_participants,
            ++generation,
            deadline,
            status.words[abi::kStatusPeersSeen]);
    };
    uint64_t wins = 0;
    const uint64_t start = get_timestamp();
    if (!synchronize()) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    for (uint32_t round = 0; round < args.count; ++round) {
        asm volatile("fence r, rw" ::: "memory");
        const uint32_t previous = __atomic_exchange_n(lock, 1u, __ATOMIC_ACQUIRE);
        status.words[abi::kStatusMismatches] += previous > 1;
        if (previous == 0) {
            wins |= 1ull << round;
        }
        // A late exchange after the release would look like a double grant.
        asm volatile("fence rw, w" ::: "memory");
        const bool all_tried = synchronize();
        if (previous == 0) {
            release_lock(lock, args.leg == abi::kLegSwapRelease);
            asm volatile("fence rw, w" ::: "memory");
        }
        if (!all_tried || !synchronize()) {
            status.fail(abi::kCodePeerTimeout);
            break;
        }
    }
    status.words[abi::kStatusCycles] = static_cast<uint32_t>(get_timestamp() - start);
    status.words[abi::kStatusReturnedLo] = static_cast<uint32_t>(wins);
    status.words[abi::kStatusReturnedHi] = static_cast<uint32_t>(wins >> 32);
    if (args.participant == 0) {
        asm volatile("fence r, rw" ::: "memory");
        status.words[abi::kStatusLockFinal] = amoadd_w(lock, 0);
    }
    // The next launch may reuse this line with fewer harts, which then cannot discard a copy left here.
    finish_participants(args, abi::kLineBytes, deadline, status);
}

static void run_sweep(const Args& args, const WaitDeadline& deadline, Status& status) {
    const uint32_t num_bytes = args.num_points * abi::kSweepPointBytes;
    discard_participant_range(args, num_bytes);
    bool expired = false;
    for (uint32_t point = 0; point < args.num_points && !expired; ++point) {
        volatile uint32_t* entry = own_tl1_words(args.table_offset + point * abi::kSweepEntryWords * sizeof(uint32_t));
        const uint32_t value = entry[abi::kSweepEntryValue];
        const uint32_t count = entry[abi::kSweepEntryCount];
        if (!barrier(
                args.flag_offset,
                args.participant,
                args.num_participants,
                point + 1,
                deadline,
                status.words[abi::kStatusPeersSeen])) {
            status.fail(abi::kCodePeerTimeout);
            return;
        }
        const uintptr_t base = args.target_offset + point * abi::kSweepPointBytes;
        const uintptr_t address = base + args.participant * args.stride_bytes;
        volatile uint32_t* lock = cached_tl1_words(base + abi::kLineBytes);
        uint64_t return_sum = 0;
        LockStats stats;
        uint32_t interleaved = 0;
        uint64_t last = 0;
        const bool doubleword = abi::is_doubleword_op(args.operation);
        const uint64_t start = get_timestamp();
        for (uint32_t iteration = 0; iteration < count && iteration < abi::kMaxCount; ++iteration) {
            if (deadline.expired()) {
                expired = true;
                status.fail(abi::kCodeBudgetExpired);
                break;
            }
            uint64_t previous = 0;
            if (!increment(args.operation, address, lock, value, deadline, previous, stats)) {
                expired = true;
                status.fail(abi::kCodeBudgetExpired);
                break;
            }
            interleaved += iteration != 0 && previous != low_bits(doubleword, last + value) ? 1 : 0;
            last = previous;
            return_sum += previous;
        }
        const uint32_t cycles = static_cast<uint32_t>(get_timestamp() - start);
        volatile uint32_t* result =
            own_tl1_words(args.result_offset + (args.participant * args.num_points + point) * abi::kSweepResultBytes);
        result[abi::kSweepResultReturnSumLo] = static_cast<uint32_t>(return_sum);
        result[abi::kSweepResultReturnSumHi] = static_cast<uint32_t>(return_sum >> 32);
        result[abi::kSweepResultAcquireSpins] = stats.acquire_spins;
        result[abi::kSweepResultMaxAcquireSpins] = stats.max_acquire_spins;
        result[abi::kSweepResultCycles] = cycles;
        result[abi::kSweepResultInterleaved] = interleaved;
        result[abi::kSweepResultLockBreaches] = stats.lock_breaches;
    }
    finish_participants(args, num_bytes, deadline, status);
}

static void run_line_state(const Args& args, Status& status) {
    const uint32_t line = args.target_offset;
    const uint32_t control_line = line + abi::kLineBytes;
    volatile uint32_t* words = cached_tl1_words(line);
    switch (args.leg) {
        case abi::kLegClean:
            discard_line(line);
            read_line_cached(line);
            break;
        case abi::kLegDirty:
        case abi::kLegFlushBeforeAtomic:
            discard_line(line);
            for (uint32_t word = 1; word < abi::kLineBytes / sizeof(uint32_t); ++word) {
                words[word] = args.seed + word;
            }
            if (args.leg == abi::kLegFlushBeforeAtomic) {
                flush_line(line);
            }
            break;
        case abi::kLegWarm:
            discard_line(line);
            discard_line(control_line);
            read_line_cached(line);
            read_line_cached(control_line);
            status.words[abi::kStatusObservedFirst] = words[0];
            status.words[abi::kStatusObservedSecond] = *cached_tl1_words(control_line);
            return;
        default: break;
    }
    status.words[abi::kStatusObservedFirst] = *own_tl1_words(line);
    if (args.leg == abi::kLegAfterWrite || args.leg == abi::kLegInvalidateAfterWrite) {
        status.words[abi::kStatusObservedSecond] = *cached_tl1_words(control_line);
    }
    if (args.leg == abi::kLegInvalidateAfterWrite) {
        discard_line(line);
    }
    status.words[abi::kStatusReturnedLo] = amoadd_w(words, args.value);
    flush_line(line);
}

static uint32_t ordering_word(uint32_t seed, uint32_t round, uint32_t word) {
    return (seed & 0xFFFF0000u) | (round << 4) | word;
}

static uint32_t acquire_read_w(uintptr_t address) {
    uint32_t value;
    asm volatile("amoadd.w.aq %0, zero, (%1)" : "=r"(value) : "r"(address) : "memory");
    return value;
}

static bool wait_acquire(uintptr_t address, uint32_t value, const WaitDeadline& deadline) {
    return cce_test::wait_until(deadline, [address, value] { return acquire_read_w(address) == value; });
}

static void run_ordering(const Args& args, const WaitDeadline& deadline, Status& status) {
    const uint32_t data_line = args.target_offset;
    const uintptr_t flag_word = args.target_offset + abi::kLineBytes;
    const uintptr_t ack_word = args.target_offset + 2 * abi::kLineBytes;
    discard_participant_range(args, 3 * abi::kLineBytes);
    if (!barrier(
            args.flag_offset,
            args.participant,
            args.num_participants,
            1,
            deadline,
            status.words[abi::kStatusPeersSeen])) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    volatile uint32_t* data = cached_tl1_words(data_line);
    const uint32_t words_per_line = abi::kLineBytes / sizeof(uint32_t);
    const uint64_t start = get_timestamp();
    for (uint32_t round = 0; round < args.count; ++round) {
        if (args.participant == 0) {
            for (uint32_t word = 0; word < words_per_line; ++word) {
                data[word] = ordering_word(args.seed, round, word);
            }
            if (args.leg == abi::kLegFlushRelease) {
                flush_l1_dcache(data_line);
            }
            release_swap_w(flag_word, round + 1);
            if (!wait_acquire(ack_word, round + 1, deadline)) {
                status.fail(abi::kCodePeerTimeout);
                break;
            }
        } else {
            if (!wait_acquire(flag_word, round + 1, deadline)) {
                status.fail(abi::kCodePeerTimeout);
                break;
            }
            invalidate_l1_dcache(data_line);
            bool round_mismatched = false;
            for (uint32_t word = 0; word < words_per_line; ++word) {
                const uint32_t observed = data[word];
                const uint32_t expected = ordering_word(args.seed, round, word);
                if (observed != expected && !round_mismatched) {
                    round_mismatched = true;
                    if (status.words[abi::kStatusMismatches] == 0) {
                        status.words[abi::kStatusFirstMismatch] = round;
                        status.words[abi::kStatusObservedFirst] = observed;
                        status.words[abi::kStatusObservedSecond] = expected;
                    }
                    status.words[abi::kStatusMismatches]++;
                }
            }
            release_swap_w(ack_word, round + 1);
        }
    }
    status.words[abi::kStatusCycles] = static_cast<uint32_t>(get_timestamp() - start);
}

static void run_neighbour_write(const Args& args, const WaitDeadline& deadline, Status& status) {
    discard_participant_range(args, abi::kLineBytes);
    if (!barrier(
            args.flag_offset,
            args.participant,
            args.num_participants,
            1,
            deadline,
            status.words[abi::kStatusPeersSeen])) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    volatile uint32_t* words = cached_tl1_words(args.target_offset);
    const uint64_t start = get_timestamp();
    for (uint32_t iteration = 0; iteration < args.count; ++iteration) {
        if (deadline.expired()) {
            status.fail(abi::kCodeBudgetExpired);
            break;
        }
        if (args.participant == 0) {
            status.words[abi::kStatusAmoReturnSum] += amoadd_w(words, args.value);
        } else {
            words[args.participant] = abi::neighbour_word(args.seed, args.participant, iteration);
        }
    }
    status.words[abi::kStatusCycles] = static_cast<uint32_t>(get_timestamp() - start);
    if (args.participant == 0) {
        status.words[abi::kStatusAmoFinal] = amoadd_w(words, 0);
    }
    finish_participants(args, abi::kLineBytes, deadline, status);
}

static uint32_t storm_history_index(const abi::StormDraw& draw) { return (draw.doubleword ? 4 : 0) + draw.slot; }

static void run_storm(const Args& args, const WaitDeadline& deadline, Status& status) {
    const bool soak = args.mode == abi::kModeSoak;
    const uint32_t num_sets = args.leg == abi::kLegDisjoint ? args.num_participants : 1;
    const uint32_t num_bytes = num_sets * abi::kStormSetBytes;
    discard_participant_range(args, num_bytes);
    uint32_t generation = 1;
    if (!barrier(
            args.flag_offset,
            args.participant,
            args.num_participants,
            generation,
            deadline,
            status.words[abi::kStatusPeersSeen])) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    const uint32_t set_offset =
        args.target_offset + (args.leg == abi::kLegDisjoint ? args.participant * abi::kStormSetBytes : 0);
    volatile uint32_t* result = own_tl1_words(args.result_offset + args.participant * abi::kLineBytes);
    uint32_t state = abi::storm_state(args.seed, args.participant);
    uint32_t schedule = abi::soak_schedule_state(args.seed);
    uint64_t last_add[2 * abi::kStormSlots] = {};
    uint64_t last_lock_add[2 * abi::kStormSlots] = {};
    uint32_t add_seen = 0;
    uint32_t lock_add_seen = 0;
    uint32_t add_violations = 0;
    uint32_t lock_add_violations = 0;
    uint32_t interleaved = 0;
    LockStats stats;
    uint64_t swap_xor = 0;
    uint64_t swap_sum = 0;
    uint32_t barriers = 0;
    uint32_t max_barrier_cycles = 0;
    uint32_t done = 0;
    const uint64_t start = get_timestamp();
    bool expired = false;
    while (done < args.count && !expired) {
        const uint32_t burst = soak ? abi::soak_burst(schedule) : args.count;
        for (uint32_t index = 0; index < burst && done < args.count; ++index, ++done) {
            if (deadline.expired()) {
                expired = true;
                status.fail(abi::kCodeBudgetExpired);
                break;
            }
            const abi::StormDraw draw = abi::storm_draw(state, soak);
            const uintptr_t address = set_offset + abi::storm_slot_offset(draw);
            const uint32_t history = storm_history_index(draw);
            const uint32_t width_offset = draw.doubleword ? abi::kOpAmoSwapD - abi::kOpAmoSwapW : 0;
            uint64_t previous = 0;
            switch (draw.op) {
                case abi::kStormAddDiscard:
                    if (draw.doubleword) {
                        asm volatile("amoadd.d zero, %1, (%0)" ::"r"(address), "r"(draw.operand) : "memory");
                    } else {
                        asm volatile("amoadd.w zero, %1, (%0)" ::"r"(address), "r"(draw.operand) : "memory");
                    }
                    // This participant's own update: the next value it gets back is at least one higher.
                    last_add[history] += 1;
                    break;
                case abi::kStormAddReturn:
                    previous = amo(abi::kOpAmoAddW + width_offset, address, draw.operand);
                    add_violations += (add_seen >> history & 1u) != 0 && previous <= last_add[history] ? 1 : 0;
                    interleaved += (add_seen >> history & 1u) != 0 && previous > last_add[history] + 1 ? 1 : 0;
                    last_add[history] = previous;
                    add_seen |= 1u << history;
                    break;
                case abi::kStormSwap:
                    previous = amo(abi::kOpAmoSwapW + width_offset, address, draw.operand);
                    swap_xor ^= previous;
                    swap_sum += previous;
                    break;
                case abi::kStormLockAdd: {
                    volatile uint32_t* lock =
                        cached_tl1_words(set_offset + abi::kStormClasses * abi::kLineBytes) + history;
                    const uint32_t op = draw.doubleword ? abi::kOpLockAmoAddD : abi::kOpLockAmoAddW;
                    if (!increment(op, address, lock, draw.operand, deadline, previous, stats)) {
                        expired = true;
                        status.fail(abi::kCodeBudgetExpired);
                        break;
                    }
                    lock_add_violations +=
                        (lock_add_seen >> history & 1u) != 0 && previous <= last_lock_add[history] ? 1 : 0;
                    interleaved +=
                        (lock_add_seen >> history & 1u) != 0 && previous > last_lock_add[history] + 1 ? 1 : 0;
                    last_lock_add[history] = previous;
                    lock_add_seen |= 1u << history;
                    break;
                }
                case abi::kStormXor: amo(abi::kOpAmoXorW + width_offset, address, draw.operand); break;
                case abi::kStormOr: amo(abi::kOpAmoOrW + width_offset, address, draw.operand); break;
                case abi::kStormAnd: amo(abi::kOpAmoAndW + width_offset, address, draw.operand); break;
                case abi::kStormMax: amo(abi::kOpAmoMaxW + width_offset, address, draw.operand); break;
                case abi::kStormMin: amo(abi::kOpAmoMinW + width_offset, address, draw.operand); break;
                case abi::kStormMaxu: amo(abi::kOpAmoMaxuW + width_offset, address, draw.operand); break;
                case abi::kStormMinu: amo(abi::kOpAmoMinuW + width_offset, address, draw.operand); break;
                default: break;
            }
            if (expired) {
                break;
            }
        }
        if (soak && !expired && done < args.count && abi::soak_barrier(schedule)) {
            result[abi::kStormResultProgress] = done;
            const uint64_t barrier_start = get_timestamp();
            if (!barrier(
                    args.flag_offset,
                    args.participant,
                    args.num_participants,
                    ++generation,
                    deadline,
                    status.words[abi::kStatusPeersSeen])) {
                status.fail(abi::kCodePeerTimeout);
                break;
            }
            const uint32_t barrier_cycles = static_cast<uint32_t>(get_timestamp() - barrier_start);
            max_barrier_cycles = barrier_cycles > max_barrier_cycles ? barrier_cycles : max_barrier_cycles;
            barriers++;
        }
    }
    result[abi::kStormResultProgress] = done;
    result[abi::kStormResultAddViolations] = add_violations;
    result[abi::kStormResultLockAddViolations] = lock_add_violations;
    result[abi::kStormResultAcquireSpins] = stats.acquire_spins;
    result[abi::kStormResultMaxAcquireSpins] = stats.max_acquire_spins;
    result[abi::kStormResultSwapXorLo] = static_cast<uint32_t>(swap_xor);
    result[abi::kStormResultSwapXorHi] = static_cast<uint32_t>(swap_xor >> 32);
    result[abi::kStormResultSwapSumLo] = static_cast<uint32_t>(swap_sum);
    result[abi::kStormResultSwapSumHi] = static_cast<uint32_t>(swap_sum >> 32);
    result[abi::kStormResultBarriers] = barriers;
    result[abi::kStormResultMaxBarrierCycles] = max_barrier_cycles;
    result[abi::kStormResultCycles] = static_cast<uint32_t>(get_timestamp() - start);
    result[abi::kStormResultInterleaved] = interleaved;
    result[abi::kStormResultLockBreaches] = stats.lock_breaches;
    finish_participants(args, num_bytes, deadline, status);
}

static void run_itn_writer(const Args& args, const WaitDeadline& deadline, Status& status) {
    volatile uint32_t* ready = peer_tl1_word(args.peer_cce, flag_line(args.flag_offset, 0));
    if (!cce_test::wait_until(deadline, [ready] { return *ready == 1; })) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    status.words[abi::kStatusPeersSeen] = 1;
    volatile uint32_t* data = peer_tl1_word(args.peer_cce, args.target_offset);
    *data = args.value;
    // Full fence: orders the SPA store before the SPA read-back, which `fence w, w` does not.
    asm volatile("fence" ::: "memory");
    // The data write has landed before the flag lets the receiver run its AMO.
    bool is_visible = *data == args.value;
    while (!is_visible && !deadline.expired()) {
        is_visible = *data == args.value;
    }
    if (!is_visible) {
        status.fail(abi::kCodeReadBackTimeout);
        return;
    }
    asm volatile("fence" ::: "memory");
    *peer_tl1_word(args.peer_cce, flag_line(args.flag_offset, 1)) = 1;
    asm volatile("fence" ::: "memory");
}

static void run_itn_receiver(const Args& args, const WaitDeadline& deadline, Status& status) {
    const uint32_t line = args.target_offset;
    volatile uint32_t* words = cached_tl1_words(line);
    discard_line(line);
    read_line_cached(line);
    status.words[abi::kStatusObservedFirst] = words[0];
    *own_tl1_words(flag_line(args.flag_offset, 0)) = 1;
    // Only uncached loads until the writer's flag shows its ITN writes have landed.
    volatile uint32_t* written = own_tl1_words(flag_line(args.flag_offset, 1));
    if (!cce_test::wait_until(deadline, [written] { return *written == 1; })) {
        status.fail(abi::kCodePeerTimeout);
        return;
    }
    status.words[abi::kStatusPeersSeen] = 1;
    status.words[abi::kStatusObservedSecond] = words[0];
    invalidate_l2_cache_line(line);
    invalidate_l1_dcache(line);
    status.words[abi::kStatusReturnedLo] = amoadd_w(words, args.value);
    flush_line(line);
}

void kernel_main() {
    Args args;
    args.mode = get_arg_val<uint32_t>(abi::kArgMode);
    args.status_offset = get_arg_val<uint32_t>(abi::kArgStatusOffset);
    args.budget_cycles = arg_u64(abi::kArgPollBudgetLo, abi::kArgPollBudgetHi);
    args.target_offset = get_arg_val<uint32_t>(abi::kArgTargetOffset);
    args.count = get_arg_val<uint32_t>(abi::kArgCount);
    args.value = get_arg_val<uint32_t>(abi::kArgValue);
    args.flag_offset = get_arg_val<uint32_t>(abi::kArgFlagOffset);
    args.num_participants = get_arg_val<uint32_t>(abi::kArgNumParticipants);
    args.participant = get_arg_val<uint32_t>(abi::kArgParticipant);
    args.result_offset = get_arg_val<uint32_t>(abi::kArgResultOffset);
    args.table_offset = get_arg_val<uint32_t>(abi::kArgTableOffset);
    args.num_points = get_arg_val<uint32_t>(abi::kArgNumPoints);
    args.operation = get_arg_val<uint32_t>(abi::kArgOperation);
    args.stride_bytes = get_arg_val<uint32_t>(abi::kArgStrideBytes);
    args.leg = get_arg_val<uint32_t>(abi::kArgLeg);
    args.seed = get_arg_val<uint32_t>(abi::kArgSeed);
    args.peer_cce = get_arg_val<uint32_t>(abi::kArgPeerCce);
    const WaitDeadline deadline(args.budget_cycles);

    Status status;
    if (!args_valid(args)) {
        status.fail(abi::kCodeBadArgs);
    } else {
        switch (args.mode) {
            case abi::kModeTwoHartIncrement: run_two_hart_increment(args, status); break;
            case abi::kModeAcquireRound: run_acquire_round(args, deadline, status); break;
            case abi::kModeOpMatrix: run_op_matrix(args, deadline, status); break;
            case abi::kModeSweep: run_sweep(args, deadline, status); break;
            case abi::kModeLineState: run_line_state(args, status); break;
            case abi::kModeOrdering: run_ordering(args, deadline, status); break;
            case abi::kModeNeighbourWrite: run_neighbour_write(args, deadline, status); break;
            case abi::kModeStorm:
            case abi::kModeSoak: run_storm(args, deadline, status); break;
            case abi::kModeItnWriter: run_itn_writer(args, deadline, status); break;
            case abi::kModeItnReceiver: run_itn_receiver(args, deadline, status); break;
            default: status.fail(abi::kCodeBadArgs); break;
        }
    }

    volatile uint32_t* status_line = own_tl1_words(args.status_offset);
    status_line[abi::kStatusCode] = status.code;
    for (uint32_t word = abi::kStatusCode + 1; word < abi::kStatusWords; ++word) {
        status_line[word] = status.words[word];
    }
    cce_test::publish_done_magic(status_line, abi::kDoneMagic);
}
