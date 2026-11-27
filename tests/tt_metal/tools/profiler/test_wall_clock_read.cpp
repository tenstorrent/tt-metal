// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only tests for the torn-read-safe 64-bit wall-clock reader the device profiler uses on Blackhole
// (tools/profiler/wall_clock_read.hpp). The register reads are replaced by scripted or modelled reads, so LOW rollovers
// land at exact points between the HIGH / LOW / HIGH loads. No device is opened.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "hostdevcommon/profiler_common.h"
#include "tools/profiler/wall_clock_read.hpp"

namespace {

using kernel_profiler::read_split_wall_clock_64;
using kernel_profiler::WALL_CLOCK_WORD_BITS;

constexpr uint64_t LOW_WORD_PERIOD = uint64_t{1} << WALL_CLOCK_WORD_BITS;
constexpr uint32_t LOW_WORD_MAX = UINT32_MAX;

constexpr uint64_t make_stamp(uint32_t high, uint32_t low) {
    return (static_cast<uint64_t>(high) << WALL_CLOCK_WORD_BITS) | low;
}

// Returns a fixed sequence of values for each register; fails the test if the reader asks for more than scripted.
class ScriptedWallClock {
public:
    ScriptedWallClock(std::vector<uint32_t> high_reads, std::vector<uint32_t> low_reads) :
        high_reads_(std::move(high_reads)), low_reads_(std::move(low_reads)) {}

    uint64_t read() {
        return read_split_wall_clock_64(
            [this] { return next(high_reads_, high_index_); }, [this] { return next(low_reads_, low_index_); });
    }

    bool consumed_all_reads() const { return high_index_ == high_reads_.size() && low_index_ == low_reads_.size(); }

private:
    static uint32_t next(const std::vector<uint32_t>& reads, std::size_t& index) {
        EXPECT_LT(index, reads.size()) << "reader issued more register reads than scripted";
        return index < reads.size() ? reads[index++] : 0;
    }

    std::vector<uint32_t> high_reads_;
    std::vector<uint32_t> low_reads_;
    std::size_t high_index_ = 0;
    std::size_t low_index_ = 0;
};

TEST(WallClockSplitRead, NoRolloverReadsOnce) {
    constexpr uint32_t high = 5;
    constexpr uint32_t low = 0x1234;
    ScriptedWallClock clock({high, high}, {low});
    EXPECT_EQ(clock.read(), make_stamp(high, low));
    EXPECT_TRUE(clock.consumed_all_reads());
}

// HIGH = n, LOW wraps to a small value, HIGH = n + 1. Combining the first HIGH with that LOW is the torn value
// (2^32 cycles early); the reader must retry and return the second, coherent sample.
TEST(WallClockSplitRead, LowRolloverBetweenHighReadsRetries) {
    constexpr uint32_t high = 0x41;
    constexpr uint32_t low_after_wrap = 3;
    constexpr uint32_t low_on_retry = 9;
    ScriptedWallClock clock({high, high + 1, high + 1, high + 1}, {low_after_wrap, low_on_retry});
    const uint64_t stamp = clock.read();
    EXPECT_EQ(stamp, make_stamp(high + 1, low_on_retry));
    EXPECT_NE(stamp, make_stamp(high, low_after_wrap)) << "torn HIGH-before / LOW-after-wrap value returned";
    EXPECT_TRUE(clock.consumed_all_reads());
}

// LOW read just before the wrap: (n, 0xFFFFFFFF) would be coherent, but the reader cannot tell which side of the wrap
// LOW was on, so it retries anyway and returns the later sample.
TEST(WallClockSplitRead, LowReadBeforeWrapAlsoRetries) {
    constexpr uint32_t high = 7;
    constexpr uint32_t low_on_retry = 2;
    ScriptedWallClock clock({high, high + 1, high + 1, high + 1}, {LOW_WORD_MAX, low_on_retry});
    EXPECT_EQ(clock.read(), make_stamp(high + 1, low_on_retry));
    EXPECT_TRUE(clock.consumed_all_reads());
}

// HIGH changes on two consecutive passes; the reader keeps retrying until one pass sees a stable HIGH.
TEST(WallClockSplitRead, BackToBackRolloverRetriesUntilStable) {
    constexpr uint32_t high = 100;
    constexpr uint32_t low_first_pass = 1;
    constexpr uint32_t low_second_pass = 1;
    constexpr uint32_t low_third_pass = 4;
    ScriptedWallClock clock(
        {high, high + 1, high + 1, high + 2, high + 2, high + 2}, {low_first_pass, low_second_pass, low_third_pass});
    EXPECT_EQ(clock.read(), make_stamp(high + 2, low_third_pass));
    EXPECT_TRUE(clock.consumed_all_reads());
}

TEST(WallClockSplitRead, HighWordWrapRetries) {
    constexpr uint32_t high = UINT32_MAX;
    constexpr uint32_t low_on_retry = 6;
    ScriptedWallClock clock({high, 0, 0, 0}, {0, low_on_retry});
    EXPECT_EQ(clock.read(), make_stamp(0, low_on_retry));
    EXPECT_TRUE(clock.consumed_all_reads());
}

// A free-running 64-bit counter that advances by a fixed number of ticks after every register read, modelling time
// passing between loads. Each register read returns its word of the counter at the time of that read.
class TickingWallClock {
public:
    TickingWallClock(uint64_t start, uint64_t ticks_per_read) : now_(start), ticks_per_read_(ticks_per_read) {}

    uint32_t read_high() {
        const auto word = static_cast<uint32_t>(now_ >> WALL_CLOCK_WORD_BITS);
        now_ += ticks_per_read_;
        return word;
    }
    uint32_t read_low() {
        last_low_read_at_ = now_;
        const auto word = static_cast<uint32_t>(now_);
        now_ += ticks_per_read_;
        return word;
    }

    // Reader under test.
    uint64_t read_split() {
        return read_split_wall_clock_64([this] { return read_high(); }, [this] { return read_low(); });
    }
    // Pre-fix Blackhole profiler reader: HIGH, then LOW, no retry.
    uint64_t read_high_then_low() {
        const uint32_t high = read_high();
        return make_stamp(high, read_low());
    }

    void advance(uint64_t ticks) { now_ += ticks; }
    uint64_t now() const { return now_; }
    uint64_t last_low_read_at() const { return last_low_read_at_; }

private:
    uint64_t now_;
    uint64_t ticks_per_read_;
    uint64_t last_low_read_at_ = 0;
};

constexpr uint64_t TICKS_PER_REGISTER_READ = 3;
// Start offsets before a LOW wrap, sweeping it across every position inside and around one HIGH / LOW / HIGH pass.
constexpr uint64_t SWEEP_TICKS_BEFORE_WRAP = 4 * TICKS_PER_REGISTER_READ;
// A HIGH value whose wrap stays clear of the profiler's 44-bit marker timestamp wrap (separate effect, not tested).
constexpr uint32_t SWEEP_HIGH = 0x123;

TEST(WallClockSplitRead, ModelledCounterNeverTearsAcrossLowRollover) {
    const uint64_t wrap = make_stamp(SWEEP_HIGH, LOW_WORD_MAX) + 1;
    for (uint64_t before = 1; before <= SWEEP_TICKS_BEFORE_WRAP; ++before) {
        TickingWallClock clock(wrap - before, TICKS_PER_REGISTER_READ);
        const uint64_t call_start = clock.now();
        const uint64_t stamp = clock.read_split();
        EXPECT_EQ(stamp, clock.last_low_read_at()) << "ticks before wrap: " << before;
        EXPECT_GE(stamp, call_start) << "ticks before wrap: " << before;
        EXPECT_LT(stamp, clock.now()) << "ticks before wrap: " << before;
    }
}

// Shows the model reproduces the original defect, so the test above is meaningful.
TEST(WallClockSplitRead, ModelledCounterTearsWithHighThenLow) {
    const uint64_t wrap = make_stamp(SWEEP_HIGH, LOW_WORD_MAX) + 1;
    bool saw_torn_read = false;
    for (uint64_t before = 1; before <= SWEEP_TICKS_BEFORE_WRAP; ++before) {
        TickingWallClock clock(wrap - before, TICKS_PER_REGISTER_READ);
        const uint64_t call_start = clock.now();
        const uint64_t stamp = clock.read_high_then_low();
        if (stamp < call_start) {
            saw_torn_read = true;
            EXPECT_EQ(clock.last_low_read_at() - stamp, LOW_WORD_PERIOD) << "ticks before wrap: " << before;
        }
    }
    EXPECT_TRUE(saw_torn_read);
}

// Guaranteed DRAM-PUSH / NOC-FLUSH markers written by finish_profiler in accumulate mode. The device samples
// push_start, (DRAM writes), flush_start, (NoC flush), flush_end, (two marker stores), push_end; the host sorts a
// core's markers by timestamp and pairs START/END with a stack, so it needs push_start <= flush_start <= flush_end <
// push_end after decoding. Model that sequence with a LOW wrap at every point.
struct FinishProfilerStamps {
    uint64_t push_start;
    uint64_t flush_start;
    uint64_t flush_end;
    uint64_t push_end;
};

constexpr uint64_t DRAM_WRITE_TICKS = 40;
constexpr uint64_t NOC_FLUSH_TICKS = 25;
constexpr uint64_t MARKER_STORE_TICKS = 2;
constexpr uint64_t STAMPS_PER_FINISH = 4;
constexpr uint64_t REGISTER_READS_PER_STAMP = 3;  // HIGH / LOW / HIGH on a pass without retry
constexpr uint64_t FINISH_SEQUENCE_TICKS = DRAM_WRITE_TICKS + NOC_FLUSH_TICKS + MARKER_STORE_TICKS +
                                           STAMPS_PER_FINISH * REGISTER_READS_PER_STAMP * TICKS_PER_REGISTER_READ;

template <typename ReadStamp>
FinishProfilerStamps model_finish_profiler_stamps(TickingWallClock& clock, ReadStamp read_stamp) {
    FinishProfilerStamps stamps{};
    stamps.push_start = read_stamp(clock);
    clock.advance(DRAM_WRITE_TICKS);
    stamps.flush_start = read_stamp(clock);
    clock.advance(NOC_FLUSH_TICKS);
    stamps.flush_end = read_stamp(clock);
    clock.advance(MARKER_STORE_TICKS);
    stamps.push_end = read_stamp(clock);
    return stamps;
}

// The host decodes a marker as (H-word & TS_HIGH_MASK) << 32 | L-word.
uint64_t host_decoded_timestamp(uint64_t device_stamp) {
    const auto high = static_cast<uint32_t>(device_stamp >> WALL_CLOCK_WORD_BITS);
    return make_stamp(high & kernel_profiler::PROFILER_MARKER_TS_HIGH_MASK, static_cast<uint32_t>(device_stamp));
}

bool host_sees_push_zone_around_flush_zone(const FinishProfilerStamps& stamps) {
    const uint64_t push_start = host_decoded_timestamp(stamps.push_start);
    const uint64_t flush_start = host_decoded_timestamp(stamps.flush_start);
    const uint64_t flush_end = host_decoded_timestamp(stamps.flush_end);
    const uint64_t push_end = host_decoded_timestamp(stamps.push_end);
    return push_start <= flush_start && flush_start <= flush_end && flush_end < push_end;
}

TEST(WallClockSplitRead, GuaranteedMarkersStayNestedAcrossLowRollover) {
    const uint64_t wrap = make_stamp(SWEEP_HIGH, LOW_WORD_MAX) + 1;
    for (uint64_t before = 1; before <= FINISH_SEQUENCE_TICKS; ++before) {
        TickingWallClock clock(wrap - before, TICKS_PER_REGISTER_READ);
        const auto stamps = model_finish_profiler_stamps(clock, [](TickingWallClock& c) { return c.read_split(); });
        EXPECT_TRUE(host_sees_push_zone_around_flush_zone(stamps)) << "ticks before wrap: " << before;
    }
}

// Same sequence with the pre-fix reader: some wrap positions break the nesting (orphan END on the host).
TEST(WallClockSplitRead, GuaranteedMarkersBreakWithHighThenLow) {
    const uint64_t wrap = make_stamp(SWEEP_HIGH, LOW_WORD_MAX) + 1;
    bool saw_broken_nesting = false;
    for (uint64_t before = 1; before <= FINISH_SEQUENCE_TICKS; ++before) {
        TickingWallClock clock(wrap - before, TICKS_PER_REGISTER_READ);
        const auto stamps =
            model_finish_profiler_stamps(clock, [](TickingWallClock& c) { return c.read_high_then_low(); });
        saw_broken_nesting |= !host_sees_push_zone_around_flush_zone(stamps);
    }
    EXPECT_TRUE(saw_broken_nesting);
}

}  // namespace
