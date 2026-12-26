// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "harness/bringup_io.hpp"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_stubs.hpp"

namespace quasar_bringup {

namespace {

constexpr size_t WORDS_PER_TRANSFER = MAX_TRANSFER_BYTES / sizeof(uint32_t);

void check_aligned(uint64_t addr) {
    if (addr % sizeof(uint32_t) != 0) {
        throw std::invalid_argument(fmt::format("unaligned host access at {:#x}", addr));
    }
}

// False, with a test failure, if the write would change code that a core released earlier in this process
// ran. Writing the same bytes again is fine. Reads the device only when the write overlaps such code.
bool keeps_ran_code(
    tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, std::span<const uint32_t> words) {
    const uint64_t end = addr + (words.size() * sizeof(uint32_t));
    for (const RanCode& ran : ran_code_overlaps(core, addr, end - addr)) {
        const uint64_t first = std::max(addr, ran.addr);
        const uint64_t last = std::min(end, ran.addr + ran.bytes);
        std::vector<uint32_t> now((last - first) / sizeof(uint32_t), 0);
        read_words(cluster, core, first, now);
        const auto from = words.begin() + static_cast<std::ptrdiff_t>((first - addr) / sizeof(uint32_t));
        if (!std::equal(now.begin(), now.end(), from)) {
            const std::string what = fmt::format(
                "{} host write of {} bytes at L1 {:#x} not done: it would change {} at {:#x}-{:#x}, which a core "
                "released earlier in this process ran, so that core may still hold the old code in a cache",
                xy(core),
                end - addr,
                addr,
                ran.name,
                ran.addr,
                ran.addr + ran.bytes);
            log_line("{}", what);
            ADD_FAILURE() << what;
            return false;
        }
    }
    return true;
}

}  // namespace

void write_words(
    tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, std::span<const uint32_t> words) {
    check_aligned(addr);
    if (!keeps_ran_code(cluster, core, addr, words)) {
        return;
    }
    for (size_t done = 0; done < words.size(); done += WORDS_PER_TRANSFER) {
        const size_t count = std::min(WORDS_PER_TRANSFER, words.size() - done);
        cluster.write_to_device(
            words.subspan(done, count).data(), count * sizeof(uint32_t), 0, core, addr + (done * sizeof(uint32_t)));
    }
}

void read_words(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, std::span<uint32_t> words) {
    check_aligned(addr);
    for (size_t done = 0; done < words.size(); done += WORDS_PER_TRANSFER) {
        const size_t count = std::min(WORDS_PER_TRANSFER, words.size() - done);
        cluster.read_from_device(
            words.subspan(done, count).data(), 0, core, addr + (done * sizeof(uint32_t)), count * sizeof(uint32_t));
    }
}

void write32(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr, uint32_t value) {
    write_words(cluster, core, addr, std::span<const uint32_t>(&value, 1));
}

uint32_t read32(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core, uint64_t addr) {
    uint32_t value = 0;
    read_words(cluster, core, addr, std::span<uint32_t>(&value, 1));
    return value;
}

uint64_t read64_ttsim_tile_reset(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& core) {
    uint64_t value = 0;
    cluster.read_from_device(&value, 0, core, BRINGUP_TTSIM_TILE_RESET, sizeof(value));
    return value;
}

}  // namespace quasar_bringup
