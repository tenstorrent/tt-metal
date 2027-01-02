// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "harness/bringup_wait.hpp"

#include <fmt/format.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>

#include "bringup_layout.h"
#include "harness/bringup_io.hpp"

namespace quasar_bringup {

namespace {

constexpr uint64_t TTSIM_MAX_POLLS = 20000;
constexpr uint64_t TTSIM_WALL_MS = 60000;
constexpr uint64_t TTSIM_DEFAULT_TICKS = 64;
// Per emulator wait. If no DM ever reports, L2_3 and L3 wait 27 times (810 s) on 2x3_DISPATCH, 44 times on 2x3.
constexpr uint64_t EMU_DEFAULT_WAIT_MS = 30000;
constexpr auto EMU_POLL_SLEEP = std::chrono::milliseconds(5);

// The whole value must be a decimal number: no sign, no spaces, no trailing text.
uint64_t env_u64(const char* name, uint64_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    const std::string_view text(value);
    uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(fmt::format("{}='{}' is not a whole decimal number", name, text));
    }
    return parsed;
}

}  // namespace

WaitBudget wait_budget() {
    return WaitBudget{
        .ttsim_ticks = env_u64("QUASAR_BRINGUP_TTSIM_TICKS", TTSIM_DEFAULT_TICKS),
        .emu_wait_ms = env_u64("QUASAR_BRINGUP_WAIT_MS", EMU_DEFAULT_WAIT_MS),
    };
}

SlotWait wait_slot_final(
    tt::umd::Cluster& cluster,
    Backend backend,
    const WaitBudget& budget,
    const tt::umd::CoreCoord& node,
    uint32_t slot) {
    const bool ttsim = backend == Backend::TTSIM;
    const uint64_t ticks = ttsim ? budget.ttsim_ticks : 0;
    const uint64_t wall_ms = ttsim ? TTSIM_WALL_MS : budget.emu_wait_ms;
    const uint64_t max_polls = ttsim ? TTSIM_MAX_POLLS : UINT64_MAX;
    const uint64_t addr = BRINGUP_SLOT_BASE + (static_cast<uint64_t>(slot) * BRINGUP_SLOT_BYTES);

    SlotWait result;
    const auto start = std::chrono::steady_clock::now();
    // Head of the slot: alive, id, postcode, final.
    std::array<uint32_t, 4> head{};
    while (result.polls < max_polls) {
        read_words(cluster, node, addr, head);
        result.polls++;
        if (!result.alive_poll && head[BRINGUP_OFF_ALIVE / 4] != 0) {
            result.alive_poll = result.polls;
        }
        if (head[BRINGUP_OFF_FINAL / 4] != 0) {
            result.final_poll = result.polls;
            result.finished = true;
            break;
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >= static_cast<int64_t>(wall_ms)) {
            break;
        }
        if (ttsim) {
            for (uint64_t i = 0; i < ticks; i++) {
                cluster.advance_device_execution(0);
            }
        } else {
            std::this_thread::sleep_for(EMU_POLL_SLEEP);
        }
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

PollResult poll_until(
    tt::umd::Cluster& cluster, Backend backend, const WaitBudget& budget, const std::function<bool()>& done) {
    const bool ttsim = backend == Backend::TTSIM;
    const uint64_t wall_ms = ttsim ? TTSIM_WALL_MS : budget.emu_wait_ms;
    const uint64_t max_polls = ttsim ? TTSIM_MAX_POLLS : UINT64_MAX;

    PollResult result;
    const auto start = std::chrono::steady_clock::now();
    while (result.polls < max_polls) {
        result.polls++;
        if (done()) {
            result.done = true;
            break;
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >= static_cast<int64_t>(wall_ms)) {
            break;
        }
        if (ttsim) {
            for (uint64_t i = 0; i < budget.ttsim_ticks; i++) {
                cluster.advance_device_execution(0);
            }
        } else {
            std::this_thread::sleep_for(EMU_POLL_SLEEP);
        }
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

}  // namespace quasar_bringup
