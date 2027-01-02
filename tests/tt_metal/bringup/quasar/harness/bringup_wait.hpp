// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/types/core_coordinates.hpp>

#include "harness/bringup_env.hpp"

namespace quasar_bringup {

// Result of polling one report slot until its final word is non-zero.
struct SlotWait {
    bool finished = false;
    uint64_t polls = 0;
    double seconds = 0.0;
    std::optional<uint64_t> alive_poll;  // first poll that saw the alive word
    std::optional<uint64_t> final_poll;  // first poll that saw the final word
};

// Wait settings from the environment. Read them before a release, so a bad value throws while the DMs are held.
struct WaitBudget {
    uint64_t ttsim_ticks = 0;  // QUASAR_BRINGUP_TTSIM_TICKS, default 64
    uint64_t emu_wait_ms = 0;  // QUASAR_BRINGUP_WAIT_MS, default 30,000
};

// Reads both variables on every back-end; unset or empty gives the default.
// Throws std::invalid_argument, naming the variable, unless the value is digits only.
WaitBudget wait_budget();

// Polls slot i of node with the back-end's budget.
// ttsim: each poll reads the slot head, then advances the clock budget.ttsim_ticks times;
// at most 20,000 polls and 60 s. Emulator: read, sleep 5 ms, for at most budget.emu_wait_ms.
SlotWait wait_slot_final(
    tt::umd::Cluster& cluster,
    Backend backend,
    const WaitBudget& budget,
    const tt::umd::CoreCoord& node,
    uint32_t slot);

// Result of poll_until.
struct PollResult {
    bool done = false;
    uint64_t polls = 0;
    double seconds = 0.0;
};

// Calls done() once per poll until it returns true, with the limits and the pause of wait_slot_final.
PollResult poll_until(
    tt::umd::Cluster& cluster, Backend backend, const WaitBudget& budget, const std::function<bool()>& done);

}  // namespace quasar_bringup
