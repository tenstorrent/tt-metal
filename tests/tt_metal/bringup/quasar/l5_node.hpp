// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-umd/types/core_coordinates.hpp>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_report.hpp"
#include "harness/bringup_wait.hpp"

// Layer 5 helpers that Layer 6 also uses (l5_node.cpp), so the pinger runs through the same release and checks.
namespace quasar_bringup {

using XY = std::pair<size_t, size_t>;
using ModesDm = std::array<uint32_t, 8>;
using ModesTrisc = std::array<uint32_t, BRINGUP_NUM_TRISCS>;

inline XY key(const tt::umd::CoreCoord& node) { return {node.x, node.y}; }

// Not a mode: written to the mode echo word of every core, and to the data words of every DM, before its release, so a
// missing store fails and the wait can tell when a park-mode core is done.
constexpr uint32_t ECHO_SENTINEL = 0xEC40EC40;

// The first letter that is not P.
char first_bad(char current, char next);
void fail_all(const std::vector<std::string>& why);
ModesDm dm_modes_all(uint32_t mode);
// Data word index of a slot (from BRINGUP_OFF_DATA).
uint32_t data_word(const Slot& slot, uint32_t index);

// One release of cores on the target nodes.
struct CoreRun {
    std::string phase;
    std::vector<tt::umd::CoreCoord> targets;
    // Release only this DM of the one target; else every DM through ALL_NEO_DMS, which on the emulator is chip-wide, so
    // every other Tensix node and every DE that is not a target runs the stub in park mode (on qsr.s1, one command per
    // DM of each target instead).
    std::optional<uint32_t> lone_dm;
    ModesDm dm_modes{};
    uint32_t host_triscs = 0;  // TRISCs the host starts on each target (bit k), from their override copies
    uint32_t dm_triscs = 0;    // TRISCs a DM of the target starts (L5_6)
    ModesTrisc trisc_modes{};
};

// What a run left on one target: its slots after the holds, the letter of the common checks and its reasons.
struct TargetResult {
    tt::umd::CoreCoord node;
    Slots slots{};
    char letter = 'P';
    std::vector<std::string> why;
};

// Releases the cores of run, waits until each is done, holds the DMs then the TRISCs, and checks every reached node.
// On every exit: every core held, TRISC starts reset, mode words parked, slots cleared.
std::vector<TargetResult> run_cores(Harness& h, const WaitBudget& budget, const CoreRun& run);

// qsr.s1: DM0 of N0 alone in report mode, a control run before any DE or ATT result is read. Empty on a pass, else
// the reasons.
std::vector<std::string> qsr_n0_dm0_control(Harness& h);

}  // namespace quasar_bringup
