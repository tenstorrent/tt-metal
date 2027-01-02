// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/types/core_coordinates.hpp>

#include "bringup_layout.h"

namespace quasar_bringup {

// One 64-byte report slot.
struct Slot {
    std::array<uint32_t, BRINGUP_SLOT_BYTES / 4> words{};

    uint32_t at(uint32_t offset) const { return words.at(offset / 4); }
    uint64_t counter() const { return at(BRINGUP_OFF_COUNT_LO) | (uint64_t{at(BRINGUP_OFF_COUNT_HI)} << 32); }
    bool is_zero() const;
};

using Slots = std::array<Slot, BRINGUP_NUM_SLOTS>;

// All 24 slots of a node in one read.
Slots read_slots(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// Zeroes all 24 slots of a node in one write.
void clear_slots(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// What DM n in report mode must leave in its slot.
struct DmExpect {
    uint32_t dm = 0;
    uint32_t marker = BRINGUP_MARK_A;
    uint32_t mode = BRINGUP_DM_MODE_REPORT;
    uint32_t data_words = 0;  // words from BRINGUP_OFF_DATA the mode reports; the caller checks them
};

// Report letter for one core: P pass, F wrong field, T no alive code, H alive but no final code,
// W another slot changed. Each reason is appended to why.
// Count mode does not check the counter words; park mode expects no final code.
char check_dm_report(const Slot& slot, const DmExpect& expect, std::vector<std::string>& why);

// What TRISC k leaves in slot 8 + k: the marker and start address of the copy it should run.
struct TriscExpect {
    uint32_t k = 0;
    uint32_t marker = 0;
    uint32_t start_pc = 0;
    uint32_t mode = BRINGUP_TRISC_MODE_REPORT;
    uint32_t data_words = 0;  // words from BRINGUP_OFF_DATA the mode reports; the caller checks them
};

// As check_dm_report, plus A (wrong copy) when the id's k, the postcode or the start address names another copy.
char check_trisc_report(const Slot& slot, const TriscExpect& expect, std::vector<std::string>& why);

// Prints one slot as hex words.
void print_slot(const tt::umd::CoreCoord& node, uint32_t index, const Slot& slot);

// Prints the letter and attaches it to the test with RecordProperty, so --gtest_output=json carries it.
void record_letter(const std::string& core, const tt::umd::CoreCoord& node, char letter);

// Letters by node (x, y).
using GridLetters = std::map<std::pair<size_t, size_t>, char>;

// Prints the letters as a grid map: one row per y, one column per x, '.' where a node has no letter.
void print_grid(const std::string& title, const GridLetters& letters);

}  // namespace quasar_bringup
