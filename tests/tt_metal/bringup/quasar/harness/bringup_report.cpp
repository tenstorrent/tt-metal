// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "harness/bringup_report.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <algorithm>

#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"

namespace quasar_bringup {

namespace {

// Whether offset is one of the first `words` words from BRINGUP_OFF_DATA.
bool in_data(uint32_t offset, uint32_t words) {
    return offset >= BRINGUP_OFF_DATA && offset < BRINGUP_OFF_DATA + (4 * words);
}

}  // namespace

bool Slot::is_zero() const {
    return std::all_of(words.begin(), words.end(), [](uint32_t w) { return w == 0; });
}

Slots read_slots(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    std::array<uint32_t, BRINGUP_NUM_SLOTS * BRINGUP_SLOT_BYTES / 4> raw{};
    read_words(cluster, node, BRINGUP_SLOT_BASE, raw);
    Slots slots{};
    for (size_t i = 0; i < slots.size(); i++) {
        std::copy_n(raw.begin() + (i * slots[i].words.size()), slots[i].words.size(), slots[i].words.begin());
    }
    return slots;
}

void clear_slots(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    const std::array<uint32_t, BRINGUP_NUM_SLOTS * BRINGUP_SLOT_BYTES / 4> zeros{};
    write_words(cluster, node, BRINGUP_SLOT_BASE, zeros);
}

char check_dm_report(const Slot& slot, const DmExpect& expect, std::vector<std::string>& why) {
    const uint32_t mode = expect.mode & ~static_cast<uint32_t>(BRINGUP_MODE_SCRATCH_FLAG);
    const bool parks = mode == BRINGUP_DM_MODE_PARK;
    const bool counts = mode == BRINGUP_DM_MODE_COUNT;
    if (slot.at(BRINGUP_OFF_ALIVE) == 0) {
        why.push_back(fmt::format("DM{}: no alive code", expect.dm));
        return 'T';
    }
    if (!parks && slot.at(BRINGUP_OFF_FINAL) == 0) {
        why.push_back(fmt::format("DM{}: alive but no final code", expect.dm));
        return 'H';
    }
    struct Field {
        const char* name;
        uint32_t offset;
        uint32_t expected;
    };
    const Field fields[] = {
        {"alive", BRINGUP_OFF_ALIVE, BRINGUP_ALIVE_DM},
        {"id", BRINGUP_OFF_ID, BRINGUP_ID_DM_BASE | expect.dm},
        {"postcode", BRINGUP_OFF_POSTCODE, expect.marker},
        {"final", BRINGUP_OFF_FINAL, parks ? 0U : static_cast<uint32_t>(BRINGUP_FINAL_DM)},
        {"counter lo", BRINGUP_OFF_COUNT_LO, 0},
        {"counter hi", BRINGUP_OFF_COUNT_HI, 0},
        {"mode echo", BRINGUP_OFF_MODE_ECHO, expect.mode},
    };
    char letter = 'P';
    for (const Field& field : fields) {
        const bool is_counter = field.offset == BRINGUP_OFF_COUNT_LO || field.offset == BRINGUP_OFF_COUNT_HI;
        if (counts && is_counter) {
            continue;
        }
        if (slot.at(field.offset) != field.expected) {
            why.push_back(fmt::format(
                "DM{} {} (+{:#04x}): expected {:#010x}, read {:#010x}",
                expect.dm,
                field.name,
                field.offset,
                field.expected,
                slot.at(field.offset)));
            letter = 'F';
        }
    }
    for (uint32_t offset = BRINGUP_OFF_MODE_ECHO + 4; offset < BRINGUP_SLOT_BYTES; offset += 4) {
        if (slot.at(offset) != 0 && !in_data(offset, expect.data_words)) {
            why.push_back(
                fmt::format("DM{} step data +{:#04x} = {:#010x}, expected 0", expect.dm, offset, slot.at(offset)));
            letter = 'F';
        }
    }
    return letter;
}

char check_trisc_report(const Slot& slot, const TriscExpect& expect, std::vector<std::string>& why) {
    const bool parks = expect.mode == BRINGUP_TRISC_MODE_PARK;
    const bool counts = expect.mode == BRINGUP_TRISC_MODE_COUNT;
    if (slot.at(BRINGUP_OFF_ALIVE) == 0) {
        why.push_back(fmt::format("TRISC{}: no alive code", expect.k));
        return 'T';
    }
    if (!parks && slot.at(BRINGUP_OFF_FINAL) == 0) {
        why.push_back(fmt::format("TRISC{}: alive but no final code", expect.k));
        return 'H';
    }
    struct Field {
        const char* name;
        uint32_t offset;
        uint32_t expected;
        bool names_copy;  // a mismatch here means another copy ran
    };
    const uint32_t id = BRINGUP_ID_TRISC_BASE | (expect.k << 16) | ((expect.k / 4) << 8) | (expect.k % 4);
    const Field fields[] = {
        {"alive", BRINGUP_OFF_ALIVE, BRINGUP_ALIVE_TRISC, false},
        {"id", BRINGUP_OFF_ID, id, ((slot.at(BRINGUP_OFF_ID) >> 16) & 0xFFU) != expect.k},
        {"postcode", BRINGUP_OFF_POSTCODE, expect.marker, true},
        {"final", BRINGUP_OFF_FINAL, parks ? 0U : static_cast<uint32_t>(BRINGUP_FINAL_TRISC), false},
        {"counter lo", BRINGUP_OFF_COUNT_LO, 0, false},
        {"counter hi", BRINGUP_OFF_COUNT_HI, 0, false},
        {"mode echo", BRINGUP_OFF_MODE_ECHO, expect.mode, false},
        {"start pc", BRINGUP_OFF_START_PC, expect.start_pc, true},
    };
    bool wrong_copy = false;
    bool wrong = false;
    for (const Field& field : fields) {
        if ((counts && field.offset == BRINGUP_OFF_COUNT_LO) || slot.at(field.offset) == field.expected) {
            continue;
        }
        why.push_back(fmt::format(
            "TRISC{} {} (+{:#04x}): expected {:#010x}, read {:#010x}",
            expect.k,
            field.name,
            field.offset,
            field.expected,
            slot.at(field.offset)));
        wrong_copy = wrong_copy || field.names_copy;
        wrong = true;
    }
    for (uint32_t offset = BRINGUP_OFF_START_PC + 4; offset < BRINGUP_SLOT_BYTES; offset += 4) {
        if (slot.at(offset) != 0 && !in_data(offset, expect.data_words)) {
            why.push_back(fmt::format("TRISC{} +{:#04x} = {:#010x}, expected 0", expect.k, offset, slot.at(offset)));
            wrong = true;
        }
    }
    if (wrong_copy) {
        return 'A';
    }
    return wrong ? 'F' : 'P';
}

void print_slot(const tt::umd::CoreCoord& node, uint32_t index, const Slot& slot) {
    log_line("{} slot {:2}: {:08x}", xy(node), index, fmt::join(slot.words, " "));
}

void record_letter(const std::string& core, const tt::umd::CoreCoord& node, char letter) {
    const std::string key = fmt::format("{}_{}_{}", core, node.x, node.y);
    log_line("report {} = {}", key, letter);
    ::testing::Test::RecordProperty(key, std::string(1, letter));
}

void print_grid(const std::string& title, const GridLetters& letters) {
    size_t max_x = 0;
    size_t max_y = 0;
    for (const auto& [node, letter] : letters) {
        max_x = std::max(max_x, node.first);
        max_y = std::max(max_y, node.second);
    }
    log_line("{}: grid map, x = 0..{} across", title, max_x);
    for (size_t y = 0; y <= max_y; y++) {
        std::string row;
        for (size_t x = 0; x <= max_x; x++) {
            const auto it = letters.find({x, y});
            row += it == letters.end() ? '.' : it->second;
            row += ' ';
        }
        log_line("  y={} {}", y, row);
    }
}

}  // namespace quasar_bringup
