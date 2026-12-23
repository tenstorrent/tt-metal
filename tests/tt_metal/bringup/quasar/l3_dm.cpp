// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 3: data-movement cores.

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"
#include "harness/bringup_report.hpp"
#include "harness/bringup_reset.hpp"
#include "harness/bringup_stubs.hpp"
#include "harness/bringup_wait.hpp"
#include "internal/tt-2xx/tt-2.0.0/meta/registers/tt_cache_controller_reg.h"
#include "layers.hpp"

namespace quasar_bringup {

static_assert(BRINGUP_L2_FLUSH64 == TT_CACHE_CONTROLLER_FLUSH64_REG_ADDR);
static_assert(BRINGUP_L2_INVALIDATE == TT_CACHE_CONTROLLER_INVALIDATEFLUSHDIRTY_REG_ADDR);

namespace {

// ttsim only: logs the raw tile reset register of node and the DMs tt-umd reports as held there; returns whether DM
// dm is held.
bool log_dm_held(Harness& h, const CoreCoord& node, const char* when, uint32_t dm) {
    const uint64_t raw = read64_ttsim_tile_reset(h.cluster(), node);
    const tt::umd::RiscType held = held_cores(h.cluster(), node);
    log_line("ttsim {} {}: tile reset {:#018x}, held DMs {}", xy(node), when, raw, held_dms_string(held));
    return dm_held(held, dm);
}

using XY = std::pair<size_t, size_t>;

// ttsim: bits 16-19 of the tile reset register read 0xF at open and never change (observed).
constexpr uint64_t TTSIM_TILE_RESET_FIXED = 0xF0000;
// Increments each counting DM must show while it runs (L3.2 calibration of K, L3.3).
constexpr uint64_t COUNT_STEPS = 3;
constexpr uint32_t ALL_DMS = 0xFF;
// Not a mode: written to the mode echo word of a report-mode target before its release, so a missing echo store fails.
constexpr uint32_t ECHO_SENTINEL = 0xEC40EC40;

XY key(const CoreCoord& node) { return {node.x, node.y}; }

// ttsim only: whether the tile reset register of node holds the fixed bits plus running in bits 8-15 (a set bit
// runs DM n). Logs the raw value when it does not, or when always_log is set.
bool ttsim_running_is(Harness& h, const CoreCoord& node, uint32_t running, std::string_view when, bool always_log) {
    const uint64_t raw = read64_ttsim_tile_reset(h.cluster(), node);
    const uint64_t expected = TTSIM_TILE_RESET_FIXED | (uint64_t{running} << 8);
    if (raw != expected || always_log) {
        log_line("ttsim {} {}: tile reset {:#018x}, expected {:#018x}", xy(node), when, raw, expected);
    }
    return raw == expected;
}

// Mode words: mode for each DM in dms (bit n = DM n), others for the rest.
std::array<uint32_t, 8> modes_for(uint32_t dms, uint32_t mode, uint32_t others) {
    std::array<uint32_t, 8> modes{};
    for (uint32_t dm = 0; dm < modes.size(); dm++) {
        modes[dm] = ((dms >> dm) & 1U) != 0 ? mode : others;
    }
    return modes;
}

void set_echo_sentinel(tt::umd::Cluster& cluster, const CoreCoord& node, uint32_t dm) {
    write32(
        cluster, node, BRINGUP_SLOT_BASE + (uint64_t{dm} * BRINGUP_SLOT_BYTES) + BRINGUP_OFF_MODE_ECHO, ECHO_SENTINEL);
}

// Keeps the first letter that is not P.
char first_bad(char current, char next) { return current == 'P' ? next : current; }

// Letter for one node: check_dm_report for each DM in dms with mode, then W for any other slot that is not zero.
char check_node(const CoreCoord& node, const Slots& slots, uint32_t dms, uint32_t mode, std::vector<std::string>& why) {
    char letter = 'P';
    for (uint32_t i = 0; i < slots.size(); i++) {
        if (i < 8 && ((dms >> i) & 1U) != 0) {
            std::vector<std::string> reasons;
            letter = first_bad(letter, check_dm_report(slots[i], DmExpect{.dm = i, .mode = mode}, reasons));
            for (const std::string& reason : reasons) {
                why.push_back(fmt::format("{} {}", xy(node), reason));
            }
        } else if (!slots[i].is_zero()) {
            why.push_back(fmt::format("{} slot {} changed", xy(node), i));
            letter = first_bad(letter, 'W');
        }
    }
    return letter;
}

// Prints the slots of dms and every other slot that is not zero.
void print_node_slots(const CoreCoord& node, const Slots& slots, uint32_t dms) {
    for (uint32_t i = 0; i < slots.size(); i++) {
        if ((i < 8 && ((dms >> i) & 1U) != 0) || !slots[i].is_zero()) {
            print_slot(node, i, slots[i]);
        }
    }
}

void fail_all(const std::vector<std::string>& why) {
    for (const std::string& reason : why) {
        ADD_FAILURE() << reason;
    }
}

// The 64-bit counter of slot i.
uint64_t read_counter(tt::umd::Cluster& cluster, const CoreCoord& node, uint32_t slot) {
    std::array<uint32_t, 2> words{};
    read_words(cluster, node, BRINGUP_SLOT_BASE + (uint64_t{slot} * BRINGUP_SLOT_BYTES) + BRINGUP_OFF_COUNT_LO, words);
    return words[0] | (uint64_t{words[1]} << 32);
}

// Loads (or re-checks) the DM stub; false, with a failure, if any byte differs. Nothing is released on false.
bool stub_ready(tt::umd::Cluster& cluster, const CoreCoord& node) {
    const StubCheck load = ensure_dm_stub_loaded(cluster, node);
    const StubCheck code = verify_dm_stub(cluster, node);
    if (load.mismatches == 0 && code.mismatches == 0) {
        return true;
    }
    ADD_FAILURE() << xy(node) << ": DM stub does not read back: " << load.first_mismatch << " " << code.first_mismatch;
    return false;
}

// L3.1 on one node: DM dm alone in report mode.
char start_one_dm_on(Harness& h, const WaitBudget& budget, const CoreCoord& node, uint32_t dm) {
    tt::umd::Cluster& cluster = h.cluster();
    const bool show = key(node) == key(h.n0());
    // Declared before the guard, so on every exit the DM is held first and the mode words are parked after.
    const OnScopeExit park([&] { park_dm_modes(cluster, node); });
    if (!stub_ready(cluster, node)) {
        return 'F';
    }
    write_dm_modes(cluster, node, modes_for(ALL_DMS, BRINGUP_DM_MODE_REPORT, BRINGUP_DM_MODE_REPORT));
    clear_slots(cluster, node);
    set_echo_sentinel(cluster, node, dm);
    DmHoldGuard guard(cluster, node, dm);
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "before release", show)) << xy(node);
    }
    guard.release();
    const SlotWait wait = wait_slot_final(cluster, h.backend(), budget, node, dm);
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 1U << dm, "after release", show)) << xy(node);
    }
    guard.hold();
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "after hold", show)) << xy(node);
    }

    const Slots slots = read_slots(cluster, node);
    std::vector<std::string> why;
    const char letter = check_node(node, slots, 1U << dm, BRINGUP_DM_MODE_REPORT, why);
    if (show || letter != 'P') {
        print_node_slots(node, slots, 1U << dm);
    }
    log_line(
        "DM{} on {}: {} (final at poll {}, {:.3f} s)",
        dm,
        xy(node),
        letter,
        wait.final_poll ? std::to_string(*wait.final_poll) : "-",
        wait.seconds);
    fail_all(why);
    return letter;
}

// L3.2 on one node: count, calibrate K, hold for K polls, then restart.
char hold_and_restart_on(Harness& h, const WaitBudget& budget, const CoreCoord& node, uint32_t dm) {
    tt::umd::Cluster& cluster = h.cluster();
    const bool show = key(node) == key(h.n0());
    const OnScopeExit park([&] { park_dm_modes(cluster, node); });
    if (!stub_ready(cluster, node)) {
        return 'F';
    }
    write_dm_modes(cluster, node, modes_for(1U << dm, BRINGUP_DM_MODE_COUNT, BRINGUP_DM_MODE_PARK));
    clear_slots(cluster, node);
    DmHoldGuard guard(cluster, node, dm);
    std::vector<std::string> why;
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "before release", show)) << xy(node);
    }

    // Run 1: start, then calibrate K = the polls for COUNT_STEPS increments.
    guard.release();
    const SlotWait start = wait_slot_final(cluster, h.backend(), budget, node, dm);
    const uint64_t first = read_counter(cluster, node, dm);
    uint64_t now = first;
    PollResult calibrate;
    if (start.finished) {
        calibrate = poll_until(cluster, h.backend(), budget, [&] {
            now = read_counter(cluster, node, dm);
            return now >= first + COUNT_STEPS;
        });
    }
    const uint64_t k = calibrate.polls;
    if (calibrate.done) {
        // K + 1 more pauses before the hold, so the held count clearly exceeds the first count after the restart,
        // which comes at most one pause after the final code. Each pause reads the counter like a calibration poll,
        // since on ttsim a read also clocks the chip.
        uint64_t polls = 0;
        poll_until(cluster, h.backend(), budget, [&] {
            read_counter(cluster, node, dm);
            return polls++ > k;
        });
    }
    guard.hold();
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "after hold", show)) << xy(node);
    }
    Slots slots = read_slots(cluster, node);
    char letter = check_node(node, slots, 1U << dm, BRINGUP_DM_MODE_COUNT, why);
    if (show || letter != 'P') {
        print_node_slots(node, slots, 1U << dm);
    }
    if (!calibrate.done) {
        why.push_back(fmt::format(
            "{} DM{}: counter went {} -> {}, not up by {} ({} polls)",
            xy(node),
            dm,
            first,
            now,
            COUNT_STEPS,
            calibrate.polls));
        fail_all(why);
        return first_bad(letter, 'F');
    }

    // Held: K pauses (at least the calibration window), then the counter must still equal its value at the hold.
    const uint64_t held = read_counter(cluster, node, dm);
    uint64_t last = held;
    uint64_t polls = 0;
    poll_until(cluster, h.backend(), budget, [&] {
        last = read_counter(cluster, node, dm);
        return ++polls > k;
    });
    if (last != held) {
        why.push_back(fmt::format("{} DM{}: counter moved while held: {} -> {}", xy(node), dm, held, last));
        letter = first_bad(letter, 'F');
    }

    // Run 2: zero the slots while held, release, and expect a fresh start: the alive and final codes again, then a
    // count above 0 and below the held value.
    clear_slots(cluster, node);
    guard.release();
    const SlotWait restart = wait_slot_final(cluster, h.backend(), budget, node, dm);
    uint64_t again = 0;
    PollResult counting;
    if (restart.finished) {
        counting = poll_until(cluster, h.backend(), budget, [&] {
            again = read_counter(cluster, node, dm);
            return again != 0;
        });
    }
    guard.hold();
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "after the second hold", show)) << xy(node);
    }
    slots = read_slots(cluster, node);
    letter = first_bad(letter, check_node(node, slots, 1U << dm, BRINGUP_DM_MODE_COUNT, why));
    if (restart.finished && !counting.done) {
        why.push_back(fmt::format("{} DM{}: no count after the restart", xy(node), dm));
        letter = first_bad(letter, 'F');
    } else if (counting.done && again >= held) {
        why.push_back(
            fmt::format("{} DM{}: count {} after the restart is not below the held {}", xy(node), dm, again, held));
        letter = first_bad(letter, 'F');
    }
    log_line(
        "DM{} on {}: {} (K = {} polls for {} -> {} in {:.3f} s; held at {}; restarted at {})",
        dm,
        xy(node),
        letter,
        k,
        first,
        now,
        calibrate.seconds,
        held,
        again);
    fail_all(why);
    return letter;
}

// L3.3 phase: all 8 DMs of each target counting at once. Every other Tensix node, and on the emulator every DE, is
// released too, with park mode words, and must show a park report: on the emulator ALL_NEO_DMS is chip-wide, and ttsim
// releases the Tensix nodes one by one.
void all_dms_phase(
    Harness& h,
    const WaitBudget& budget,
    const std::vector<CoreCoord>& targets,
    const std::string& phase,
    GridLetters& letters) {
    tt::umd::Cluster& cluster = h.cluster();
    const bool chip_wide = !h.is_ttsim();
    std::set<XY> target_keys;
    for (const CoreCoord& node : targets) {
        target_keys.insert(key(node));
    }
    // Emulator: the chip-wide release also starts every DE DM at L1[0], so each DE runs the stub in park mode too; the
    // code at its L1[0] never changes after its DMs ran it (a DM may keep old code in its caches after a rewrite).
    std::vector<CoreCoord> reached = h.tensix();
    if (chip_wide) {
        reached.insert(reached.end(), h.de().begin(), h.de().end());
    }
    const OnScopeExit park([&] {
        for (const CoreCoord& node : reached) {
            park_dm_modes(cluster, node);
        }
    });
    for (const CoreCoord& node : reached) {
        if (!stub_ready(cluster, node)) {
            return;
        }
    }
    for (const CoreCoord& node : reached) {
        const bool target = target_keys.contains(key(node));
        write_dm_modes(cluster, node, modes_for(ALL_DMS, target ? BRINGUP_DM_MODE_COUNT : BRINGUP_DM_MODE_PARK, 0));
        clear_slots(cluster, node);
        // Emulator: the host waits for each parked node's park echoes just before the hold, so no DM is mid-store then
        // (holding a DM mid-store trips a simulation assertion).
        for (uint32_t dm = 0; chip_wide && !target && dm < 8; dm++) {
            set_echo_sentinel(cluster, node, dm);
        }
    }
    // On the emulator one node's ALL_NEO_DMS command covers the chip; on ttsim the guard covers every node.
    DmHoldGuard guard(cluster, chip_wide ? std::vector<CoreCoord>{h.n0()} : reached);
    log_line(
        "{}: all DMs counting on {} node(s); {} other node(s) parked",
        phase,
        targets.size(),
        reached.size() - targets.size());

    std::vector<Slots> slots(targets.size());
    const auto read_targets = [&] {
        for (size_t i = 0; i < targets.size(); i++) {
            slots[i] = read_slots(cluster, targets[i]);
        }
    };
    const auto counters = [&] {
        std::vector<std::array<uint64_t, 8>> out(targets.size());
        for (size_t i = 0; i < targets.size(); i++) {
            for (uint32_t dm = 0; dm < 8; dm++) {
                out[i][dm] = slots[i][dm].counter();
            }
        }
        return out;
    };

    if (h.is_ttsim()) {
        for (const CoreCoord& node : reached) {
            EXPECT_TRUE(ttsim_running_is(h, node, 0, "before release", key(node) == key(h.n0()))) << xy(node);
        }
    }
    guard.release();
    if (h.is_ttsim()) {
        for (const CoreCoord& node : reached) {
            EXPECT_TRUE(ttsim_running_is(h, node, ALL_DMS, "after release", key(node) == key(h.n0()))) << xy(node);
        }
    }
    const PollResult started = poll_until(cluster, h.backend(), budget, [&] {
        read_targets();
        for (const Slots& node_slots : slots) {
            for (uint32_t dm = 0; dm < 8; dm++) {
                if (node_slots[dm].at(BRINGUP_OFF_FINAL) == 0) {
                    return false;
                }
            }
        }
        return true;
    });
    const std::vector<std::array<uint64_t, 8>> first = counters();
    PollResult calibrate;
    if (started.done) {
        calibrate = poll_until(cluster, h.backend(), budget, [&] {
            read_targets();
            const std::vector<std::array<uint64_t, 8>> now = counters();
            for (size_t i = 0; i < targets.size(); i++) {
                for (uint32_t dm = 0; dm < 8; dm++) {
                    if (now[i][dm] < first[i][dm] + COUNT_STEPS) {
                        return false;
                    }
                }
            }
            return true;
        });
    }
    const std::vector<std::array<uint64_t, 8>> ran = counters();
    // Emulator: every parked DM stores its park echo before the chip-wide hold, so no DM is held mid-store. A missing
    // echo is reported by the park check below, not by the targets.
    if (chip_wide) {
        poll_until(cluster, h.backend(), budget, [&] {
            for (const CoreCoord& node : reached) {
                if (target_keys.contains(key(node))) {
                    continue;
                }
                const Slots parked = read_slots(cluster, node);
                for (uint32_t dm = 0; dm < 8; dm++) {
                    if (parked[dm].at(BRINGUP_OFF_MODE_ECHO) == ECHO_SENTINEL) {
                        return false;
                    }
                }
            }
            return true;
        });
    }
    guard.hold();
    if (h.is_ttsim()) {
        for (const CoreCoord& node : reached) {
            EXPECT_TRUE(ttsim_running_is(h, node, 0, "after hold", key(node) == key(h.n0()))) << xy(node);
        }
    }
    log_line(
        "{}: finals after {} polls; K = {} polls ({:.3f} s) for {} increments on every DM",
        phase,
        started.polls,
        calibrate.polls,
        calibrate.seconds,
        COUNT_STEPS);

    // Held: K pauses, then the counters must equal their values at the hold (counters only grow).
    // On the emulator, which cannot read the reset state back, this is the only proof of the hold.
    read_targets();
    const std::vector<std::array<uint64_t, 8>> held = counters();
    if (calibrate.done) {
        uint64_t polls = 0;
        poll_until(cluster, h.backend(), budget, [&] {
            read_targets();
            return ++polls > calibrate.polls;
        });
    }
    const std::vector<std::array<uint64_t, 8>> after = counters();

    for (size_t i = 0; i < targets.size(); i++) {
        const CoreCoord& node = targets[i];
        std::vector<std::string> why;
        char letter = check_node(node, slots[i], ALL_DMS, BRINGUP_DM_MODE_COUNT, why);
        for (uint32_t dm = 0; dm < 8; dm++) {
            if (ran[i][dm] < first[i][dm] + COUNT_STEPS) {
                why.push_back(fmt::format(
                    "{} DM{}: counter went {} -> {}, not up by {}",
                    xy(node),
                    dm,
                    first[i][dm],
                    ran[i][dm],
                    COUNT_STEPS));
                letter = first_bad(letter, 'F');
            }
        }
        for (uint32_t dm = 0; dm < 8; dm++) {
            if (after[i][dm] != held[i][dm]) {
                why.push_back(fmt::format(
                    "{} DM{}: counter moved while held: {} -> {}", xy(node), dm, held[i][dm], after[i][dm]));
                letter = first_bad(letter, 'F');
            }
        }
        if (key(node) == key(h.n0()) || letter != 'P') {
            print_node_slots(node, slots[i], ALL_DMS);
        }
        fail_all(why);
        char& grid = letters[key(node)];
        grid = grid == 0 ? letter : first_bad(grid, letter);
        record_letter(phase, node, letter);
    }

    // The parked nodes, and on the emulator the DEs, must show a park report from every DM.
    for (const CoreCoord& node : reached) {
        if (target_keys.contains(key(node))) {
            continue;
        }
        const Slots parked = read_slots(cluster, node);
        std::vector<std::string> why;
        const char letter = check_node(node, parked, ALL_DMS, BRINGUP_DM_MODE_PARK, why);
        if (letter != 'P') {
            print_node_slots(node, parked, ALL_DMS);
        }
        fail_all(why);
        record_letter(phase + "_parked", node, letter);
    }
}

// L2_3: one byte (sb) or half-word (sh) store of the partial mode, as dm_stub.S makes it in each line.
struct PartialStore {
    uint32_t offset;  // from the start of the line
    uint32_t bytes;   // 1 for sb, 2 for sh
    uint32_t reg;     // the register; the store keeps its low bytes
};

constexpr std::array<PartialStore, 12> PARTIAL_STORES = {{
    {0x04, 1, BRINGUP_PARTIAL_B0},
    {0x09, 1, BRINGUP_PARTIAL_B1},
    {0x0E, 1, BRINGUP_PARTIAL_B2},
    {0x13, 1, BRINGUP_PARTIAL_B3},
    {0x14, 2, BRINGUP_PARTIAL_H0},
    {0x1A, 2, BRINGUP_PARTIAL_H1},
    {0x1C, 1, BRINGUP_PARTIAL_B0},
    {0x1D, 1, BRINGUP_PARTIAL_B1},
    {0x1E, 1, BRINGUP_PARTIAL_B2},
    {0x1F, 1, BRINGUP_PARTIAL_B3},
    {0x20, 2, BRINGUP_PARTIAL_H0},
    {0x22, 2, BRINGUP_PARTIAL_H1},
}};

// Host-written word in every window before a release: a different byte per lane, none 0x00, 0xFF, a stored byte or
// a register byte, so a lane swap, an extended store or a too-wide store changes a byte that must keep it.
constexpr uint32_t PARTIAL_BACKGROUND = 0x1E2D3C4B;
constexpr size_t PARTIAL_LINE_WORDS = BRINGUP_PARTIAL_LINE / sizeof(uint32_t);
constexpr size_t PARTIAL_WINDOW_WORDS = BRINGUP_PARTIAL_STRIDE / sizeof(uint32_t);
constexpr size_t PARTIAL_NODE_WORDS = 8 * PARTIAL_WINDOW_WORDS;

// The words of one line after the partial stores.
std::array<uint32_t, PARTIAL_LINE_WORDS> partial_line_expected() {
    std::array<uint32_t, PARTIAL_LINE_WORDS> words{};
    words.fill(PARTIAL_BACKGROUND);
    for (const PartialStore& store : PARTIAL_STORES) {
        for (uint32_t b = 0; b < store.bytes; b++) {
            const uint32_t at = store.offset + b;
            const uint32_t shift = 8 * (at % sizeof(uint32_t));
            uint32_t& word = words.at(at / sizeof(uint32_t));
            word = (word & ~(0xFFU << shift)) | (((store.reg >> (8 * b)) & 0xFFU) << shift);
        }
    }
    return words;
}

// Byte lanes where two words differ, as "0,2".
std::string lanes_differ(uint32_t a, uint32_t b) {
    std::string out;
    for (uint32_t lane = 0; lane < sizeof(uint32_t); lane++) {
        if (((a ^ b) >> (8 * lane) & 0xFFU) != 0) {
            out += fmt::format("{}{}", out.empty() ? "" : ",", lane);
        }
    }
    return out;
}

// Letters for the windows of one node after DM dm ran: its uncached line, its cached line, and every other window.
struct PartialLetters {
    char uncached = 'P';
    char cached = 'P';
    char others = 'P';
};

// F for a wrong word in DM dm's window, W for a changed word in another DM's window. Each reason goes to why.
PartialLetters check_partial_windows(
    const CoreCoord& node, uint32_t dm, const std::vector<uint32_t>& actual, std::vector<std::string>& why) {
    const std::array<uint32_t, PARTIAL_LINE_WORDS> stored = partial_line_expected();
    PartialLetters letters;
    size_t stray = 0;
    for (size_t i = 0; i < actual.size(); i++) {
        const size_t window = i / PARTIAL_WINDOW_WORDS;
        const size_t line = (i % PARTIAL_WINDOW_WORDS) / PARTIAL_LINE_WORDS;
        const bool own = window == dm;
        const uint32_t expected = own ? stored[i % PARTIAL_LINE_WORDS] : PARTIAL_BACKGROUND;
        if (actual[i] == expected) {
            continue;
        }
        const uint64_t addr = BRINGUP_PARTIAL_BASE + (i * sizeof(uint32_t));
        if (own) {
            (line == 0 ? letters.uncached : letters.cached) = 'F';
        } else {
            letters.others = 'W';
        }
        const std::string where = own ? fmt::format(
                                            "{} line +{:#04x}",
                                            line == 0 ? "uncached" : "cached",
                                            (i % PARTIAL_LINE_WORDS) * sizeof(uint32_t))
                                      : fmt::format(
                                            "window of DM{} +{:#04x}, which DM{} must not touch",
                                            window,
                                            (i % PARTIAL_WINDOW_WORDS) * sizeof(uint32_t),
                                            dm);
        if (own || stray++ < 4) {
            why.push_back(fmt::format(
                "{} DM{} {} (L1 {:#x}): expected {:#010x}, read {:#010x}, wrong lanes {}",
                xy(node),
                dm,
                where,
                addr,
                expected,
                actual[i],
                lanes_differ(expected, actual[i])));
        }
    }
    if (stray > 4) {
        why.push_back(fmt::format("{} DM{}: {} changed words in other windows in all", xy(node), dm, stray));
    }
    return letters;
}

// L2.3 on one node: DM dm alone in partial mode. Then its slot, and every byte of the node's 8 windows, are checked.
char partial_words_on(Harness& h, const WaitBudget& budget, const CoreCoord& node, uint32_t dm) {
    tt::umd::Cluster& cluster = h.cluster();
    const bool show = key(node) == key(h.n0());
    const OnScopeExit park([&] { park_dm_modes(cluster, node); });
    if (!stub_ready(cluster, node)) {
        return 'F';
    }
    write_dm_modes(cluster, node, modes_for(1U << dm, BRINGUP_DM_MODE_PARTIAL, BRINGUP_DM_MODE_PARK));
    // The background goes into all 8 windows and is read back, so a store into another DM's window shows too.
    const std::vector<uint32_t> background(PARTIAL_NODE_WORDS, PARTIAL_BACKGROUND);
    write_words(cluster, node, BRINGUP_PARTIAL_BASE, background);
    std::vector<uint32_t> actual(PARTIAL_NODE_WORDS, 0);
    read_words(cluster, node, BRINGUP_PARTIAL_BASE, actual);
    if (actual != background) {
        ADD_FAILURE() << xy(node) << ": the partial-word windows do not read back the background";
        return 'F';
    }
    clear_slots(cluster, node);
    DmHoldGuard guard(cluster, node, dm);
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "before release", show)) << xy(node);
    }
    guard.release();
    const SlotWait wait = wait_slot_final(cluster, h.backend(), budget, node, dm);
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 1U << dm, "after release", show)) << xy(node);
    }
    guard.hold();
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_running_is(h, node, 0, "after hold", show)) << xy(node);
    }

    const Slots slots = read_slots(cluster, node);
    std::vector<std::string> why;
    const char report = check_node(node, slots, 1U << dm, BRINGUP_DM_MODE_PARTIAL, why);
    if (show || report != 'P') {
        print_node_slots(node, slots, 1U << dm);
    }
    // Read even without a final code, so each line still gets its own letter.
    read_words(cluster, node, BRINGUP_PARTIAL_BASE, actual);
    const PartialLetters windows = check_partial_windows(node, dm, actual, why);
    const char letter = first_bad(first_bad(first_bad(report, windows.uncached), windows.cached), windows.others);
    if (show || letter != 'P') {
        for (size_t line = 0; line < 2; line++) {
            const size_t first = (dm * PARTIAL_WINDOW_WORDS) + (line * PARTIAL_LINE_WORDS);
            log_line(
                "{} DM{} window line {}: {:08x}",
                xy(node),
                dm,
                line,
                fmt::join(actual.begin() + first, actual.begin() + first + PARTIAL_LINE_WORDS, " "));
        }
    }
    log_line(
        "DM{} on {}: {} (report {}, uncached line {}, cached line {}, other windows {}; final at poll {}, {:.3f} s)",
        dm,
        xy(node),
        letter,
        report,
        windows.uncached,
        windows.cached,
        windows.others,
        wait.final_poll ? std::to_string(*wait.final_poll) : "-",
        wait.seconds);
    record_letter(fmt::format("DM{}_uncached", dm), node, windows.uncached);
    record_letter(fmt::format("DM{}_cached", dm), node, windows.cached);
    fail_all(why);
    return letter;
}

}  // namespace

// Release DM0 of the first single-DM node (N0) in report mode and check slot 0; every other slot must stay zero.
void l3_0_canary_dm0(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    // A per-DM command must not reach a DE (one for (1,1) on 2x3_DISPATCH does), so the node comes from
    // single_dm_nodes.
    const SingleDmNodes nodes = single_dm_nodes(h);
    ASSERT_FALSE(nodes.run.empty()) << "no Tensix node where one DM can be released alone";
    const CoreCoord node = nodes.run.front();
    constexpr uint32_t dm = 0;
    const WaitBudget budget = wait_budget();
    // Declared before the stub check and the guard, so on every exit the mode words end parked.
    const OnScopeExit park([&] { park_dm_modes(cluster, node); });

    const StubCheck load = ensure_dm_stub_loaded(cluster, node);
    ASSERT_EQ(load.mismatches, 0U) << load.first_mismatch;
    const StubCheck code = verify_dm_stub(cluster, node);
    ASSERT_EQ(code.mismatches, 0U) << code.first_mismatch;

    // Report mode for every DM, and empty slots.
    write_dm_modes(cluster, node, {});
    write_words(cluster, node, BRINGUP_SLOT_BASE, std::vector<uint32_t>(BRINGUP_NUM_SLOTS * BRINGUP_SLOT_BYTES / 4, 0));
    set_echo_sentinel(cluster, node, dm);

    if (h.is_ttsim()) {
        EXPECT_TRUE(log_dm_held(h, node, "before release", dm)) << "DM0 is not held before the release";
    }
    DmHoldGuard guard(cluster, node, dm);
    log_line("releasing DM{} on {}", dm, xy(node));
    release_dm(cluster, node, dm);
    const SlotWait wait = wait_slot_final(cluster, h.backend(), budget, node, dm);
    log_line(
        "wait: finished={} polls={} alive at poll {} final at poll {} ({:.3f} s)",
        wait.finished,
        wait.polls,
        wait.alive_poll ? std::to_string(*wait.alive_poll) : "-",
        wait.final_poll ? std::to_string(*wait.final_poll) : "-",
        wait.seconds);
    const Slots slots = read_slots(cluster, node);
    if (h.is_ttsim()) {
        EXPECT_FALSE(log_dm_held(h, node, "after release", dm)) << "DM0 is still held after the release";
    }
    guard.hold();
    if (h.is_ttsim()) {
        EXPECT_TRUE(log_dm_held(h, node, "after hold", dm)) << "DM0 is not held after the hold";
    }

    for (uint32_t i = 0; i < slots.size(); i++) {
        if (i == dm || !slots[i].is_zero()) {
            print_slot(node, i, slots[i]);
        }
    }
    std::vector<std::string> why;
    char letter = check_dm_report(slots[dm], DmExpect{.dm = dm}, why);
    for (uint32_t i = 0; i < slots.size(); i++) {
        if (i != dm && !slots[i].is_zero()) {
            why.push_back(fmt::format("slot {} changed", i));
            letter = letter == 'P' ? 'W' : letter;
        }
    }
    for (const std::string& reason : why) {
        ADD_FAILURE() << reason;
    }
    EXPECT_TRUE(wait.finished) << "slot " << dm << " final word stayed 0 after " << wait.polls << " polls";
    record_letter(fmt::format("DM{}", dm), node, letter);
}

// L2.3 sits in this file because it runs the DM stub. Every DM of N0 in turn, then DM0 on every other node.
void l2_3_partial_words(Harness& h) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    ASSERT_FALSE(nodes.run.empty()) << "no Tensix node where one DM can be released alone";
    GridLetters letters;
    for (const CoreCoord& node : nodes.blocked) {
        log_line("partial words on {}: {}", xy(node), nodes.blocked_reason);
        letters[key(node)] = 'S';
        record_letter("DM0", node, 'S');
    }
    for (size_t i = 0; i < nodes.run.size(); i++) {
        const CoreCoord& node = nodes.run[i];
        char& grid = letters[key(node)];
        for (uint32_t dm = 0; dm < (i == 0 ? 8U : 1U); dm++) {
            const char letter = partial_words_on(h, budget, node, dm);
            record_letter(fmt::format("DM{}", dm), node, letter);
            grid = grid == 0 ? letter : first_bad(grid, letter);
        }
    }
    print_grid("L2_3 partial words (sb, sh): every DM on N0, DM0 elsewhere", letters);
}

void l3_1_start_one_dm(Harness& h, uint32_t dm) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    const std::string core = fmt::format("DM{}", dm);
    GridLetters letters;
    for (const CoreCoord& node : nodes.blocked) {
        log_line("{} on {}: {}", core, xy(node), nodes.blocked_reason);
        letters[key(node)] = 'S';
        record_letter(core, node, 'S');
    }
    for (const CoreCoord& node : nodes.run) {
        const char letter = start_one_dm_on(h, budget, node, dm);
        letters[key(node)] = letter;
        record_letter(core, node, letter);
    }
    print_grid(fmt::format("L3_1 {} alone, report mode", core), letters);
}

void l3_2_hold_and_restart(Harness& h, uint32_t dm) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    const std::string core = fmt::format("DM{}", dm);
    GridLetters letters;
    for (const CoreCoord& node : nodes.blocked) {
        log_line("{} on {}: {}", core, xy(node), nodes.blocked_reason);
        letters[key(node)] = 'S';
        record_letter(core, node, 'S');
    }
    for (const CoreCoord& node : nodes.run) {
        const char letter = hold_and_restart_on(h, budget, node, dm);
        letters[key(node)] = letter;
        record_letter(core, node, letter);
    }
    print_grid(fmt::format("L3_2 {} hold and restart, count mode", core), letters);
}

void l3_3_all_dms_together(Harness& h) {
    const WaitBudget budget = wait_budget();
    GridLetters letters;
    all_dms_phase(h, budget, {h.n0()}, "all_dms_one_node", letters);
    if (h.tensix().size() > 1) {
        all_dms_phase(h, budget, h.tensix(), "all_dms_every_node", letters);
    } else {
        log_line("one Tensix node: the every-node phase is the same as the one-node phase");
    }
    print_grid("L3_3 all DMs together, count mode", letters);
}

}  // namespace quasar_bringup
