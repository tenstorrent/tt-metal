// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 4: the TRISCs.

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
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
#include "l4_trisc.hpp"
#include "layers.hpp"

namespace quasar_bringup {

namespace {

using XY = std::pair<size_t, size_t>;
using TriscCounters = std::array<uint64_t, BRINGUP_NUM_TRISCS>;

XY key(const CoreCoord& node) { return {node.x, node.y}; }

// ttsim: the tile reset register with every DM held (bits 16-19 always read 0xF, as observed).
constexpr uint64_t TTSIM_TILE_RESET_DMS_HELD = 0xF0000;
// Increments each counting TRISC must show while it runs (L4.3).
constexpr uint64_t COUNT_STEPS = 3;
constexpr uint32_t ALL_TRISCS = (1U << BRINGUP_NUM_TRISCS) - 1;
// Not a mode: written to the mode echo word of a report-mode target before its release, so a missing echo store fails.
constexpr uint32_t ECHO_SENTINEL = 0xEC40EC40;
// L4_0: polls after the coarse release during which no TRISC slot may change.
constexpr uint64_t GUARD_POLLS = 16;

// Emulator: the coarse Tensix release is chip-wide and stays released, so it is sent once per process.
bool g_coarse_released = false;

uint32_t trisc_slot(uint32_t k) { return BRINGUP_TRISC_SLOT_FIRST + k; }

// Keeps the first letter that is not P.
char first_bad(char current, char next) { return current == 'P' ? next : current; }

void fail_all(const std::vector<std::string>& why) {
    for (const std::string& reason : why) {
        ADD_FAILURE() << reason;
    }
}

// ttsim only: a TRISC release or hold must leave the tile reset register as it is with every DM held, bits 11-14
// (DM3-DM6) included. Logs the raw value when it differs, or when always_log is set.
bool ttsim_dms_held(Harness& h, const CoreCoord& node, std::string_view when, bool always_log) {
    const uint64_t raw = read64_ttsim_tile_reset(h.cluster(), node);
    if (raw != TTSIM_TILE_RESET_DMS_HELD || always_log) {
        log_line("ttsim {} {}: tile reset {:#018x}, expected {:#018x}", xy(node), when, raw, TTSIM_TILE_RESET_DMS_HELD);
    }
    return raw == TTSIM_TILE_RESET_DMS_HELD;
}

}  // namespace

// Whether SOFT_RESET_0 of every engine of node reads value; each engine that does not goes to why.
bool soft_reset0_reads(
    tt::umd::Cluster& cluster,
    const CoreCoord& node,
    uint32_t value,
    std::string_view when,
    bool always_log,
    std::vector<std::string>& why) {
    std::array<uint32_t, BRINGUP_NUM_ENGINES> read{};
    bool ok = true;
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        read[engine] = read_soft_reset0(cluster, node, engine);
        if (read[engine] != value) {
            why.push_back(fmt::format(
                "{} engine {} SOFT_RESET_0 {}: expected {:#x}, read {:#x}",
                xy(node),
                engine,
                when,
                value,
                read[engine]));
            ok = false;
        }
    }
    if (!ok || always_log) {
        log_line("{} SOFT_RESET_0 engines 0-3 {}: {:#06x}", xy(node), when, fmt::join(read, " "));
    }
    return ok;
}

namespace {

// Loads (or re-checks) the TRISC copies; false, with a failure, if any byte differs. Nothing is released on false.
bool trisc_stubs_ready(tt::umd::Cluster& cluster, const CoreCoord& node) {
    const StubCheck load = ensure_trisc_stubs_loaded(cluster, node);
    if (load.mismatches == 0) {
        return true;
    }
    ADD_FAILURE() << xy(node) << ": TRISC stubs do not read back: " << load.first_mismatch;
    return false;
}

}  // namespace

// Gate before an L4 release: on every Tensix node the TRISC copies read back, the modes are parked and SOFT_RESET_0
// reads 0x7800 (else fail, hold, re-read). Then the emulator coarse release, once. False: release nothing.
bool triscs_ready(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    for (const CoreCoord& node : h.tensix()) {
        if (!trisc_stubs_ready(cluster, node)) {
            return false;
        }
        park_trisc_modes(cluster, node);
        std::vector<std::string> why;
        if (!soft_reset0_reads(cluster, node, BRINGUP_SOFT_RESET_0_TRISC_MASK, "before the test", false, why)) {
            fail_all(why);
            hold_all_triscs(cluster, node);
            std::vector<std::string> again;
            if (!soft_reset0_reads(cluster, node, BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the hold", true, again)) {
                fail_all(again);
                return false;
            }
        }
    }
    if (h.backend() == Backend::AETHER && !g_coarse_released) {
        coarse_tensix_release(cluster, h.backend(), h.n0());
        g_coarse_released = true;
    }
    return true;
}

TriscExpect trisc_expect(uint32_t k, bool override, uint32_t mode) {
    return TriscExpect{
        .k = k,
        .marker = trisc_marker(k, override),
        .start_pc = static_cast<uint32_t>(trisc_stub_addr(k, override)),
        .mode = mode,
    };
}

namespace {

// Letter for one node: check_trisc_report for each TRISC in triscs (bit k = TRISC k), then W for any other slot that
// is not zero, DM slots included.
char check_trisc_node(
    const CoreCoord& node,
    const Slots& slots,
    uint32_t triscs,
    bool override,
    uint32_t mode,
    std::vector<std::string>& why) {
    char letter = 'P';
    for (uint32_t i = 0; i < slots.size(); i++) {
        const uint32_t k = i - BRINGUP_TRISC_SLOT_FIRST;
        if (i >= BRINGUP_TRISC_SLOT_FIRST && ((triscs >> k) & 1U) != 0) {
            std::vector<std::string> reasons;
            letter = first_bad(letter, check_trisc_report(slots[i], trisc_expect(k, override, mode), reasons));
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

// Prints the slots of triscs and every other slot that is not zero.
void print_node_slots(const CoreCoord& node, const Slots& slots, uint32_t triscs) {
    for (uint32_t i = 0; i < slots.size(); i++) {
        const bool target = i >= BRINGUP_TRISC_SLOT_FIRST && ((triscs >> (i - BRINGUP_TRISC_SLOT_FIRST)) & 1U) != 0;
        if (target || !slots[i].is_zero()) {
            print_slot(node, i, slots[i]);
        }
    }
}

}  // namespace

// Start registers of TRISC k: its override copy, or the RTL default. False, with a failure, if they do not read back.
bool start_from(tt::umd::Cluster& cluster, const CoreCoord& node, uint32_t k, bool override) {
    const auto pc = static_cast<uint32_t>(trisc_stub_addr(k, override));
    set_trisc_start(cluster, node, k, override ? std::optional<uint32_t>(pc) : std::nullopt);
    const TriscStart start = read_trisc_start(cluster, node, k);
    const uint32_t expected_pc = override ? pc : 0;
    if (start.override == override && start.pc == expected_pc) {
        return true;
    }
    ADD_FAILURE()
        << xy(node) << " TRISC" << k << " start registers read back pc "
        << fmt::format(
               "{:#x} override {}, expected pc {:#x} override {}", start.pc, start.override, expected_pc, override);
    return false;
}

namespace {

// L4.1 on one node: TRISC k alone in report mode, from its default copy (the RTL start address) or its override copy.
char one_trisc_on(Harness& h, const WaitBudget& budget, const CoreCoord& node, uint32_t k, bool override) {
    tt::umd::Cluster& cluster = h.cluster();
    const bool show = key(node) == key(h.n0());
    const uint32_t engine = k / 4;
    const uint32_t slot = trisc_slot(k);
    // Declared before the guard, so on every exit TRISC k is held first; then its start registers are reset, the mode
    // words parked and the slots cleared.
    const OnScopeExit restore([&] {
        set_trisc_start(cluster, node, k, std::nullopt);
        park_trisc_modes(cluster, node);
        clear_slots(cluster, node);
    });
    std::array<uint32_t, BRINGUP_NUM_TRISCS> modes{};
    modes.fill(BRINGUP_TRISC_MODE_PARK);
    modes[k] = BRINGUP_TRISC_MODE_REPORT;
    write_trisc_modes(cluster, node, modes);
    clear_slots(cluster, node);
    write32(
        cluster,
        node,
        BRINGUP_SLOT_BASE + (uint64_t{slot} * BRINGUP_SLOT_BYTES) + BRINGUP_OFF_MODE_ECHO,
        ECHO_SENTINEL);
    if (show) {
        log_line("TRISC{} on {}: start registers for the {} copy", k, xy(node), override ? "override" : "default");
    }
    if (!start_from(cluster, node, k, override)) {
        return 'F';
    }

    std::vector<std::string> why;
    TriscHoldGuard guard(cluster, {node}, k);
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_dms_held(h, node, "before release", show)) << xy(node);
    }
    guard.release();
    const uint32_t released = read_soft_reset0(cluster, node, engine);
    const SlotWait wait = wait_slot_final(cluster, h.backend(), budget, node, slot);
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_dms_held(h, node, "after release", show)) << xy(node);
    }
    guard.hold();
    const uint32_t held = read_soft_reset0(cluster, node, engine);
    // The hold sets only TRISC k's bit, so any other TRISC left released shows here: hold them all and read again.
    const bool all_held =
        soft_reset0_reads(cluster, node, BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the hold", false, why);
    if (!all_held) {
        hold_all_triscs(cluster, node);
        if (soft_reset0_reads(cluster, node, BRINGUP_SOFT_RESET_0_TRISC_MASK, "after holding every TRISC", true, why)) {
            why.push_back(fmt::format(
                "{} every TRISC held again: SOFT_RESET_0 reads {:#x} on every engine",
                xy(node),
                BRINGUP_SOFT_RESET_0_TRISC_MASK));
        }
    }
    if (h.is_ttsim()) {
        EXPECT_TRUE(ttsim_dms_held(h, node, "after hold", show)) << xy(node);
    }

    const Slots slots = read_slots(cluster, node);
    char letter = check_trisc_node(node, slots, 1U << k, override, BRINGUP_TRISC_MODE_REPORT, why);
    if (!all_held) {
        letter = first_bad(letter, 'F');
    }
    const uint32_t expect_released = BRINGUP_SOFT_RESET_0_TRISC_MASK & ~trisc_reset_bit(k);
    if (released != expect_released || held != BRINGUP_SOFT_RESET_0_TRISC_MASK) {
        why.push_back(fmt::format(
            "{} engine {} SOFT_RESET_0: {:#x} after the release (expected {:#x}), {:#x} after the hold (expected "
            "{:#x})",
            xy(node),
            engine,
            released,
            expect_released,
            held,
            BRINGUP_SOFT_RESET_0_TRISC_MASK));
        letter = first_bad(letter, 'F');
    }
    if (show || letter != 'P') {
        log_line("{} engine {} SOFT_RESET_0: {:#06x} released, {:#06x} held", xy(node), engine, released, held);
        print_node_slots(node, slots, 1U << k);
    }
    log_line(
        "TRISC{} ({} copy) on {}: {} (final at poll {}, {:.3f} s)",
        k,
        override ? "override" : "default",
        xy(node),
        letter,
        wait.final_poll ? std::to_string(*wait.final_poll) : "-",
        wait.seconds);
    fail_all(why);
    return letter;
}

// L4.1 on every Tensix node. TRISC control is a register write, not a per-DM command, so no node is left out.
void one_trisc(Harness& h, uint32_t k, bool override) {
    const WaitBudget budget = wait_budget();
    if (!triscs_ready(h)) {
        return;
    }
    const std::string core = fmt::format("TRISC{}", k);
    GridLetters letters;
    for (const CoreCoord& node : h.tensix()) {
        const char letter = one_trisc_on(h, budget, node, k, override);
        letters[key(node)] = letter;
        record_letter(core, node, letter);
    }
    print_grid(
        fmt::format("L4_1 {} alone from its {} copy, report mode", core, override ? "override" : "default"), letters);
}

// Counters of the 16 TRISC slots.
TriscCounters trisc_counters(const Slots& slots) {
    TriscCounters out{};
    for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
        out[k] = slots[trisc_slot(k)].counter();
    }
    return out;
}

// L4.3 phase: all 16 TRISCs of each target counting at once from their override copies. Then held: no counter may
// move. Then started again with cleared slots: the alive and final codes must come back.
void all_triscs_phase(
    Harness& h,
    const WaitBudget& budget,
    const std::vector<CoreCoord>& targets,
    const std::string& phase,
    GridLetters& letters) {
    tt::umd::Cluster& cluster = h.cluster();
    const OnScopeExit restore([&] {
        for (const CoreCoord& node : targets) {
            for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
                set_trisc_start(cluster, node, k, std::nullopt);
            }
            park_trisc_modes(cluster, node);
            clear_slots(cluster, node);
        }
    });
    std::array<uint32_t, BRINGUP_NUM_TRISCS> modes{};
    modes.fill(BRINGUP_TRISC_MODE_COUNT);
    for (const CoreCoord& node : targets) {
        write_trisc_modes(cluster, node, modes);
        clear_slots(cluster, node);
        for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
            if (!start_from(cluster, node, k, true)) {
                return;
            }
        }
    }
    TriscHoldGuard guard(cluster, targets, std::nullopt);
    log_line("{}: all 16 TRISCs counting on {} node(s)", phase, targets.size());

    std::vector<Slots> slots(targets.size());
    const auto read_targets = [&] {
        for (size_t i = 0; i < targets.size(); i++) {
            slots[i] = read_slots(cluster, targets[i]);
        }
    };
    const auto counters = [&] {
        std::vector<TriscCounters> out;
        out.reserve(slots.size());
        for (const Slots& node_slots : slots) {
            out.push_back(trisc_counters(node_slots));
        }
        return out;
    };
    const auto all_final = [&] {
        read_targets();
        for (const Slots& node_slots : slots) {
            for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
                if (node_slots[trisc_slot(k)].at(BRINGUP_OFF_FINAL) == 0) {
                    return false;
                }
            }
        }
        return true;
    };
    std::vector<std::vector<std::string>> why(targets.size());
    const auto check_soft_reset0 = [&](uint32_t value, std::string_view when) {
        for (size_t i = 0; i < targets.size(); i++) {
            soft_reset0_reads(cluster, targets[i], value, when, key(targets[i]) == key(h.n0()), why[i]);
        }
    };
    const auto check_ttsim = [&](std::string_view when) {
        if (h.is_ttsim()) {
            for (const CoreCoord& node : targets) {
                EXPECT_TRUE(ttsim_dms_held(h, node, when, key(node) == key(h.n0()))) << xy(node);
            }
        }
    };

    // Run 1: start, then calibrate K = the polls for COUNT_STEPS increments on every TRISC.
    check_ttsim("before release");
    guard.release();
    check_soft_reset0(0, "after the release");
    const PollResult started = poll_until(cluster, h.backend(), budget, all_final);
    const std::vector<TriscCounters> first = counters();
    PollResult calibrate;
    if (started.done) {
        calibrate = poll_until(cluster, h.backend(), budget, [&] {
            read_targets();
            const std::vector<TriscCounters> now = counters();
            for (size_t i = 0; i < targets.size(); i++) {
                for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
                    if (now[i][k] < first[i][k] + COUNT_STEPS) {
                        return false;
                    }
                }
            }
            return true;
        });
    }
    const std::vector<TriscCounters> ran = counters();
    check_ttsim("after release");
    guard.hold();
    check_soft_reset0(BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the hold");
    check_ttsim("after hold");
    log_line(
        "{}: finals after {} polls; K = {} polls ({:.3f} s) for {} increments on every TRISC",
        phase,
        started.polls,
        calibrate.polls,
        calibrate.seconds,
        COUNT_STEPS);

    // Held: K pauses, then every counter must equal its value at the hold.
    read_targets();
    const std::vector<Slots> run1 = slots;
    const std::vector<TriscCounters> held = counters();
    if (calibrate.done) {
        uint64_t polls = 0;
        poll_until(cluster, h.backend(), budget, [&] {
            read_targets();
            return ++polls > calibrate.polls;
        });
    }
    const std::vector<TriscCounters> after = counters();

    // Run 2: cleared slots, release, and the alive and final codes must come back: a restart, not a resume.
    for (const CoreCoord& node : targets) {
        clear_slots(cluster, node);
    }
    guard.release();
    const PollResult restarted = poll_until(cluster, h.backend(), budget, all_final);
    guard.hold();
    check_soft_reset0(BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the second hold");
    read_targets();
    log_line("{}: after the restart, finals after {} polls ({})", phase, restarted.polls, restarted.done);

    for (size_t i = 0; i < targets.size(); i++) {
        const CoreCoord& node = targets[i];
        char letter = check_trisc_node(node, run1[i], ALL_TRISCS, true, BRINGUP_TRISC_MODE_COUNT, why[i]);
        for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
            // Only after the calibrate step ran: without it ran equals first, and every TRISC would fail here.
            if (started.done && ran[i][k] < first[i][k] + COUNT_STEPS) {
                why[i].push_back(fmt::format(
                    "{} TRISC{}: counter went {} -> {}, not up by {}",
                    xy(node),
                    k,
                    first[i][k],
                    ran[i][k],
                    COUNT_STEPS));
                letter = first_bad(letter, 'F');
            }
            if (after[i][k] != held[i][k]) {
                why[i].push_back(fmt::format(
                    "{} TRISC{}: counter moved while held: {} -> {}", xy(node), k, held[i][k], after[i][k]));
                letter = first_bad(letter, 'F');
            }
        }
        std::vector<std::string> restart_why;
        const char restart = check_trisc_node(node, slots[i], ALL_TRISCS, true, BRINGUP_TRISC_MODE_COUNT, restart_why);
        for (const std::string& reason : restart_why) {
            why[i].push_back("after the restart: " + reason);
        }
        letter = first_bad(letter, restart);
        if (key(node) == key(h.n0()) || letter != 'P') {
            print_node_slots(node, run1[i], ALL_TRISCS);
        }
        if (letter == 'P' && !why[i].empty()) {
            letter = 'F';
        }
        fail_all(why[i]);
        char& grid = letters[key(node)];
        grid = grid == 0 ? letter : first_bad(grid, letter);
        record_letter(phase, node, letter);
    }
}

}  // namespace

// SOFT_RESET_0 reads 0x7800 on every engine as found; then, with the TRISC copies loaded in park mode and every TRISC
// held, the coarse release (emulator only, first time in the process) must start nothing: the TRISC slots stay zero.
void l4_0_guard(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const std::vector<CoreCoord>& nodes = h.tensix();
    const WaitBudget budget = wait_budget();
    // Declared before the guard, so on every exit the TRISCs are held first and the mode words parked after.
    const OnScopeExit park([&] {
        for (const CoreCoord& node : nodes) {
            park_trisc_modes(cluster, node);
        }
    });
    TriscHoldGuard guard(cluster, nodes, std::nullopt);
    std::vector<std::vector<std::string>> why(nodes.size());
    std::vector<char> letter(nodes.size(), 'P');

    // As found: the harness has not written SOFT_RESET_0 on the emulator; on ttsim it wrote 0x7800 at open.
    for (size_t i = 0; i < nodes.size(); i++) {
        const bool show = key(nodes[i]) == key(h.n0());
        if (!soft_reset0_reads(cluster, nodes[i], BRINGUP_SOFT_RESET_0_TRISC_MASK, "as found", show, why[i])) {
            letter[i] = 'F';
        }
        if (show) {
            std::array<uint32_t, BRINGUP_NUM_ENGINES> override{};
            for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
                override[engine] =
                    read32(cluster, nodes[i], BRINGUP_TRISC_PC_OVERRIDE + (uint64_t{engine} * BRINGUP_ENGINE_STRIDE));
            }
            log_line("{} PC_OVERRIDE engines 0-3 as found: {:#x}", xy(nodes[i]), fmt::join(override, " "));
        }
    }
    // The TRISC copies in park mode, so a TRISC that starts early reports and parks.
    const auto fail_every_node = [&] {
        for (const std::vector<std::string>& reasons : why) {
            fail_all(reasons);
        }
    };
    for (size_t i = 0; i < nodes.size(); i++) {
        if (!trisc_stubs_ready(cluster, nodes[i])) {
            fail_every_node();
            return;
        }
        park_trisc_modes(cluster, nodes[i]);
    }
    // Every TRISC held, read back, before anything is released.
    bool held = true;
    for (size_t i = 0; i < nodes.size(); i++) {
        hold_all_triscs(cluster, nodes[i]);
        std::vector<std::string> again;
        if (!soft_reset0_reads(cluster, nodes[i], BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the hold", false, again)) {
            fail_all(again);
            held = false;
        }
    }
    if (!held) {
        fail_every_node();
        return;
    }

    if (h.backend() == Backend::AETHER && g_coarse_released) {
        log_line(
            "emulator: the coarse Tensix release was sent earlier in this process; not sent again, so the watch "
            "only checks that held TRISCs stay still");
    } else if (h.backend() == Backend::AETHER) {
        coarse_tensix_release(cluster, h.backend(), h.n0());
        g_coarse_released = true;
    } else {
        log_line("ttsim: no coarse Tensix reset; SOFT_RESET_0 is the only TRISC gate (read and check only)");
    }
    // No TRISC slot may change while the TRISCs stay held.
    uint64_t polls = 0;
    const PollResult watch = poll_until(cluster, h.backend(), budget, [&] { return ++polls > GUARD_POLLS; });
    for (size_t i = 0; i < nodes.size(); i++) {
        const Slots slots = read_slots(cluster, nodes[i]);
        for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
            if (!slots[trisc_slot(k)].is_zero()) {
                print_slot(nodes[i], trisc_slot(k), slots[trisc_slot(k)]);
                why[i].push_back(fmt::format("{} TRISC{} started while held: its slot changed", xy(nodes[i]), k));
                letter[i] = first_bad(letter[i], 'W');
            }
        }
        if (!soft_reset0_reads(cluster, nodes[i], BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the watch", false, why[i])) {
            letter[i] = first_bad(letter[i], 'F');
        }
    }
    log_line("watched the TRISC slots of {} node(s) for {} polls ({:.3f} s)", nodes.size(), watch.polls, watch.seconds);
    guard.hold();

    GridLetters letters;
    for (size_t i = 0; i < nodes.size(); i++) {
        fail_all(why[i]);
        letters[key(nodes[i])] = letter[i];
        record_letter("trisc_guard", nodes[i], letter[i]);
    }
    print_grid("L4_0 TRISC guard", letters);
}

void l4_1_one_trisc_default(Harness& h, uint32_t k) { one_trisc(h, k, false); }

void l4_1_one_trisc_override(Harness& h, uint32_t k) { one_trisc(h, k, true); }

// All 16 TRISCs one at a time on N0, then all 16 together on N0, then on every Tensix node at once. Override start.
void l4_3_all_triscs(Harness& h) {
    const WaitBudget budget = wait_budget();
    if (!triscs_ready(h)) {
        return;
    }
    GridLetters one_letters;
    char one = 'P';
    for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
        const char letter = one_trisc_on(h, budget, h.n0(), k, true);
        record_letter(fmt::format("one_at_a_time_TRISC{}", k), h.n0(), letter);
        one = first_bad(one, letter);
    }
    one_letters[key(h.n0())] = one;
    print_grid("L4_3 every TRISC of N0 one at a time, report mode", one_letters);

    GridLetters letters;
    all_triscs_phase(h, budget, {h.n0()}, "all_triscs_one_node", letters);
    if (h.tensix().size() > 1) {
        all_triscs_phase(h, budget, h.tensix(), "all_triscs_every_node", letters);
    } else {
        log_line("one Tensix node: the every-node phase is the same as the one-node phase");
    }
    print_grid("L4_3 all TRISCs together, count mode", letters);
}

}  // namespace quasar_bringup
