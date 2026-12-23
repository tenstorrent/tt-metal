// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 5: a whole node, then every node, and the core-side paths (node id, L1 atomics, ports, DM-started TRISCs).

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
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
#include "internal/tt-2xx/quasar/noc/noc_parameters.h"
#include "internal/tt-2xx/quasar/tensix_neo_reg.h"
#include "internal/tt-2xx/tt-2.0.0/meta/registers/tt_rocc_accel_reg.h"
#include "l4_trisc.hpp"
#include "l5_node.hpp"
#include "layers.hpp"

namespace quasar_bringup {

namespace {

// ttsim: bits 16-19 of the tile reset register read 0xF at open and never change (observed).
constexpr uint64_t TTSIM_TILE_RESET_FIXED = 0xF0000;
constexpr uint32_t ALL_DMS = 0xFF;
constexpr uint32_t ALL_TRISCS = (1U << BRINGUP_NUM_TRISCS) - 1;
// TRISC0 of each engine (k = 0, 4, 8, 12).
constexpr uint32_t TRISC0_OF_EACH_ENGINE = 0x1111;
constexpr uint32_t PORT_LINE_WORDS = 16;
// Grendel L2 line (L2_CACHE_LINE_SIZE in quasar/overlay/overlay_addresses.h).
constexpr uint32_t L2_LINE_BYTES = 64;

}  // namespace

char first_bad(char current, char next) { return current == 'P' ? next : current; }

void fail_all(const std::vector<std::string>& why) {
    for (const std::string& reason : why) {
        ADD_FAILURE() << reason;
    }
}

ModesDm dm_modes_all(uint32_t mode) {
    ModesDm modes{};
    modes.fill(mode);
    return modes;
}

namespace {

ModesTrisc trisc_modes_for(uint32_t triscs, uint32_t mode) {
    ModesTrisc modes{};
    for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
        modes[k] = ((triscs >> k) & 1U) != 0 ? mode : BRINGUP_TRISC_MODE_PARK;
    }
    return modes;
}

uint64_t slot_word(uint32_t slot, uint32_t offset) {
    return BRINGUP_SLOT_BASE + (uint64_t{slot} * BRINGUP_SLOT_BYTES) + offset;
}

// Words from BRINGUP_OFF_DATA that a DM mode reports; the rest of the slot must stay zero.
constexpr uint32_t dm_data_words(uint32_t mode, uint32_t dm) {
    switch (mode) {
        case BRINGUP_DM_MODE_NODE_ID: return 1;
        case BRINGUP_DM_MODE_ATOMIC: return dm == 0 ? 2 : 0;
        case BRINGUP_DM_MODE_PORT_READ: return 2;
        case BRINGUP_DM_MODE_START_TRISCS: return 8;
        case BRINGUP_DM_MODE_ROCC: return 6;
        case BRINGUP_DM_MODE_PINGER: return 8;
        case BRINGUP_DM_MODE_PINGER_ATT: return 8;
        case BRINGUP_DM_MODE_MULTICAST: return 4;
        case BRINGUP_DM_MODE_NOC_ATOMIC: return 7;
        default: return 0;
    }
}
// Start-TRISCs reports the most data words; they end inside the slot.
static_assert(BRINGUP_OFF_DATA + (4 * dm_data_words(BRINGUP_DM_MODE_START_TRISCS, 0)) <= BRINGUP_SLOT_BYTES);

uint32_t trisc_data_words(uint32_t mode) {
    return mode == BRINGUP_TRISC_MODE_NODE_ID || mode == BRINGUP_TRISC_MODE_PORT_READ ? 1 : 0;
}

}  // namespace

uint32_t data_word(const Slot& slot, uint32_t index) { return slot.at(BRINGUP_OFF_DATA + (4 * index)); }

namespace {

// ttsim only: whether the tile reset register of node holds the fixed bits plus running in bits 8-15 (a set bit runs
// DM n). Logs the raw value when it does not, or when always_log is set.
bool ttsim_running_is(Harness& h, const CoreCoord& node, uint32_t running, std::string_view when, bool always_log) {
    const uint64_t raw = read64_ttsim_tile_reset(h.cluster(), node);
    const uint64_t expected = TTSIM_TILE_RESET_FIXED | (uint64_t{running} << 8);
    if (raw != expected || always_log) {
        log_line("ttsim {} {}: tile reset {:#018x}, expected {:#018x}", xy(node), when, raw, expected);
    }
    return raw == expected;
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

// Letter for one node: each DM in dms and TRISC in triscs checked in its mode, W for any other slot that is not zero.
char check_slots(
    const CoreCoord& node,
    const Slots& slots,
    uint32_t dms,
    const ModesDm& dm_modes,
    uint32_t triscs,
    const ModesTrisc& trisc_modes,
    std::vector<std::string>& why) {
    char letter = 'P';
    for (uint32_t i = 0; i < slots.size(); i++) {
        std::vector<std::string> reasons;
        const uint32_t k = i - BRINGUP_TRISC_SLOT_FIRST;
        if (i < BRINGUP_TRISC_SLOT_FIRST && ((dms >> i) & 1U) != 0) {
            const DmExpect expect{.dm = i, .mode = dm_modes[i], .data_words = dm_data_words(dm_modes[i], i)};
            letter = first_bad(letter, check_dm_report(slots[i], expect, reasons));
        } else if (i >= BRINGUP_TRISC_SLOT_FIRST && ((triscs >> k) & 1U) != 0) {
            TriscExpect expect = trisc_expect(k, true, trisc_modes[k]);
            expect.data_words = trisc_data_words(trisc_modes[k]);
            letter = first_bad(letter, check_trisc_report(slots[i], expect, reasons));
        } else if (!slots[i].is_zero()) {
            reasons.push_back(fmt::format("slot {} changed", i));
            letter = first_bad(letter, 'W');
        }
        for (const std::string& reason : reasons) {
            why.push_back(fmt::format("{} {}", xy(node), reason));
        }
    }
    return letter;
}

// Prints the slots of the running cores and every other slot that is not zero.
void print_node_slots(const CoreCoord& node, const Slots& slots, uint32_t dms, uint32_t triscs) {
    for (uint32_t i = 0; i < slots.size(); i++) {
        const bool runs = i < BRINGUP_TRISC_SLOT_FIRST ? ((dms >> i) & 1U) != 0
                                                       : ((triscs >> (i - BRINGUP_TRISC_SLOT_FIRST)) & 1U) != 0;
        if (runs || !slots[i].is_zero()) {
            print_slot(node, i, slots[i]);
        }
    }
}

// The value SOFT_RESET_0 reads on every engine once the TRISCs in triscs run; they must be the same TRISCs on each
// engine.
uint32_t soft_reset0_running(uint32_t triscs) {
    const uint32_t per_engine = triscs & 0xF;
    for (uint32_t engine = 1; engine < BRINGUP_NUM_ENGINES; engine++) {
        if (((triscs >> (4 * engine)) & 0xF) != per_engine) {
            throw std::logic_error(fmt::format("TRISC set {:#06x} differs between engines", triscs));
        }
    }
    return BRINGUP_SOFT_RESET_0_TRISC_MASK & ~(per_engine << BRINGUP_SOFT_RESET_0_TRISC_SHIFT);
}

}  // namespace

std::vector<TargetResult> run_cores(Harness& h, const WaitBudget& budget, const CoreRun& run) {
    tt::umd::Cluster& cluster = h.cluster();
    const bool all_dms = !run.lone_dm.has_value();
    // qsr.s1 never sends a chip-wide release (bringup_reset.cpp): every DM of each target gets its own command.
    const bool per_dm_targets = all_dms && h.backend() == Backend::QSR_S1;
    const bool chip_wide = all_dms && !h.is_ttsim() && !per_dm_targets;
    const uint32_t dms = all_dms ? ALL_DMS : (1U << *run.lone_dm);
    const uint32_t triscs = run.host_triscs | run.dm_triscs;
    if (!all_dms && run.targets.size() != 1) {
        throw std::logic_error("a lone-DM run has exactly one target");
    }
    std::set<XY> target_keys;
    std::vector<TargetResult> results;
    for (const CoreCoord& node : run.targets) {
        target_keys.insert(key(node));
        results.push_back(TargetResult{.node = node});
    }
    const auto fail_targets = [&](const std::string& reason) {
        for (TargetResult& result : results) {
            result.letter = 'F';
            result.why.push_back(fmt::format("{} {}", xy(result.node), reason));
        }
        return results;
    };
    // Nodes whose DMs this run releases, for every DM: every Tensix node, and every DE on the emulator (chip-wide) or
    // a DE that is a target on ttsim (L6_4). A DE that is not a target runs the stub in park mode, so the code at its
    // L1[0] never changes after its DMs ran it (a DM may keep old code in its caches after a rewrite). On qsr.s1 only
    // the targets are reached.
    std::vector<CoreCoord> reached = all_dms && !per_dm_targets ? h.tensix() : run.targets;
    for (const CoreCoord& de : h.de()) {
        if (all_dms && !per_dm_targets && (chip_wide || target_keys.contains(key(de)))) {
            reached.push_back(de);
        }
    }
    const ModesDm parked = dm_modes_all(BRINGUP_DM_MODE_PARK);
    const OnScopeExit restore([&] {
        for (const CoreCoord& node : reached) {
            if (triscs != 0 && target_keys.contains(key(node))) {
                for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
                    set_trisc_start(cluster, node, k, std::nullopt);
                }
            }
            park_dm_modes(cluster, node);
            park_trisc_modes(cluster, node);
            clear_slots(cluster, node);
        }
    });
    for (const CoreCoord& node : reached) {
        if (!stub_ready(cluster, node)) {
            return fail_targets("DM stub not ready; nothing released");
        }
    }
    if (triscs != 0 && !triscs_ready(h)) {
        return fail_targets("TRISC gate failed; nothing released");
    }
    for (const CoreCoord& node : reached) {
        const bool target = target_keys.contains(key(node));
        write_dm_modes(cluster, node, target ? run.dm_modes : parked);
        clear_slots(cluster, node);
        for (uint32_t dm = 0; dm < 8; dm++) {
            if (((dms >> dm) & 1U) != 0) {
                write32(cluster, node, slot_word(dm, BRINGUP_OFF_MODE_ECHO), ECHO_SENTINEL);
                const uint32_t data_words = dm_data_words(target ? run.dm_modes[dm] : BRINGUP_DM_MODE_PARK, dm);
                for (uint32_t i = 0; i < data_words; i++) {
                    write32(cluster, node, slot_word(dm, BRINGUP_OFF_DATA + (4 * i)), ECHO_SENTINEL);
                }
            }
        }
        if (!target || triscs == 0) {
            continue;
        }
        write_trisc_modes(cluster, node, run.trisc_modes);
        for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
            if (((triscs >> k) & 1U) != 0) {
                write32(cluster, node, slot_word(BRINGUP_TRISC_SLOT_FIRST + k, BRINGUP_OFF_MODE_ECHO), ECHO_SENTINEL);
            }
            // A TRISC the DM starts begins from the RTL default, so only the DM's writes can point it at its override
            // copy.
            const bool host = ((run.host_triscs >> k) & 1U) != 0;
            if (((triscs >> k) & 1U) != 0 && !start_from(cluster, node, k, host)) {
                return fail_targets(fmt::format("TRISC{} start registers wrong; nothing released", k));
            }
        }
    }

    // SOFT_RESET_0 once the host has released its TRISCs; worked out first, so a bad TRISC set throws with nothing run.
    const uint32_t host_released = run.host_triscs != 0 ? soft_reset0_running(run.host_triscs) : 0;
    // Declared in this order so the DM guard unwinds first: DMs are held before the TRISCs.
    std::optional<TriscHoldGuard> trisc_guard;
    if (triscs != 0) {
        trisc_guard.emplace(cluster, run.targets, std::nullopt);
    }
    std::optional<DmHoldGuard> dm_guard;
    std::vector<CoreCoord> dm_nodes = reached;
    if (!all_dms) {
        dm_guard.emplace(cluster, run.targets.front(), *run.lone_dm);
    } else if (chip_wide) {
        // On the emulator one node's ALL_NEO_DMS command covers the chip.
        dm_guard.emplace(cluster, std::vector<CoreCoord>{h.n0()});
        dm_nodes.clear();
    } else {
        dm_guard.emplace(cluster, reached);
    }
    const auto check_ttsim = [&](uint32_t running, std::string_view when) {
        if (h.is_ttsim()) {
            for (const CoreCoord& node : dm_nodes) {
                EXPECT_TRUE(ttsim_running_is(h, node, running, when, key(node) == key(h.n0()))) << xy(node);
            }
        }
    };
    log_line(
        "{}: DMs {:#04x} and TRISCs {:#06x} on {} target node(s); {} other node(s) parked",
        run.phase,
        dms,
        triscs,
        run.targets.size(),
        reached.size() - run.targets.size());

    check_ttsim(0, "before release");
    // The DM's SOFT_RESET_0 writes start these TRISCs; the host never writes them, so it records them here: a TRISC
    // may keep old code in its cache after a rewrite.
    for (const CoreCoord& node : run.targets) {
        note_triscs_released(node, run.dm_triscs);
    }
    dm_guard->release();
    if (run.host_triscs == ALL_TRISCS) {
        trisc_guard->release();
    } else if (run.host_triscs != 0) {
        log_line("releasing TRISCs {:#06x} on {} node(s)", run.host_triscs, run.targets.size());
        for (const CoreCoord& node : run.targets) {
            for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
                if (((run.host_triscs >> k) & 1U) != 0) {
                    release_trisc(cluster, node, k);
                }
            }
        }
    }
    for (TargetResult& result : results) {
        if (run.host_triscs != 0) {
            soft_reset0_reads(
                cluster, result.node, host_released, "after the release", key(result.node) == key(h.n0()), result.why);
        }
    }

    // Wait until every core that runs has finished: its final code, or for a park-mode core its mode echo.
    std::map<XY, Slots> slots;
    const auto finished = [](const Slot& slot, bool parks) {
        return parks ? slot.at(BRINGUP_OFF_MODE_ECHO) != ECHO_SENTINEL : slot.at(BRINGUP_OFF_FINAL) != 0;
    };
    const PollResult wait = poll_until(cluster, h.backend(), budget, [&] {
        bool done = true;
        for (const CoreCoord& node : reached) {
            const bool target = target_keys.contains(key(node));
            Slots& node_slots = slots[key(node)];
            node_slots = read_slots(cluster, node);
            for (uint32_t dm = 0; dm < 8; dm++) {
                const uint32_t mode = target ? run.dm_modes[dm] : BRINGUP_DM_MODE_PARK;
                if (((dms >> dm) & 1U) != 0 && !finished(node_slots[dm], mode == BRINGUP_DM_MODE_PARK)) {
                    done = false;
                }
            }
            for (uint32_t k = 0; target && k < BRINGUP_NUM_TRISCS; k++) {
                const Slot& slot = node_slots[BRINGUP_TRISC_SLOT_FIRST + k];
                if (((triscs >> k) & 1U) != 0 && !finished(slot, run.trisc_modes[k] == BRINGUP_TRISC_MODE_PARK)) {
                    done = false;
                }
            }
        }
        return done;
    });
    log_line("{}: every core finished: {} after {} polls ({:.3f} s)", run.phase, wait.done, wait.polls, wait.seconds);
    // A DM-started TRISC runs only if the DM's SOFT_RESET_0 writes took effect: every TRISC bit clear.
    for (TargetResult& result : results) {
        if (run.dm_triscs != 0) {
            soft_reset0_reads(cluster, result.node, 0, "after the DM's release", true, result.why);
        }
    }
    check_ttsim(dms, "after release");

    dm_guard->hold();
    check_ttsim(0, "after hold");
    if (trisc_guard) {
        trisc_guard->hold();
        for (TargetResult& result : results) {
            if (!soft_reset0_reads(
                    cluster, result.node, BRINGUP_SOFT_RESET_0_TRISC_MASK, "after the hold", false, result.why)) {
                hold_all_triscs(cluster, result.node);
                soft_reset0_reads(
                    cluster,
                    result.node,
                    BRINGUP_SOFT_RESET_0_TRISC_MASK,
                    "after holding every TRISC again",
                    true,
                    result.why);
            }
        }
    }

    for (TargetResult& result : results) {
        result.slots = read_slots(cluster, result.node);
        result.letter = check_slots(result.node, result.slots, dms, run.dm_modes, triscs, run.trisc_modes, result.why);
        if (!result.why.empty()) {
            result.letter = first_bad(result.letter, 'F');
        }
        if (key(result.node) == key(h.n0()) || result.letter != 'P') {
            print_node_slots(result.node, result.slots, dms, triscs);
        }
    }
    // The other reached nodes ran the stub in park mode; their TRISCs stayed held.
    for (const CoreCoord& node : reached) {
        if (target_keys.contains(key(node))) {
            continue;
        }
        const Slots parked_slots = read_slots(cluster, node);
        std::vector<std::string> why;
        const char letter = check_slots(node, parked_slots, dms, parked, 0, {}, why);
        if (letter != 'P') {
            print_node_slots(node, parked_slots, dms, 0);
        }
        fail_all(why);
        record_letter(run.phase + "_parked", node, letter);
    }
    return results;
}

std::vector<std::string> qsr_n0_dm0_control(Harness& h) {
    const CoreRun run{
        .phase = "qsr_n0_dm0_control",
        .targets = {h.n0()},
        .lone_dm = 0,
        .dm_modes = dm_modes_all(BRINGUP_DM_MODE_REPORT)};
    TargetResult result = run_cores(h, wait_budget(), run).front();
    record_letter("qsr_n0_dm0_control", result.node, result.letter);
    if (result.letter == 'P') {
        return {};
    }
    result.why.push_back(fmt::format(
        "{} control: DM0 alone in report mode gave {}, so the per-DM release path does not work",
        xy(result.node),
        result.letter));
    return result.why;
}

namespace {

// Records one target's letter, fails its reasons and puts the letter in the grid.
void finish_target(const std::string& core, TargetResult& result, GridLetters& letters) {
    fail_all(result.why);
    record_letter(core, result.node, result.letter);
    char& grid = letters[key(result.node)];
    grid = grid == 0 ? result.letter : first_bad(grid, result.letter);
}

// L5.1 and L5.2: every DM and every TRISC of each target in report mode.
void full_nodes(Harness& h, const std::vector<CoreCoord>& targets, const std::string& phase, const std::string& title) {
    const WaitBudget budget = wait_budget();
    const CoreRun run{
        .phase = phase,
        .targets = targets,
        .dm_modes = dm_modes_all(BRINGUP_DM_MODE_REPORT),
        .host_triscs = ALL_TRISCS,
        .trisc_modes = trisc_modes_for(ALL_TRISCS, BRINGUP_TRISC_MODE_REPORT),
    };
    GridLetters letters;
    for (TargetResult& result : run_cores(h, budget, run)) {
        finish_target(phase, result, letters);
    }
    print_grid(title, letters);
}

// The checksum the port-read modes compute: rotate left by 1, then xor the next word.
uint32_t port_checksum(const std::vector<uint32_t>& words) {
    uint32_t sum = 0;
    for (const uint32_t word : words) {
        sum = ((sum << 1) | (sum >> 31)) ^ word;
    }
    return sum;
}

// The port area is three whole L2 lines (the stub drops three) below the slots, so cached and uncached stores never
// share a line.
static_assert(BRINGUP_PORT_BASE % L2_LINE_BYTES == 0);
static_assert(4 * BRINGUP_PORT_WORDS == 3 * L2_LINE_BYTES);
static_assert(BRINGUP_PORT_BASE + (4 * BRINGUP_PORT_WORDS) <= BRINGUP_SLOT_BASE);

// A pattern that differs for each port run and node, so a value left from an earlier run cannot pass.
std::vector<uint32_t> port_pattern(uint32_t run, const CoreCoord& node) {
    std::vector<uint32_t> words(BRINGUP_PORT_WORDS);
    for (uint32_t i = 0; i < words.size(); i++) {
        words[i] = (0x9E3779B9U * (i + 1)) ^ (run << 24) ^ (static_cast<uint32_t>(node.x) << 16) ^
                   (static_cast<uint32_t>(node.y) << 8);
    }
    return words;
}

// What port-write leaves in each pattern word, and which writer that is.
uint32_t port_written(uint32_t i, std::string& writer) {
    const auto addr = static_cast<uint32_t>(BRINGUP_PORT_BASE + (4 * i));
    const uint32_t line = i / PORT_LINE_WORDS;
    if (line == 0) {
        writer = "DM0 cached";
        return BRINGUP_PORT_TAG_DM_CACHED | addr;
    }
    if (line == 1) {
        writer = "DM0 uncached";
        return BRINGUP_PORT_TAG_DM_UNCACHED | addr;
    }
    const uint32_t engine = (i % PORT_LINE_WORDS) / 4;
    writer = fmt::format("TRISC{}", 4 * engine);
    return BRINGUP_PORT_TAG_TRISC | (engine << 16) | addr;
}

// Writes the pattern area and reads it back; false, with a failure, if it does not read back.
bool write_port_area(tt::umd::Cluster& cluster, const CoreCoord& node, const std::vector<uint32_t>& words) {
    write_words(cluster, node, BRINGUP_PORT_BASE, words);
    std::vector<uint32_t> back(words.size(), 0);
    read_words(cluster, node, BRINGUP_PORT_BASE, back);
    if (back == words) {
        return true;
    }
    ADD_FAILURE() << xy(node) << ": the port pattern does not read back";
    return false;
}

uint32_t g_port_runs = 0;

// L5.5 on one node: DM0 and TRISC0 of each engine read the host's pattern, then write their own words for the host.
char port_consistency_on(Harness& h, const WaitBudget& budget, const CoreCoord& node) {
    tt::umd::Cluster& cluster = h.cluster();
    std::vector<std::string> why;
    char letter = 'P';

    // Host to cores: each reader's checksum must equal the host's.
    const std::vector<uint32_t> pattern = port_pattern(++g_port_runs, node);
    if (!write_port_area(cluster, node, pattern)) {
        return 'F';
    }
    const uint32_t expected = port_checksum(pattern);
    ModesDm read_modes = dm_modes_all(BRINGUP_DM_MODE_PARK);
    read_modes[0] = BRINGUP_DM_MODE_PORT_READ;
    CoreRun run{
        .phase = "port_read",
        .targets = {node},
        .lone_dm = 0,
        .dm_modes = read_modes,
        .host_triscs = TRISC0_OF_EACH_ENGINE,
        .trisc_modes = trisc_modes_for(TRISC0_OF_EACH_ENGINE, BRINGUP_TRISC_MODE_PORT_READ),
    };
    TargetResult read = run_cores(h, budget, run).front();
    letter = first_bad(letter, read.letter);
    why.insert(why.end(), read.why.begin(), read.why.end());
    struct Reader {
        std::string name;
        uint32_t slot;
        uint32_t word;
    };
    std::vector<Reader> readers = {{"DM0_cached", 0, 0}, {"DM0_uncached", 0, 1}};
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        readers.push_back({fmt::format("TRISC{}", 4 * engine), BRINGUP_TRISC_SLOT_FIRST + (4 * engine), 0});
    }
    for (const Reader& reader : readers) {
        const uint32_t sum = data_word(read.slots[reader.slot], reader.word);
        const char reader_letter = sum == expected ? 'P' : 'F';
        if (reader_letter != 'P') {
            why.push_back(
                fmt::format("{} {} read checksum {:#010x}, host's {:#010x}", xy(node), reader.name, sum, expected));
        }
        record_letter("port_read_" + reader.name, node, reader_letter);
        letter = first_bad(letter, reader_letter);
    }
    log_line("{} port read: host checksum {:#010x}", xy(node), expected);

    // Cores to host: a fresh pattern first, so a store that does not land shows.
    if (!write_port_area(cluster, node, port_pattern(++g_port_runs, node))) {
        fail_all(why);
        return 'F';
    }
    ModesDm write_modes = dm_modes_all(BRINGUP_DM_MODE_PARK);
    write_modes[0] = BRINGUP_DM_MODE_PORT_WRITE;
    run.phase = "port_write";
    run.dm_modes = write_modes;
    run.trisc_modes = trisc_modes_for(TRISC0_OF_EACH_ENGINE, BRINGUP_TRISC_MODE_PORT_WRITE);
    TargetResult write = run_cores(h, budget, run).front();
    letter = first_bad(letter, write.letter);
    why.insert(why.end(), write.why.begin(), write.why.end());
    std::vector<uint32_t> area(BRINGUP_PORT_WORDS, 0);
    read_words(cluster, node, BRINGUP_PORT_BASE, area);
    std::map<std::string, char> writer_letters;
    for (uint32_t i = 0; i < area.size(); i++) {
        std::string writer;
        const uint32_t want = port_written(i, writer);
        char& writer_letter = writer_letters.try_emplace(writer, 'P').first->second;
        if (area[i] != want) {
            why.push_back(fmt::format(
                "{} {} word at L1 {:#x}: expected {:#010x}, read {:#010x}",
                xy(node),
                writer,
                BRINGUP_PORT_BASE + (4 * i),
                want,
                area[i]));
            writer_letter = 'F';
        }
    }
    for (const auto& [writer, writer_letter] : writer_letters) {
        std::string name = writer;
        std::replace(name.begin(), name.end(), ' ', '_');
        record_letter("port_write_" + name, node, writer_letter);
        letter = first_bad(letter, writer_letter);
    }
    if (key(node) == key(h.n0()) || letter != 'P') {
        for (uint32_t line = 0; line * PORT_LINE_WORDS < area.size(); line++) {
            log_line(
                "{} port area line {} after port-write: {:08x}",
                xy(node),
                line,
                fmt::join(area.begin() + (line * PORT_LINE_WORDS), area.begin() + ((line + 1) * PORT_LINE_WORDS), " "));
        }
    }
    fail_all(why);
    return letter;
}

// L5.6 on one node: DM0 alone starts all 16 TRISCs, as tt-metal firmware does; each TRISC reports from its override
// copy.
char dm_starts_triscs_on(Harness& h, const WaitBudget& budget, const CoreCoord& node) {
    ModesDm modes = dm_modes_all(BRINGUP_DM_MODE_PARK);
    modes[0] = BRINGUP_DM_MODE_START_TRISCS;
    const CoreRun run{
        .phase = "dm_starts_triscs",
        .targets = {node},
        .lone_dm = 0,
        .dm_modes = modes,
        .dm_triscs = ALL_TRISCS,
        .trisc_modes = trisc_modes_for(ALL_TRISCS, BRINGUP_TRISC_MODE_REPORT),
    };
    TargetResult result = run_cores(h, budget, run).front();
    // DM0's own read-back: SOFT_RESET_0 with every TRISC bit clear, PC_OVERRIDE = 0xF, on each engine.
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        const uint32_t soft_reset0 = data_word(result.slots[0], engine);
        const uint32_t override = data_word(result.slots[0], BRINGUP_NUM_ENGINES + engine);
        if (soft_reset0 != 0 || override != BRINGUP_TRISC_PC_OVERRIDE_MASK) {
            result.why.push_back(fmt::format(
                "{} engine {} as DM0 read it: SOFT_RESET_0 {:#x} (expected 0), PC_OVERRIDE {:#x} (expected {:#x})",
                xy(node),
                engine,
                soft_reset0,
                override,
                BRINGUP_TRISC_PC_OVERRIDE_MASK));
            result.letter = first_bad(result.letter, 'F');
        }
    }
    log_line(
        "{} DM0 read SOFT_RESET_0 {:#x} and PC_OVERRIDE {:#x} (engines 0-3)",
        xy(node),
        fmt::join(
            result.slots[0].words.begin() + (BRINGUP_OFF_DATA / 4),
            result.slots[0].words.begin() + (BRINGUP_OFF_DATA / 4) + BRINGUP_NUM_ENGINES,
            " "),
        fmt::join(
            result.slots[0].words.begin() + (BRINGUP_OFF_DATA / 4) + BRINGUP_NUM_ENGINES,
            result.slots[0].words.begin() + (BRINGUP_OFF_DATA / 4) + (2 * BRINGUP_NUM_ENGINES),
            " "));
    fail_all(result.why);
    return result.letter;
}

// The rocc blocks sit between the port lines and the slots, one whole line per source and target.
static_assert(BRINGUP_ROCC_BASE % L2_LINE_BYTES == 0 && BRINGUP_ROCC_STRIDE % L2_LINE_BYTES == 0);
static_assert(BRINGUP_PORT_BASE + (4 * BRINGUP_PORT_WORDS) <= BRINGUP_ROCC_BASE);
static_assert(BRINGUP_ROCC_BASE + (8 * BRINGUP_ROCC_STRIDE) + L2_LINE_BYTES <= BRINGUP_SLOT_BASE);
static_assert(BRINGUP_ROCC_V1_DST + BRINGUP_ROCC_BYTES <= BRINGUP_ROCC_STRIDE && BRINGUP_ROCC_BYTES == L2_LINE_BYTES);
// The DM stacks start above the L2_3 partial windows and end below the free area.
static_assert(BRINGUP_DM_STACK_BASE >= BRINGUP_PARTIAL_BASE + (8 * BRINGUP_PARTIAL_STRIDE));
static_assert(BRINGUP_DM_STACK_BASE + (8 << BRINGUP_DM_STACK_SHIFT) <= BRINGUP_FREE);
// Rocc mode reports the most data words after start-TRISCs; they end inside the slot.
static_assert(BRINGUP_OFF_DATA + (4 * dm_data_words(BRINGUP_DM_MODE_ROCC, 0)) <= BRINGUP_SLOT_BYTES);
// The stub's RoCC registers and values (tt-2.0.0, Grendel; noc_cmd_buf_common.h, a device-only header, has the values:
// CMD_BUF_MISC_WRITE_TRANS, NOC_OVERLAY_WR_REQ_VC / _RESP_VC, NOC_OVERLAY_MAX_BYTES_IN_PACKET).
static_assert(BRINGUP_ROCC_WR_SENT_TR_ID == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_WR_SENT_TR_ID_REG_OFFSET);
static_assert(BRINGUP_ROCC_TR_ACK_TR_ID == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_TR_ACK_TR_ID_REG_OFFSET);
static_assert(BRINGUP_ROCC_SRC_ADDR == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET);
static_assert(BRINGUP_ROCC_SRC_COORD == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_COORD_REG_OFFSET);
static_assert(BRINGUP_ROCC_DEST_ADDR == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET);
static_assert(BRINGUP_ROCC_DEST_COORD == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_COORD_REG_OFFSET);
static_assert(BRINGUP_ROCC_LEN_BYTES == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET);
static_assert(BRINGUP_ROCC_REQ_VC == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET);
static_assert(BRINGUP_ROCC_RESP_VC == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET);
static_assert(BRINGUP_ROCC_TR_ID == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_TR_ID_REG_OFFSET);
static_assert(BRINGUP_ROCC_MAX_BYTES_IN_PACKET == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MAX_BYTES_IN_PACKET_REG_OFFSET);
static_assert(BRINGUP_ROCC_MISC == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MISC_REG_OFFSET);
static_assert(BRINGUP_ROCC_MISC_WRITE == (1 << 9) && BRINGUP_ROCC_WR_REQ_VC == 1 && BRINGUP_ROCC_WR_RESP_VC == 13);
static_assert(BRINGUP_ROCC_MAX_PACKET == 8192);
// The two paths never share a transaction ID.
static_assert(BRINGUP_ROCC_TRID != BRINGUP_NIU_TRID && BRINGUP_ROCC_TRID <= NOC_MAX_TRANSACTION_ID);
// The stub's NIU registers and write command (noc_nonblocking_api_v1.h: VC 1 = NOC_UNICAST_WRITE_VC, response VC 14 =
// WRITE_RESPONSE_STATIC_VC).
static_assert(BRINGUP_NIU_TARG_ADDR_LO == NOC_TARG_ADDR_LO && BRINGUP_NIU_TARG_ADDR_MID == NOC_TARG_ADDR_MID);
static_assert(BRINGUP_NIU_TARG_ADDR_HI == NOC_TARG_ADDR_HI && BRINGUP_NIU_RET_ADDR_LO == NOC_RET_ADDR_LO);
static_assert(BRINGUP_NIU_RET_ADDR_MID == NOC_RET_ADDR_MID && BRINGUP_NIU_RET_ADDR_HI == NOC_RET_ADDR_HI);
static_assert(BRINGUP_NIU_CTRL_LO == NOC_CTRL_LO && BRINGUP_NIU_CTRL_HI == NOC_CTRL_HI);
static_assert(BRINGUP_NIU_AT_LEN == NOC_AT_LEN && BRINGUP_NIU_CMD_CTRL == NOC_CMD_CTRL);
static_assert(BRINGUP_NIU_WR_ACK_RECEIVED == NOC_STATUS(NIU_MST_WR_ACK_RECEIVED));
static_assert(
    BRINGUP_NIU_WRITE_CMD ==
    (NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_STATIC_VC(1) | NOC_RESP_STATIC_VC(14)));
static_assert(BRINGUP_NIU_SEND_REQ == NOC_CTRL_SEND_REQ);
static_assert(BRINGUP_NODE_COORD_MASK == ((1 << (2 * NOC_ADDR_NODE_ID_BITS)) - 1));

// Source words: a path tag, the run's low byte, the DM and the word index, so a word from the other path, another DM or
// one of the last 255 runs cannot pass.
constexpr uint32_t ROCC_TAG = 0x5C0C0000;
constexpr uint32_t V1_TAG = 0x5C010000;
constexpr uint32_t ROCC_LINE_WORDS = BRINGUP_ROCC_BYTES / 4;

uint32_t g_rocc_runs = 0;

std::vector<uint32_t> rocc_source(uint32_t tag, uint32_t run, uint32_t dm) {
    std::vector<uint32_t> words(ROCC_LINE_WORDS);
    for (uint32_t i = 0; i < words.size(); i++) {
        words[i] = tag | ((run & 0xFF) << 8) | (dm << 4) | i;
    }
    return words;
}

std::vector<uint32_t> inverted(const std::vector<uint32_t>& words) {
    std::vector<uint32_t> out(words.size());
    std::transform(words.begin(), words.end(), out.begin(), [](uint32_t w) { return ~w; });
    return out;
}

// Letter for one write path: its target must hold the source, the source must not change, the polls must be in range
// and the DM's read of the last target word must match.
char rocc_path_letter(
    const std::string& path,
    const std::vector<uint32_t>& source,
    const uint32_t* src_after,
    const uint32_t* dst_after,
    uint32_t polls,
    uint32_t dm_read,
    std::vector<std::string>& why) {
    char letter = 'P';
    for (uint32_t i = 0; i < ROCC_LINE_WORDS; i++) {
        if (dst_after[i] != source[i] || src_after[i] != source[i]) {
            why.push_back(fmt::format(
                "{} word {}: target {:#010x}, source {:#010x}, expected {:#010x}",
                path,
                i,
                dst_after[i],
                src_after[i],
                source[i]));
            letter = 'F';
        }
    }
    if (polls == 0 || polls > BRINGUP_POLL_LIMIT) {
        why.push_back(fmt::format("{} ack after {} polls, expected 1 to {}", path, polls, BRINGUP_POLL_LIMIT));
        letter = 'F';
    }
    if (dm_read != source.back()) {
        why.push_back(fmt::format("{} DM read the last target word as {:#010x}", path, dm_read));
        letter = 'F';
    }
    return letter;
}

// L5.7 on one node: DM dm alone writes its RoCC source line to its target line through the RoCC command buffer, then
// its v1 source line to its v1 target line through NIU command buffer 0, both to its own node.
char rocc_smoke_on(Harness& h, const WaitBudget& budget, const CoreCoord& node, uint32_t dm) {
    tt::umd::Cluster& cluster = h.cluster();
    const uint32_t run_id = ++g_rocc_runs;
    const uint64_t base = BRINGUP_ROCC_BASE + (uint64_t{BRINGUP_ROCC_STRIDE} * dm);
    const std::vector<uint32_t> rocc_src = rocc_source(ROCC_TAG, run_id, dm);
    const std::vector<uint32_t> v1_src = rocc_source(V1_TAG, run_id, dm);
    std::vector<uint32_t> block;
    for (const std::vector<uint32_t>& line : {rocc_src, inverted(rocc_src), v1_src, inverted(v1_src)}) {
        block.insert(block.end(), line.begin(), line.end());
    }
    write_words(cluster, node, base, block);
    std::vector<uint32_t> after(block.size(), 0);
    read_words(cluster, node, base, after);
    if (after != block) {
        ADD_FAILURE() << xy(node) << ": the rocc block of DM" << dm << " does not read back";
        return 'F';
    }
    // The line after the block must not change: a write longer than 64 B would reach it.
    const uint64_t next_line = base + BRINGUP_ROCC_STRIDE;
    std::vector<uint32_t> next_before(ROCC_LINE_WORDS, 0);
    read_words(cluster, node, next_line, next_before);

    ModesDm modes = dm_modes_all(BRINGUP_DM_MODE_PARK);
    modes[dm] = BRINGUP_DM_MODE_ROCC;
    const CoreRun run{.phase = "rocc", .targets = {node}, .lone_dm = dm, .dm_modes = modes};
    TargetResult result = run_cores(h, budget, run).front();
    read_words(cluster, node, base, after);
    std::vector<uint32_t> next_after(ROCC_LINE_WORDS, 0);
    read_words(cluster, node, next_line, next_after);
    if (next_after != next_before) {
        result.why.push_back(
            fmt::format("{} DM{} the line after its block (L1 {:#x}) changed", xy(node), dm, next_line));
    }
    const Slot& slot = result.slots[dm];
    if (slot.at(BRINGUP_OFF_FINAL) == BRINGUP_FINAL_TRAP) {
        result.why.push_back(fmt::format(
            "{} DM{} trapped: mcause {:#x}, mepc {:#x}", xy(node), dm, data_word(slot, 0), data_word(slot, 1)));
    }
    std::vector<std::string> rocc_why;
    std::vector<std::string> v1_why;
    char rocc_letter = rocc_path_letter(
        "RoCC",
        rocc_src,
        after.data(),
        after.data() + (BRINGUP_ROCC_DST / 4),
        data_word(slot, 0),
        data_word(slot, 1),
        rocc_why);
    const char v1_letter = rocc_path_letter(
        "v1",
        v1_src,
        after.data() + (BRINGUP_ROCC_V1_SRC / 4),
        after.data() + (BRINGUP_ROCC_V1_DST / 4),
        data_word(slot, 2),
        data_word(slot, 3),
        v1_why);
    const uint32_t host_id = read32(cluster, node, BRINGUP_NOC_NODE_ID);
    const auto coord = static_cast<uint32_t>((node.y << BRINGUP_NODE_ID_BITS) | node.x);
    if (data_word(slot, 4) != coord || (host_id & BRINGUP_NODE_COORD_MASK) != coord) {
        result.why.push_back(fmt::format(
            "{} DM{} used coordinate {:#x}; ({},{}) is {:#x}, the host's NOC_NODE_ID {:#010x}",
            xy(node),
            dm,
            data_word(slot, 4),
            node.x,
            node.y,
            coord,
            host_id));
    }
    // The RoCC write raises the NIU write-ack counter by exactly 1, on ttsim and on every emulator image so far.
    const uint32_t niu_acks = data_word(slot, 5);
    if (niu_acks != 1) {
        rocc_why.push_back(
            niu_acks == ECHO_SENTINEL ? std::string("NIU write acks not written, expected +1")
                                      : fmt::format("NIU write acks +{}, expected +1", niu_acks));
        rocc_letter = 'F';
    }
    log_line(
        "{} DM{} rocc: RoCC ack after {} polls (NIU acks +{}), v1 ack after {} polls, coordinate {:#x}; RoCC {}, v1 {}",
        xy(node),
        dm,
        data_word(slot, 0),
        data_word(slot, 5),
        data_word(slot, 2),
        data_word(slot, 4),
        rocc_letter,
        v1_letter);
    for (const std::string& reason : rocc_why) {
        result.why.push_back(fmt::format("{} DM{} {}", xy(node), dm, reason));
    }
    for (const std::string& reason : v1_why) {
        result.why.push_back(fmt::format("{} DM{} {}", xy(node), dm, reason));
    }
    record_letter(fmt::format("rocc_DM{}", dm), node, rocc_letter);
    record_letter(fmt::format("v1_DM{}", dm), node, v1_letter);
    if (!result.why.empty()) {
        result.letter = first_bad(result.letter, 'F');
    }
    if (result.letter != 'P') {
        for (uint32_t line = 0; line < 4; line++) {
            log_line(
                "{} rocc block line {} after the run: {:08x}",
                xy(node),
                line,
                fmt::join(
                    after.begin() + (line * ROCC_LINE_WORDS), after.begin() + ((line + 1) * ROCC_LINE_WORDS), " "));
        }
    }
    fail_all(result.why);
    return result.letter;
}

// The engine clock-gating registers of one engine (tensix_neo_reg.h, each engine at +0x10000).
struct CgReg {
    const char* name;
    uint64_t addr;
};
constexpr CgReg CG_REGS[] = {
    {"CG_CTRL_HYST0", NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_CG_CTRL_HYST0_REG_ADDR},
    {"CG_CTRL_HYST1", NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_CG_CTRL_HYST1_REG_ADDR},
    {"CG_CTRL_HYST2", NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_CG_CTRL_HYST2_REG_ADDR},
    {"DEST_CG_CTRL", NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_DEST_CG_CTRL_REG_ADDR},
    {"CG_CTRL_EN", NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_CG_CTRL_EN_REG_ADDR},
};
constexpr size_t CG_NUM_REGS = std::size(CG_REGS);
constexpr size_t CG_DEST_INDEX = 3;
constexpr size_t CG_CTRL_EN_INDEX = 4;
static_assert(CG_REGS[CG_DEST_INDEX].addr == NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_DEST_CG_CTRL_REG_ADDR);
static_assert(
    NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_CG_CTRL_EN_REG_ADDR == CG_REGS[CG_CTRL_EN_INDEX].addr + BRINGUP_ENGINE_STRIDE);
// CG_CTRL_EN bits 0-20 gate REGBLOCKS, FPU, MOVE, PACKER0-1, UNPACK0-2, XSEARCH, THCON, TRISC0-3, RETMUX, ITHREAD,
// L1BANK, SRCB, MTILE, SFPU and GTILE; 31:21 are reserved (aether tensix-dbg-reg.adoc; dynamic_aether_tb.py sets
// 0..0x1FFFFF).
constexpr uint32_t CG_CTRL_EN_ALL = 0x1FFFFF;
// dynamic_aether_tb.py keeps every 7-bit HYST field at 3 or more whenever gating may be on.
constexpr uint32_t CG_HYST_MIN = 3;

using CgValues = std::array<std::array<uint32_t, CG_NUM_REGS>, BRINGUP_NUM_ENGINES>;

uint64_t cg_addr(uint32_t engine, size_t reg) { return CG_REGS[reg].addr + (uint64_t{engine} * BRINGUP_ENGINE_STRIDE); }

// Registers before first_reg are not read and stay 0.
CgValues read_cg(tt::umd::Cluster& cluster, const CoreCoord& node, size_t first_reg) {
    CgValues values{};
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        for (size_t reg = first_reg; reg < CG_NUM_REGS; reg++) {
            values[engine][reg] = read32(cluster, node, cg_addr(engine, reg));
        }
    }
    return values;
}

void log_cg(const CoreCoord& node, const std::string& when, const CgValues& values, size_t first_reg) {
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        std::string line;
        for (size_t reg = first_reg; reg < CG_NUM_REGS; reg++) {
            line += fmt::format(" {} {:#010x}", CG_REGS[reg].name, values[engine][reg]);
        }
        log_line("{} engine {} clock gating {}:{}", xy(node), engine, when, line);
    }
}

// Writes CG_CTRL_EN on every engine and reads it back; false, with a failure, if an engine reads another value.
bool set_cg_ctrl_en(tt::umd::Cluster& cluster, const CoreCoord& node, uint32_t value) {
    bool ok = true;
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        write32(cluster, node, cg_addr(engine, CG_CTRL_EN_INDEX), value);
        const uint32_t back = read32(cluster, node, cg_addr(engine, CG_CTRL_EN_INDEX));
        if (back != value) {
            ADD_FAILURE() << fmt::format(
                "{} engine {} CG_CTRL_EN reads {:#010x} after writing {:#010x}", xy(node), engine, back, value);
            ok = false;
        }
    }
    log_line("{} CG_CTRL_EN {:#010x} on every engine: {}", xy(node), value, ok ? "reads back" : "does not read back");
    return ok;
}

}  // namespace

void l5_1_full_node(Harness& h) { full_nodes(h, {h.n0()}, "full_node", "L5_1 every DM and TRISC of N0, report mode"); }

void l5_2_every_node(Harness& h) {
    full_nodes(h, h.tensix(), "every_node", "L5_2 every DM and TRISC of every node at once, report mode");
}

// Every DM and TRISC of every node reads NOC_NODE_ID from its side: x and y must name its node, bits 12 and up must be
// non-zero, and the whole word must equal the host's read of that node.
void l5_3_core_sees_own_node(Harness& h) {
    const WaitBudget budget = wait_budget();
    // ttsim stops on a TRISC read of NOC_NODE_ID ("UnimplementedFunctionality: t_tile_mmio_rd32: addr=0x2000064"),
    // so there only the DMs read it.
    const uint32_t triscs = h.is_ttsim() ? 0 : ALL_TRISCS;
    if (triscs == 0) {
        log_line("TRISCs skipped on ttsim: a TRISC read of NOC_NODE_ID stops it (t_tile_mmio_rd32: addr=0x2000064)");
    }
    const CoreRun run{
        .phase = "core_node_id",
        .targets = h.tensix(),
        .dm_modes = dm_modes_all(BRINGUP_DM_MODE_NODE_ID),
        .host_triscs = triscs,
        .trisc_modes = trisc_modes_for(triscs, BRINGUP_TRISC_MODE_NODE_ID),
    };
    std::vector<TargetResult> results = run_cores(h, budget, run);
    constexpr uint32_t ID_MASK = (1U << BRINGUP_NODE_ID_BITS) - 1;
    constexpr uint32_t UPPER_SHIFT = 2 * BRINGUP_NODE_ID_BITS;
    // The upper bits most cores read, for the log only.
    std::map<uint32_t, size_t> upper_count;
    const auto cores = [triscs](const TargetResult& result) {
        std::vector<std::pair<std::string, uint32_t>> out;
        for (uint32_t dm = 0; dm < 8; dm++) {
            out.emplace_back(fmt::format("DM{}", dm), data_word(result.slots[dm], 0));
        }
        for (uint32_t k = 0; triscs != 0 && k < BRINGUP_NUM_TRISCS; k++) {
            out.emplace_back(fmt::format("TRISC{}", k), data_word(result.slots[BRINGUP_TRISC_SLOT_FIRST + k], 0));
        }
        return out;
    };
    for (const TargetResult& result : results) {
        for (const auto& [core, raw] : cores(result)) {
            upper_count[raw >> UPPER_SHIFT]++;
        }
    }
    const uint32_t upper =
        upper_count.empty() ? 0 : std::max_element(upper_count.begin(), upper_count.end(), [](auto a, auto b) {
                                      return a.second < b.second;
                                  })->first;
    log_line("NOC_NODE_ID bits 12 and up: {:#x} on most cores ({} distinct value(s))", upper, upper_count.size());
    GridLetters letters;
    for (TargetResult& result : results) {
        const uint32_t host = read32(h.cluster(), result.node, BRINGUP_NOC_NODE_ID);
        std::set<uint32_t> seen;
        for (const auto& [core, raw] : cores(result)) {
            seen.insert(raw);
            const XY decoded = {raw & ID_MASK, (raw >> BRINGUP_NODE_ID_BITS) & ID_MASK};
            std::string wrong;
            if (decoded != key(result.node)) {
                wrong = fmt::format("decodes to ({},{})", decoded.first, decoded.second);
            } else if ((raw >> UPPER_SHIFT) == 0) {
                wrong = "bits 12 and up are 0";
            } else if (raw != host) {
                wrong = fmt::format("the host reads {:#010x}", host);
            }
            if (!wrong.empty()) {
                result.why.push_back(
                    fmt::format("{} {} reads NOC_NODE_ID {:#010x}: {}", xy(result.node), core, raw, wrong));
                result.letter = first_bad(result.letter, 'F');
            }
        }
        log_line(
            "{} NOC_NODE_ID: cores read {:#010x}; the host reads {:#010x}",
            xy(result.node),
            fmt::join(seen, " "),
            host);
        finish_target("core_node_id", result, letters);
        if (triscs == 0) {
            record_letter("core_node_id_triscs", result.node, 'S');
        }
    }
    print_grid(
        triscs == 0 ? "L5_3 NOC_NODE_ID as each DM reads it (TRISCs S on ttsim)"
                    : "L5_3 NOC_NODE_ID as each DM and TRISC reads it",
        letters);
}

// The atomic word owns a whole L2 line between the mode words and the port lines, so no uncached store shares it.
static_assert(BRINGUP_ATOMIC_WORD % L2_LINE_BYTES == 0);
static_assert(BRINGUP_DM_MODE_BASE + BRINGUP_MODE_AREA_BYTES <= BRINGUP_ATOMIC_WORD);
static_assert(BRINGUP_ATOMIC_WORD + L2_LINE_BYTES <= BRINGUP_PORT_BASE);

// Every DM of N0 adds 1 to the atomic word BRINGUP_ATOMIC_ADDS times; DM0 then flushes the line. The host expects 8N.
void l5_4_l1_atomics(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const WaitBudget budget = wait_budget();
    const CoreCoord node = h.n0();
    constexpr uint32_t LINE_WORDS = 16;
    constexpr uint32_t EXPECTED = 8 * BRINGUP_ATOMIC_ADDS;
    const std::vector<uint32_t> zeros(LINE_WORDS, 0);
    write_words(cluster, node, BRINGUP_ATOMIC_WORD, zeros);
    std::vector<uint32_t> line(LINE_WORDS, 1);
    read_words(cluster, node, BRINGUP_ATOMIC_WORD, line);
    ASSERT_EQ(line, zeros) << xy(node) << ": the atomic line does not read back zero";

    const CoreRun run{
        .phase = "atomics",
        .targets = {node},
        .dm_modes = dm_modes_all(BRINGUP_DM_MODE_ATOMIC),
    };
    TargetResult result = run_cores(h, budget, run).front();
    read_words(cluster, node, BRINGUP_ATOMIC_WORD, line);
    const uint32_t dm0_read = data_word(result.slots[0], 0);
    const uint32_t go = data_word(result.slots[0], 1);
    log_line(
        "{} atomic word: host reads {} ({:#x}), DM0 read {} after the flush; expected {} = 8 x {}",
        xy(node),
        line[0],
        line[0],
        dm0_read,
        EXPECTED,
        BRINGUP_ATOMIC_ADDS);
    if (line[0] != EXPECTED) {
        result.why.push_back(
            fmt::format("{} the host reads {} at the atomic word, expected {}", xy(node), line[0], EXPECTED));
    }
    if (dm0_read != EXPECTED) {
        result.why.push_back(fmt::format("{} DM0 read {} after the flush, expected {}", xy(node), dm0_read, EXPECTED));
    }
    if (go != BRINGUP_ATOMIC_GO) {
        result.why.push_back(
            fmt::format("{} DM0's go word is {:#010x}, expected {:#010x}", xy(node), go, BRINGUP_ATOMIC_GO));
    }
    for (uint32_t i = 1; i < LINE_WORDS; i++) {
        if (line[i] != 0) {
            result.why.push_back(fmt::format(
                "{} atomic line word at L1 {:#x} is {:#010x}, expected 0",
                xy(node),
                BRINGUP_ATOMIC_WORD + (4 * i),
                line[i]));
        }
    }
    if (!result.why.empty()) {
        result.letter = first_bad(result.letter, 'F');
    }
    GridLetters letters;
    finish_target("atomics", result, letters);
    print_grid("L5_4 L1 atomics: every DM of N0 adds to one cached word", letters);
}

// On every node where DM0 can be released alone: the host's pattern read by DM0 (cached and uncached) and by TRISC0 of
// each engine; then words those cores write, read by the host.
void l5_5_port_consistency(Harness& h) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    ASSERT_FALSE(nodes.run.empty()) << "no Tensix node where one DM can be released alone";
    GridLetters letters;
    for (const CoreCoord& node : nodes.blocked) {
        log_line("port consistency on {}: {}", xy(node), nodes.blocked_reason);
        letters[key(node)] = 'S';
        record_letter("ports", node, 'S');
    }
    for (const CoreCoord& node : nodes.run) {
        const char letter = port_consistency_on(h, budget, node);
        letters[key(node)] = letter;
        record_letter("ports", node, letter);
    }
    print_grid("L5_5 port consistency: DM0 cached and uncached, TRISC0 of each engine, both directions", letters);
}

// On every node where DM0 can be released alone: DM0 starts the 16 TRISCs itself; the host does not release them.
void l5_6_dm_starts_triscs(Harness& h) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    ASSERT_FALSE(nodes.run.empty()) << "no Tensix node where one DM can be released alone";
    GridLetters letters;
    for (const CoreCoord& node : nodes.blocked) {
        log_line("DM-started TRISCs on {}: {}", xy(node), nodes.blocked_reason);
        letters[key(node)] = 'S';
        record_letter("dm_starts_triscs", node, 'S');
    }
    for (const CoreCoord& node : nodes.run) {
        const char letter = dm_starts_triscs_on(h, budget, node);
        letters[key(node)] = letter;
        record_letter("dm_starts_triscs", node, letter);
    }
    print_grid("L5_6 DM0 starts the 16 TRISCs (dm.cc order), report mode", letters);
}

// DM dm alone, on every node where it can be released alone: one NOC write to its own L1 through the RoCC command
// buffer, then the same through the v1 NIU registers.
void l5_7_rocc_smoke(Harness& h, uint32_t dm) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    ASSERT_FALSE(nodes.run.empty()) << "no Tensix node where one DM can be released alone";
    GridLetters letters;
    for (const CoreCoord& node : nodes.blocked) {
        log_line("rocc smoke on {}: {}", xy(node), nodes.blocked_reason);
        letters[key(node)] = 'S';
        record_letter("rocc_smoke", node, 'S');
    }
    for (const CoreCoord& node : nodes.run) {
        const char letter = rocc_smoke_on(h, budget, node, dm);
        letters[key(node)] = letter;
        record_letter("rocc_smoke", node, letter);
    }
    print_grid(fmt::format("L5_7 DM{} writes its own L1 through RoCC, then through v1", dm), letters);
}

// L5.1 on N0 with engine clock gating on (CG_CTRL_EN = every gate), then off (0). The clock-gating registers of N0 are
// read first and written back on every way out.
void l5_8_clock_gating(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const CoreCoord node = h.n0();
    // ttsim stops on a read of CG_CTRL_HYST0-2 ("UnimplementedFunctionality: riscv_debug_regs_rd32: CG_CTRL_HYST0"), so
    // there only DEST_CG_CTRL and CG_CTRL_EN are read and restored, and the hysteresis check is S.
    const size_t first_reg = h.is_ttsim() ? CG_DEST_INDEX : 0;
    const CgValues found = read_cg(cluster, node, first_reg);
    log_cg(node, "as found", found, first_reg);
    const OnScopeExit restore([&] {
        for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
            for (size_t reg = first_reg; reg < CG_NUM_REGS; reg++) {
                write32(cluster, node, cg_addr(engine, reg), found[engine][reg]);
            }
        }
        const CgValues back = read_cg(cluster, node, first_reg);
        if (back != found) {
            log_cg(node, "after the restore", back, first_reg);
            ADD_FAILURE() << xy(node) << ": the clock-gating registers do not read back as found after the restore";
        } else {
            log_line("{} clock-gating registers restored as found", xy(node));
        }
    });
    if (first_reg != 0) {
        log_line("hysteresis check skipped on ttsim: a read of CG_CTRL_HYST0 stops it (riscv_debug_regs_rd32)");
        record_letter("cg_hyst_check", node, 'S');
    }
    for (uint32_t engine = 0; first_reg == 0 && engine < BRINGUP_NUM_ENGINES; engine++) {
        for (size_t reg = 0; reg < CG_DEST_INDEX; reg++) {
            for (uint32_t shift = 0; shift < 32; shift += 8) {
                const uint32_t hyst = (found[engine][reg] >> shift) & 0x7F;
                if (hyst < CG_HYST_MIN) {
                    record_letter("cg_hyst_check", node, 'F');
                }
                ASSERT_GE(hyst, CG_HYST_MIN)
                    << xy(node) << " engine " << engine << " " << CG_REGS[reg].name << " bits " << shift + 6 << ":"
                    << shift << ": too short a hysteresis to turn gating on";
            }
        }
    }
    if (first_reg == 0) {
        record_letter("cg_hyst_check", node, 'P');
    }

    record_letter("cg_on_write", node, set_cg_ctrl_en(cluster, node, CG_CTRL_EN_ALL) ? 'P' : 'F');
    full_nodes(h, {node}, "cg_on_full_node", "L5_8 every DM and TRISC of N0, report mode, clock gating on");
    record_letter("cg_off_write", node, set_cg_ctrl_en(cluster, node, 0) ? 'P' : 'F');
    full_nodes(h, {node}, "cg_off_full_node", "L5_8 every DM and TRISC of N0, report mode, clock gating off");
}

}  // namespace quasar_bringup
