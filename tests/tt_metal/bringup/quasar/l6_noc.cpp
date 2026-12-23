// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 6: NOC traffic from DM0 in pinger mode, to its own node, a neighbour, each DRAM core and the DE, and from the
// DE; then every pair, a multicast to a 2x1 row and NOC atomic increments; on qsr.s1, pings with ATT addresses.

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-umd/coordinates/att/att_resolver.hpp>
#include <tt-umd/coordinates/att/configs/grendel_qsr1_att_map.hpp>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"
#include "harness/bringup_report.hpp"
#include "harness/bringup_wait.hpp"
#include "internal/tt-2xx/quasar/noc/noc_parameters.h"
#include "internal/tt-2xx/tt-2.0.0/meta/registers/tt_rocc_accel_reg.h"
#include "l5_node.hpp"
#include "layers.hpp"

namespace quasar_bringup {

namespace {

constexpr uint32_t LINE_BYTES = 64;
constexpr uint32_t PING_WORDS = BRINGUP_PINGER_BYTES / 4;
// The read-back area starts as the pattern xor this, so a read that never lands differs from one that brings back the
// window's pre-fill (the pattern inverted).
constexpr uint32_t BACK_FILL = 0xA5A5A5A5;
// The DRAM the emulator images back, less than the descriptor lists.
constexpr uint64_t EMU_DRAM_BACKED = uint64_t{64} << 20;
// Mismatching words logged per region; the rest are counted.
constexpr uint32_t MISMATCHES_LOGGED = 4;
// qsr.s1: N0's tile ATT enable register and endpoint row 256, the row its own operands resolve through (grendel
// firmware att_firmware_data.c); read only to explain a failed L6_8 ping.
constexpr uint64_t QSR_ATT_ENABLE = 0x02010000;
constexpr uint64_t QSR_ATT_ENDPOINT_256 = 0x02012400;

// The pinger blocks lie between the slots and the TRISC stubs; in a block the command, source, read-back and window
// each start a new L2 line and do not overlap.
static_assert(BRINGUP_SLOT_BASE + (BRINGUP_NUM_SLOTS * BRINGUP_SLOT_BYTES) <= BRINGUP_PINGER_BASE);
static_assert(BRINGUP_PINGER_BASE + (8 * BRINGUP_PINGER_STRIDE) <= BRINGUP_TRISC_STUB_BASE);
static_assert(BRINGUP_PINGER_CMD_LEN + 4 <= BRINGUP_PINGER_SRC);
// An ATT ping's command runs on past CMD_LEN: CMD_COUNT, then the flat address in two halves.
static_assert(BRINGUP_PINGER_CMD_COUNT == BRINGUP_PINGER_CMD_LEN + 4);
static_assert(BRINGUP_PINGER_CMD_FLAT_LO == BRINGUP_PINGER_CMD_COUNT + 4);
static_assert(BRINGUP_PINGER_CMD_FLAT_HI == BRINGUP_PINGER_CMD_FLAT_LO + 4);
static_assert(BRINGUP_PINGER_CMD_FLAT_HI + 4 <= BRINGUP_PINGER_SRC);
static_assert(BRINGUP_PINGER_SRC + BRINGUP_PINGER_BYTES <= BRINGUP_PINGER_BACK);
static_assert(BRINGUP_PINGER_BACK + BRINGUP_PINGER_BYTES <= BRINGUP_PINGER_WINDOW);
static_assert(BRINGUP_PINGER_WINDOW + BRINGUP_PINGER_BYTES <= BRINGUP_PINGER_STRIDE);
static_assert(BRINGUP_PINGER_SRC % LINE_BYTES == 0 && BRINGUP_PINGER_BACK % LINE_BYTES == 0);
static_assert(BRINGUP_PINGER_WINDOW % LINE_BYTES == 0 && BRINGUP_PINGER_BYTES % LINE_BYTES == 0);
// The DRAM window, with a line on each side, is inside the emulator's DRAM backing.
static_assert(BRINGUP_PINGER_DRAM_WINDOW >= LINE_BYTES);
static_assert(BRINGUP_PINGER_DRAM_WINDOW + BRINGUP_PINGER_BYTES + LINE_BYTES <= EMU_DRAM_BACKED);
// The stub's read as init_rd_cmd_buf and ncrisc_noc_fast_read set it (noc_cmd_buf_common.h, a device-only header:
// CMD_BUF_MISC_READ = the MISC reset value, NOC_OVERLAY_RD_REQ_VC 1, NOC_OVERLAY_RD_RESP_VC 12).
static_assert(BRINGUP_ROCC_MISC_READ == TT_ROCC_CMD_BUF_MISC_REG_DEFAULT);
static_assert(BRINGUP_ROCC_RD_REQ_VC == 1 && BRINGUP_ROCC_RD_RESP_VC == 12);
static_assert(BRINGUP_NIU_RD_RESP_RECEIVED == NOC_STATUS(NIU_MST_RD_RESP_RECEIVED));
// The read's transaction ID differs from the write's and from the NIU path's.
static_assert(BRINGUP_PINGER_READ_TRID != BRINGUP_ROCC_TRID && BRINGUP_PINGER_READ_TRID != BRINGUP_NIU_TRID);
static_assert(BRINGUP_PINGER_READ_TRID <= NOC_MAX_TRANSACTION_ID);
// Multicast (L6_6): the write as ncrisc_noc_fast_write_loopback_src sets it (noc_nonblocking_api_v2.h; MISC write,
// source include and multicast; NOC_MULTICAST_WRITE_VC 8 and NOC_OVERLAY_MCAST_RESP_VC 14 for Quasar).
static_assert(BRINGUP_ROCC_MISC_MCAST_WRITE == (BRINGUP_ROCC_MISC_WRITE | (1 << 5) | (1 << 3)));
static_assert(BRINGUP_ROCC_MCAST_REQ_VC == 8 && BRINGUP_ROCC_MCAST_RESP_VC == 14);
static_assert(BRINGUP_ROCC_MCAST_DESTS == TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MCAST_DESTS_REG_OFFSET);
static_assert(BRINGUP_MCAST_COORD_MASK == (1U << (4 * BRINGUP_NODE_ID_BITS)) - 1);
static_assert(
    BRINGUP_PINGER_CMD_COUNT == BRINGUP_PINGER_CMD_LEN + 4 && BRINGUP_PINGER_CMD_COUNT + 4 <= BRINGUP_PINGER_SRC);
// NOC atomic (L6_7): noc_fast_atomic_increment on the simple command buffer (MISC atomic and source include, response
// VC 13, increment with wrap 31 of word 0 of the atom, old value to word 0), whose offsets equal the complex buffer's.
static_assert(BRINGUP_ROCC_MISC_ATOMIC == ((1 << 10) | (1 << 5)));
static_assert(
    BRINGUP_NOC_ATOMIC_INCR_LEN ==
    (NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32(0) | NOC_AT_IND_32_SRC(0)));
static_assert(BRINGUP_ROCC_MISC == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_MISC_REG_OFFSET);
static_assert(BRINGUP_ROCC_REQ_VC == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_REQ_VC_REG_OFFSET);
static_assert(BRINGUP_ROCC_RESP_VC == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_RESP_VC_REG_OFFSET);
static_assert(BRINGUP_ROCC_TR_ID == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_TR_ID_REG_OFFSET);
static_assert(BRINGUP_ROCC_SRC_COORD == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_SRC_COORD_REG_OFFSET);
static_assert(BRINGUP_ROCC_SRC_ADDR == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_SRC_ADDR_REG_OFFSET);
static_assert(BRINGUP_ROCC_DEST_COORD == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_DEST_COORD_REG_OFFSET);
static_assert(BRINGUP_ROCC_DEST_ADDR == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_DEST_ADDR_REG_OFFSET);
static_assert(BRINGUP_ROCC_LEN_BYTES == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_LEN_BYTES_REG_OFFSET);
static_assert(BRINGUP_ROCC_INLINE_DATA == TT_ROCC_ACCEL_TT_ROCC_CPU0_SIMPLE_CMD_BUF_INLINE_DATA_REG_OFFSET);
static_assert(BRINGUP_NIU_ATOMIC_RESP_RECEIVED == NOC_STATUS(NIU_MST_ATOMIC_RESP_RECEIVED));
// The atomic's ID differs from the other modes' and from the NIU path's (ttsim stops on a reused one).
static_assert(BRINGUP_NOC_ATOMIC_TRID != BRINGUP_NIU_TRID && BRINGUP_NOC_ATOMIC_TRID != BRINGUP_ROCC_TRID);
static_assert(BRINGUP_NOC_ATOMIC_TRID != BRINGUP_PINGER_READ_TRID && BRINGUP_NOC_ATOMIC_TRID <= NOC_MAX_TRANSACTION_ID);
// The target word and the return word each start a 16-byte atom (atom index 0).
static_assert(BRINGUP_PINGER_WINDOW % 16 == 0 && BRINGUP_PINGER_BACK % 16 == 0);

// Increments per L6_7 pair, so the second old value checks the first increment.
constexpr uint32_t ATOMIC_INCREMENTS = 2;
static_assert(ATOMIC_INCREMENTS <= BRINGUP_NOC_ATOMIC_MAX_COUNT);
constexpr uint32_t ATOM_WORDS = 4;
// Multicast target t's window starts as the pattern inverted xor t times this, so it differs from the pattern and
// between the targets.
constexpr uint32_t TARGET_FILL = 0x5A5A5A5A;
// Nodes L6_5 and L6_7 use on ttsim when QUASAR_BRINGUP_NODES is unset and the image has no 2x2 block.
constexpr size_t TTSIM_PAIR_NODES = 4;

uint32_t g_pings = 0;

// A pattern that differs for each ping, so a value left from an earlier ping cannot pass.
std::vector<uint32_t> ping_pattern(uint32_t run) {
    std::vector<uint32_t> words(PING_WORDS);
    for (uint32_t i = 0; i < words.size(); i++) {
        words[i] = (0x9E3779B9U * (i + 1)) ^ (0x01000193U * run);
    }
    return words;
}

uint32_t noc_coord(const CoreCoord& node) { return static_cast<uint32_t>((node.y << BRINGUP_NODE_ID_BITS) | node.x); }

bool is_de(const Harness& h, const CoreCoord& node) {
    return std::any_of(h.de().begin(), h.de().end(), [&](const CoreCoord& de) { return key(de) == key(node); });
}

// One ping: DM0 of source writes its pattern to addr on dest through the NOC, reads it back and compares.
struct Ping {
    std::string kind;
    CoreCoord source;
    CoreCoord dest;
    uint64_t addr = 0;
    bool every_dm = false;  // release every DM of the source even where DM0 could run alone
    uint32_t mode = BRINGUP_DM_MODE_PINGER;
    // ATT mode: the 64-bit address DM0 targets (dest and addr stay the host's view), and the coordinate DM0 reads from
    // its NOC_NODE_ID.
    std::optional<uint64_t> flat;
    std::optional<uint32_t> source_coord;
};

// Words the host reads before and after a ping, and the words it expects after.
struct Region {
    std::string name;
    CoreCoord node;
    uint64_t addr = 0;
    std::vector<uint32_t> expected;
};

// DM0 of source alone where it can be released alone and the ping does not ask for every DM; else every DM (chip-wide
// on the emulator), the others parked.
// A DE's DMs are released one at a time on ttsim only: on 2x3_DISPATCH a per-DM command for a DE fails.
CoreRun ping_run(const Harness& h, const SingleDmNodes& nodes, const Ping& ping) {
    const CoreCoord& source = ping.source;
    ModesDm modes = dm_modes_all(BRINGUP_DM_MODE_PARK);
    modes[0] = ping.mode;
    const char* phase = ping.mode == BRINGUP_DM_MODE_MULTICAST    ? "multicast"
                        : ping.mode == BRINGUP_DM_MODE_NOC_ATOMIC ? "noc_atomic"
                                                                  : "pinger";
    CoreRun run{.phase = phase, .targets = {source}, .dm_modes = modes};
    const auto is_source = [&](const CoreCoord& node) { return key(node) == key(source); };
    const bool alone = is_de(h, source) ? h.is_ttsim() : std::any_of(nodes.run.begin(), nodes.run.end(), is_source);
    if (alone && !ping.every_dm) {
        run.lone_dm = 0;
    }
    return run;
}

std::string final_name(uint32_t final) {
    switch (final) {
        case BRINGUP_FINAL_DM: return "done";
        case BRINGUP_FINAL_PING_MISMATCH: return "the read-back differs from the pattern";
        case BRINGUP_FINAL_GAVE_UP_PING_WRITE: return "gave up waiting for the write ack";
        case BRINGUP_FINAL_GAVE_UP_PING_READ: return "gave up waiting for the read";
        case BRINGUP_FINAL_PING_BAD_LENGTH: return "bad length in the command";
        case BRINGUP_FINAL_GAVE_UP_MCAST_ACK: return "gave up waiting for the multicast write ack";
        case BRINGUP_FINAL_GAVE_UP_ATOMIC_ACK: return "gave up waiting for the atomic ack";
        case BRINGUP_FINAL_GAVE_UP_ATOMIC_RETURN: return "gave up waiting for the atomic's old value";
        case BRINGUP_FINAL_TRAP: return "trapped";
        default: return "not a pinger final";
    }
}

// text holding data word index, or "<name> not written" while the word still holds the host's sentinel (the stub
// stopped first).
std::string data_clause(const Slot& slot, uint32_t index, fmt::format_string<uint32_t> text, std::string_view name) {
    const uint32_t value = data_word(slot, index);
    return value == ECHO_SENTINEL ? fmt::format("{} not written", name)
                                  : fmt::vformat(text, fmt::make_format_args(value));
}

// The words of a region that differ from what the host expects; a few are logged in why.
uint32_t region_mismatches(
    const std::string& what, const Region& region, const std::vector<uint32_t>& actual, std::vector<std::string>& why) {
    uint32_t count = 0;
    for (uint32_t i = 0; i < actual.size(); i++) {
        if (actual[i] == region.expected[i]) {
            continue;
        }
        if (count < MISMATCHES_LOGGED) {
            why.push_back(fmt::format(
                "{} {} {} word at {:#x}: expected {:#010x}, read {:#010x}",
                what,
                region.name,
                xy(region.node),
                region.addr + (4 * i),
                region.expected[i],
                actual[i]));
        }
        count++;
    }
    if (count > MISMATCHES_LOGGED) {
        why.push_back(fmt::format("{} {} {}: {} words differ in all", what, region.name, xy(region.node), count));
    }
    return count;
}

// Sets the words of region that lie in [addr, addr + words) to words.
void expect_words(Region& region, const CoreCoord& node, uint64_t addr, const std::vector<uint32_t>& words) {
    if (key(region.node) != key(node) || addr < region.addr) {
        return;
    }
    const uint64_t first = (addr - region.addr) / 4;
    for (uint64_t i = 0; i < words.size() && first + i < region.expected.size(); i++) {
        region.expected[first + i] = words[i];
    }
}

// One ping, with the host's checks: the window holds the pattern, the read-back holds the pattern, nothing else in the
// source block or around the window changed, and DM0's slot reports a clean write, read and compare.
char ping_once(Harness& h, const WaitBudget& budget, const SingleDmNodes& nodes, const Ping& ping) {
    tt::umd::Cluster& cluster = h.cluster();
    const std::string what = fmt::format(
        "{} {}->{}{}",
        ping.kind,
        xy(ping.source),
        xy(ping.dest),
        ping.flat ? fmt::format(" via {:#x}", *ping.flat) : "");
    const uint32_t run_id = ++g_pings;
    const std::vector<uint32_t> pattern = ping_pattern(run_id);
    std::vector<uint32_t> back_fill(PING_WORDS);
    std::vector<uint32_t> window_fill(PING_WORDS);
    for (uint32_t i = 0; i < PING_WORDS; i++) {
        back_fill[i] = pattern[i] ^ BACK_FILL;
        window_fill[i] = ~pattern[i];
    }
    const uint64_t block = BRINGUP_PINGER_BASE;
    std::vector<uint32_t> command = {noc_coord(ping.dest), static_cast<uint32_t>(ping.addr), BRINGUP_PINGER_BYTES};
    if (ping.flat) {
        command.insert(command.end(), {0, static_cast<uint32_t>(*ping.flat), static_cast<uint32_t>(*ping.flat >> 32)});
    }

    // The command, the source and the read-back fill on the source; the window fill on dest.
    write_words(cluster, ping.source, block + BRINGUP_PINGER_CMD_COORD, command);
    write_words(cluster, ping.source, block + BRINGUP_PINGER_SRC, pattern);
    write_words(cluster, ping.source, block + BRINGUP_PINGER_BACK, back_fill);
    write_words(cluster, ping.dest, ping.addr, window_fill);

    // DM0's block and the line after it on the source; the window and a line on each side on another dest.
    std::vector<Region> regions = {
        {.name = "source block", .node = ping.source, .addr = block, .expected = {}},
    };
    regions.front().expected.resize((BRINGUP_PINGER_STRIDE + LINE_BYTES) / 4);
    if (key(ping.dest) != key(ping.source)) {
        regions.push_back({.name = "window", .node = ping.dest, .addr = ping.addr - LINE_BYTES, .expected = {}});
        regions.back().expected.resize((BRINGUP_PINGER_BYTES + (2 * LINE_BYTES)) / 4);
    }
    // Before: the host's writes must read back; the rest is what must not change.
    for (Region& region : regions) {
        read_words(cluster, region.node, region.addr, region.expected);
    }
    std::vector<Region> host_writes = regions;
    for (Region& region : host_writes) {
        expect_words(region, ping.source, block + BRINGUP_PINGER_CMD_COORD, command);
        expect_words(region, ping.source, block + BRINGUP_PINGER_SRC, pattern);
        expect_words(region, ping.source, block + BRINGUP_PINGER_BACK, back_fill);
        expect_words(region, ping.dest, ping.addr, window_fill);
    }
    std::vector<std::string> setup_why;
    for (size_t r = 0; r < regions.size(); r++) {
        region_mismatches(what + " before the release:", host_writes[r], regions[r].expected, setup_why);
    }
    if (!setup_why.empty()) {
        fail_all(setup_why);
        ADD_FAILURE() << what << ": the host's pinger writes do not read back; nothing released";
        return 'F';
    }
    // After: the read-back and the window hold the pattern.
    for (Region& region : regions) {
        expect_words(region, ping.source, block + BRINGUP_PINGER_BACK, pattern);
        expect_words(region, ping.dest, ping.addr, pattern);
    }

    TargetResult result = run_cores(h, budget, ping_run(h, nodes, ping)).front();
    for (const Region& region : regions) {
        std::vector<uint32_t> after(region.expected.size(), 0);
        read_words(cluster, region.node, region.addr, after);
        region_mismatches(what, region, after, result.why);
    }

    const Slot& slot = result.slots[0];
    const uint32_t final = slot.at(BRINGUP_OFF_FINAL);
    if (final != BRINGUP_FINAL_DM) {
        result.why.push_back(fmt::format("{} DM0 final {:#010x}: {}", what, final, final_name(final)));
    }
    // Released but never ran: ALIVE is 0 and the echo still holds the sentinel; a run that released nothing never read
    // the slots, so they are all 0. A host write that would change code a DM ran fails where it happens: a DM may keep
    // old code in its caches after a rewrite.
    if (is_de(h, ping.source) && slot.at(BRINGUP_OFF_ALIVE) == 0 && slot.at(BRINGUP_OFF_MODE_ECHO) == ECHO_SENTINEL) {
        result.why.push_back(fmt::format(
            "{} DE DM0 never ran the stub: released, but ALIVE 0 and the echo unchanged (it may have run old code "
            "from a cache: see any refused-write failure above)",
            what));
    }
    // A trap stores mcause and mepc over data words 0 and 1, so the counts below are not read then.
    const bool trapped = final == BRINGUP_FINAL_TRAP;
    if (trapped) {
        result.why.push_back(
            fmt::format("{} DM0 trapped: mcause {:#x}, mepc {:#x}", what, data_word(slot, 0), data_word(slot, 1)));
    }
    const uint32_t coord = data_word(slot, 0);
    const uint32_t source_coord = ping.source_coord.value_or(noc_coord(ping.source));
    if (!trapped && coord != source_coord) {
        result.why.push_back(fmt::format(
            "{} DM0 {}; {} is {:#x}",
            what,
            data_clause(slot, 0, "used source coordinate {:#x}", "source coordinate"),
            xy(ping.source),
            source_coord));
    }
    for (const auto& [name, index] : {std::pair{"write ack", 1U}, std::pair{"read", 3U}}) {
        const uint32_t polls = data_word(slot, index);
        if (!trapped && (polls == 0 || polls > BRINGUP_POLL_LIMIT)) {
            result.why.push_back(fmt::format(
                "{} DM0 {} {}, expected 1 to {}",
                what,
                name,
                data_clause(slot, index, "after {} polls", "polls"),
                BRINGUP_POLL_LIMIT));
        }
    }
    // The stub writes words 5 to 7 together.
    if (!trapped && (data_word(slot, 5) != 0 || data_word(slot, 6) != ~0U || data_word(slot, 7) != 0)) {
        result.why.push_back(
            data_word(slot, 5) == ECHO_SENTINEL
                ? fmt::format("{} DM0 compare: not written", what)
                : fmt::format(
                      "{} DM0 compare: {} word(s) differ, the first at index {:#x} reads {:#010x}",
                      what,
                      data_word(slot, 5),
                      data_word(slot, 6),
                      data_word(slot, 7)));
    }
    // Each ping raises the NIU write-ack and read-response counters by exactly 1, on ttsim and on every emulator image
    // so far.
    if (!trapped && data_word(slot, 2) != 1) {
        result.why.push_back(
            fmt::format("{} DM0 {}, expected +1", what, data_clause(slot, 2, "NIU write acks +{}", "NIU write acks")));
    }
    if (!trapped && data_word(slot, 4) != 1) {
        result.why.push_back(fmt::format(
            "{} DM0 {}, expected +1", what, data_clause(slot, 4, "NIU read responses +{}", "NIU read responses")));
    }
    if (!trapped) {
        log_line(
            "{} at {:#x}: write ack {} ({}), read {} ({}), {}",
            what,
            ping.addr,
            data_clause(slot, 1, "after {} polls", "polls"),
            data_clause(slot, 2, "NIU write acks +{}", "NIU write acks"),
            data_clause(slot, 3, "after {} polls", "polls"),
            data_clause(slot, 4, "NIU read responses +{}", "NIU read responses"),
            data_clause(slot, 5, "{} word(s) differ", "mismatch count"));
    }
    if (!result.why.empty()) {
        result.letter = first_bad(result.letter, 'F');
        print_slot(ping.source, 0, slot);
    }
    fail_all(result.why);
    return result.letter;
}

// The window a ping from DM0 lands in on a Tensix node or a DE.
uint64_t l1_window() { return BRINGUP_PINGER_BASE + BRINGUP_PINGER_WINDOW; }

// The first 2x2 block of Tensix nodes, so pairs also go along y and diagonally; the first 4 nodes if there is none.
std::vector<CoreCoord> first_block(const std::vector<CoreCoord>& tensix) {
    const auto find = [&](size_t x, size_t y) {
        return std::find_if(tensix.begin(), tensix.end(), [&](const CoreCoord& core) { return key(core) == XY{x, y}; });
    };
    for (const CoreCoord& node : tensix) {
        const auto east = find(node.x + 1, node.y);
        const auto south = find(node.x, node.y + 1);
        const auto corner = find(node.x + 1, node.y + 1);
        if (east != tensix.end() && south != tensix.end() && corner != tensix.end()) {
            return {node, *east, *south, *corner};
        }
    }
    return {tensix.begin(), tensix.begin() + static_cast<std::ptrdiff_t>(std::min(TTSIM_PAIR_NODES, tensix.size()))};
}

// The Tensix nodes L6_5 and L6_7 pair: QUASAR_BRINGUP_NODES, "all" or "x-y,x-y,..."; unset, the first 2x2 block on
// ttsim and all elsewhere. Throws, before any release, on a node that is not a Tensix node of the descriptor or is
// listed twice.
std::vector<CoreCoord> pair_nodes(const Harness& h) {
    const char* env = std::getenv("QUASAR_BRINGUP_NODES");
    const std::string value = env == nullptr ? "" : env;
    const std::vector<CoreCoord>& tensix = h.tensix();
    if (value == "all" || (value.empty() && !h.is_ttsim())) {
        return tensix;
    }
    if (value.empty()) {
        return first_block(tensix);
    }
    std::vector<CoreCoord> nodes;
    std::set<XY> seen;
    for (size_t start = 0; start <= value.size();) {
        const size_t end = std::min(value.find(',', start), value.size());
        const std::string_view item(value.data() + start, end - start);
        start = end + 1;
        const size_t dash = item.find('-');
        if (dash == std::string_view::npos) {
            throw std::invalid_argument(fmt::format("QUASAR_BRINGUP_NODES: '{}' is not x-y", item));
        }
        const char* const mid = item.data() + dash;
        const char* const last = item.data() + item.size();
        size_t x = 0;
        size_t y = 0;
        const auto [x_end, x_error] = std::from_chars(item.data(), mid, x);
        const auto [y_end, y_error] = std::from_chars(mid + 1, last, y);
        if (x_error != std::errc() || y_error != std::errc() || x_end != mid || y_end != last) {
            throw std::invalid_argument(fmt::format("QUASAR_BRINGUP_NODES: '{}' is not x-y", item));
        }
        const auto node =
            std::find_if(tensix.begin(), tensix.end(), [&](const CoreCoord& core) { return key(core) == XY{x, y}; });
        if (node == tensix.end()) {
            throw std::invalid_argument(fmt::format("QUASAR_BRINGUP_NODES: ({},{}) is not a Tensix node", x, y));
        }
        if (!seen.insert(XY{x, y}).second) {
            throw std::invalid_argument(fmt::format("QUASAR_BRINGUP_NODES: ({},{}) is listed twice", x, y));
        }
        nodes.push_back(*node);
    }
    return nodes;
}

// A host write before a release.
struct HostWrite {
    CoreCoord node;
    uint64_t addr = 0;
    std::vector<uint32_t> words;
};

// The window on node and a line on each side.
Region window_region(const std::string& name, const CoreCoord& node) {
    return {
        .name = name,
        .node = node,
        .addr = l1_window() - LINE_BYTES,
        .expected = std::vector<uint32_t>((BRINGUP_PINGER_BYTES + (2 * LINE_BYTES)) / 4)};
}

// Does the host writes, then reads every region: the writes must read back, and the rest is what must not change.
// Fails the test and returns false when a write does not read back.
bool prepare_regions(
    tt::umd::Cluster& cluster,
    const std::string& what,
    const std::vector<HostWrite>& writes,
    std::vector<Region>& regions) {
    for (const HostWrite& write : writes) {
        write_words(cluster, write.node, write.addr, write.words);
    }
    std::vector<std::string> why;
    for (Region& region : regions) {
        read_words(cluster, region.node, region.addr, region.expected);
        Region written = region;
        for (const HostWrite& write : writes) {
            expect_words(written, write.node, write.addr, write.words);
        }
        region_mismatches(what + " before the release:", written, region.expected, why);
    }
    if (!why.empty()) {
        fail_all(why);
        ADD_FAILURE() << what << ": the host's writes do not read back; nothing released";
        return false;
    }
    return true;
}

// Reads every region after the run; each word that differs from what it expects goes to why.
void check_regions(
    tt::umd::Cluster& cluster,
    const std::string& what,
    const std::vector<Region>& regions,
    std::vector<std::string>& why) {
    for (const Region& region : regions) {
        std::vector<uint32_t> after(region.expected.size(), 0);
        read_words(cluster, region.node, region.addr, after);
        region_mismatches(what, region, after, why);
    }
}

// DM0's final and the coordinate it used. Returns whether it trapped: a trap stores mcause and mepc over data words 0
// and 1, so the caller does not read the counts then.
bool dm0_trapped(const std::string& what, const CoreCoord& source, const Slot& slot, std::vector<std::string>& why) {
    const uint32_t final = slot.at(BRINGUP_OFF_FINAL);
    if (final != BRINGUP_FINAL_DM) {
        why.push_back(fmt::format("{} DM0 final {:#010x}: {}", what, final, final_name(final)));
    }
    if (final == BRINGUP_FINAL_TRAP) {
        why.push_back(
            fmt::format("{} DM0 trapped: mcause {:#x}, mepc {:#x}", what, data_word(slot, 0), data_word(slot, 1)));
        return true;
    }
    if (data_word(slot, 0) != noc_coord(source)) {
        why.push_back(fmt::format(
            "{} DM0 {}; {} is {:#x}",
            what,
            data_clause(slot, 0, "used source coordinate {:#x}", "source coordinate"),
            xy(source),
            noc_coord(source)));
    }
    return false;
}

// Data word index holds a poll count from least to POLL_LIMIT.
void check_polls(
    const std::string& what,
    const Slot& slot,
    uint32_t index,
    std::string_view name,
    uint32_t least,
    std::vector<std::string>& why) {
    const uint32_t polls = data_word(slot, index);
    if (polls < least || polls > BRINGUP_POLL_LIMIT) {
        why.push_back(fmt::format(
            "{} DM0 {} {}, expected {} to {}",
            what,
            name,
            data_clause(slot, index, "after {} polls", "polls"),
            least,
            BRINGUP_POLL_LIMIT));
    }
}

// DM0 of west writes its pattern once to the window of every node of the row west..east, itself included. The host
// checks both windows, the source block, and that the window of every other Tensix node and DE did not change.
char multicast_once(
    Harness& h, const WaitBudget& budget, const SingleDmNodes& nodes, const CoreCoord& west, const CoreCoord& east) {
    tt::umd::Cluster& cluster = h.cluster();
    const std::string what = fmt::format("multicast {}->{}..{}", xy(west), xy(west), xy(east));
    const std::vector<uint32_t> pattern = ping_pattern(++g_pings);
    const uint64_t block = BRINGUP_PINGER_BASE;
    const std::vector<CoreCoord> row = {west, east};
    const std::vector<uint32_t> command = {
        NOC_MULTICAST_COORD(west.x, west.y, east.x, east.y),
        static_cast<uint32_t>(l1_window()),
        BRINGUP_PINGER_BYTES,
        static_cast<uint32_t>(row.size())};
    std::vector<HostWrite> writes = {
        {.node = west, .addr = block + BRINGUP_PINGER_CMD_COORD, .words = command},
        {.node = west, .addr = block + BRINGUP_PINGER_SRC, .words = pattern},
    };
    for (uint32_t t = 0; t < row.size(); t++) {
        std::vector<uint32_t> fill(PING_WORDS);
        for (uint32_t i = 0; i < PING_WORDS; i++) {
            fill[i] = ~pattern[i] ^ (TARGET_FILL * t);
        }
        writes.push_back({.node = row[t], .addr = l1_window(), .words = fill});
    }
    std::vector<Region> regions = {
        {.name = "source block",
         .node = west,
         .addr = block,
         .expected = std::vector<uint32_t>((BRINGUP_PINGER_STRIDE + LINE_BYTES) / 4)},
        window_region("window", east),
    };
    for (const CoreCoord& node : h.tensix()) {
        if (key(node) != key(west) && key(node) != key(east)) {
            regions.push_back(window_region("bystander window", node));
        }
    }
    for (const CoreCoord& de : h.de()) {
        regions.push_back(window_region("DE window", de));
    }
    if (!prepare_regions(cluster, what, writes, regions)) {
        return 'F';
    }
    for (Region& region : regions) {
        for (const CoreCoord& node : row) {
            expect_words(region, node, l1_window(), pattern);
        }
    }

    const Ping ping{
        .kind = "multicast", .source = west, .dest = east, .addr = l1_window(), .mode = BRINGUP_DM_MODE_MULTICAST};
    TargetResult result = run_cores(h, budget, ping_run(h, nodes, ping)).front();
    check_regions(cluster, what, regions, result.why);
    const Slot& slot = result.slots[0];
    if (!dm0_trapped(what, west, slot, result.why)) {
        check_polls(what, slot, 1, "multicast ack", 1, result.why);
        if (data_word(slot, 3) != pattern.back()) {
            result.why.push_back(fmt::format(
                "{} DM0 {}, expected {:#010x}",
                what,
                data_clause(slot, 3, "read {:#010x} from the last word of its own copy", "own copy"),
                pattern.back()));
        }
        // A multicast raises the NIU write-ack counter by its number of destinations (ttsim and plain 2x3).
        if (data_word(slot, 2) != row.size()) {
            result.why.push_back(fmt::format(
                "{} DM0 {}, expected +{}",
                what,
                data_clause(slot, 2, "NIU write acks +{}", "NIU write acks"),
                row.size()));
        }
        log_line(
            "{}: ack {}, {}",
            what,
            data_clause(slot, 1, "after {} polls", "polls"),
            data_clause(slot, 2, "NIU write acks +{}", "NIU write acks"));
    }
    if (!result.why.empty()) {
        result.letter = first_bad(result.letter, 'F');
        print_slot(west, 0, slot);
    }
    fail_all(result.why);
    return result.letter;
}

// DM0 of source increments the word at dest's window ATOMIC_INCREMENTS times, each old value back in its read-back
// area. The host checks the word, the old values and that nothing else in the source block or the window changed.
char atomic_once(
    Harness& h, const WaitBudget& budget, const SingleDmNodes& nodes, const CoreCoord& source, const CoreCoord& dest) {
    tt::umd::Cluster& cluster = h.cluster();
    const std::string what = fmt::format("atomic {}->{}", xy(source), xy(dest));
    const uint32_t run_id = ++g_pings;
    // The low 24 bits all ones, so the first increment carries into bit 24.
    const uint32_t start = ((run_id & 0x7F) << 24) | 0x00FFFFFF;
    const uint32_t end = start + ATOMIC_INCREMENTS;
    const uint64_t block = BRINGUP_PINGER_BASE;
    const uint64_t back = block + BRINGUP_PINGER_BACK;
    const std::vector<uint32_t> command = {noc_coord(dest), static_cast<uint32_t>(l1_window()), 0, ATOMIC_INCREMENTS};
    // The target word, then the rest of its line, which must not change.
    std::vector<uint32_t> line = ping_pattern(run_id);
    line.resize(LINE_BYTES / 4);
    line[0] = start;
    std::vector<uint32_t> back_fill(ATOM_WORDS);
    for (uint32_t i = 0; i < ATOM_WORDS; i++) {
        back_fill[i] = start ^ BACK_FILL ^ i;
    }
    const std::vector<HostWrite> writes = {
        {.node = source, .addr = block + BRINGUP_PINGER_CMD_COORD, .words = command},
        {.node = source, .addr = back, .words = back_fill},
        {.node = dest, .addr = l1_window(), .words = line},
    };
    // The source block and the line after it, around words 1 to 3 of the return atom, which are checked on their own;
    // the window and a line on each side on another dest.
    std::vector<Region> regions = {
        {.name = "source block",
         .node = source,
         .addr = block,
         .expected = std::vector<uint32_t>((BRINGUP_PINGER_BACK / 4) + 1)},
        {.name = "source block",
         .node = source,
         .addr = back + (4 * ATOM_WORDS),
         .expected =
             std::vector<uint32_t>((BRINGUP_PINGER_STRIDE + LINE_BYTES - BRINGUP_PINGER_BACK) / 4 - ATOM_WORDS)},
    };
    if (key(dest) != key(source)) {
        regions.push_back(window_region("window", dest));
    }
    if (!prepare_regions(cluster, what, writes, regions)) {
        return 'F';
    }
    for (Region& region : regions) {
        expect_words(region, dest, l1_window(), {end});
        expect_words(region, source, back, {end - 1});
    }

    const Ping ping{
        .kind = "atomic", .source = source, .dest = dest, .addr = l1_window(), .mode = BRINGUP_DM_MODE_NOC_ATOMIC};
    TargetResult result = run_cores(h, budget, ping_run(h, nodes, ping)).front();
    check_regions(cluster, what, regions, result.why);
    std::vector<uint32_t> atom(ATOM_WORDS, 0);
    read_words(cluster, source, back, atom);
    const Slot& slot = result.slots[0];
    if (!dm0_trapped(what, source, slot, result.why)) {
        check_polls(what, slot, 1, "atomic acks", ATOMIC_INCREMENTS, result.why);
        check_polls(what, slot, 3, "atomic old values", ATOMIC_INCREMENTS, result.why);
        for (const auto& [name, index, expected] :
             {std::tuple{"first old value", 4U, start},
              std::tuple{"last old value", 5U, end - 1},
              std::tuple{"increments done", 6U, ATOMIC_INCREMENTS}}) {
            const uint32_t value = data_word(slot, index);
            if (value != expected) {
                // The sentinel means the stub stopped before it wrote this word.
                const std::string read = value == ECHO_SENTINEL ? "not written" : fmt::format("{:#010x}", value);
                result.why.push_back(fmt::format("{} DM0 {} {}, expected {:#010x}", what, name, read, expected));
            }
        }
        // Each increment raises the NIU atomic-response counter by 1, on ttsim and on every emulator image so far.
        if (data_word(slot, 2) != ATOMIC_INCREMENTS) {
            result.why.push_back(fmt::format(
                "{} DM0 {}, expected +{}",
                what,
                data_clause(slot, 2, "NIU atomic responses +{}", "NIU atomic responses"),
                ATOMIC_INCREMENTS));
        }
        log_line(
            "{} at {:#x}: acks {}, old values {}, {}; return atom words 1-3 {:#010x} {:#010x} {:#010x}",
            what,
            l1_window(),
            data_clause(slot, 1, "after {} polls", "polls"),
            data_clause(slot, 3, "after {} polls", "polls"),
            data_clause(slot, 2, "NIU atomic responses +{}", "NIU atomic responses"),
            atom[1],
            atom[2],
            atom[3]);
    }
    // The old value lands in word 0 of the return atom only; words 1 to 3 keep the host's back fill (ttsim and every
    // emulator image so far).
    for (uint32_t i = 1; i < ATOM_WORDS; i++) {
        if (atom[i] != back_fill[i]) {
            result.why.push_back(fmt::format(
                "{} return atom word {} at {:#x} reads {:#010x}, expected the host's back fill {:#010x}",
                what,
                i,
                back + (4 * i),
                atom[i],
                back_fill[i]));
        }
    }
    if (!result.why.empty()) {
        result.letter = first_bad(result.letter, 'F');
        print_slot(source, 0, slot);
    }
    fail_all(result.why);
    return result.letter;
}

}  // namespace

// DM0 of every Tensix node writes and reads its own L1 through the NOC.
void l6_1_self(Harness& h) {
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    GridLetters letters;
    for (const CoreCoord& node : h.tensix()) {
        const char letter =
            ping_once(h, budget, nodes, {.kind = "self", .source = node, .dest = node, .addr = l1_window()});
        letters[key(node)] = letter;
        record_letter("ping_self", node, letter);
    }
    print_grid("L6_1 DM0 writes and reads its own L1 through the NOC", letters);
}

// Node pairs in descriptor order, both ways: DM0 of each node pings its partner's L1.
void l6_2_neighbour(Harness& h) {
    const std::vector<CoreCoord>& tensix = h.tensix();
    if (tensix.size() < 2) {
        GTEST_SKIP() << "S:1n: the image has one Tensix node";
    }
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    GridLetters letters;
    for (size_t i = 0; i < tensix.size(); i++) {
        // An odd last node pairs with the first.
        const size_t partner = (i ^ 1U) < tensix.size() ? (i ^ 1U) : 0;
        const CoreCoord& dest = tensix[partner];
        const char letter =
            ping_once(h, budget, nodes, {.kind = "neighbour", .source = tensix[i], .dest = dest, .addr = l1_window()});
        letters[key(tensix[i])] = letter;
        record_letter(fmt::format("ping_to_{}_{}", dest.x, dest.y), tensix[i], letter);
    }
    print_grid("L6_2 DM0 of each node writes and reads its pair's L1 (letter at the source)", letters);
}

// DM0 of every Tensix node to every DRAM core, at a window inside the emulator's DRAM backing.
void l6_3_dram(Harness& h) {
    ASSERT_FALSE(h.dram().empty()) << "the descriptor lists no DRAM core";
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    GridLetters letters;
    for (const CoreCoord& node : h.tensix()) {
        char letter = 'P';
        for (const CoreCoord& dram : h.dram()) {
            const char ping_letter = ping_once(
                h, budget, nodes, {.kind = "dram", .source = node, .dest = dram, .addr = BRINGUP_PINGER_DRAM_WINDOW});
            record_letter(fmt::format("ping_to_dram_{}_{}", dram.x, dram.y), node, ping_letter);
            letter = first_bad(letter, ping_letter);
        }
        letters[key(node)] = letter;
    }
    print_grid("L6_3 DM0 of each node writes and reads each DRAM core (letter at the source)", letters);
}

// DM0 of every Tensix node to every DE's L1, then DM0 of every DE to every Tensix node's L1.
void l6_4_de(Harness& h) {
    if (h.de().empty()) {
        GTEST_SKIP() << "S:noDE: the image has no DE";
    }
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    GridLetters letters;
    for (const CoreCoord& node : h.tensix()) {
        char letter = 'P';
        for (const CoreCoord& de : h.de()) {
            const char ping_letter =
                ping_once(h, budget, nodes, {.kind = "to DE", .source = node, .dest = de, .addr = l1_window()});
            record_letter(fmt::format("ping_to_de_{}_{}", de.x, de.y), node, ping_letter);
            letter = first_bad(letter, ping_letter);
        }
        letters[key(node)] = letter;
    }
    for (const CoreCoord& de : h.de()) {
        char letter = 'P';
        for (const CoreCoord& node : h.tensix()) {
            const char ping_letter =
                ping_once(h, budget, nodes, {.kind = "from DE", .source = de, .dest = node, .addr = l1_window()});
            record_letter(fmt::format("ping_from_de_{}_{}", de.x, de.y), node, ping_letter);
            letter = first_bad(letter, ping_letter);
        }
        letters[key(de)] = letter;
    }
    // ttsim releases a DE's DM0 alone above, so one ping per DE also releases all 8 of its DMs, as the emulator does.
    if (h.is_ttsim()) {
        for (const CoreCoord& de : h.de()) {
            const Ping ping{
                .kind = "from DE, every DM", .source = de, .dest = h.n0(), .addr = l1_window(), .every_dm = true};
            const char letter = ping_once(h, budget, nodes, ping);
            record_letter(fmt::format("ping_from_de_every_dm_{}_{}", de.x, de.y), h.n0(), letter);
            letters[key(de)] = first_bad(letters[key(de)], letter);
        }
    }
    print_grid(
        "L6_4 Tensix DM0 to each DE's L1 (letter at the Tensix node); DE DM0 to each Tensix node (at the DE)", letters);
}

// Every ordered pair of different nodes among pair_nodes: DM0 of the first pings the second's L1.
void l6_5_matrix(Harness& h) {
    if (h.tensix().size() < 2) {
        GTEST_SKIP() << "S:1n: the image has one Tensix node";
    }
    const std::vector<CoreCoord> chosen = pair_nodes(h);
    if (chosen.size() < 2) {
        GTEST_SKIP() << "QUASAR_BRINGUP_NODES names one node; the matrix needs two";
    }
    log_line("L6_5: {} nodes, {} ordered pairs", chosen.size(), chosen.size() * (chosen.size() - 1));
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    GridLetters letters;
    for (const CoreCoord& source : chosen) {
        char letter = 'P';
        for (const CoreCoord& dest : chosen) {
            if (key(dest) == key(source)) {
                continue;
            }
            const char ping_letter =
                ping_once(h, budget, nodes, {.kind = "matrix", .source = source, .dest = dest, .addr = l1_window()});
            record_letter(fmt::format("ping_to_{}_{}", dest.x, dest.y), source, ping_letter);
            letter = first_bad(letter, ping_letter);
        }
        letters[key(source)] = letter;
    }
    print_grid(
        "L6_5 DM0 of each chosen node writes and reads every other chosen node's L1 (letter at the source)", letters);
}

// DM0 of the west node of the first 2x1 row in the descriptor multicasts one write to the row.
void l6_6_multicast_2x1(Harness& h) {
    const std::vector<CoreCoord>& tensix = h.tensix();
    if (tensix.size() < 2) {
        GTEST_SKIP() << "S:1n: the image has one Tensix node";
    }
    std::optional<std::pair<CoreCoord, CoreCoord>> row;
    for (size_t i = 0; i < tensix.size() && !row; i++) {
        for (const CoreCoord& east : tensix) {
            if (east.y == tensix[i].y && east.x == tensix[i].x + 1) {
                row.emplace(tensix[i], east);
                break;
            }
        }
    }
    if (!row) {
        GTEST_SKIP() << "no two Tensix nodes in the descriptor sit side by side on one row";
    }
    const auto& [west, east] = *row;
    const char letter = multicast_once(h, wait_budget(), single_dm_nodes(h), west, east);
    record_letter("multicast_2x1", west, letter);
    print_grid(
        fmt::format(
            "L6_6 DM0 of {} multicasts one write to {}..{} (letter at the source)", xy(west), xy(west), xy(east)),
        {{key(west), letter}});
}

// Every ordered pair among pair_nodes, each node with itself included: DM0 of the first increments a word of the
// second's L1 through the NOC.
void l6_7_noc_atomic(Harness& h) {
    const std::vector<CoreCoord> chosen = pair_nodes(h);
    log_line("L6_7: {} nodes, {} ordered pairs", chosen.size(), chosen.size() * chosen.size());
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    GridLetters letters;
    for (const CoreCoord& source : chosen) {
        char letter = 'P';
        for (const CoreCoord& dest : chosen) {
            const char atomic_letter = atomic_once(h, budget, nodes, source, dest);
            record_letter(fmt::format("atomic_to_{}_{}", dest.x, dest.y), source, atomic_letter);
            letter = first_bad(letter, atomic_letter);
        }
        letters[key(source)] = letter;
    }
    print_grid(
        "L6_7 DM0 of each chosen node increments a word of every chosen node's L1 (letter at the source)", letters);
}

// qsr.s1 only (the scope table skips it elsewhere): DM0 of N0 pings with the operands tt-metal uses with the NOC ATT
// on, the target named only by its 64-bit address: its own L1 through the local window, then through the worker window,
// then each DE, then each DRAM channel. A host access that does not decode ends the grendel session, so DRAM, which no
// earlier qsr.s1 host access reached, comes last, and a line names each target before the host first touches it.
void l6_8_att_addressing(Harness& h) {
    namespace att = tt::umd::att;
    const att::EndpointResolver resolver(att::GRENDEL_QSR1_MAP);
    const CoreCoord& n0 = h.n0();
    // DM0 reads NOC_NODE_ID, which counts from the package origin: the descriptor's coordinate plus the map's offset.
    const auto n0_coord = static_cast<uint32_t>(
        ((n0.y + att::GRENDEL_QSR1_MAP.package_offset_y) << BRINGUP_NODE_ID_BITS) |
        (n0.x + att::GRENDEL_QSR1_MAP.package_offset_x));
    const auto flat = [&](const CoreCoord& dest, uint64_t addr) {
        return att::resolve_core(resolver, h.soc(), dest, addr, BRINGUP_PINGER_BYTES);
    };
    struct AttPing {
        std::string name;
        CoreCoord dest;
        uint64_t addr = 0;
        uint64_t flat = 0;
    };
    std::vector<AttPing> pings = {
        {.name = "self_local", .dest = n0, .addr = l1_window(), .flat = BRINGUP_ATT_LOCAL_BASE | l1_window()},
        {.name = "self_worker", .dest = n0, .addr = l1_window(), .flat = flat(n0, l1_window())},
    };
    std::vector<CoreCoord> des = h.de();
    std::sort(des.begin(), des.end(), [](const CoreCoord& a, const CoreCoord& b) {
        return std::pair(a.x, a.y) > std::pair(b.x, b.y);
    });
    for (const CoreCoord& de : des) {
        pings.push_back(
            {.name = fmt::format("de_{}_{}", de.x, de.y),
             .dest = de,
             .addr = l1_window(),
             .flat = flat(de, l1_window())});
    }
    const std::vector<std::vector<CoreCoord>> channels = h.soc().get_dram_cores();
    for (size_t ch = 0; ch < channels.size(); ch++) {
        const CoreCoord& dram = channels[ch].at(0);
        pings.push_back(
            {.name = fmt::format("dram_ch{}", ch),
             .dest = dram,
             .addr = BRINGUP_PINGER_DRAM_WINDOW,
             .flat = flat(dram, BRINGUP_PINGER_DRAM_WINDOW)});
    }
    // Before any I/O, tt-umd's map against grendel's boot tables: worker windows of 16 MiB from 0x100_0000_0000 (N0
    // first), full-tile windows of 128 MiB from 0x18_0000_0000 (DE (10,6) at 56), DRAM channels of 8 GiB from
    // 0x1_0000_0000_0000.
    const std::vector<std::pair<std::string, uint64_t>> anchors = {
        {"self_worker", 0x100'0000'0000 + l1_window()},
        {"de_10_6", 0x18'0000'0000 + (uint64_t{56} << 27) + l1_window()},
        {"dram_ch0", 0x1'0000'0000'0000 + BRINGUP_PINGER_DRAM_WINDOW},
    };
    for (const auto& [name, want] : anchors) {
        const auto it =
            std::find_if(pings.begin(), pings.end(), [&](const AttPing& ping) { return ping.name == name; });
        ASSERT_NE(it, pings.end()) << "no " << name << " ping: the descriptor is not the qsr.s1 t6x1 one";
        ASSERT_EQ(it->flat, want) << fmt::format(
            "{}: tt-umd's map gives {:#x}, grendel's boot {:#x}", name, it->flat, want);
    }

    // DM0 of N0 alone through a per-DM release first: without it no ping result means anything.
    const std::vector<std::string> control = qsr_n0_dm0_control(h);
    if (!control.empty()) {
        fail_all(control);
        FAIL() << "the per-DM release does not work on N0 " << xy(n0) << ", so no ping can run";
    }
    const WaitBudget budget = wait_budget();
    const SingleDmNodes nodes = single_dm_nodes(h);
    std::string summary;
    bool all_pass = true;
    for (const AttPing& ping : pings) {
        log_line(
            "L6_8 {}: DM0 of {} to {} at {:#x} through {:#x} (if the session ends here, the host's access to {} "
            "failed)",
            ping.name,
            xy(n0),
            xy(ping.dest),
            ping.addr,
            ping.flat,
            xy(ping.dest));
        const char letter = ping_once(
            h,
            budget,
            nodes,
            {.kind = "ATT " + ping.name,
             .source = n0,
             .dest = ping.dest,
             .addr = ping.addr,
             .mode = BRINGUP_DM_MODE_PINGER_ATT,
             .flat = ping.flat,
             .source_coord = n0_coord});
        record_letter("att_" + ping.name, n0, letter);
        summary += fmt::format("{}{} {}", summary.empty() ? "" : ", ", ping.name, letter);
        all_pass = all_pass && letter == 'P';
    }
    log_line("L6_8 DM0 of {} with ATT addresses: {}", xy(n0), summary);
    // Log only, to explain a failure: a host read that does not decode would end the session.
    if (!all_pass) {
        log_line(
            "L6_8 log only: N0's ATT enable at {:#x} and endpoint row 256 at {:#x}",
            QSR_ATT_ENABLE,
            QSR_ATT_ENDPOINT_256);
        log_line("N0 ATT enable = {:#x} (bit 0 set: on)", read32(h.cluster(), n0, QSR_ATT_ENABLE));
        log_line(
            "N0 endpoint 256 = {:#x} (the boot writes N0's own coordinate, {:#x})",
            read32(h.cluster(), n0, QSR_ATT_ENDPOINT_256),
            n0_coord);
    }
}

}  // namespace quasar_bringup
