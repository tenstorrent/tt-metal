// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "harness/bringup_stubs.hpp"

#include <fmt/format.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"

namespace quasar_bringup {

namespace {

constexpr size_t MARKER_WORD = 1;  // the marker sits at entry+4

std::set<std::pair<size_t, size_t>>& loaded_nodes() {
    static std::set<std::pair<size_t, size_t>> nodes;
    return nodes;
}

void compare_range(
    tt::umd::Cluster& cluster,
    const tt::umd::CoreCoord& node,
    uint64_t addr,
    const std::vector<uint32_t>& expected,
    StubCheck& check) {
    std::vector<uint32_t> actual(expected.size(), 0);
    read_words(cluster, node, addr, actual);
    check.bytes_checked += expected.size() * sizeof(uint32_t);
    for (size_t i = 0; i < expected.size(); i++) {
        if (actual[i] != expected[i]) {
            if (check.mismatches == 0) {
                check.first_mismatch = fmt::format(
                    "{} L1 {:#x}: expected {:#010x}, read {:#010x}",
                    xy(node),
                    addr + (i * sizeof(uint32_t)),
                    expected[i],
                    actual[i]);
            }
            check.mismatches++;
        }
    }
}

}  // namespace

std::filesystem::path stub_dir() {
    const char* env = std::getenv("QUASAR_BRINGUP_STUB_DIR");
    if (env != nullptr && *env != '\0') {
        return env;
    }
    return QUASAR_BRINGUP_STUB_DIR;
}

std::vector<uint32_t> read_stub_file(const std::string& file_name, size_t max_bytes) {
    const std::filesystem::path path = stub_dir() / file_name;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(fmt::format("cannot open stub {}", path.string()));
    }
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.empty() || bytes.size() > max_bytes) {
        throw std::runtime_error(fmt::format("stub {} is {} bytes; limit {}", path.string(), bytes.size(), max_bytes));
    }
    std::vector<uint32_t> words((bytes.size() + sizeof(uint32_t) - 1) / sizeof(uint32_t), 0);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

namespace {

// qsr.s1 runs the NOC ATT, so it loads the build whose pinger takes ATT operands.
const char* dm_stub_file() { return Harness::get().backend() == Backend::QSR_S1 ? "dm_stub_qsr.bin" : "dm_stub.bin"; }

}  // namespace

const std::vector<uint32_t>& dm_stub_image() {
    static const std::vector<uint32_t> image = [] {
        std::vector<uint32_t> words = read_stub_file(dm_stub_file(), BRINGUP_STUB_MAX_BYTES);
        if (words.size() <= MARKER_WORD) {
            throw std::runtime_error(fmt::format("{} has no marker word", dm_stub_file()));
        }
        words[MARKER_WORD] = BRINGUP_MARK_A;
        return words;
    }();
    return image;
}

StubCheck ensure_dm_stub_loaded(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    const auto key = std::make_pair(node.x, node.y);
    if (loaded_nodes().contains(key)) {
        return verify_dm_stub(cluster, node);
    }
    const std::vector<uint32_t>& code = dm_stub_image();
    // DM mode words 0; TRISC mode words park, since TRISC mode 0 is report.
    std::vector<uint32_t> modes(BRINGUP_MODE_AREA_BYTES / sizeof(uint32_t), 0);
    for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
        modes[(BRINGUP_TRISC_MODE_BASE - BRINGUP_DM_MODE_BASE + (k * BRINGUP_MODE_STRIDE)) / sizeof(uint32_t)] =
            BRINGUP_TRISC_MODE_PARK;
    }
    const std::vector<uint32_t> zero_slots(BRINGUP_NUM_SLOTS * BRINGUP_SLOT_BYTES / sizeof(uint32_t), 0);
    log_line("loading {} ({} bytes) on {}", dm_stub_file(), code.size() * sizeof(uint32_t), xy(node));
    write_words(cluster, node, BRINGUP_STUB_A, code);
    write_words(cluster, node, BRINGUP_DM_MODE_BASE, modes);
    write_words(cluster, node, BRINGUP_SLOT_BASE, zero_slots);

    StubCheck check;
    compare_range(cluster, node, BRINGUP_STUB_A, code, check);
    compare_range(cluster, node, BRINGUP_DM_MODE_BASE, modes, check);
    compare_range(cluster, node, BRINGUP_SLOT_BASE, zero_slots, check);
    if (check.mismatches == 0) {
        loaded_nodes().insert(key);
    }
    return check;
}

StubCheck verify_dm_stub(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    StubCheck check;
    compare_range(cluster, node, BRINGUP_STUB_A, dm_stub_image(), check);
    return check;
}

void forget_dm_stub(const tt::umd::CoreCoord& node) { loaded_nodes().erase(std::make_pair(node.x, node.y)); }

void write_dm_modes(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, const std::array<uint32_t, 8>& modes) {
    std::array<uint32_t, 8 * BRINGUP_MODE_STRIDE / sizeof(uint32_t)> words{};
    for (size_t dm = 0; dm < modes.size(); dm++) {
        words[dm * BRINGUP_MODE_STRIDE / sizeof(uint32_t)] = modes[dm];
    }
    write_words(cluster, node, BRINGUP_DM_MODE_BASE, words);
}

void park_dm_modes(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    std::array<uint32_t, 8> modes{};
    modes.fill(BRINGUP_DM_MODE_PARK);
    write_dm_modes(cluster, node, modes);
}

namespace {

std::set<std::pair<size_t, size_t>>& trisc_loaded_nodes() {
    static std::set<std::pair<size_t, size_t>> nodes;
    return nodes;
}

// The TRISC stub as read from the file, its marker not yet patched.
const std::vector<uint32_t>& trisc_stub_file() {
    static const std::vector<uint32_t> image = [] {
        std::vector<uint32_t> words = read_stub_file("trisc_stub.bin", BRINGUP_TRISC_STUB_MAX_BYTES);
        if (words.size() <= MARKER_WORD) {
            throw std::runtime_error("trisc_stub.bin has no marker word");
        }
        return words;
    }();
    return image;
}

std::vector<uint32_t> trisc_copy(uint32_t k, bool override) {
    std::vector<uint32_t> words = trisc_stub_file();
    words[MARKER_WORD] = trisc_marker(k, override);
    return words;
}

}  // namespace

uint64_t trisc_stub_addr(uint32_t k, bool override) {
    return override ? BRINGUP_TRISC_OVR_BASE + (uint64_t{k} * BRINGUP_TRISC_OVR_STRIDE)
                    : BRINGUP_TRISC_STUB_BASE + (uint64_t{k} * BRINGUP_TRISC_STUB_STRIDE);
}

uint32_t trisc_marker(uint32_t k, bool override) { return BRINGUP_MARK_T | (override ? BRINGUP_MARK_T_OVR : 0U) | k; }

StubCheck ensure_trisc_stubs_loaded(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    const auto key = std::make_pair(node.x, node.y);
    if (trisc_loaded_nodes().contains(key)) {
        return verify_trisc_stubs(cluster, node);
    }
    log_line(
        "loading trisc_stub.bin ({} bytes) x {} default + {} override copies on {}",
        trisc_stub_file().size() * sizeof(uint32_t),
        BRINGUP_NUM_TRISCS,
        BRINGUP_NUM_TRISCS,
        xy(node));
    for (const bool override : {false, true}) {
        for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
            write_words(cluster, node, trisc_stub_addr(k, override), trisc_copy(k, override));
        }
    }
    park_trisc_modes(cluster, node);
    const std::vector<uint32_t> zero_slots(BRINGUP_NUM_TRISCS * BRINGUP_SLOT_BYTES / sizeof(uint32_t), 0);
    const uint64_t slots_addr = BRINGUP_SLOT_BASE + (BRINGUP_TRISC_SLOT_FIRST * BRINGUP_SLOT_BYTES);
    write_words(cluster, node, slots_addr, zero_slots);

    StubCheck check = verify_trisc_stubs(cluster, node);
    std::vector<uint32_t> modes(BRINGUP_NUM_TRISCS * BRINGUP_MODE_STRIDE / sizeof(uint32_t), 0);
    for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
        modes[k * BRINGUP_MODE_STRIDE / sizeof(uint32_t)] = BRINGUP_TRISC_MODE_PARK;
    }
    compare_range(cluster, node, BRINGUP_TRISC_MODE_BASE, modes, check);
    compare_range(cluster, node, slots_addr, zero_slots, check);
    if (check.mismatches == 0) {
        trisc_loaded_nodes().insert(key);
    }
    return check;
}

StubCheck verify_trisc_stubs(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    StubCheck check;
    for (const bool override : {false, true}) {
        for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
            compare_range(cluster, node, trisc_stub_addr(k, override), trisc_copy(k, override), check);
        }
    }
    return check;
}

void forget_trisc_stubs(const tt::umd::CoreCoord& node) { trisc_loaded_nodes().erase(std::make_pair(node.x, node.y)); }

void write_trisc_modes(
    tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, const std::array<uint32_t, BRINGUP_NUM_TRISCS>& modes) {
    std::array<uint32_t, BRINGUP_NUM_TRISCS * BRINGUP_MODE_STRIDE / sizeof(uint32_t)> words{};
    for (size_t k = 0; k < modes.size(); k++) {
        words[k * BRINGUP_MODE_STRIDE / sizeof(uint32_t)] = modes[k];
    }
    write_words(cluster, node, BRINGUP_TRISC_MODE_BASE, words);
}

void park_trisc_modes(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    std::array<uint32_t, BRINGUP_NUM_TRISCS> modes{};
    modes.fill(BRINGUP_TRISC_MODE_PARK);
    write_trisc_modes(cluster, node, modes);
}

namespace {

// Per node: whether any DM was released, and the TRISCs (bit k) that were.
struct Released {
    bool dms = false;
    uint32_t triscs = 0;
};

std::map<std::pair<size_t, size_t>, Released>& released_nodes() {
    static std::map<std::pair<size_t, size_t>, Released> nodes;
    return nodes;
}

}  // namespace

void note_dms_released(const tt::umd::CoreCoord& node) { released_nodes()[std::make_pair(node.x, node.y)].dms = true; }

void note_triscs_released(const tt::umd::CoreCoord& node, uint32_t triscs) {
    if (triscs != 0) {
        released_nodes()[std::make_pair(node.x, node.y)].triscs |= triscs;
    }
}

std::vector<RanCode> ran_code_overlaps(const tt::umd::CoreCoord& node, uint64_t addr, uint64_t bytes) {
    std::vector<RanCode> out;
    const auto it = released_nodes().find(std::make_pair(node.x, node.y));
    if (it == released_nodes().end()) {
        return out;
    }
    const auto add = [&](uint64_t start, uint64_t size, std::string name) {
        if (addr < start + size && start < addr + bytes) {
            out.push_back(RanCode{.addr = start, .bytes = size, .name = std::move(name)});
        }
    };
    if (it->second.dms) {
        add(BRINGUP_STUB_A, BRINGUP_STUB_MAX_BYTES, "the DM stub region");
    }
    for (uint32_t k = 0; k < BRINGUP_NUM_TRISCS; k++) {
        if (((it->second.triscs >> k) & 1U) != 0) {
            add(trisc_stub_addr(k, false), BRINGUP_TRISC_STUB_MAX_BYTES, fmt::format("TRISC{}'s default copy", k));
            add(trisc_stub_addr(k, true), BRINGUP_TRISC_STUB_MAX_BYTES, fmt::format("TRISC{}'s override copy", k));
        }
    }
    return out;
}

}  // namespace quasar_bringup
