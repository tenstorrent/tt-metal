// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 2: memory and stub loading.

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"
#include "harness/bringup_report.hpp"
#include "harness/bringup_stubs.hpp"
#include "internal/tt-2xx/quasar/noc/noc_parameters.h"
#include "layers.hpp"
#include "llrt/hal/tt-2xx/quasar/qa_emulator_models.hpp"

namespace quasar_bringup {

static_assert(BRINGUP_NOC_NODE_ID == NOC_NODE_ID);
static_assert(BRINGUP_NODE_ID_BITS == NOC_ADDR_NODE_ID_BITS);

namespace {

using XY = std::pair<size_t, size_t>;

constexpr uint64_t WINDOW_BYTES = 64 * 1024;
constexpr uint64_t MIB = 1024 * 1024;
constexpr uint32_t NODE_ID_MASK = (1U << BRINGUP_NODE_ID_BITS) - 1;
// Node patterns hold the word index in 20 bits, so they cover at most 4 MiB of L1.
constexpr uint64_t PATTERN_L1_LIMIT = uint64_t{1} << 22;
constexpr uint32_t WORD_INDEX_MASK = (1U << 20) - 1;

XY key(const CoreCoord& node) { return {node.x, node.y}; }

// How many mismatches a check prints in full; the rest are only counted.
constexpr size_t PRINT_LIMIT = 4;

// One L1 range of one node: written first, read back later.
struct Range {
    CoreCoord node;
    uint64_t addr = 0;
    std::vector<uint32_t> words;
};

// L2_2 word: x in bits 31:26, y in bits 25:20, the word index in bits 19:0.
uint32_t node_word(const CoreCoord& node, uint64_t addr) {
    return (static_cast<uint32_t>(node.x) << 26) | (static_cast<uint32_t>(node.y) << 20) |
           static_cast<uint32_t>(addr / sizeof(uint32_t));
}

// Fills a range with node_word.
Range node_range(const CoreCoord& node, uint64_t addr, uint64_t bytes) {
    Range range{.node = node, .addr = addr, .words = std::vector<uint32_t>(bytes / sizeof(uint32_t))};
    for (size_t i = 0; i < range.words.size(); i++) {
        range.words[i] = node_word(node, addr + (i * sizeof(uint32_t)));
    }
    return range;
}

// L2_4 word: bit 31, the sweep in bits 29:28, the node index in bits 27:20, the word index in bits 19:0.
uint32_t sweep_word(uint32_t sweep, size_t node_index, uint64_t addr) {
    return 0x80000000U | (sweep << 28) | (static_cast<uint32_t>(node_index) << 20) |
           static_cast<uint32_t>(addr / sizeof(uint32_t));
}

// L2_5 / L2_5b word: 0xD7A in bits 31:20, the DRAM core index in bits 19:12, the probe index in bits 11:0.
constexpr uint32_t DRAM_TAG = 0xD7A00000U;
uint32_t dram_word(size_t core_index, size_t probe) {
    return DRAM_TAG | (static_cast<uint32_t>(core_index) << 12) | static_cast<uint32_t>(probe);
}

// Rewrites the park word at L1[0] and parks the DM and TRISC mode words of each node on every way out; the nodes are
// marked not loaded up front. For the tests that overwrite low L1 (L2_2, L2_4). A node whose DMs ran the stub keeps it:
// the test skips that region there, and L1[0] is not rewritten (a DM may keep old code in its caches after a rewrite).
class LowL1Restore {
public:
    LowL1Restore(tt::umd::Cluster& cluster, std::vector<CoreCoord> nodes) :
        cluster_(cluster), nodes_(std::move(nodes)) {
        for (const CoreCoord& node : nodes_) {
            const bool keep = !ran_code_overlaps(node, BRINGUP_STUB_A, BRINGUP_STUB_MAX_BYTES).empty();
            keeps_stub_.push_back(keep);
            if (!keep) {
                forget_dm_stub(node);
            }
            forget_trisc_stubs(node);
        }
    }
    ~LowL1Restore() {
        try {
            const auto kept = static_cast<size_t>(std::count(keeps_stub_.begin(), keeps_stub_.end(), true));
            log_line("rewriting the park word at L1[0] and parking the mode words of {} node(s)", nodes_.size() - kept);
            if (kept != 0) {
                log_line("parking the mode words of {} node(s) that keep the DM stub their DMs ran", kept);
            }
            for (size_t i = 0; i < nodes_.size(); i++) {
                if (!keeps_stub_[i]) {
                    write32(cluster_, nodes_[i], BRINGUP_STUB_A, BRINGUP_PARK_WORD);
                }
                park_dm_modes(cluster_, nodes_[i]);
                park_trisc_modes(cluster_, nodes_[i]);
            }
        } catch (const std::exception& e) {
            log_line("rewriting the park word failed: {}", e.what());
            ADD_FAILURE() << "rewriting the park word failed: " << e.what();
        } catch (...) {
            log_line("rewriting the park word failed");
            ADD_FAILURE() << "rewriting the park word failed";
        }
    }
    LowL1Restore(const LowL1Restore&) = delete;
    LowL1Restore& operator=(const LowL1Restore&) = delete;
    LowL1Restore(LowL1Restore&&) = delete;
    LowL1Restore& operator=(LowL1Restore&&) = delete;

private:
    tt::umd::Cluster& cluster_;
    std::vector<CoreCoord> nodes_;
    std::vector<bool> keeps_stub_;
};

// The code that cores released in this process ran in [addr, addr + bytes) of node, as text; empty if none.
std::string ran_code_in(const CoreCoord& node, uint64_t addr, uint64_t bytes) {
    std::string names;
    for (const RanCode& ran : ran_code_overlaps(node, addr, bytes)) {
        names += fmt::format("{}{}", names.empty() ? "" : ", ", ran.name);
    }
    return names;
}

// The DRAM size L2_5 probes: the emulator model's backing on the aether images, which back less DRAM than the
// descriptor lists; else the descriptor's.
uint64_t dram_cap(const Harness& h) {
    if (h.backend() == Backend::AETHER) {
        return tt::tt_metal::quasar_emu::find_model(sim_target().name)->dram_size_per_channel;
    }
    return h.soc().get_dram_bank_size();
}

// 0, then 1 MiB, 2 MiB, 4 MiB ... below cap, then the last word below cap.
std::vector<uint64_t> dram_offsets(uint64_t cap) {
    std::vector<uint64_t> offsets = {0};
    for (uint64_t offset = MIB; offset < cap; offset *= 2) {
        offsets.push_back(offset);
    }
    if (cap >= sizeof(uint32_t) && offsets.back() != cap - sizeof(uint32_t)) {
        offsets.push_back(cap - sizeof(uint32_t));
    }
    return offsets;
}

}  // namespace

void l2_1_node_id_map(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    // Tensix nodes, then DRAM, then DE. A non-empty reason means the node is not read and gets S.
    std::vector<std::tuple<std::string, CoreCoord, std::string>> nodes;
    for (const CoreCoord& node : h.tensix()) {
        nodes.emplace_back("tensix", node, "");
    }
    // DRAM is never read: the aether DRAM tile has no register space on the NoC (tile_dram_model.sv), and on ttsim a
    // DRAM-node read returns DRAM data too.
    for (const CoreCoord& node : h.dram()) {
        nodes.emplace_back("dram", node, "the DRAM tile has no register space on the NoC; a read returns DRAM data");
    }
    for (const CoreCoord& node : h.de()) {
        nodes.emplace_back("de", node, h.is_ttsim() ? "a DE register read is unverified on ttsim" : "");
    }
    std::set<XY> known;
    for (const auto& [type, node, skip] : nodes) {
        known.insert(key(node));
    }

    GridLetters letters;
    for (const auto& [type, node, skip] : nodes) {
        if (!skip.empty()) {
            log_line("{} {}: not read ({}) = S", type, xy(node), skip);
            letters[key(node)] = 'S';
            record_letter("node_id", node, 'S');
            continue;
        }
        const uint32_t raw = read32(cluster, node, BRINGUP_NOC_NODE_ID);
        const XY seen = {raw & NODE_ID_MASK, (raw >> BRINGUP_NODE_ID_BITS) & NODE_ID_MASK};
        // Bits 12 and up hold the NoC grid size (ttsim reads 0x40C there), so 0 means the register was not reached.
        const bool no_size = (raw >> (2 * BRINGUP_NODE_ID_BITS)) == 0;
        const char letter = no_size ? 'F' : (seen == key(node) ? 'P' : (known.contains(seen) ? 'W' : 'F'));
        log_line(
            "{} {}: NOC_NODE_ID {:#010x}, decodes to ({},{}){} = {}",
            type,
            xy(node),
            raw,
            seen.first,
            seen.second,
            no_size ? ", bits 12 and up are 0: register not reached" : "",
            letter);
        if (no_size) {
            ADD_FAILURE() << type << " " << xy(node) << " reads NOC_NODE_ID " << fmt::format("{:#010x}", raw)
                          << ": bits 12 and up are 0, so the register was not reached";
        } else if (letter != 'P') {
            ADD_FAILURE() << type << " " << xy(node) << " reads NOC_NODE_ID " << fmt::format("{:#010x}", raw)
                          << ", which decodes to (" << seen.first << "," << seen.second << ")";
        }
        letters[key(node)] = letter;
        record_letter("node_id", node, letter);
    }
    print_grid("L2_1 NOC_NODE_ID", letters);
}

void l2_2_write_all_read_all(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const uint64_t l1_bytes = h.soc().get_worker_l1_size();
    ASSERT_GE(l1_bytes, 3 * WINDOW_BYTES) << "worker_l1_size";
    ASSERT_LE(l1_bytes, PATTERN_L1_LIMIT) << "worker_l1_size is above what the node pattern encodes";

    // Bottom, middle and top 64 KiB of every Tensix node; on the emulator also the bottom 64 KiB of each DE, whose
    // L1 size is not in the descriptor. ttsim: Tensix nodes only.
    // A range that holds code a released core ran is written around that code (it may still be cached); only the
    // bottom one can.
    std::vector<Range> ranges;
    std::vector<CoreCoord> touched;
    std::vector<CoreCoord> low;
    std::set<XY> written;
    uint64_t written_bytes = 0;
    const auto add_range = [&](const CoreCoord& node, uint64_t addr) {
        std::vector<RanCode> code = ran_code_overlaps(node, addr, WINDOW_BYTES);
        if (!code.empty()) {
            log_line(
                "{} L1 {:#x}-{:#x}: written around {} = S: a core released earlier in this process ran it, so it may "
                "still be cached",
                xy(node),
                addr,
                addr + WINDOW_BYTES,
                ran_code_in(node, addr, WINDOW_BYTES));
            record_letter("kept_code_skip", node, 'S');
        }
        std::sort(code.begin(), code.end(), [](const RanCode& a, const RanCode& b) { return a.addr < b.addr; });
        code.push_back(RanCode{.addr = addr + WINDOW_BYTES});
        const size_t before = ranges.size();
        uint64_t start = addr;
        for (const RanCode& ran : code) {
            if (ran.addr > start) {
                ranges.push_back(node_range(node, start, ran.addr - start));
                written.insert(key(node));
                written_bytes += ran.addr - start;
            }
            start = std::max(start, ran.addr + ran.bytes);
        }
        if (addr == 0 && ranges.size() > before) {
            low.push_back(node);
        }
    };
    for (const CoreCoord& node : h.tensix()) {
        touched.push_back(node);
        for (const uint64_t addr : {uint64_t{0}, l1_bytes / 2, l1_bytes - WINDOW_BYTES}) {
            add_range(node, addr);
        }
    }
    if (!h.is_ttsim()) {
        for (const CoreCoord& node : h.de()) {
            touched.push_back(node);
            add_range(node, 0);
        }
    }
    std::set<XY> touched_keys;
    for (const CoreCoord& node : touched) {
        touched_keys.insert(key(node));
    }
    const LowL1Restore restore(cluster, low);

    log_line("writing {} KiB in {} range(s) on {} node(s)", written_bytes / 1024, ranges.size(), touched.size());
    for (const Range& range : ranges) {
        write_words(cluster, range.node, range.addr, range.words);
    }
    log_line("reading them all back");
    std::map<XY, size_t> mismatches;
    std::map<XY, char> worst;
    for (const Range& range : ranges) {
        std::vector<uint32_t> actual(range.words.size(), 0);
        read_words(cluster, range.node, range.addr, actual);
        for (size_t i = 0; i < actual.size(); i++) {
            if (actual[i] == range.words[i]) {
                continue;
            }
            // W if the word is another written (node, address) pattern; F otherwise.
            const XY from = {actual[i] >> 26, (actual[i] >> 20) & 0x3F};
            const char letter = touched_keys.contains(from) ? 'W' : 'F';
            const uint64_t addr = range.addr + (i * sizeof(uint32_t));
            if (mismatches[key(range.node)]++ < PRINT_LIMIT) {
                log_line(
                    "{} L1 {:#x}: expected {:#010x}, read {:#010x} ({})",
                    xy(range.node),
                    addr,
                    range.words[i],
                    actual[i],
                    letter == 'W' ? fmt::format(
                                        "written for ({},{}) L1 {:#x}",
                                        from.first,
                                        from.second,
                                        uint64_t{actual[i] & WORD_INDEX_MASK} * sizeof(uint32_t))
                                  : std::string("not a written pattern"));
            }
            char& node_letter = worst[key(range.node)];
            node_letter = node_letter == 'F' ? 'F' : letter;
        }
    }
    GridLetters letters;
    for (const CoreCoord& node : touched) {
        // S: nothing was written on the node, because all of its ranges are code that ran and may still be cached.
        const char letter = mismatches[key(node)] != 0 ? worst[key(node)] : (written.contains(key(node)) ? 'P' : 'S');
        if (mismatches[key(node)] != 0) {
            ADD_FAILURE() << xy(node) << ": " << mismatches[key(node)] << " words read back wrong";
        }
        letters[key(node)] = letter;
        record_letter("l1", node, letter);
    }
    print_grid("L2_2 write all, read all", letters);
}

void l2_4_walking_address(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const uint64_t l1_bytes = h.soc().get_worker_l1_size();
    ASSERT_LE(l1_bytes, PATTERN_L1_LIMIT) << "worker_l1_size is above what the sweep pattern encodes";
    const std::vector<CoreCoord>& nodes = h.tensix();
    ASSERT_LE(nodes.size(), 256U) << "the sweep pattern holds the node index in 8 bits";
    const LowL1Restore restore(cluster, nodes);

    // Sweep 0: L1[0] and each address bit 2^k below the L1 size (k = 2..21 for 4 MiB).
    // Sweep 1: every 64 B over the bottom 64 KiB. Sweep 2: every 4 KiB over all of L1.
    std::vector<std::vector<uint64_t>> sweeps(3);
    sweeps[0].push_back(0);
    for (uint64_t addr = 4; addr < l1_bytes; addr *= 2) {
        sweeps[0].push_back(addr);
    }
    for (uint64_t addr = 0; addr < WINDOW_BYTES; addr += 64) {
        sweeps[1].push_back(addr);
    }
    for (uint64_t addr = 0; addr < l1_bytes; addr += 4096) {
        sweeps[2].push_back(addr);
    }

    // An address in code that a released core ran is neither written nor read: it may still be cached.
    const auto ran_code = [&](size_t n, uint64_t addr) {
        return !ran_code_overlaps(nodes[n], addr, sizeof(uint32_t)).empty();
    };
    std::map<XY, size_t> skipped;
    std::map<XY, char> node_letter;
    for (uint32_t sweep = 0; sweep < sweeps.size(); sweep++) {
        log_line("sweep {}: {} addresses per node, {} node(s)", sweep, sweeps[sweep].size(), nodes.size());
        for (size_t n = 0; n < nodes.size(); n++) {
            for (const uint64_t addr : sweeps[sweep]) {
                if (ran_code(n, addr)) {
                    skipped[key(nodes[n])]++;
                    continue;
                }
                write32(cluster, nodes[n], addr, sweep_word(sweep, n, addr));
            }
        }
        for (size_t n = 0; n < nodes.size(); n++) {
            size_t bad = 0;
            for (const uint64_t addr : sweeps[sweep]) {
                if (ran_code(n, addr)) {
                    continue;
                }
                const uint32_t expected = sweep_word(sweep, n, addr);
                const uint32_t actual = read32(cluster, nodes[n], addr);
                if (actual == expected) {
                    continue;
                }
                // W if the word belongs to this sweep (another address or node); F otherwise.
                const bool from_sweep = (actual >> 28) == (0x8U | sweep);
                if (bad++ < PRINT_LIMIT) {
                    log_line(
                        "{} sweep {} L1 {:#x}: expected {:#010x}, read {:#010x}{}",
                        xy(nodes[n]),
                        sweep,
                        addr,
                        expected,
                        actual,
                        from_sweep ? fmt::format(
                                         " (written for node {} L1 {:#x})",
                                         (actual >> 20) & 0xFF,
                                         uint64_t{actual & WORD_INDEX_MASK} * sizeof(uint32_t))
                                   : "");
                }
                char& letter = node_letter[key(nodes[n])];
                letter = letter == 'F' ? 'F' : (from_sweep ? 'W' : 'F');
            }
            if (bad != 0) {
                ADD_FAILURE() << xy(nodes[n]) << " sweep " << sweep << ": " << bad << " of " << sweeps[sweep].size()
                              << " words read back wrong";
            }
        }
    }
    for (const CoreCoord& node : nodes) {
        const auto skip = skipped.find(key(node));
        if (skip != skipped.end()) {
            log_line(
                "{}: {} sweep address(es) not written = S: code that a core released earlier in this process ran, so "
                "it may still be cached",
                xy(node),
                skip->second);
            record_letter("kept_code_skip", node, 'S');
        }
    }
    GridLetters letters;
    for (const CoreCoord& node : nodes) {
        const auto it = node_letter.find(key(node));
        const char letter = it == node_letter.end() ? 'P' : it->second;
        letters[key(node)] = letter;
        record_letter("walk", node, letter);
    }
    print_grid("L2_4 walking address", letters);
}

void l2_5_dram_probe(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const std::vector<CoreCoord>& cores = h.dram();
    ASSERT_FALSE(cores.empty()) << "the descriptor lists no DRAM core";
    const uint64_t cap = dram_cap(h);
    const std::vector<uint64_t> offsets = dram_offsets(cap);
    log_line(
        "DRAM cap {} MiB (descriptor dram_bank_size {} MiB); {} offsets per core on {} core(s)",
        cap / MIB,
        h.soc().get_dram_bank_size() / MIB,
        offsets.size(),
        cores.size());

    // Write every core first, then read every core.
    for (size_t c = 0; c < cores.size(); c++) {
        for (size_t p = 0; p < offsets.size(); p++) {
            write32(cluster, cores[c], offsets[p], dram_word(c, p));
        }
    }
    for (size_t c = 0; c < cores.size(); c++) {
        char letter = 'P';
        for (size_t p = 0; p < offsets.size(); p++) {
            const uint32_t expected = dram_word(c, p);
            const uint32_t actual = read32(cluster, cores[c], offsets[p]);
            if (actual == expected) {
                continue;
            }
            // W if the word is another probe's (aliasing); F otherwise.
            const bool aliased = (actual & 0xFFF00000U) == DRAM_TAG && (actual & 0xFFFU) < offsets.size();
            std::string why = "not a probe value";
            if (aliased) {
                const size_t from_core = (actual >> 12) & 0xFF;
                const size_t from_probe = actual & 0xFFF;
                why = fmt::format(
                    "written at DRAM core {} offset {:#x}",
                    from_core < cores.size() ? xy(cores[from_core]) : std::to_string(from_core),
                    offsets[from_probe]);
            }
            log_line(
                "DRAM {} offset {:#x}: expected {:#010x}, read {:#010x} ({})",
                xy(cores[c]),
                offsets[p],
                expected,
                actual,
                why);
            ADD_FAILURE() << "DRAM " << xy(cores[c]) << " offset " << fmt::format("{:#x}", offsets[p]) << ": " << why;
            letter = letter == 'F' ? 'F' : (aliased ? 'W' : 'F');
        }
        log_line("DRAM {}: {} offsets up to {:#x} = {}", xy(cores[c]), offsets.size(), offsets.back(), letter);
        record_letter("dram", cores[c], letter);
    }
}

void l2_5b_dram_past_backing(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    const std::vector<CoreCoord>& cores = h.dram();
    const uint64_t cap = dram_cap(h);
    const uint64_t bank = h.soc().get_dram_bank_size();
    if (bank <= cap) {
        GTEST_SKIP() << "dram_bank_size " << bank << " is not above the backing cap " << cap;
    }
    // Two words below the cap, then offsets past it: cap, cap + 1 MiB, 2 cap, 4 cap ... below dram_bank_size.
    const std::vector<uint64_t> below = {0, MIB};
    std::vector<uint64_t> past = {cap, cap + MIB};
    for (uint64_t offset = 2 * cap; offset < bank; offset *= 2) {
        past.push_back(offset);
    }
    std::vector<uint64_t> offsets = below;
    offsets.insert(offsets.end(), past.begin(), past.end());
    log_line("probing past the {} MiB backing up to {} MiB on {} DRAM core(s)", cap / MIB, bank / MIB, cores.size());

    for (size_t c = 0; c < cores.size(); c++) {
        for (size_t p = 0; p < offsets.size(); p++) {
            write32(cluster, cores[c], offsets[p], dram_word(c, p));
        }
    }
    // Recorded, not checked: the emulator backs only the cap, so a wrap is expected.
    for (size_t c = 0; c < cores.size(); c++) {
        bool wrapped = false;
        std::string summary;
        for (size_t p = 0; p < offsets.size(); p++) {
            const uint32_t actual = read32(cluster, cores[c], offsets[p]);
            const bool own = actual == dram_word(c, p);
            const bool is_probe = (actual & 0xFFF00000U) == DRAM_TAG && (actual & 0xFFFU) < offsets.size();
            const std::string seen = own        ? "own value"
                                     : is_probe ? fmt::format("value written at {:#x}", offsets[actual & 0xFFF])
                                                : fmt::format("{:#010x}", actual);
            log_line("DRAM {} offset {:#x}: {}", xy(cores[c]), offsets[p], seen);
            wrapped = wrapped || (p < below.size() && !own);
            summary += fmt::format("{}{:#x}={}", summary.empty() ? "" : "; ", offsets[p], seen);
        }
        ::testing::Test::RecordProperty(fmt::format("dram_past_backing_{}_{}", cores[c].x, cores[c].y), summary);
        log_line("DRAM {}: {} (recorded, not a failure)", xy(cores[c]), wrapped ? "wraps" : "no wrap below the cap");
        record_letter("dram_past", cores[c], wrapped ? 'W' : 'P');
    }
}

void l2_6a_load_dm_stub_one_node(Harness& h) {
    const CoreCoord& node = h.n0();
    const OnScopeExit park([&] { park_dm_modes(h.cluster(), node); });
    log_line("stub folder {}", stub_dir().string());
    const StubCheck load = ensure_dm_stub_loaded(h.cluster(), node);
    log_line("load on {}: {} bytes compared, {} mismatched", xy(node), load.bytes_checked, load.mismatches);
    EXPECT_EQ(load.mismatches, 0U) << load.first_mismatch;
    const StubCheck again = verify_dm_stub(h.cluster(), node);
    log_line("re-check on {}: {} code bytes compared, {} mismatched", xy(node), again.bytes_checked, again.mismatches);
    EXPECT_EQ(again.mismatches, 0U) << again.first_mismatch;
    record_letter("dm_stub", node, ::testing::Test::HasFailure() ? 'F' : 'P');
}

void l2_6_load_and_check(Harness& h) {
    tt::umd::Cluster& cluster = h.cluster();
    std::vector<CoreCoord> nodes = h.tensix();
    nodes.insert(nodes.end(), h.de().begin(), h.de().end());
    GridLetters letters;
    for (const CoreCoord& node : nodes) {
        const OnScopeExit park([&] { park_dm_modes(cluster, node); });
        const StubCheck load = ensure_dm_stub_loaded(cluster, node);
        const StubCheck code = verify_dm_stub(cluster, node);
        log_line(
            "{}: load {} bytes compared, {} mismatched; re-check {} code bytes, {} mismatched",
            xy(node),
            load.bytes_checked,
            load.mismatches,
            code.bytes_checked,
            code.mismatches);
        EXPECT_EQ(load.mismatches, 0U) << load.first_mismatch;
        EXPECT_EQ(code.mismatches, 0U) << code.first_mismatch;
        const char letter = load.mismatches == 0 && code.mismatches == 0 ? 'P' : 'F';
        letters[key(node)] = letter;
        record_letter("dm_stub", node, letter);
    }
    print_grid("L2_6 load and check (Tensix and DE)", letters);
}

}  // namespace quasar_bringup
