// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "noc_plan.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <climits>
#include <cstdlib>
#include <stdexcept>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <internal/mesh_device.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/experimental/ethernet_cores.hpp>
#include <tt-metalium/experimental/noc_test_endpoints.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt_stl/assert.hpp>

#include "impl/context/metal_context.hpp"
#include "noc_report.hpp"

namespace tt::tt_metal::noc_eth {
namespace {

std::string_view strip(std::string_view s) {
    const auto space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    while (!s.empty() && space(s.front())) {
        s.remove_prefix(1);
    }
    while (!s.empty() && space(s.back())) {
        s.remove_suffix(1);
    }
    return s;
}

std::vector<std::string_view> split(std::string_view s, char sep) {
    std::vector<std::string_view> parts;
    for (size_t start = 0;;) {
        const size_t at = s.find(sep, start);
        parts.push_back(s.substr(start, at == std::string_view::npos ? std::string_view::npos : at - start));
        if (at == std::string_view::npos) {
            return parts;
        }
        start = at + 1;
    }
}

// Python's int(text, base), base 0 (0x, 0o and 0b prefixes) or 10: surrounding whitespace, a sign, and single
// underscores between digits; base 0 takes no leading zero on a non-zero decimal
int64_t py_int(std::string_view text, int base) {
    const auto invalid = [&] {
        return std::invalid_argument(fmt::format("invalid literal for int() with base {}: '{}'", base, text));
    };
    std::string_view s = strip(text);
    bool negative = false;
    if (!s.empty() && (s.front() == '+' || s.front() == '-')) {
        negative = s.front() == '-';
        s.remove_prefix(1);
    }
    int radix = 10;
    if (base == 0 && s.size() >= 2 && s[0] == '0') {
        switch (std::tolower(static_cast<unsigned char>(s[1]))) {
            case 'x': radix = 16; break;
            case 'o': radix = 8; break;
            case 'b': radix = 2; break;
            default: break;
        }
    }
    const bool prefixed = radix != 10;
    if (prefixed) {
        s.remove_prefix(2);
    }
    std::string digits;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] != '_') {
            digits += s[i];
            continue;
        }
        const bool after_digit = i == 0 ? prefixed : s[i - 1] != '_';
        if (!after_digit || i + 1 == s.size()) {
            throw invalid();
        }
    }
    if (digits.empty() ||
        (base == 0 && !prefixed && digits[0] == '0' && digits.find_first_not_of('0') != std::string::npos)) {
        throw invalid();
    }
    uint64_t magnitude = 0;
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), magnitude, radix);
    const uint64_t limit = negative ? uint64_t{1} << 63 : static_cast<uint64_t>(INT64_MAX);
    if (ec != std::errc() || end != digits.data() + digits.size() || magnitude > limit) {
        throw invalid();
    }
    return negative ? static_cast<int64_t>(0 - magnitude) : static_cast<int64_t>(magnitude);
}

// test_noc_integrity.py's env_int: int(os.environ.get(name, str(fallback)), 0)
int64_t env_int(const char* name, int64_t fallback) {
    const char* value = std::getenv(name);
    return value == nullptr ? fallback : py_int(value, 0);
}

std::shared_ptr<const Dest> make_dest(std::string kind, uint32_t x, uint32_t y, std::string label, int channel = -1) {
    return std::make_shared<const Dest>(
        Dest{.kind = std::move(kind), .x = x, .y = y, .label = std::move(label), .channel = channel});
}

// An endpoint from noc_test::get_endpoints as a destination (_extra_dests): the NOCs that target it, its address (none:
// the DRAM region's), and whether each source writes its own slot there
struct Extra {
    std::shared_ptr<const Dest> dest;
    std::array<bool, 2> nocs{};
    std::optional<uint64_t> base;
    bool per_slot = true;
};

// The cores an Ethernet sender reads back after its multicasts (from_eth_multicast): the whole Tensix grid of the
// rows under test, from its Ethernet tile (down its own column, then along every row). Never inside the rectangle: no
// self entry, an ack from every core, no loopback types. With fewer rows than the grid, the first core of the next row
// must keep its poison.
std::vector<std::shared_ptr<const Dest>> eth_mcast_entries(
    distributed::MeshDevice& mesh, const CoreCoord& grid, int64_t rows) {
    TT_FATAL(rows > 0 && grid.x > 0, "list index out of range");  // Python's cores[0] of an empty grid
    const CoreCoord lo = mesh.worker_core_from_logical_core(CoreCoord(0, 0));
    const CoreCoord hi = mesh.worker_core_from_logical_core(CoreCoord(grid.x - 1, rows - 1));
    const std::array<uint32_t, 4> rect = {
        static_cast<uint32_t>(lo.x),
        static_cast<uint32_t>(lo.y),
        static_cast<uint32_t>(hi.x),
        static_cast<uint32_t>(hi.y)};
    struct Member {
        CoreCoord logical;
        std::string shape;
        uint32_t role = 0;
    };
    std::vector<Member> members;
    for (int64_t y = 0; y < rows; y++) {
        for (uint32_t x = 0; x < grid.x; x++) {
            members.push_back({CoreCoord(x, y), "grid"});
        }
    }
    const auto acks = static_cast<uint32_t>(members.size());
    if (rows < static_cast<int64_t>(grid.y)) {
        members.push_back({CoreCoord(0, rows), "grid leak", NOC_MCAST_LEAK});
    }
    std::vector<std::shared_ptr<const Dest>> entries;
    for (size_t k = 0; k < members.size(); k++) {
        const Member& m = members[k];
        const CoreCoord v = mesh.worker_core_from_logical_core(m.logical);
        Dest entry{
            .kind = "mcast",
            .x = static_cast<uint32_t>(v.x),
            .y = static_cast<uint32_t>(v.y),
            .label = fmt::format("tensix [logical {}-{}, virtual {}-{}]", m.logical.x, m.logical.y, v.x, v.y),
            .via = " by " + m.shape,
            .shape = m.shape,
            .flags = m.role | (k == 0 ? uint32_t{NOC_MCAST_FIRST} : 0u),
            .acks = acks,
            .rect = rect,
        };
        entries.push_back(std::make_shared<const Dest>(std::move(entry)));
    }
    return entries;
}

}  // namespace

std::string_view case_name(Case test_case) {
    switch (test_case) {
        case Case::UNICAST: return "from_eth_unicast";
        case Case::MULTICAST: return "from_eth_multicast";
    }
    TT_THROW("unknown NOC integrity case {}", static_cast<int>(test_case));
}

std::string round_name(const Settings& p, size_t r) {
    if (std::any_of(p.rounds.begin(), p.rounds.end(), [](const Round& q) { return q.back_to_back; })) {
        return p.rounds.at(r).back_to_back ? "back to back" : "one at a time";
    }
    return fmt::format("burst {}", p.rounds.at(r).burst);
}

std::string rounds_str(const Settings& p) {
    std::vector<int64_t> bursts;
    for (const Round& r : p.rounds) {
        if (std::find(bursts.begin(), bursts.end(), r.burst) == bursts.end()) {
            bursts.push_back(r.burst);
        }
    }
    std::string text = fmt::format("burst {}", fmt::join(bursts, " and "));
    if (std::none_of(p.rounds.begin(), p.rounds.end(), [](const Round& q) { return q.back_to_back; })) {
        return text;
    }
    return text + ", one at a time, then again back to back (several in flight, one barrier per chain)";
}

std::string rounds_suffix(const Settings& p, const std::set<int64_t>& rounds) {
    if (std::none_of(p.rounds.begin(), p.rounds.end(), [](const Round& q) { return q.back_to_back; })) {
        std::vector<int64_t> bursts;
        bursts.reserve(rounds.size());
        for (const int64_t r : rounds) {
            bursts.push_back(p.rounds.at(static_cast<size_t>(r)).burst);
        }
        std::sort(bursts.begin(), bursts.end());
        return fmt::format(" at burst{} {}", bursts.size() > 1 ? "s" : "", fmt::join(bursts, " and "));
    }
    if (rounds.size() == p.rounds.size()) {
        return " in both rounds";
    }
    return fmt::format(" {} only", round_name(p, static_cast<size_t>(*rounds.begin())));
}

Settings read_settings(Case test_case) {
    Settings p;
    p.test_case = test_case;
    const bool mcast = test_case == Case::MULTICAST;
    if (mcast) {
        // What the multicasts send around their data, as production does: NOC_TEST_MCAST_FLAGS=0 / _ATOMICS=0 drop
        // the 4-byte flag that ends each chain / the multicast atomic increments
        p.mcast_sync = (env_int("NOC_TEST_MCAST_FLAGS", 1) != 0 ? uint32_t{NOC_MCAST_SYNC_FLAG} : 0u) |
                       (env_int("NOC_TEST_MCAST_ATOMICS", 1) != 0 ? uint32_t{NOC_MCAST_SYNC_ATOMIC} : 0u);
    }
    p.iterations = env_int("NOC_TEST_ITERATIONS", 1);
    p.slice_size = env_int("NOC_TEST_SLICE_SIZE", 4096);
    p.timeout_ms = env_int("NOC_TEST_TIMEOUT_MS", 2000);
    p.packet_size = env_int("NOC_TEST_PACKET_SIZE", 2048);
    // from_eth_unicast runs every launch at burst 1, then at burst 8 (each slice written 8 times before the barrier,
    // more packets in flight, as fabric forwards to local cores); from_eth_multicast one at a time, then back to back
    // (several in flight, one barrier per chain), as fabric forwards back to back. NOC_TEST_BURST=n sets every round's
    // burst (from_eth_unicast then runs one); NOC_TEST_MCAST_BACK_TO_BACK=0 drops the back-to-back round
    std::vector<Round> rounds = {{1, false}, {8, false}};
    if (mcast) {
        rounds = {{1, false}, {1, true}};
    }
    if (const char* burst = std::getenv("NOC_TEST_BURST"); burst != nullptr && *burst != '\0') {
        for (Round& r : rounds) {
            r.burst = env_int("NOC_TEST_BURST", 1);
        }
    }
    if (env_int("NOC_TEST_MCAST_BACK_TO_BACK", 1) == 0) {
        std::erase_if(rounds, [](const Round& r) { return r.back_to_back; });
    }
    p.rounds.clear();
    for (const Round& r : rounds) {  // the distinct rounds, in order
        if (std::find(p.rounds.begin(), p.rounds.end(), r) == p.rounds.end()) {
            p.rounds.push_back(r);
        }
    }
    p.vc = env_int("NOC_TEST_VC", 2);
    p.tensix_rows = env_int("NOC_TEST_TENSIX_ROWS", 0);
    p.dram_all_nius = env_int("NOC_TEST_DRAM_ALL_NIUS", 0);
    p.pcie = env_int("NOC_TEST_PCIE", 2);
    p.arc = env_int("NOC_TEST_ARC", 2);
    p.x280 = env_int("NOC_TEST_X280", 2);
    if (const char* channels = std::getenv("NOC_TEST_ETH_CHANNELS"); channels != nullptr && *channels != '\0') {
        p.eth_channels.emplace();
        for (const std::string_view c : split(channels, ',')) {
            if (!strip(c).empty()) {
                p.eth_channels->insert(py_int(c, 10));
            }
        }
    }
    // Zero pattern passes or a zero packet size would run no transfers (or never end a slice) yet look like a pass
    TT_FATAL(p.iterations >= 1, "NOC_TEST_ITERATIONS must be at least 1");
    TT_FATAL(p.slice_size > 0 && p.slice_size % ALIGN == 0, "NOC_TEST_SLICE_SIZE must be a positive multiple of 64");
    TT_FATAL(p.packet_size > 0 && p.packet_size % 16 == 0, "NOC_TEST_PACKET_SIZE must be a positive multiple of 16");
    for (const Round& r : p.rounds) {
        TT_FATAL(r.burst >= 1, "NOC_TEST_BURST must be at least 1");
    }
    TT_FATAL(0 <= p.vc && p.vc < 4, "NOC_TEST_VC must be a unicast VC (0-3)");
    // from_eth_unicast runs all 16 types at each burst, from_eth_multicast the 8 multicast types without loopback
    const int64_t default_mask = mcast ? int64_t{MCAST_ETH_TXNS} : int64_t{ALL_TXNS};
    p.txn_mask = env_int("NOC_TEST_TXN_MASK", default_mask);
    const int64_t case_txns = mcast ? int64_t{MCAST_TXNS} : int64_t{ALL_TXNS};
    TT_FATAL(p.txn_mask != 0 && (p.txn_mask & ~case_txns) == 0, "NOC_TEST_TXN_MASK must select from {:#x}", case_txns);
    p.inject_txn = env_int("NOC_TEST_INJECT_TXN", NOC_INJECT_ANY);
    TT_FATAL(
        p.inject_txn == NOC_INJECT_ANY || (0 <= p.inject_txn && p.inject_txn < NUM_ANY_TXNS),
        "NOC_TEST_INJECT_TXN must be 0-31");
    p.inject_chip = env_int("NOC_TEST_INJECT_CHIP", -1);
    if (const char* dest = std::getenv("NOC_TEST_INJECT_DEST"); dest != nullptr && *dest != '\0') {
        p.inject_dest = dest;
        std::vector<int64_t> xy;
        for (const std::string_view v : split(dest, '-')) {
            xy.push_back(py_int(v, 0));
        }
        TT_FATAL(xy.size() == 2, "NOC_TEST_INJECT_DEST is the destination's x-y as the kernel gets it");
        p.inject_xy = {xy[0], xy[1]};
    }
    if (p.inject_txn != NOC_INJECT_ANY) {
        log_warning(
            tt::LogTest,
            "NOC integrity: NOC_TEST_INJECT_TXN={}: a test-only fault on {} (chip {}, destination {})",
            p.inject_txn,
            txn_str(static_cast<uint32_t>(p.inject_txn), p.packet_size),
            p.inject_chip < 0 ? std::string("every") : std::to_string(p.inject_chip),
            p.inject_dest.value_or("every"));
    }
    // NOC_TEST_DRY_RUN=1 launches no kernels, to check that every pair then fails
    const char* dry_run = std::getenv("NOC_TEST_DRY_RUN");
    p.dry_run = dry_run != nullptr && std::string_view(dry_run) == "1";
    const char* exit_on_hang = std::getenv("NOC_TEST_EXIT_ON_HANG");
    p.exit_on_hang = exit_on_hang == nullptr || std::string_view(exit_on_hang) != "0";
    return p;
}

std::optional<double> read_wait_s() {
    const char* value = std::getenv("NOC_TEST_WAIT_S");
    if (value == nullptr || *value == '\0') {
        return std::nullopt;
    }
    const std::string text(strip(value));
    char* end = nullptr;
    const double seconds = text.empty() ? 0 : std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size()) {
        throw std::invalid_argument(fmt::format("could not convert string to float: '{}'", value));
    }
    return seconds;
}

CoreLayout core_layout(
    uint64_t base, uint64_t max_dests, uint64_t slice_size, uint64_t num_slots, uint64_t slot_bytes, uint32_t nocs) {
    slot_bytes = slot_bytes != 0 ? slot_bytes : slice_size;
    CoreLayout l;
    const uint64_t progress = tt::align(base, ALIGN);
    l.results = progress + nocs * ALIGN;
    const uint64_t src = tt::align(l.results + 2 * max_dests * RECORD_BYTES, ALIGN);
    const uint64_t readback = src + nocs * slice_size;
    l.dest = tt::align(readback + nocs * slot_bytes, ALIGN);
    l.end = l.dest + num_slots * slot_bytes;
    for (uint32_t noc = 0; noc < 2; noc++) {
        const uint64_t k = nocs > 1 ? noc : 0;
        l.progress[noc] = progress + k * ALIGN;
        l.src[noc] = src + k * slice_size;
        l.readback[noc] = readback + k * slot_bytes;
    }
    return l;
}

std::vector<std::pair<size_t, uint32_t>> Plan::batch_sources(
    const ChipPlan& chip, uint32_t noc, uint32_t wave, uint32_t batch) const {
    const Window& w = windows[noc][batch];
    std::vector<std::pair<size_t, uint32_t>> out;
    for (size_t i = 0; i < chip.sources.size(); i++) {
        const Source& s = chip.sources[i];
        const size_t size = s.targets[noc].size();
        const size_t n = w.offset < size ? std::min<size_t>(w.size, size - w.offset) : 0;
        if (s.wave == wave && (!w.senders || w.senders->contains(s.channel)) && n > 0) {
            out.emplace_back(i, static_cast<uint32_t>(n));
        }
    }
    return out;
}

std::vector<uint32_t> Plan::pass_nocs() const {
    return nocs_together ? std::vector<uint32_t>{0} : std::vector<uint32_t>{0, 1};
}

std::vector<uint32_t> Plan::launch_nocs(uint32_t noc) const {
    return nocs_together ? std::vector<uint32_t>{0, 1} : std::vector<uint32_t>{noc};
}

uint64_t Plan::results_addr(uint32_t noc, uint32_t batch) const {
    return eth_layout.results + (uint64_t{noc} * max_dests + windows[noc][batch].offset) * RECORD_BYTES;
}

std::pair<uint32_t, uint32_t> Plan::eth_risc_noc(bool active, uint32_t noc) const {
    // As the deployment Ethernet tests pick them (set_arch_specific_eth_config): the second processor only where the
    // core's mode has two RISCs; an active core whose firmware keeps one RISC for itself runs both passes on NOC1
    const uint32_t riscs = active ? eth_risc.active_eth_riscs : eth_risc.idle_eth_riscs;
    const uint32_t processor = riscs > 1 ? noc : 0;
    uint32_t kernel_noc = noc;
    if (active && !eth_risc.active_fw_cooperative) {
        kernel_noc = eth_risc.active_eth_riscs > 1 ? processor : 1;
    }
    return {processor, kernel_noc};
}

std::string Plan::noc_label(const Source& s, uint32_t noc) const {
    const uint32_t k = kernel_noc(s, noc);
    return k == noc ? fmt::format("noc {}", noc) : fmt::format("noc {} (runs on NOC{})", noc, k);
}

std::string Plan::where(int64_t passes, const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) const {
    const std::string& label = windows[nocs.front()][batch].label;
    return fmt::format(
        "pass {} NOC{}{} batch {}{}",
        passes,
        fmt::join(nocs, "+"),
        num_waves > 1 ? fmt::format(" wave {}/{}", wave + 1, num_waves) : "",
        batch,
        label.empty() ? "" : fmt::format(" ({})", label));
}

std::string Plan::batch_str(uint32_t noc, uint32_t batch) const {
    const std::string& label = windows[noc][batch].label;
    return fmt::format(
        "batch {}/{}{}", batch + 1, windows[noc].size(), label.empty() ? "" : fmt::format(" ({})", label));
}

bool Plan::unused(const Source& s, const Dest& d) const {
    const auto unused_channel = [](int channel) {
        return std::find(UNUSED_GALAXY_ETH_CHANNELS.begin(), UNUSED_GALAXY_ETH_CHANNELS.end(), channel) !=
               UNUSED_GALAXY_ETH_CHANNELS.end();
    };
    return blackhole_galaxy &&
           ((s.kind == "eth" && unused_channel(s.channel)) || (d.kind == "eth" && unused_channel(d.channel)));
}

Plan make_plan(distributed::MeshDevice& mesh, const Settings& settings) {
    Plan plan;
    plan.p = settings;
    const Settings& p = plan.p;
    plan.txn_mask = static_cast<uint32_t>(p.txn_mask);
    plan.mcast = p.test_case == Case::MULTICAST;
    plan.mcast_sync = p.mcast_sync;
    const CoreCoord grid = mesh.compute_with_storage_grid_size();
    const int64_t rows = p.tensix_rows != 0 ? std::min<int64_t>(p.tensix_rows, grid.y) : static_cast<int64_t>(grid.y);
    plan.grid = grid;
    const auto& hal = MetalContext::instance().hal();
    plan.eth_risc = {
        .active_fw_cooperative = hal.get_eth_fw_is_cooperative(),
        .active_eth_riscs = hal.get_num_risc_processors(HalProgrammableCoreType::ACTIVE_ETH),
        .idle_eth_riscs = hal.get_num_risc_processors(HalProgrammableCoreType::IDLE_ETH),
    };
    const experimental::ethernet::EthernetL1Range eth_range =
        experimental::ethernet::get_common_unreserved_l1_range(mesh);
    plan.blackhole_galaxy = GetNumAvailableDevices() == 32;  // the fixture runs on Blackhole only

    std::vector<std::shared_ptr<const Dest>> tensix_dests;
    for (int64_t y = 0; y < rows; y++) {
        for (uint32_t x = 0; x < grid.x; x++) {
            const CoreCoord v = mesh.worker_core_from_logical_core(CoreCoord(x, y));
            tensix_dests.push_back(make_dest(
                "tensix",
                static_cast<uint32_t>(v.x),
                static_cast<uint32_t>(v.y),
                fmt::format("tensix [logical {}-{}, virtual {}-{}]", x, y, v.x, v.y)));
        }
    }
    const auto num_banks = static_cast<uint32_t>(mesh.dram_grid_size().x);
    std::vector<std::shared_ptr<const Dest>> dram_dests;
    dram_dests.reserve(num_banks);
    for (uint32_t b = 0; b < num_banks; b++) {
        dram_dests.push_back(make_dest("dram", NOC_DEST_DRAM_BANK, b, fmt::format("dram bank {}", b)));
    }

    // Per chip: Ethernet cores differ (active or idle, which channels exist); Tensix and DRAM do not
    plan.device_ids = mesh.get_device_ids();
    std::vector<std::vector<std::shared_ptr<const Dest>>> eth_dests;
    for (const auto& coord : distributed::MeshCoordinateRange(mesh.shape())) {
        ChipPlan chip{.id = internal::get_device(mesh, coord)->id(), .coord = coord};
        std::vector<std::shared_ptr<const Dest>> chip_eth;
        for (const auto& e : experimental::ethernet::get_ethernet_cores(mesh, coord)) {
            const char* mode = e.active ? "active" : "idle";
            if (!p.eth_channels || p.eth_channels->contains(e.channel)) {
                chip.sources.push_back(
                    Source{
                        .logical = e.logical,
                        .virtual_core = e.virtual_core,
                        .active = e.active,
                        .channel = e.channel,
                        .name = fmt::format("eth ch {} [{}, logical {}-{}]", e.channel, mode, e.logical.x, e.logical.y),
                    });
            }
            if (!plan.mcast) {  // only Tensix cores receive a multicast
                chip_eth.push_back(make_dest(
                    "eth",
                    static_cast<uint32_t>(e.virtual_core.x),
                    static_cast<uint32_t>(e.virtual_core.y),
                    fmt::format("eth ch {} [{}]", e.channel, mode),
                    e.channel));
            }
        }
        plan.chip_index[chip.id] = plan.chips.size();
        plan.chips.push_back(std::move(chip));
        eth_dests.push_back(std::move(chip_eth));
    }

    size_t max_sources = 0;
    for (const ChipPlan& chip : plan.chips) {
        max_sources = std::max(max_sources, chip.sources.size());
    }
    // The endpoints get_endpoints adds per chip, with room for a slot per source before any waves; none for
    // from_eth_multicast
    namespace noc_test = experimental::noc_test;
    const noc_test::EndpointOptions options{
        .dram = p.dram_all_nius != 0,
        .pcie = static_cast<noc_test::Use>(static_cast<uint8_t>(p.pcie)),
        .arc = static_cast<noc_test::Use>(static_cast<uint8_t>(p.arc)),
        .l2cpu = static_cast<noc_test::Use>(static_cast<uint8_t>(p.x280)),
        .region_bytes = static_cast<uint32_t>(max_sources * p.slice_size),
        .packet_bytes = static_cast<uint32_t>(p.packet_size),
    };
    std::vector<std::vector<Extra>> extras(plan.chips.size());
    for (size_t c = 0; c < plan.chips.size() && !plan.mcast; c++) {
        ChipPlan& chip = plan.chips[c];
        std::vector<Extra>& extra = extras[c];
        for (const auto& e : noc_test::get_endpoints(mesh, chip.coord, options)) {
            const auto x = static_cast<uint32_t>(e.xy.x);
            const auto y = static_cast<uint32_t>(e.xy.y);
            const std::string noc0 = fmt::format("noc0 {}-{}", e.noc0.x, e.noc0.y);
            switch (e.kind) {
                case noc_test::EndpointKind::DRAM:  // the bank address is the same through every NIU of a channel
                    extra.push_back(
                        {make_dest("dram", x, y, fmt::format("dram ch {} niu {} [{}]", e.index, e.subchannel, noc0)),
                         e.nocs,
                         std::nullopt,
                         true});
                    break;
                case noc_test::EndpointKind::PCIE:
                    extra.push_back(
                        {make_dest("pcie", NOC_DEST_PCIE, 0, fmt::format("pcie [{}]", noc0)), e.nocs, e.address, true});
                    break;
                case noc_test::EndpointKind::ARC:
                    extra.push_back(
                        {make_dest("arc", x | NOC_DEST_READ_ONLY, y, fmt::format("arc [{}] (read-only)", noc0)),
                         e.nocs,
                         e.address,
                         false});
                    chip.golden = e.expected;
                    break;
                case noc_test::EndpointKind::L2CPU:
                    extra.push_back(
                        {make_dest("x280", x | NOC_DEST_UNLINKED, y, fmt::format("x280 {} [{}]", e.index, noc0)),
                         e.nocs,
                         e.address,
                         true});
                    break;
            }
        }
    }
    // from_eth_multicast: every Ethernet sender reads the same cores back, in its own slot of each
    std::vector<std::shared_ptr<const Dest>> entries;
    if (plan.mcast) {
        TT_FATAL(max_sources > 0, "max() arg is an empty sequence");  // Python's max over no source's entries
        entries = eth_mcast_entries(mesh, grid, rows);
        plan.max_dests = static_cast<uint32_t>(entries.size());
        // Each Ethernet sender alone per chip, its whole list in one launch: its grid multicast crosses every router
        TT_FATAL(
            plan.max_dests <= MCAST_ETH_MAX_DESTS,
            "an Ethernet sender reads {} cores back, more than {}",
            plan.max_dests,
            MCAST_ETH_MAX_DESTS);
        std::set<int> channels;
        for (const ChipPlan& chip : plan.chips) {
            for (const Source& s : chip.sources) {
                channels.insert(s.channel);
            }
        }
        for (auto& windows : plan.windows) {
            for (const int channel : channels) {
                windows.push_back(
                    {.offset = 0,
                     .size = plan.max_dests,
                     .senders = std::set<int>{channel},
                     .label = fmt::format("eth ch {}", channel)});
            }
        }
    } else {
        size_t max_other = 0;
        for (size_t c = 0; c < plan.chips.size(); c++) {
            max_other = std::max(max_other, eth_dests[c].size() + extras[c].size());
        }
        plan.max_dests = static_cast<uint32_t>(tensix_dests.size() + dram_dests.size() + max_other);
        // Kernel launches per NOC: batches of MAX_DESTS destinations
        for (auto& windows : plan.windows) {
            for (uint32_t offset = 0; offset < plan.max_dests; offset += MAX_DESTS) {
                windows.push_back({.offset = offset, .size = MAX_DESTS});
            }
        }
    }
    const int64_t slice = p.slice_size;
    plan.slot_bytes = static_cast<uint32_t>(slice + (plan.mcast_sync != 0 ? int64_t{NOC_MCAST_SYNC_BYTES} : 0));
    // The multicast case runs each launch's NOC0 and NOC1 kernels at once, as the 2D matmul multicasts on both: each
    // NOC then has its own progress block, buffers and slots. An Ethernet core takes both NOCs at once only on two
    // RISCs (single-ERISC mode: one, on NOC1).
    plan.nocs_together = plan.mcast && env_int("NOC_TEST_NOCS_TOGETHER", 1) == 1 &&
                         plan.windows[0].size() == plan.windows[1].size() &&
                         std::all_of(plan.chips.begin(), plan.chips.end(), [&](const ChipPlan& chip) {
                             return std::all_of(chip.sources.begin(), chip.sources.end(), [&](const Source& s) {
                                 return plan.eth_risc_noc(s.active, 0).first != plan.eth_risc_noc(s.active, 1).first;
                             });
                         });
    const uint32_t nocs = plan.nocs_together ? 2 : 1;

    if (plan.mcast) {
        // A slot per Ethernet source in every Tensix core, per NOC when both run at once; s.slot also seeds its
        // patterns
        plan.role_slots = static_cast<uint32_t>(max_sources);
        plan.num_slots = plan.role_slots * nocs;
        plan.num_waves = 1;
        for (ChipPlan& chip : plan.chips) {
            for (size_t i = 0; i < chip.sources.size(); i++) {
                chip.sources[i].slot = static_cast<uint32_t>(i);
                chip.sources[i].wave = 0;
            }
        }
    } else {
        // Each source owns a slot in every destination. When they do not all fit in Ethernet L1 (the smallest
        // destination region), sources run in waves that reuse the slots.
        const int64_t capacity = (static_cast<int64_t>(eth_range.end) -
                                  static_cast<int64_t>(core_layout(eth_range.start, plan.max_dests, slice, 0).dest)) /
                                 slice;
        TT_FATAL(capacity > 0, "NOC_TEST_SLICE_SIZE {} leaves no room for a destination slot in Ethernet L1", slice);
        plan.num_slots = static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(max_sources), capacity));
        // Python's math.ceil(max_sources / num_slots) raises here when no chip has a source (NOC_TEST_ETH_CHANNELS)
        TT_FATAL(plan.num_slots > 0, "division by zero");
        plan.num_waves = static_cast<uint32_t>((max_sources + plan.num_slots - 1) / plan.num_slots);
        for (ChipPlan& chip : plan.chips) {
            for (size_t i = 0; i < chip.sources.size(); i++) {
                chip.sources[i].slot = static_cast<uint32_t>(i % plan.num_slots);
                chip.sources[i].wave = static_cast<uint32_t>(i / plan.num_slots);
            }
        }
    }

    // Ethernet L1 has no allocator: the free range every Ethernet core leaves to kernels. No Ethernet core receives a
    // multicast, so it has no slots in from_eth_multicast.
    plan.eth_layout =
        core_layout(eth_range.start, plan.max_dests, slice, plan.mcast ? 0 : plan.num_slots, plan.slot_bytes, nocs);
    TT_FATAL(
        plan.eth_layout.end <= eth_range.end,
        "Ethernet L1 layout needs {} B, only {} B free; lower NOC_TEST_SLICE_SIZE",
        plan.eth_layout.end - eth_range.start,
        eth_range.end - eth_range.start);
    // Tensix L1 and DRAM come from the allocator, as the Python test's tensors: a uint32 row-major [rows, 16] tensor,
    // height-sharded over the whole worker grid, and one interleaved in DRAM, both alive for the whole test
    const uint64_t tensix_bytes = core_layout(0, plan.max_dests, slice, plan.num_slots, plan.slot_bytes, nocs).end;
    const auto shard_rows = static_cast<uint32_t>(tt::align(tensix_bytes, ALIGN) / ALIGN);
    const auto num_cores = static_cast<uint32_t>(grid.x * grid.y);
    const CoreRangeSet grid_set(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
    const distributed::DeviceLocalBufferConfig l1_config{
        .page_size = ALIGN,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(
            ShardSpecBuffer(
                grid_set,
                {shard_rows, ALIGN / 4},
                ShardOrientation::ROW_MAJOR,
                {1, ALIGN / 4},
                {num_cores * shard_rows, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED),
    };
    plan.tensix_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = uint64_t{num_cores} * shard_rows * ALIGN}, l1_config, &mesh);
    plan.tensix_layout =
        core_layout(plan.tensix_buffer->address(), plan.max_dests, slice, plan.num_slots, plan.slot_bytes, nocs);
    const uint64_t dram_rows = uint64_t{num_banks} * plan.num_slots * slice / ALIGN;
    plan.dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = dram_rows * ALIGN},
        distributed::DeviceLocalBufferConfig{.page_size = ALIGN, .buffer_type = BufferType::DRAM},
        &mesh);
    plan.dram_base = static_cast<uint32_t>(plan.dram_buffer->address());

    // Destination lists per chip and source: everything but the source itself, then the endpoints per NOC.
    // from_eth_multicast: the cores read back, all in the source's slot, among that NOC's slots when both NOCs run at
    // once.
    for (size_t c = 0; c < plan.chips.size(); c++) {
        for (Source& s : plan.chips[c].sources) {
            if (plan.mcast) {
                for (uint32_t noc = 0; noc < 2; noc++) {
                    const uint64_t slot = s.slot + (plan.nocs_together ? noc * plan.role_slots : 0);
                    const auto addr = static_cast<uint32_t>(plan.tensix_layout.dest + slot * plan.slot_bytes);
                    for (const auto& e : entries) {
                        s.targets[noc].push_back({e, addr});
                    }
                }
                continue;
            }
            const uint64_t slot = uint64_t{s.slot} * slice;
            std::vector<Target> dests;
            dests.reserve(tensix_dests.size() + eth_dests[c].size() + dram_dests.size());
            for (const auto& d : tensix_dests) {
                dests.push_back({d, static_cast<uint32_t>(plan.tensix_layout.dest + slot)});
            }
            for (const auto& d : eth_dests[c]) {
                if (d->x != s.virtual_core.x || d->y != s.virtual_core.y) {
                    dests.push_back({d, static_cast<uint32_t>(plan.eth_layout.dest + slot)});
                }
            }
            for (const auto& d : dram_dests) {
                dests.push_back({d, static_cast<uint32_t>(plan.dram_base + slot)});
            }
            s.targets = {dests, dests};
            for (const Extra& e : extras[c]) {
                const uint64_t addr = e.base.value_or(plan.dram_base) + (e.per_slot ? slot : 0);
                for (uint32_t noc = 0; noc < 2; noc++) {
                    if (e.nocs[noc]) {
                        s.targets[noc].push_back({e.dest, static_cast<uint32_t>(addr)});
                    }
                }
            }
        }
    }

    const size_t n_eth = plan.chips.front().sources.size();  // every source is an Ethernet core
    if (plan.mcast) {
        log_info(
            tt::LogTest,
            "NOC integrity: case {}, every Ethernet core ({} per chip) multicasts to the whole Tensix grid ({} cores "
            "read back per source and NOC), one Ethernet core at a time per chip so no two multicasts of a launch pass "
            "through one router of a NOC; per pass {} launches on NOC0 and {} on NOC1{}; slice {} B, packets {} and {} "
            "B, {}, transaction types: {}, {} pattern pass(es) per pair",
            case_name(p.test_case),
            n_eth,
            plan.max_dests,
            plan.windows[0].size(),
            plan.windows[1].size(),
            plan.nocs_together ? ", both NOCs at once" : "",
            slice,
            p.packet_size,
            static_cast<uint32_t>(NOC_SMALL_PACKET),
            rounds_str(p),
            txns_str(plan.txn_mask, plan.txn_mask, p.packet_size),
            p.iterations);
        return plan;
    }
    log_info(
        tt::LogTest,
        "NOC integrity: case {}, sources eth ({} Ethernet + 0 Tensix per chip, 0 of them to Ethernet cores only), "
        "up to {} destinations each ({} Tensix, {} DRAM banks, Ethernet), {} slots, {} wave(s) x {} batch(es) x 2 "
        "NOCs per pass, slice {} B, packets {} and {} B, {}, transaction types: {}, {} pattern pass(es) per pair",
        case_name(p.test_case),
        n_eth,
        plan.max_dests,
        tensix_dests.size(),
        dram_dests.size(),
        plan.num_slots,
        plan.num_waves,
        plan.windows[0].size(),
        slice,
        p.packet_size,
        static_cast<uint32_t>(NOC_SMALL_PACKET),
        rounds_str(p),
        txns_str(plan.txn_mask, plan.txn_mask, p.packet_size),
        p.iterations);
    return plan;
}

}  // namespace tt::tt_metal::noc_eth
