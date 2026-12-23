// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/tt_metal/deployment/eth/common.hpp"
#include "tt_metal/tt_metal/deployment/deployment_common.hpp"
#include "tt_metal/tt_metal/deployment/kernels/noc_integrity_types.hpp"

#include <gtest/gtest.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/arch/blackhole_implementation.hpp>
#include <tt-umd/arch/wormhole_implementation.hpp>
#include <tt-umd/pcie/pci_device.hpp>
#include <tt_stl/assert.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

#include "command_queue_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "tt_metal/tt_metal/eth/eth_test_common.hpp"

namespace tt::tt_metal {
namespace deployment_noc {

using namespace std;

constexpr uint32_t MAX_DESTS = 64;
constexpr const char* KERNEL_PATH = "tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp";
// Exit code when devices are left open; the exabox health check's noc_integrity check reads it and asks for a reset.
constexpr int EXIT_DEVICES_LEFT_OPEN = 2;

struct params {
    uint32_t iterations;
    uint32_t slice_size;
    uint32_t timeout_ms;
    uint32_t dram_all_nius;
    uint32_t packet_size;
    uint32_t burst;
    uint32_t tensix_rows;
    uint32_t watchdog_s;
};

static params get_params() {
    TEST_PARAM(uint32_t, iterations, 1, "NOC_TEST_ITERATIONS");
    TEST_PARAM(uint32_t, slice_size, 4096, "NOC_TEST_SLICE_SIZE");
    TEST_PARAM(uint32_t, timeout_ms, 2000, "NOC_TEST_TIMEOUT_MS");
    TEST_PARAM(uint32_t, dram_all_nius, 0, "NOC_TEST_DRAM_ALL_NIUS");
    // 2 KB packets mirror fabric EDM local writes. Every transaction type (see noc_integrity_types.hpp) uses them,
    // on its own VC. NOC_TEST_BURST > 1 adds stress, but rewrites the same slice, so only the last write is checked.
    TEST_PARAM(uint32_t, packet_size, 2048, "NOC_TEST_PACKET_SIZE");
    TEST_PARAM(uint32_t, burst, 1, "NOC_TEST_BURST");
    TEST_PARAM(uint32_t, tensix_rows, 0, "NOC_TEST_TENSIX_ROWS");
    TEST_PARAM(uint32_t, watchdog_s, 120, "NOC_TEST_WATCHDOG_S");
    TT_FATAL(slice_size >= 64 && (slice_size % 64) == 0, "NOC_TEST_SLICE_SIZE must be a multiple of 64");
    TT_FATAL(packet_size >= 16 && (packet_size % 16) == 0, "NOC_TEST_PACKET_SIZE must be a multiple of 16");
    TT_FATAL(burst >= 1, "NOC_TEST_BURST must be at least 1");
    return {iterations, slice_size, timeout_ms, dram_all_nius, packet_size, burst, tensix_rows, watchdog_s};
}

struct core_layout {
    uint32_t progress;
    uint32_t results;
    uint32_t src;
    uint32_t readback;
};

struct dest_layout {
    core_layout core;
    uint32_t dest_region;
};

// Unreserved L1 that is safe on both active (base firmware running) and idle Ethernet cores.
static l1_allocator new_common_eth_allocator() {
    const auto& hal = MetalContext::instance().hal();
    uint32_t active_start = hal.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
    uint32_t active_end =
        active_start + hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
    uint32_t idle_start = hal.get_dev_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);
    uint32_t idle_end = idle_start + hal.get_dev_size(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::UNRESERVED);
    return {.start = max(active_start, idle_start), .end = min(active_end, idle_end)};
}

static core_layout alloc_core_layout(l1_allocator* alloc, uint32_t slice_size) {
    core_layout l{};
    l.progress = l1_alloc(alloc, NOC_PROGRESS_WORDS * sizeof(uint32_t));
    l.results = l1_alloc(alloc, MAX_DESTS * NOC_RESULT_WORDS * sizeof(uint32_t));
    l.src = l1_alloc(alloc, slice_size);
    l.readback = l1_alloc(alloc, slice_size);
    return l;
}

// How many sources' slots fit in a destination region after the core layout.
static uint32_t slot_capacity(l1_allocator alloc, uint32_t slice_size) {
    alloc_core_layout(&alloc, slice_size);
    const uint32_t start = ROUND_UP(alloc.start, DEFAULT_L1_ALIGNMENT);
    return start < alloc.end ? (alloc.end - start) / slice_size : 0;
}

static dest_layout make_layout(l1_allocator alloc, uint32_t slice_size, uint32_t num_slots) {
    dest_layout l{};
    l.core = alloc_core_layout(&alloc, slice_size);
    l.dest_region = l1_alloc(&alloc, num_slots * slice_size);
    return l;
}

struct source {
    shared_ptr<distributed::MeshDevice> mesh;
    IDevice* device;
    CoreCoord logical;
    CoreCoord virt;
    CoreCoord noc0;
    bool is_eth;
    bool active;
    int chan;
    uint32_t slot;        // this source's slot in every destination, within its wave
    bool eth_dests_only;  // non-corner Tensix sources only target Ethernet cores
};

struct dest {
    CoreCoord noc0;
    tt::umd::CoreCoord umd_noc0;
    CoreCoord logical;
    bool is_tensix;
    bool is_dram;
    bool active;
    int chan;
    int subchan;
    uint32_t base_addr;  // start of the slot region; each source adds slot * slice_size
    uint8_t dram_noc_mask;
};

struct failure {
    uint32_t noc;
    source src;
    dest dst;
    uint32_t addr;
    vector<uint32_t> record;
};

static string chip_str(IDevice* device) {
    return fmt::format("chip {} ({}, {})", device->id(), pci_bdf_for_device_id(device->id()), get_ubb(device));
}

static string src_str(const source& s) {
    if (s.is_eth) {
        return fmt::format(
            "src eth ch {} [noc0 {}-{}, logical {}, {}]",
            s.chan,
            s.noc0.x,
            s.noc0.y,
            s.logical,
            s.active ? "active" : "idle");
    }
    return fmt::format("src tensix [noc0 {}-{}, logical {}]", s.noc0.x, s.noc0.y, s.logical);
}

static string dst_str(const dest& d) {
    if (d.is_dram) {
        return fmt::format("dst dram ch {} sub {} [noc0 {}-{}]", d.chan, d.subchan, d.noc0.x, d.noc0.y);
    }
    if (d.is_tensix) {
        return fmt::format("dst tensix [noc0 {}-{}, logical {}]", d.noc0.x, d.noc0.y, d.logical);
    }
    return fmt::format("dst eth ch {} [noc0 {}-{}, {}]", d.chan, d.noc0.x, d.noc0.y, d.active ? "active" : "idle");
}

// Turns a host-side hang into a failure that names the chip being accessed.
class watchdog {
public:
    static watchdog& get() {
        static watchdog* const w = new watchdog();  // leaked: the detached thread must outlive static destructors
        return *w;
    }

    void arm(uint32_t limit_s) {
        limit_ms_ = static_cast<int64_t>(limit_s) * 1000;
        step("starting");
        armed_ = true;
    }

    void disarm() { armed_ = false; }

    void step(string what) {
        {
            lock_guard<mutex> lock(mutex_);
            activity_ = std::move(what);
        }
        kick();
    }

    void kick() { last_ms_ = now_ms(); }

    void note_wedged(string what) {
        lock_guard<mutex> lock(mutex_);
        wedged_.push_back(std::move(what));
    }

private:
    watchdog() { thread([this] { run(); }).detach(); }

    static int64_t now_ms() {
        return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now().time_since_epoch()).count();
    }

    void run() {
        for (;;) {
            this_thread::sleep_for(chrono::milliseconds(500));
            const int64_t idle = now_ms() - last_ms_;
            if (!armed_ || limit_ms_ == 0 || idle < limit_ms_) {
                continue;
            }
            lock_guard<mutex> lock(mutex_);
            log_critical(tt::LogTest, "==================== NOC TEST HANG ====================");
            log_critical(tt::LogTest, "No host progress for {} s while {}", idle / 1000, activity_);
            for (const auto& w : wedged_) {
                log_critical(tt::LogTest, "  previously wedged: {}", w);
            }
            log_critical(
                tt::LogTest,
                "Exiting without closing devices. Reset with tt-smi -glx_reset before the next run.");
            fflush(stdout);
            fflush(stderr);
            _Exit(EXIT_DEVICES_LEFT_OPEN);
        }
    }

    mutex mutex_;
    string activity_;
    vector<string> wedged_;
    atomic<int64_t> last_ms_{0};
    atomic<int64_t> limit_ms_{0};
    atomic<bool> armed_{false};
};

// Disarms on every exit path, so an exception can't leave the watchdog firing during teardown.
struct watchdog_scope {
    explicit watchdog_scope(uint32_t limit_s) { watchdog::get().arm(limit_s); }
    ~watchdog_scope() { watchdog::get().disarm(); }
    watchdog_scope(const watchdog_scope&) = delete;
    watchdog_scope& operator=(const watchdog_scope&) = delete;
};

static vector<CoreCoord> all_eth_cores(IDevice* device) {
    vector<CoreCoord> cores;
    for (const auto& c : device->get_active_ethernet_cores(true)) {
        cores.push_back(c);
    }
    for (const auto& c : device->get_inactive_ethernet_cores()) {
        cores.push_back(c);
    }
    const auto& chan_map =
        MetalContext::instance().get_cluster().get_soc_desc(device->id()).logical_eth_core_to_chan_map;
    sort(cores.begin(), cores.end(), [&](const CoreCoord& a, const CoreCoord& b) {
        return chan_map.at(a) < chan_map.at(b);
    });
    return cores;
}

static CoreCoord to_noc0(IDevice* device, const CoreCoord& virt, CoreType type) {
    const auto& soc_d = MetalContext::instance().get_cluster().get_soc_desc(device->id());
    auto c =
        soc_d.translate_coord_to(tt::umd::CoreCoord(virt.x, virt.y, type, CoordSystem::TRANSLATED), CoordSystem::NOC0);
    return {c.x, c.y};
}

static vector<source> get_eth_sources(const shared_ptr<distributed::MeshDevice>& mesh) {
    auto* const device = mesh->impl().get_devices()[0];
    const auto& soc_d = MetalContext::instance().get_cluster().get_soc_desc(device->id());
    const auto active = device->get_active_ethernet_cores(true);

    vector<source> sources;
    uint32_t slot = 0;
    for (const auto& logical : all_eth_cores(device)) {
        CoreCoord virt = device->ethernet_core_from_logical_core(logical);
        sources.push_back({
            .mesh = mesh,
            .device = device,
            .logical = logical,
            .virt = virt,
            .noc0 = to_noc0(device, virt, CoreType::ETH),
            .is_eth = true,
            .active = active.contains(logical),
            .chan = soc_d.logical_eth_core_to_chan_map.at(logical),
            .slot = slot++,
            .eth_dests_only = false,
        });
    }
    return sources;
}

// Every Tensix core in the rows under test sends to every Ethernet core. The four corners of those rows also
// send to every other destination, which tells a source-side fault from a destination-side one.
static vector<source> get_tensix_sources(const shared_ptr<distributed::MeshDevice>& mesh, const params& p) {
    auto* const device = mesh->impl().get_devices()[0];
    CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t rows = p.tensix_rows ? min<uint32_t>(p.tensix_rows, grid.y) : grid.y;
    set<CoreCoord> corners = {
        {0, 0},
        {grid.x - 1, 0},
        {0, rows - 1},
        {grid.x - 1, rows - 1},
    };

    vector<source> sources;
    uint32_t slot = 0;
    for (uint32_t y = 0; y < rows; y++) {
        for (uint32_t x = 0; x < grid.x; x++) {
            CoreCoord logical(x, y);
            CoreCoord virt = device->worker_core_from_logical_core(logical);
            sources.push_back({
                .mesh = mesh,
                .device = device,
                .logical = logical,
                .virt = virt,
                .noc0 = to_noc0(device, virt, CoreType::TENSIX),
                .is_eth = false,
                .active = false,
                .chan = -1,
                .slot = slot++,
                .eth_dests_only = !corners.contains(logical),
            });
        }
    }
    return sources;
}

// Blackhole Galaxy leaves Ethernet channels 10 and 11 unused by design.
static bool is_unused_eth_chan(IDevice* device, bool is_eth, int chan) {
    if (!is_eth || (chan != 10 && chan != 11)) {
        return false;
    }
    const auto board = MetalContext::instance().get_cluster().get_board_type(device->id());
    return board == BoardType::UBB_BLACKHOLE || board == BoardType::UBB_BLACKHOLE_CF;
}

// Tensix cores (all worker rows unless NOC_TEST_TENSIX_ROWS is set), plus Ethernet L1 and
// DRAM endpoints in NOC rows 0/1. PCIe, ARC and router-only tiles are never targeted.
static vector<dest> get_dests(
    IDevice* device,
    const dest_layout& eth_layout,
    const dest_layout& tensix_layout,
    const shared_ptr<distributed::MeshBuffer>& dram_buffer,
    const params& p) {
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto& soc_d = cluster.get_soc_desc(device->id());
    const auto active = device->get_active_ethernet_cores(true);

    vector<dest> dests;
    CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t rows = p.tensix_rows ? min<uint32_t>(p.tensix_rows, grid.y) : grid.y;
    for (uint32_t y = 0; y < rows; y++) {
        for (uint32_t x = 0; x < grid.x; x++) {
            CoreCoord logical(x, y);
            CoreCoord noc0 = to_noc0(device, device->worker_core_from_logical_core(logical), CoreType::TENSIX);
            dests.push_back({
                .noc0 = noc0,
                .umd_noc0 = tt::umd::CoreCoord(noc0.x, noc0.y, CoreType::TENSIX, CoordSystem::NOC0),
                .logical = logical,
                .is_tensix = true,
                .is_dram = false,
                .active = false,
                .chan = -1,
                .subchan = -1,
                .base_addr = tensix_layout.dest_region,
                .dram_noc_mask = 0,
            });
        }
    }

    for (const auto& logical : all_eth_cores(device)) {
        CoreCoord noc0 = to_noc0(device, device->ethernet_core_from_logical_core(logical), CoreType::ETH);
        if (noc0.y > 1) {
            continue;
        }
        dests.push_back({
            .noc0 = noc0,
            .umd_noc0 = tt::umd::CoreCoord(noc0.x, noc0.y, CoreType::ETH, CoordSystem::NOC0),
            .logical = logical,
            .is_tensix = false,
            .is_dram = false,
            .active = active.contains(logical),
            .chan = soc_d.logical_eth_core_to_chan_map.at(logical),
            .subchan = -1,
            .base_addr = eth_layout.dest_region,
            .dram_noc_mask = 0,
        });
    }

    const auto& allocator = dram_buffer->device()->allocator();
    map<uint32_t, uint32_t> view_to_bank;
    for (uint32_t bank = 0; bank < allocator->get_num_banks(BufferType::DRAM); bank++) {
        view_to_bank[allocator->impl().get_dram_channel_from_bank_id(bank)] = bank;
    }

    for (const auto& core : soc_d.get_cores(CoreType::DRAM, CoordSystem::NOC0)) {
        if (core.y > 1) {
            continue;
        }
        auto [chan, subchan] = soc_d.get_dram_channel_for_core(core, CoordSystem::NOC0);
        optional<uint32_t> bank;
        for (size_t view = 0; view < soc_d.get_num_dram_views(); view++) {
            if (soc_d.get_channel_for_dram_view(view) == static_cast<size_t>(chan) && view_to_bank.contains(view)) {
                bank = view_to_bank.at(view);
                break;
            }
        }
        if (!bank) {
            continue;
        }
        auto translated = soc_d.translate_coord_to(core, CoordSystem::TRANSLATED);
        dests.push_back({
            .noc0 = {core.x, core.y},
            .umd_noc0 = core,
            .logical = {},
            .is_tensix = false,
            .is_dram = true,
            .active = false,
            .chan = chan,
            .subchan = subchan,
            .base_addr =
                static_cast<uint32_t>(dram_buffer->address() + allocator->get_bank_offset(BufferType::DRAM, *bank)),
            .dram_noc_mask = soc_d.get_dram_endpoint_noc_mask({translated.x, translated.y}),
        });
    }

    // A kernel stops at its first timeout, so unused channels go last to not cost coverage of the rest.
    stable_partition(dests.begin(), dests.end(), [&](const dest& d) {
        return !is_unused_eth_chan(device, !d.is_tensix && !d.is_dram, d.chan);
    });
    return dests;
}

// With DRISC firmware, NIUs that are not a DRAM view's preferred endpoint are in stream mode and don't reach GDDR.
static bool dram_niu_usable(const dest& d, uint32_t noc, const params& p) {
    if (d.dram_noc_mask & (1u << noc)) {
        return true;
    }
    const bool drisc = MetalContext::instance().hal().has_programmable_core_type(HalProgrammableCoreType::DRAM);
    return p.dram_all_nius && !drisc;
}

struct launched {
    const source* src;
    core_layout layout;
    vector<const dest*> dests;
    vector<uint32_t> addrs;
};

static vector<uint32_t> read_words(const source& s, uint32_t addr, uint32_t words) {
    return MetalContext::instance().get_cluster().read_core<uint32_t>(
        s.device->id(), s.virt, addr, words * sizeof(uint32_t));
}

struct wedged_chip {
    IDevice* device;
    uint32_t noc;
    size_t batch;
    string reason;
};

// After kernel_main the firmware asserts the NOC is idle, so a kernel that aborted with transactions
// outstanding can trap there instead of completing. Polls each core's go message, with a bound.
static bool firmware_completed(const vector<const source*>& srcs, int64_t timeout_ms) {
    const auto& hal = MetalContext::instance().hal();
    const auto& cluster = MetalContext::instance().get_cluster();
    const auto deadline = chrono::steady_clock::now() + chrono::milliseconds(timeout_ms);
    vector<const source*> pending = srcs;
    for (;;) {
        try {
            erase_if(pending, [&](const source* s) {
                auto type = HalProgrammableCoreType::TENSIX;
                if (s->is_eth) {
                    type = s->active ? HalProgrammableCoreType::ACTIVE_ETH : HalProgrammableCoreType::IDLE_ETH;
                }
                auto go = hal.get_dev_msgs_factory(type).create<dev_msgs::go_msg_t>();
                const uint64_t addr = hal.get_dev_noc_addr(type, HalL1MemAddrType::GO_MSG) & ~0x3ull;
                cluster.read_core(go.data(), go.size(), tt_cxy_pair(s->device->id(), s->virt), addr);
                return go.view().signal() == dev_msgs::RUN_MSG_DONE;
            });
        } catch (const std::exception&) {
            return false;
        }
        if (pending.empty()) {
            return true;
        }
        if (chrono::steady_clock::now() > deadline) {
            return false;
        }
        this_thread::sleep_for(chrono::milliseconds(10));
    }
}

struct poll_result {
    vector<vector<uint32_t>> last_prog;  // per run; empty if the chip could not be read
    vector<bool> stalled;                // per run: kernel stopped making progress
    map<ChipId, string> wedged;          // chips to stop using, with the reason
    set<ChipId> unreadable;              // subset of wedged whose host reads hang or fail
};

// One polling thread per chip: a host read that never returns only blocks its own chip.
static poll_result wait_for_sources(const vector<launched>& runs, const params& p) {
    using clock = chrono::steady_clock;
    const int64_t stall_limit_ms = 2 * p.timeout_ms + 5000;
    auto now_ms = [] { return chrono::duration_cast<chrono::milliseconds>(clock::now().time_since_epoch()).count(); };

    struct chip_poll {
        ChipId chip;
        vector<size_t> idx;
        vector<pair<CoreCoord, uint32_t>> targets;  // copied so a detached thread never touches `runs`
        atomic<int64_t> read_start_ms{-1};
        atomic<size_t> reading{0};
        atomic<bool> finished{false};
        vector<vector<uint32_t>> prog;
        vector<bool> stalled;
        string error;
    };

    map<ChipId, shared_ptr<chip_poll>> polls;
    for (size_t i = 0; i < runs.size(); i++) {
        ChipId chip = runs[i].src->device->id();
        auto& cp = polls[chip];
        if (!cp) {
            cp = make_shared<chip_poll>();
            cp->chip = chip;
        }
        cp->idx.push_back(i);
        cp->targets.emplace_back(runs[i].src->virt, runs[i].layout.progress);
    }

    map<ChipId, thread> threads;
    for (auto& [chip, cp] : polls) {
        cp->prog.resize(cp->targets.size());
        cp->stalled.resize(cp->targets.size(), false);
        threads[chip] = thread([cp, stall_limit_ms, now_ms] {
            const size_t n = cp->targets.size();
            vector<uint32_t> last_hb(n, ~0u);
            vector<int64_t> last_change(n, now_ms());
            for (;;) {
                bool running = false;
                for (size_t j = 0; j < n; j++) {
                    if (cp->stalled[j]) {
                        continue;
                    }
                    cp->reading = j;
                    cp->read_start_ms = now_ms();
                    try {
                        cp->prog[j] = MetalContext::instance().get_cluster().read_core<uint32_t>(
                            cp->chip,
                            cp->targets[j].first,
                            cp->targets[j].second,
                            NOC_PROGRESS_WORDS * sizeof(uint32_t));
                    } catch (const std::exception& e) {
                        cp->error = fmt::format("host read failed: {}", e.what());
                        cp->finished = true;
                        return;
                    }
                    cp->read_start_ms = -1;
                    const auto& prog = cp->prog[j];
                    if (prog[NOC_PROGRESS_STATE] == NOC_STATE_DONE || prog[NOC_PROGRESS_STATE] == NOC_STATE_ABORTED) {
                        continue;
                    }
                    if (prog[NOC_PROGRESS_HEARTBEAT] != last_hb[j]) {
                        last_hb[j] = prog[NOC_PROGRESS_HEARTBEAT];
                        last_change[j] = now_ms();
                        running = true;
                    } else if (now_ms() - last_change[j] > stall_limit_ms) {
                        cp->stalled[j] = true;
                    } else {
                        running = true;
                    }
                }
                if (!running) {
                    cp->finished = true;
                    return;
                }
                this_thread::sleep_for(chrono::milliseconds(10));
            }
        });
    }

    poll_result res;
    res.last_prog.resize(runs.size());
    res.stalled.resize(runs.size(), false);

    set<ChipId> pending;
    for (const auto& [chip, _] : polls) {
        pending.insert(chip);
    }
    while (!pending.empty()) {
        // Each chip is bounded by stall_limit_ms below, so polling counts as progress.
        watchdog::get().kick();
        this_thread::sleep_for(chrono::milliseconds(50));
        for (auto it = pending.begin(); it != pending.end();) {
            const ChipId chip = *it;
            auto& cp = polls[chip];
            if (cp->finished) {
                threads[chip].join();
                if (!cp->error.empty()) {
                    res.wedged[chip] = cp->error;
                    res.unreadable.insert(chip);
                } else {
                    size_t n_stalled = 0;
                    for (size_t j = 0; j < cp->idx.size(); j++) {
                        res.last_prog[cp->idx[j]] = cp->prog[j];
                        res.stalled[cp->idx[j]] = cp->stalled[j];
                        n_stalled += cp->stalled[j];
                    }
                    if (n_stalled) {
                        res.wedged[chip] = fmt::format("{} source(s) stopped making progress", n_stalled);
                    }
                }
                it = pending.erase(it);
                continue;
            }
            const int64_t t = cp->read_start_ms;
            if (t >= 0 && now_ms() - t > stall_limit_ms) {
                const auto& r = runs[cp->idx[cp->reading]];
                res.wedged[chip] =
                    fmt::format("host read of {} progress did not return after {} ms", src_str(*r.src), now_ms() - t);
                res.unreadable.insert(chip);
                threads[chip].detach();
                it = pending.erase(it);
                continue;
            }
            ++it;
        }
    }
    return res;
}

template <typename FIXTURE>
static vector<failure> run_phase(
    FIXTURE* fixture,
    uint32_t noc,
    const vector<vector<source>>& sources_per_chip,
    const map<ChipId, vector<dest>>& dests_per_chip,
    const dest_layout& eth_l,
    const dest_layout& tensix_l,
    const params& p,
    map<ChipId, wedged_chip>& wedged) {
    /* ==================== */
    const auto& hal = MetalContext::instance().hal();
    const uint32_t idle_eriscs = hal.get_num_risc_processors(HalProgrammableCoreType::IDLE_ETH);

    struct plan {
        const source* src;
        core_layout layout;
        vector<uint32_t> compile_args;
        uint32_t seed;
        vector<const dest*> dests;
        vector<uint32_t> addrs;
        vector<CoreCoord> xys;
    };

    vector<plan> plans;
    size_t max_dests = 0;
    for (const auto& sources : sources_per_chip) {
        for (const auto& s : sources) {
            if (s.is_eth && s.active) {
                EthernetConfig probe{
                    .noc = static_cast<NOC>(noc), .processor = static_cast<DataMovementProcessor>(noc)};
                eth_test_common::set_arch_specific_eth_config(probe);
                if (static_cast<uint32_t>(probe.noc) != noc) {
                    log_warning(
                        tt::LogTest, "{} {}: cannot run on noc {}, skipping", chip_str(s.device), src_str(s), noc);
                    continue;
                }
            }

            const core_layout& layout = s.is_eth ? eth_l.core : tensix_l.core;
            plan pl{
                .src = &s,
                .layout = layout,
                .compile_args =
                    {
                        layout.progress,
                        layout.results,
                        layout.src,
                        layout.readback,
                        p.slice_size,
                        p.iterations,
                        p.timeout_ms,
                        p.packet_size,
                        p.burst,
                    },
                .seed = 0x9E3779B9u ^ (s.device->id() << 24) ^ (s.slot << 8) ^ noc,
            };
            const auto& soc_d = MetalContext::instance().get_cluster().get_soc_desc(s.device->id());
            for (const auto& d : dests_per_chip.at(s.device->id())) {
                if (!d.is_dram && d.noc0 == s.noc0) {
                    continue;
                }
                if (s.eth_dests_only && (d.is_tensix || d.is_dram)) {
                    continue;
                }
                if (d.is_dram && !dram_niu_usable(d, noc, p)) {
                    continue;
                }
                auto xy = soc_d.translate_chip_coord_to_translated_coord(
                    d.umd_noc0, noc ? tt::umd::NocId::NOC1 : tt::umd::NocId::NOC0);
                pl.dests.push_back(&d);
                pl.addrs.push_back(d.base_addr + s.slot * p.slice_size);
                pl.xys.emplace_back(xy.x, xy.y);
            }
            max_dests = max(max_dests, pl.dests.size());
            plans.push_back(std::move(pl));
        }
    }

    // Ethernet kernels are limited in runtime args, so destinations run in batches of MAX_DESTS.
    const size_t num_batches = (max_dests + MAX_DESTS - 1) / MAX_DESTS;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    vector<failure> failures;
    for (size_t batch = 0; batch < num_batches; batch++) {
        const size_t first = batch * MAX_DESTS;
        vector<launched> runs;
        map<shared_ptr<distributed::MeshDevice>, shared_ptr<Program>> programs;

        for (const auto& pl : plans) {
            if (first >= pl.dests.size()) {
                continue;
            }
            const source& s = *pl.src;
            if (wedged.contains(s.device->id())) {
                continue;
            }
            const size_t last = min(first + MAX_DESTS, pl.dests.size());

            launched run{.src = &s, .layout = pl.layout};
            vector<uint32_t> rt_args = {pl.seed, static_cast<uint32_t>(last - first)};
            for (size_t i = first; i < last; i++) {
                rt_args.insert(
                    rt_args.end(),
                    {static_cast<uint32_t>(pl.xys[i].x), static_cast<uint32_t>(pl.xys[i].y), pl.addrs[i]});
                run.dests.push_back(pl.dests[i]);
                run.addrs.push_back(pl.addrs[i]);
            }

            if (!programs.contains(s.mesh)) {
                programs[s.mesh] = make_shared<Program>(CreateProgram(*s.mesh));
            }
            Program& program = *programs[s.mesh];

            KernelHandle kernel;
            if (s.is_eth) {
                EthernetConfig config{
                    .eth_mode = s.active ? Eth::SENDER : Eth::IDLE,
                    .noc = static_cast<NOC>(noc),
                    .processor = static_cast<DataMovementProcessor>(s.active || idle_eriscs > 1 ? noc : 0),
                    .compile_args = pl.compile_args,
                };
                if (s.active) {
                    eth_test_common::set_arch_specific_eth_config(config);
                }
                kernel = CreateKernel(program, KERNEL_PATH, s.logical, config);
            } else {
                DataMovementConfig config{
                    .processor = noc ? DataMovementProcessor::RISCV_1 : DataMovementProcessor::RISCV_0,
                    .noc = static_cast<NOC>(noc),
                    .compile_args = pl.compile_args,
                };
                kernel = CreateKernel(program, KERNEL_PATH, s.logical, config);
            }
            SetRuntimeArgs(program, kernel, s.logical, rt_args);

            // Stale progress and results from a previous batch must not look like completion if the kernel never
            // starts.
            watchdog::get().step(fmt::format(
                "noc {} batch {}/{}: resetting progress and results of {} on {}",
                noc,
                batch + 1,
                num_batches,
                src_str(s),
                chip_str(s.device)));
            MetalContext::instance().get_cluster().write_core(
                s.device->id(), s.virt, vector<uint32_t>(NOC_PROGRESS_WORDS, 0), pl.layout.progress);
            vector<uint32_t> cleared(run.dests.size() * NOC_RESULT_WORDS, 0);
            for (size_t d = 0; d < run.dests.size(); d++) {
                cleared[d * NOC_RESULT_WORDS + NOC_RESULT_STATUS] = NOC_STATUS_NOT_RUN;
            }
            MetalContext::instance().get_cluster().write_core(s.device->id(), s.virt, cleared, pl.layout.results);
            runs.push_back(std::move(run));
        }
        if (runs.empty()) {
            continue;
        }

        log_info(
            tt::LogTest,
            "  noc {} batch {}/{}: compiling and launching {} kernels on {} chips",
            noc,
            batch + 1,
            num_batches,
            runs.size(),
            programs.size());
        map<shared_ptr<distributed::MeshDevice>, shared_ptr<distributed::MeshWorkload>> workloads;
        for (auto& [mesh, program] : programs) {
            watchdog::get().step(fmt::format(
                "noc {} batch {}/{}: compiling for {}",
                noc,
                batch + 1,
                num_batches,
                chip_str(mesh->impl().get_devices()[0])));
            program->impl().compile(mesh.get());
            workloads[mesh] = make_shared<distributed::MeshWorkload>();
            workloads[mesh]->add_program(device_range, std::move(*program));
        }
        for (auto& [mesh, workload] : workloads) {
            watchdog::get().step(fmt::format(
                "noc {} batch {}/{}: launching on {}",
                noc,
                batch + 1,
                num_batches,
                chip_str(mesh->impl().get_devices()[0])));
            fixture->RunProgram(mesh, *workload, true);
        }
        log_info(tt::LogTest, "  noc {} batch {}/{}: running", noc, batch + 1, num_batches);
        watchdog::get().step(fmt::format("noc {} batch {}/{}: polling kernel progress", noc, batch + 1, num_batches));

        poll_result poll = wait_for_sources(runs, p);

        // Results are final once a kernel is done, aborted or stalled, so read them before anything that can block.
        size_t batch_failures = 0;
        set<ChipId> aborted;
        for (size_t i = 0; i < runs.size(); i++) {
            const auto& r = runs[i];
            if (poll.unreadable.contains(r.src->device->id())) {
                continue;
            }
            watchdog::get().step(fmt::format(
                "noc {} batch {}/{}: reading results of {} on {}",
                noc,
                batch + 1,
                num_batches,
                src_str(*r.src),
                chip_str(r.src->device)));
            auto results = read_words(*r.src, r.layout.results, r.dests.size() * NOC_RESULT_WORDS);
            const auto& prog = poll.last_prog[i];
            if (prog[NOC_PROGRESS_STATE] == NOC_STATE_ABORTED) {
                aborted.insert(r.src->device->id());
            }
            for (size_t d = 0; d < r.dests.size(); d++) {
                vector<uint32_t> rec(
                    results.begin() + d * NOC_RESULT_WORDS, results.begin() + (d + 1) * NOC_RESULT_WORDS);
                if (poll.stalled[i] && d == prog[NOC_PROGRESS_DEST]) {
                    rec[NOC_RESULT_STATUS] = NOC_STATUS_HANG;
                    rec[NOC_RESULT_PATTERN] = prog[NOC_PROGRESS_PATTERN];
                    rec[NOC_RESULT_ITERATION] = prog[NOC_PROGRESS_ITERATION];
                    rec[NOC_RESULT_TXN] = prog[NOC_PROGRESS_TXN];
                }
                if (rec[NOC_RESULT_STATUS] == NOC_STATUS_DONE && rec[NOC_RESULT_MISMATCHES] == 0) {
                    continue;
                }
                failures.push_back({noc, *r.src, *r.dests[d], r.addrs[d], std::move(rec)});
                batch_failures++;
            }
        }

        for (const ChipId chip : aborted) {
            if (poll.wedged.contains(chip)) {
                continue;
            }
            vector<const source*> srcs;
            for (const auto& r : runs) {
                if (r.src->device->id() == chip) {
                    srcs.push_back(r.src);
                }
            }
            watchdog::get().step(fmt::format(
                "noc {} batch {}/{}: checking firmware completion on {}",
                noc,
                batch + 1,
                num_batches,
                chip_str(srcs[0]->device)));
            if (!firmware_completed(srcs, p.timeout_ms)) {
                poll.wedged[chip] =
                    "a source aborted on a NOC timeout and its firmware did not complete (NOC transactions "
                    "still outstanding)";
            }
        }

        for (auto& [mesh, _] : workloads) {
            if (!poll.wedged.contains(mesh->get_device_ids()[0])) {
                watchdog::get().step(fmt::format(
                    "noc {} batch {}/{}: waiting for kernels to finish on {}",
                    noc,
                    batch + 1,
                    num_batches,
                    chip_str(mesh->impl().get_devices()[0])));
                fixture->FinishCommands(mesh);
            }
        }

        for (const auto& [chip, reason] : poll.wedged) {
            IDevice* device = nullptr;
            for (const auto& r : runs) {
                if (r.src->device->id() == chip) {
                    device = r.src->device;
                    break;
                }
            }
            log_critical(
                tt::LogTest,
                "  {} wedged in noc {} batch {}/{}: {}; skipping it for the rest of the test",
                chip_str(device),
                noc,
                batch + 1,
                num_batches,
                reason);
            wedged[chip] = {device, noc, batch + 1, reason};
            watchdog::get().note_wedged(
                fmt::format("{} in noc {} batch {}/{}: {}", chip_str(device), noc, batch + 1, num_batches, reason));
        }
        log_info(
            tt::LogTest,
            "  noc {} batch {}/{}: {} sources ran, {} failing source/destination pairs",
            noc,
            batch + 1,
            num_batches,
            runs.size(),
            batch_failures);
    }
    return failures;
}

static void print_failure_summary(const vector<failure>& failures, const map<ChipId, wedged_chip>& wedged) {
    using entry = pair<pair<size_t, size_t>, string>;  // (noc0 y, x) for ordering, label
    struct group {
        IDevice* device;
        size_t pairs = 0;
        map<string, vector<entry>> by_src;
        map<string, vector<entry>> by_dst;
    };
    map<pair<ChipId, uint32_t>, group> groups;
    for (const auto& f : failures) {
        auto& g = groups[{f.src.device->id(), f.noc}];
        g.device = f.src.device;
        g.pairs++;
        g.by_src[src_str(f.src)].push_back({{f.dst.noc0.y, f.dst.noc0.x}, dst_str(f.dst)});
        g.by_dst[dst_str(f.dst)].push_back({{f.src.noc0.y, f.src.noc0.x}, src_str(f.src)});
    }

    auto recurring = [](const map<string, vector<entry>>& m) {
        vector<pair<string, vector<entry>>> out;
        for (const auto& [k, v] : m) {
            if (v.size() > 1) {
                out.emplace_back(k, v);
                sort(out.back().second.begin(), out.back().second.end());
            }
        }
        stable_sort(
            out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second.size() > b.second.size(); });
        return out;
    };

    log_critical(tt::LogTest, "==================== NOC FAILURE SUMMARY ====================");
    for (const auto& [key, g] : groups) {
        log_critical(
            tt::LogTest,
            "{} noc {}: {} failing pair(s), {} source(s), {} destination(s)",
            chip_str(g.device),
            key.second,
            g.pairs,
            g.by_src.size(),
            g.by_dst.size());

        auto srcs = recurring(g.by_src);
        if (!srcs.empty()) {
            log_critical(
                tt::LogTest, "  Recurring sources (one source -> many destinations: suspect the source's path):");
        }
        for (const auto& [src, dsts] : srcs) {
            log_critical(tt::LogTest, "    {} -> {} destinations", src, dsts.size());
            for (const auto& [_, d] : dsts) {
                log_critical(tt::LogTest, "        {}", d);
            }
        }

        auto dsts = recurring(g.by_dst);
        if (!dsts.empty()) {
            log_critical(
                tt::LogTest,
                "  Recurring destinations (many sources -> one destination: suspect the destination's path):");
        }
        for (const auto& [dst, srcs_of_dst] : dsts) {
            log_critical(tt::LogTest, "    {} <- {} sources", dst, srcs_of_dst.size());
            for (const auto& [_, s] : srcs_of_dst) {
                log_critical(tt::LogTest, "        {}", s);
            }
        }

        vector<string> isolated;
        for (const auto& [src, dsts_of_src] : g.by_src) {
            if (dsts_of_src.size() == 1 && g.by_dst.at(dsts_of_src[0].second).size() == 1) {
                isolated.push_back(fmt::format("{} -> {}", src, dsts_of_src[0].second));
            }
        }
        if (!isolated.empty()) {
            log_critical(tt::LogTest, "  Isolated pairs (no recurring source or destination):");
            for (const auto& s : isolated) {
                log_critical(tt::LogTest, "    {}", s);
            }
        }
    }
    if (!wedged.empty()) {
        log_critical(tt::LogTest, "Wedged chips (not tested after this point):");
        for (const auto& [_, w] : wedged) {
            log_critical(tt::LogTest, "  {}: noc {} batch {}: {}", chip_str(w.device), w.noc, w.batch, w.reason);
        }
    }
    log_critical(tt::LogTest, "=============================================================");
}

struct test_result {
    params p;
    vector<failure> failures;
    vector<failure> warnings;
    map<ChipId, wedged_chip> wedged;
};

static bool is_warning(const failure& f) {
    return is_unused_eth_chan(f.src.device, f.src.is_eth, f.src.chan) ||
           is_unused_eth_chan(f.src.device, !f.dst.is_tensix && !f.dst.is_dram, f.dst.chan);
}

// A transaction type, e.g. "vc 3, linked, 64 B".
static string txn_str(uint32_t txn, const params& p) {
    return fmt::format(
        "vc {}, {}{} B",
        txn & NOC_TXN_VC_MASK,
        txn & NOC_TXN_LINKED ? "linked, " : "",
        txn & NOC_TXN_SMALL ? static_cast<uint32_t>(NOC_SMALL_PACKET) : p.packet_size);
}

// Every transaction type that read back wrong at least once, e.g. "all 16" or "vc 0, 2048 B; vc 0, linked, 2048 B".
static string txns_str(uint32_t mask, const params& p) {
    if (mask == (1u << NOC_TXNS) - 1) {
        return fmt::format("all {}", static_cast<uint32_t>(NOC_TXNS));
    }
    string out;
    for (uint32_t txn = 0; txn < NOC_TXNS; txn++) {
        if (mask & (1u << txn)) {
            out += (out.empty() ? "" : "; ") + txn_str(txn, p);
        }
    }
    return out;
}

static string failure_str(const failure& f, const params& p) {
    const auto& rec = f.record;
    string prefix =
        fmt::format("{} {} -> {} @0x{:x} noc {}", chip_str(f.src.device), src_str(f.src), dst_str(f.dst), f.addr, f.noc);
    const string where = fmt::format(
        "{}, {}, iteration {}",
        noc_pattern_name(rec[NOC_RESULT_PATTERN]),
        txn_str(rec[NOC_RESULT_TXN], p),
        rec[NOC_RESULT_ITERATION]);
    const string txns = rec[NOC_RESULT_TXN_MASK]
                            ? fmt::format("; failing transaction types: {}", txns_str(rec[NOC_RESULT_TXN_MASK], p))
                            : "";
    switch (rec[NOC_RESULT_STATUS]) {
        case NOC_STATUS_WRITE_TIMEOUT:
        case NOC_STATUS_READ_TIMEOUT:
            return fmt::format(
                "NOC timeout: {}: {} barrier timed out ({}){}",
                prefix,
                rec[NOC_RESULT_STATUS] == NOC_STATUS_WRITE_TIMEOUT ? "write" : "read",
                where,
                txns);
        case NOC_STATUS_NOT_RUN:
            return fmt::format("NOC not run: {}: source stopped before this destination", prefix);
        case NOC_STATUS_HANG:
            return fmt::format("NOC hang: {}: source stopped making progress ({}){}", prefix, where, txns);
        default:
            return fmt::format(
                "NOC mismatch: {}: {} words in {} transfers, first at +0x{:x}, expected 0x{:08x}, got 0x{:08x} ({}){}",
                prefix,
                rec[NOC_RESULT_MISMATCHES],
                rec[NOC_RESULT_TRANSFERS],
                rec[NOC_RESULT_FIRST_OFFSET],
                rec[NOC_RESULT_EXPECTED],
                rec[NOC_RESULT_ACTUAL],
                where,
                txns);
    }
}

static void report(const test_result& result) {
    const params& p = result.p;
    for (const auto& f : result.warnings) {
        log_warning(tt::LogTest, "{} (unused Ethernet channel on Blackhole Galaxy)", failure_str(f, p));
    }
    if (!result.warnings.empty()) {
        log_warning(
            tt::LogTest,
            "{} source/destination pairs failed on unused Ethernet channels 10/11; not counted as failures",
            result.warnings.size());
    }

    const auto& failures = result.failures;
    for (const auto& f : failures) {
        log_critical(tt::LogTest, "{}", failure_str(f, p));
    }

    if (failures.empty() && result.wedged.empty()) {
        return;
    }
    log_critical(tt::LogTest, "{} failing source/destination pairs in total", failures.size());
    print_failure_summary(failures, result.wedged);
}

// Closing a wedged chip hangs, so skip normal teardown once the report is printed.
static void exit_if_wedged(const test_result& result) {
    if (result.wedged.empty()) {
        return;
    }
    log_critical(
        tt::LogTest,
        "{} chip(s) wedged; exiting without closing devices. Reset with tt-smi -glx_reset before the next run.",
        result.wedged.size());
    fflush(stdout);
    fflush(stderr);
    _Exit(EXIT_DEVICES_LEFT_OPEN);
}

template <typename FIXTURE>
static test_result run_test(
    FIXTURE* fixture, const vector<shared_ptr<distributed::MeshDevice>>& devices, bool tensix_sources) {
    /* ==================== */
    const params p = get_params();
    const watchdog_scope wd(p.watchdog_s);

    vector<vector<source>> sources_per_chip;
    uint32_t max_sources = 0;
    for (const auto& mesh : devices) {
        sources_per_chip.push_back(tensix_sources ? get_tensix_sources(mesh, p) : get_eth_sources(mesh));
        max_sources = max<uint32_t>(max_sources, sources_per_chip.back().size());
    }

    // Each source owns a slot in every destination. When they don't all fit, sources run in waves that
    // reuse the slots.
    const uint32_t capacity = min(
        slot_capacity(new_common_eth_allocator(), p.slice_size), slot_capacity(new_tensix_allocator(), p.slice_size));
    TT_FATAL(capacity > 0, "NOC_TEST_SLICE_SIZE {} leaves no room for a destination slot", p.slice_size);
    const uint32_t num_slots = min(max_sources, capacity);
    const uint32_t num_waves = (max_sources + num_slots - 1) / num_slots;
    vector<vector<vector<source>>> waves(num_waves, vector<vector<source>>(sources_per_chip.size()));
    for (size_t c = 0; c < sources_per_chip.size(); c++) {
        for (size_t i = 0; i < sources_per_chip[c].size(); i++) {
            source s = sources_per_chip[c][i];
            s.slot = i % num_slots;
            waves[i / num_slots][c].push_back(s);
        }
    }

    const dest_layout eth_l = make_layout(new_common_eth_allocator(), p.slice_size, num_slots);
    const dest_layout tensix_l = make_layout(new_tensix_allocator(), p.slice_size, num_slots);

    log_info(
        tt::LogTest,
        "slice {} B, packets {} and {} B, burst {}, VC 0-3, linked and not, "
        "{} slots, {} wave(s), iterations {}, tensix rows {}, "
        "eth L1 dest region 0x{:x}, tensix L1 dest region 0x{:x}, DRISC firmware {}",
        p.slice_size,
        p.packet_size,
        static_cast<uint32_t>(NOC_SMALL_PACKET),
        p.burst,
        num_slots,
        num_waves,
        p.iterations,
        p.tensix_rows,
        eth_l.dest_region,
        tensix_l.dest_region,
        MetalContext::instance().hal().has_programmable_core_type(HalProgrammableCoreType::DRAM) ? "on" : "off");

    vector<shared_ptr<distributed::MeshBuffer>> dram_buffers;
    map<ChipId, vector<dest>> dests_per_chip;
    for (const auto& mesh : devices) {
        auto* const device = mesh->impl().get_devices()[0];
        const uint32_t num_banks = mesh->allocator()->get_num_banks(BufferType::DRAM);
        const uint32_t page_size = num_slots * p.slice_size;
        distributed::DeviceLocalBufferConfig local{.page_size = page_size, .buffer_type = BufferType::DRAM};
        distributed::ReplicatedBufferConfig global{.size = static_cast<DeviceAddr>(page_size) * num_banks};
        watchdog::get().step(fmt::format("allocating DRAM buffer on {}", chip_str(device)));
        auto buffer = distributed::MeshBuffer::create(global, local, mesh.get());
        dram_buffers.push_back(buffer);

        auto dests = get_dests(device, eth_l, tensix_l, buffer, p);
        for (const auto& d : dests) {
            if (d.is_tensix) {
                continue;
            }
            log_info(
                tt::LogTest,
                "  {}: {}{}",
                chip_str(device),
                dst_str(d),
                d.is_dram ? fmt::format(" (noc mask 0x{:x})", d.dram_noc_mask) : "");
        }
        dests_per_chip[device->id()] = std::move(dests);
    }

    test_result result{.p = p};
    for (uint32_t noc = 0; noc < 2; noc++) {
        for (size_t w = 0; w < waves.size(); w++) {
            if (waves.size() > 1) {
                log_info(tt::LogTest, "noc {} wave {}/{}", noc, w + 1, waves.size());
            }
            auto f = run_phase(fixture, noc, waves[w], dests_per_chip, eth_l, tensix_l, p, result.wedged);
            for (auto& fail : f) {
                (is_warning(fail) ? result.warnings : result.failures).push_back(std::move(fail));
            }
        }
    }
    return result;
}

// Parses `--ubb N` / `--ubb=N` (N in 1..4) from the command line; 0 means all trays.
static uint32_t get_ubb_arg() {
    const auto args = ::testing::internal::GetArgvs();
    for (size_t i = 1; i < args.size(); i++) {
        string val;
        if (args[i] == "--ubb") {
            TT_FATAL(i + 1 < args.size(), "--ubb requires a value (1-4)");
            val = args[i + 1];
        } else if (args[i].starts_with("--ubb=")) {
            val = args[i].substr(6);
        } else {
            continue;
        }
        uint32_t ubb = 0;
        const auto [end, ec] = from_chars(val.data(), val.data() + val.size(), ubb);
        TT_FATAL(
            ec == std::errc() && end == val.data() + val.size() && ubb >= 1 && ubb <= 4,
            "--ubb must be a number between 1 and 4, got '{}'",
            val);
        return ubb;
    }
    return 0;
}

static vector<shared_ptr<distributed::MeshDevice>> filter_by_ubb(
    const vector<shared_ptr<distributed::MeshDevice>>& devices) {
    const uint32_t ubb = get_ubb_arg();
    if (!ubb) {
        return devices;
    }
    umd::ClusterDescriptor* cluster_desc = MetalContext::instance().get_cluster().get_cluster_desc();
    vector<shared_ptr<distributed::MeshDevice>> out;
    for (const auto& mesh : devices) {
        auto* const device = mesh->impl().get_devices()[0];
        if (tt::tt_fabric::get_ubb_id(*cluster_desc, device->id()).tray_id == ubb) {
            out.push_back(mesh);
        }
    }
    log_info(tt::LogTest, "--ubb {}: testing {} of {} chips", ubb, out.size(), devices.size());
    return out;
}

// PCIe bus-number high nibble per tray (index = tray - 1), or null if the arch has no UBB layout.
static const array<uint16_t, 4>* ubb_tray_buses(const string& pci_device_id) {
    uint16_t id = 0;
    const char* const first = pci_device_id.data() + (pci_device_id.starts_with("0x") ? 2 : 0);
    const char* const last = pci_device_id.data() + pci_device_id.size();
    if (from_chars(first, last, id, 16).ec != std::errc()) {
        return nullptr;
    }
    switch (umd::arch_from_pci_device_id(id)) {
        case tt::ARCH::BLACKHOLE: return &umd::blackhole::UBB_TRAY_BUS_IDS;
        case tt::ARCH::WORMHOLE_B0: return &umd::wormhole::UBB_TRAY_BUS_IDS;
        default: return nullptr;
    }
}

// Limits UMD to the tray's PCIe devices so chips on other trays are never opened.
class ubb_visible_devices_env : public ::testing::Environment {
public:
    void SetUp() override {
        const uint32_t ubb = get_ubb_arg();
        if (!ubb) {
            return;
        }
        TT_FATAL(std::getenv("TT_VISIBLE_DEVICES") == nullptr, "--ubb cannot be combined with TT_VISIBLE_DEVICES");

        namespace fs = std::filesystem;
        vector<string> bdfs;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator("/sys/class/tenstorrent", ec)) {
            const fs::path pci = fs::canonical(entry.path() / "device", ec);
            if (ec) {
                continue;
            }
            const string bdf = pci.filename().string();
            const auto* const tray_buses = ubb_tray_buses(read_text_file_trimmed((pci / "device").string()));
            const auto colon = bdf.find(':');
            if (!tray_buses || colon == string::npos) {
                continue;
            }
            const uint32_t bus = stoul(bdf.substr(colon + 1, 2), nullptr, 16);
            if ((bus & 0xF0) == (*tray_buses)[ubb - 1]) {
                bdfs.push_back(bdf);
            }
        }
        TT_FATAL(!bdfs.empty(), "--ubb {}: no Tenstorrent PCIe devices found on that tray", ubb);
        sort(bdfs.begin(), bdfs.end());

        string visible;
        for (const auto& bdf : bdfs) {
            visible += (visible.empty() ? "" : ",") + bdf;
        }
        log_info(tt::LogTest, "--ubb {}: TT_VISIBLE_DEVICES={}", ubb, visible);
        setenv("TT_VISIBLE_DEVICES", visible.c_str(), 1);
    }
};

[[maybe_unused]] static ::testing::Environment* const ubb_env =
    ::testing::AddGlobalTestEnvironment(new ubb_visible_devices_env);

}  // namespace deployment_noc

TEST_F(MeshDispatchFixture, TensixDeploymentNoc00EthSourceIntegrity) {
    if (not this->slow_dispatch_) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }
    print_detected_devices();

    auto devices = deployment_noc::filter_by_ubb(devices_);
    if (devices.empty()) {
        GTEST_SKIP() << "no chips on the requested UBB tray";
    }
    auto result = deployment_noc::run_test(this, devices, false);
    deployment_noc::report(result);
    deployment_noc::exit_if_wedged(result);
    ASSERT_TRUE(result.failures.empty());
}

TEST_F(MeshDispatchFixture, TensixDeploymentNoc01TensixSourceIntegrity) {
    if (not this->slow_dispatch_) {
        GTEST_SKIP() << "Ethernet destinations require slow dispatch";
    }
    print_detected_devices();

    auto devices = deployment_noc::filter_by_ubb(devices_);
    if (devices.empty()) {
        GTEST_SKIP() << "no chips on the requested UBB tray";
    }
    auto result = deployment_noc::run_test(this, devices, true);
    deployment_noc::report(result);
    deployment_noc::exit_if_wedged(result);
    ASSERT_TRUE(result.failures.empty());
}

}  // namespace tt::tt_metal
