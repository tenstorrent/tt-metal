// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "eth_counters.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>

#include <tt-logger/tt-logger.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-metalium/workload/program.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/profiler/host_capture.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-metalium/mesh/legacy/device.hpp>

namespace tt::tt_metal::eth_counters {

namespace ec = llk::perf::eth;

namespace {

constexpr int kCalibrationPairs = 3;
constexpr auto kCalibrationGap = std::chrono::milliseconds(50);
constexpr std::string_view kOption = "TT_METAL_PROFILE_ETH_COUNTERS";

std::optional<ec::Arch> arch_of(tt::ARCH arch) {
    switch (arch) {
        case tt::ARCH::BLACKHOLE: return ec::Arch::BLACKHOLE;
        case tt::ARCH::WORMHOLE_B0: return ec::Arch::WORMHOLE;
        case tt::ARCH::QUASAR: return ec::Arch::QUASAR;
        default: return std::nullopt;
    }
}

// The first ethernet firmware that keeps the link counters in L1: the Blackhole firmware that also writes the queue
// copies and the Wormhole firmware the L1 addresses hold for, as in tools/triage/check_eth_status.py.
tt::umd::SemVer min_l1_firmware(ec::Arch arch) {
    return arch == ec::Arch::BLACKHOLE ? tt::umd::SemVer(1, 5, 0) : tt::umd::SemVer(6, 14, 0);
}

struct DeviceState {
    bool disabled = false;
    bool prepared = false;
    bool calibrated = false;
    bool remote_host_traffic = false;  // some chip of the cluster is reached through ethernet
    Plan plan;
    std::vector<std::pair<uint32_t, uint32_t>> cores;  // translated coordinates
    std::vector<int> channels;
    std::vector<double> idle_per_second;
    std::optional<Reading> before;  // snapshot at the go signal of the launch in flight
    std::optional<Reading> run_start;
    std::optional<Reading> last;          // latest snapshot of the run
    std::vector<uint64_t> run_registers;  // register deltas summed over the run
    double longest_gap_seconds = 0;       // longest time between two snapshots of the run
};

// The run numbers are shared by every device and context of the process.
std::atomic<uint64_t> g_run_id{0};

// Upper median; v is not empty.
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Cores are read one after another: each gets its own time, the snapshot time is the middle of the pass.
Reading read_all(MetalContext& ctx, ChipId chip, const DeviceState& st) {
    const Plan& plan = st.plan;
    Reading reading;
    reading.values.reserve(plan.reading_size());
    reading.core_times.reserve(st.cores.size());
    for (const auto& [x, y] : st.cores) {
        const tt_cxy_pair core(chip, x, y);
        const std::vector<uint32_t> block = read_stable(
            [&](uint32_t* out) { ctx.get_cluster().read_core(out, plan.l1_bytes, core, plan.l1_base); },
            plan.l1_bytes / sizeof(uint32_t));
        for (const Item& item : plan.items) {
            if (item.kind == Kind::L1) {
                const size_t word = (item.address - plan.l1_base) / sizeof(uint32_t);
                const uint64_t first = block[word];
                if (item.words == 1) {
                    reading.values.push_back(first);
                } else {
                    const uint64_t second = block[word + 1];
                    reading.values.push_back(item.high_first ? (first << 32 | second) : (second << 32 | first));
                }
            } else {
                uint32_t value = 0;
                ctx.get_cluster().read_reg(&value, core, item.address);
                reading.values.push_back(value);
            }
        }
        reading.core_times.push_back(std::chrono::steady_clock::now());
    }
    reading.time = reading.core_times.front() + (reading.core_times.back() - reading.core_times.front()) / 2;
    return reading;
}

// Counts per second that the queue registers move with no program running: the keepalive and sequence update traffic
// of whatever firmware runs on the ethernet cores when this is measured.
void calibrate_idle(MetalContext& ctx, ChipId chip, DeviceState& st) {
    std::vector<std::vector<double>> rates(st.plan.reading_size());
    for (int i = 0; i < kCalibrationPairs; i++) {
        const Reading a = read_all(ctx, chip, st);
        std::this_thread::sleep_for(kCalibrationGap);
        const Reading b = read_all(ctx, chip, st);
        const double seconds = std::chrono::duration<double>(b.time - a.time).count();
        for (size_t v = 0; v < rates.size(); v++) {
            const Item& item = st.plan.items[v % st.plan.items.size()];
            const double moved = is_register(item) ? double(uint32_t(b.values[v] - a.values[v])) : 0.0;
            rates[v].push_back(moved / seconds);
        }
    }
    st.idle_per_second.assign(rates.size(), 0.0);
    for (size_t v = 0; v < rates.size(); v++) {
        st.idle_per_second[v] = median(rates[v]);
    }
}

void write_idle_log(ChipId chip, const DeviceState& st) {
    host_capture::write_log(IDLE_LOG, IDLE_HEADER, [&](std::ostream& out) {
        const size_t per_core = st.plan.items.size();
        for (size_t v = 0; v < st.idle_per_second.size(); v++) {
            if (st.idle_per_second[v] == 0.0) {
                continue;
            }
            const size_t core = v / per_core;
            const Item& item = st.plan.items[v % per_core];
            out << chip << "," << st.cores[core].first << "," << st.cores[core].second << "," << st.channels[core]
                << "," << counter_name(item.counter) << "," << int(item.queue) << "," << st.idle_per_second[v] << "\n";
        }
    });
}

// The capture reads the firmware's own L1 layout, so the tt-llk table only has to agree with it for the decoder.
void take_l1_addresses_from_firmware(MetalContext& ctx, Plan& plan) {
    const auto wormhole_type = [](ec::EthCounter counter) -> std::optional<HalL1MemAddrType> {
        switch (counter) {
            case ec::EthCounter::FW_RETRAIN_COUNT: return HalL1MemAddrType::RETRAIN_COUNT;
            case ec::EthCounter::FW_CRC_ERR: return HalL1MemAddrType::CRC_ERR;
            case ec::EthCounter::FW_CORR_CW: return HalL1MemAddrType::CORR_CW;
            case ec::EthCounter::FW_UNCORR_CW: return HalL1MemAddrType::UNCORR_CW;
            default: return std::nullopt;
        }
    };
    for (Item& item : plan.items) {
        if (item.kind != Kind::L1) {
            continue;
        }
        if (plan.arch == ec::Arch::BLACKHOLE) {
            if (const auto address = blackhole_firmware_address(item.counter, item.queue)) {
                item.address = *address;
            }
        } else if (plan.arch == ec::Arch::WORMHOLE) {
            if (const auto type = wormhole_type(item.counter)) {
                item.address =
                    static_cast<uint32_t>(ctx.hal().get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, *type));
            }
        }
    }
    set_l1_span(plan);
}

bool prepare(MetalContext& ctx, IDevice& device, DeviceState& st) {
    if (st.disabled) {
        return false;
    }
    if (st.prepared) {
        return true;
    }
    const ChipId chip = device.id();
    const auto arch = arch_of(ctx.get_cluster().arch());
    const auto& soc = ctx.get_cluster().get_soc_desc(chip);
    std::vector<int> channels;
    for (const CoreCoord& logical : device.get_active_ethernet_cores(false)) {
        const auto it = soc.logical_eth_core_to_chan_map.find(logical);
        if (it != soc.logical_eth_core_to_chan_map.end()) {
            channels.push_back(it->second);
        }
    }
    std::sort(channels.begin(), channels.end());
    bool include_l1 = false;
    if (arch) {
        // Discovery requires one ethernet firmware version on every core, so one version covers every chip.
        const auto version = ctx.get_cluster().get_ethernet_firmware_version();
        include_l1 = version.has_value() && *version >= min_l1_firmware(*arch);
        if (!include_l1) {
            log_warning(
                tt::LogMetal,
                "TT_METAL_PROFILE_ETH_COUNTERS: the ethernet firmware is older than the first one that keeps the "
                "link counters in L1, only the queue counters are captured");
        }
    }
    auto plan = arch ? make_plan(*arch, static_cast<uint32_t>(channels.size()), include_l1) : std::nullopt;
    if (!plan || channels.empty()) {
        log_warning(
            tt::LogMetal,
            "TT_METAL_PROFILE_ETH_COUNTERS: no known ethernet counter map or no active ethernet core on device {}, "
            "nothing is captured",
            chip);
        st.disabled = true;
        return false;
    }
    take_l1_addresses_from_firmware(ctx, *plan);
    st.plan = *plan;
    st.remote_host_traffic = ctx.get_cluster().number_of_devices() > ctx.get_cluster().number_of_pci_devices();
    st.channels = std::move(channels);
    for (const int channel : st.channels) {
        const CoreCoord core = ctx.get_cluster().get_virtual_eth_core_from_channel(chip, channel);
        st.cores.emplace_back(core.x, core.y);
    }
    st.prepared = true;
    return true;
}

void disable_after_failure(DeviceState& st, const std::exception& e) {
    log_warning(tt::LogMetal, "{}: reading the ethernet cores failed ({}), capture is off", kOption, e.what());
    st.disabled = true;
    st.before.reset();
    st.run_start.reset();
    st.last.reset();
}

// Every snapshot of a run also advances its register totals.
void advance(DeviceState& st, const Reading& now) {
    if (st.last) {
        add_register_deltas(st.plan, *st.last, now, st.run_registers);
        st.longest_gap_seconds =
            std::max(st.longest_gap_seconds, std::chrono::duration<double>(now.time - st.last->time).count());
    }
    st.last = now;
}

uint64_t to_ns(std::chrono::steady_clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

uint64_t elapsed_ns(const Reading& a, const Reading& b) { return to_ns(b.time - a.time); }

// The time between the two reads of one core, so the idle rate is taken off for the span that core was watched.
uint64_t core_elapsed_ns(const Reading& a, const Reading& b, uint32_t core) {
    return core < a.core_times.size() && core < b.core_times.size() ? to_ns(b.core_times[core] - a.core_times[core])
                                                                    : elapsed_ns(a, b);
}

void write_launch(
    DeviceState& st, ChipId chip, const host_capture::Launch& launch, const Reading& before, const Reading& after) {
    uint32_t flags = launch.flags;
    const std::vector<Delta> deltas = diff(st.plan, before, after, &flags);
    const uint64_t ns = elapsed_ns(before, after);
    flags |= wrap_flags(st.plan, double(ns) * 1e-9) | (st.remote_host_traffic ? FLAG_REMOTE_HOST_TRAFFIC : 0u);
    host_capture::write_log(TRAFFIC_LOG, TRAFFIC_HEADER, [&](std::ostream& out) {
        for (const Delta& d : deltas) {
            const Item& item = st.plan.items[d.item];
            out << chip << "," << launch.program_id << "," << launch.seq << "," << flags << ","
                << core_elapsed_ns(before, after, d.core) << "," << st.cores[d.core].first << ","
                << st.cores[d.core].second << "," << st.channels[d.core] << "," << counter_name(item.counter) << ","
                << int(item.queue) << "," << d.count << "\n";
        }
        if (deltas.empty()) {
            out << chip << "," << launch.program_id << "," << launch.seq << "," << flags << "," << ns
                << ",-1,-1,-1,NONE,-1,0\n";
        }
    });
}

void write_run(DeviceState& st, ChipId chip, const Reading& before, const Reading& after) {
    uint32_t flags = 0;
    std::vector<Delta> deltas;
    for (const Delta& d : diff(st.plan, before, after, &flags)) {
        if (!is_register(st.plan.items[d.item])) {
            deltas.push_back(d);
        }
    }
    flags |= wrap_flags(st.plan, st.longest_gap_seconds) | (st.remote_host_traffic ? FLAG_REMOTE_HOST_TRAFFIC : 0u);
    const size_t per_core = st.plan.items.size();
    for (size_t v = 0; v < st.run_registers.size(); v++) {
        if (st.run_registers[v] != 0) {
            deltas.push_back({static_cast<uint32_t>(v / per_core), v % per_core, st.run_registers[v]});
        }
    }
    std::sort(deltas.begin(), deltas.end(), [](const Delta& a, const Delta& b) {
        return std::pair(a.core, a.item) < std::pair(b.core, b.item);
    });
    const uint64_t run = g_run_id++;
    host_capture::write_log(RUN_LOG, RUN_HEADER, [&](std::ostream& out) {
        for (const Delta& d : deltas) {
            const Item& item = st.plan.items[d.item];
            out << chip << "," << run << "," << flags << "," << core_elapsed_ns(before, after, d.core) << ","
                << st.cores[d.core].first << "," << st.cores[d.core].second << "," << st.channels[d.core] << ","
                << counter_name(item.counter) << "," << int(item.queue) << "," << d.count << "\n";
        }
        if (deltas.empty()) {
            out << chip << "," << run << "," << flags << "," << elapsed_ns(before, after) << ",-1,-1,-1,NONE,-1,0\n";
        }
    });
}

void start_run(MetalContext& ctx, ChipId chip, DeviceState& st) {
    st.run_start = read_all(ctx, chip, st);
    st.last = st.run_start;
    st.run_registers.assign(st.plan.reading_size(), 0);
    st.longest_gap_seconds = 0;
}

// The idle rate is measured once per device, with the fabric and dispatch firmware running, and the run window starts
// there so one rate describes all of it.
void ensure_calibrated(MetalContext& ctx, ChipId chip, DeviceState& st, std::string_view when) {
    if (st.calibrated) {
        return;
    }
    if (ctx.rtoptions().get_profiler_eth_counters_calibrate()) {
        calibrate_idle(ctx, chip, st);
        write_idle_log(chip, st);
        log_info(tt::LogMetal, "{}: idle rate of device {} measured {}", kOption, chip, when);
        if (st.run_start) {
            start_run(ctx, chip, st);
        }
    }
    st.calibrated = true;
}

}  // namespace

std::optional<Plan> make_plan(ec::Arch arch, uint32_t num_cores, bool include_l1) {
    const ec::Tables tables = ec::tables_for(arch);
    const ec::Layout& layout = tables.layout;
    const ec::QueueTable& tx = tables.tx_queue;
    const ec::QueueTable& rx = tables.rx_queue;
    if (layout.txq_base == 0 || layout.rxq_base == 0 || layout.txq_word_bytes == 0 || tx.size == 0 || rx.size == 0) {
        return std::nullopt;
    }
    Plan plan;
    plan.arch = arch;
    plan.num_cores = num_cores;
    const double bytes_per_second = double(layout.link_mbytes_per_second) * 1e6;
    // A register counts at most once per `bytes_per_count` bytes of link traffic; RXQ_BYTE_CNT counts bytes and is
    // bounded on its own, because its short period would otherwise gate every other counter.
    auto bound_wrap = [&](uint32_t bytes_per_count, bool byte_counter) {
        if (bytes_per_second == 0.0) {
            return;
        }
        const double seconds = double(1ull << 32) * bytes_per_count / bytes_per_second;
        double& bound = byte_counter ? plan.byte_wrap_seconds : plan.min_wrap_seconds;
        bound = bound == 0.0 ? seconds : std::min(bound, seconds);
    };
    for (uint32_t q = 0; q < layout.num_txq; q++) {
        for (size_t i = 0; i < tx.size; i++) {
            plan.items.push_back(
                {tx.data[i].first,
                 Kind::TX_QUEUE,
                 static_cast<int8_t>(q),
                 1,
                 false,
                 ec::tx_queue_address(arch, q, tx.data[i].second)});
            bound_wrap(layout.txq_word_bytes, false);
        }
    }
    for (uint32_t q = 0; q < layout.num_rxq; q++) {
        for (size_t i = 0; i < rx.size; i++) {
            plan.items.push_back(
                {rx.data[i].first,
                 Kind::RX_QUEUE,
                 static_cast<int8_t>(q),
                 1,
                 false,
                 ec::rx_queue_address(arch, q, rx.data[i].second)});
            const bool byte_counter = rx.data[i].first == ec::EthCounter::RXQ_BYTE_CNT;
            bound_wrap(byte_counter ? 1 : layout.rxq_word_bytes, byte_counter);
        }
    }
    const ec::L1Table& l1 = tables.l1;
    if (include_l1 && l1.size != 0) {
        for (size_t i = 0; i < l1.size; i++) {
            const ec::L1Entry& e = l1.data[i];
            plan.items.push_back(
                {e.counter,
                 Kind::L1,
                 e.queue == ec::NO_QUEUE ? NO_QUEUE : static_cast<int8_t>(e.queue),
                 e.words,
                 e.order == ec::WordOrder::HIGH_FIRST,
                 e.address});
        }
        set_l1_span(plan);
    }
    return plan;
}

void set_l1_span(Plan& plan) {
    uint32_t low = UINT32_MAX, high = 0;
    for (const Item& item : plan.items) {
        if (item.kind == Kind::L1) {
            low = std::min(low, item.address);
            high = std::max(high, item.address + 4u * item.words);
        }
    }
    plan.l1_base = high == 0 ? 0 : low;
    plan.l1_bytes = high == 0 ? 0 : high - low;
}

bool is_register(const Item& item) { return item.kind != Kind::L1; }

std::vector<Delta> diff(const Plan& plan, const Reading& before, const Reading& after, uint32_t* flags) {
    std::vector<Delta> out;
    const size_t n = std::min(before.values.size(), after.values.size());
    const size_t per_core = plan.items.size();
    // Only arches whose firmware block has a poll counter can tell a stale block from a quiet link.
    bool has_poll_counter = false;
    bool has_link_values = false;
    std::vector<bool> stale(per_core == 0 ? 0 : (n + per_core - 1) / per_core, false);
    for (size_t i = 0; i < per_core; i++) {
        has_link_values |= plan.items[i].kind == Kind::L1;
        if (plan.items[i].counter == ec::EthCounter::FW_LINK_POLL_ALIVE_COUNT) {
            has_poll_counter = true;
            for (size_t v = i; v < n; v += per_core) {
                if (uint32_t(after.values[v] - before.values[v]) == 0) {
                    stale[v / per_core] = true;
                    *flags |= FLAG_STALE;
                }
            }
        }
    }
    if (has_link_values && !has_poll_counter) {
        *flags |= FLAG_FW_UNCHECKED;
    }
    for (size_t v = 0; v < n; v++) {
        const Item& item = plan.items[v % per_core];
        if (stale[v / per_core] && item.kind == Kind::L1) {
            continue;
        }
        uint64_t count = 0;
        if (item.words == 1) {
            count = uint32_t(after.values[v] - before.values[v]);
        } else if (after.values[v] >= before.values[v]) {
            count = after.values[v] - before.values[v];
        } else {
            *flags |= FLAG_RESET;
            continue;
        }
        if (count != 0) {
            out.push_back({static_cast<uint32_t>(v / per_core), v % per_core, count});
        }
    }
    return out;
}

uint32_t wrap_flags(const Plan& plan, double seconds) {
    uint32_t flags = 0;
    if (plan.min_wrap_seconds != 0.0 && seconds > plan.min_wrap_seconds) {
        flags |= FLAG_WRAP_RISK;
    }
    if (plan.byte_wrap_seconds != 0.0 && seconds > plan.byte_wrap_seconds) {
        flags |= FLAG_BYTE_COUNT_WRAP_RISK;
    }
    return flags;
}

std::vector<uint32_t> read_stable(const std::function<void(uint32_t*)>& read_once, size_t words, int max_reads) {
    std::vector<uint32_t> block(words), again(words);
    if (words == 0) {
        return block;
    }
    read_once(block.data());
    for (int i = 1; i < max_reads; i++) {
        read_once(again.data());
        const bool agree = again == block;
        block.swap(again);
        if (agree) {
            break;
        }
    }
    return block;
}

void add_register_deltas(const Plan& plan, const Reading& before, const Reading& after, std::vector<uint64_t>& totals) {
    const size_t n = std::min({before.values.size(), after.values.size(), totals.size()});
    for (size_t v = 0; v < n; v++) {
        if (is_register(plan.items[v % plan.items.size()])) {
            totals[v] += uint32_t(after.values[v] - before.values[v]);
        }
    }
}

std::string counter_name(ec::EthCounter counter) {
#define ETH_COUNTER_NAME(name) {ec::EthCounter::name, #name}
    static constexpr std::pair<ec::EthCounter, const char*> kNames[] = {
        ETH_COUNTER_NAME(TXQ_TRANSFER_CNT),
        ETH_COUNTER_NAME(TXQ_PKT_START_CNT),
        ETH_COUNTER_NAME(TXQ_PKT_END_CNT),
        ETH_COUNTER_NAME(TXQ_WORD_CNT),
        ETH_COUNTER_NAME(TXQ_RESEND_CNT),
        ETH_COUNTER_NAME(RXQ_WORD_CNT),
        ETH_COUNTER_NAME(RXQ_PKT_START_CNT),
        ETH_COUNTER_NAME(RXQ_PKT_END_CNT),
        ETH_COUNTER_NAME(RXQ_PKT_DROP_CNT),
        ETH_COUNTER_NAME(RXQ_BYTE_CNT),
        ETH_COUNTER_NAME(FW_RETRAIN_COUNT),
        ETH_COUNTER_NAME(FW_LINK_FLAP_COUNT),
        ETH_COUNTER_NAME(FW_LINK_POLL_ALIVE_COUNT),
        ETH_COUNTER_NAME(FW_FRAMES_TXD),
        ETH_COUNTER_NAME(FW_FRAMES_TXD_OK),
        ETH_COUNTER_NAME(FW_FRAMES_TXD_BADFCS),
        ETH_COUNTER_NAME(FW_BYTES_TXD),
        ETH_COUNTER_NAME(FW_BYTES_TXD_OK),
        ETH_COUNTER_NAME(FW_BYTES_TXD_BADFCS),
        ETH_COUNTER_NAME(FW_FRAMES_RXD),
        ETH_COUNTER_NAME(FW_FRAMES_RXD_OK),
        ETH_COUNTER_NAME(FW_FRAMES_RXD_BADFCS),
        ETH_COUNTER_NAME(FW_FRAMES_RXD_DROPPED),
        ETH_COUNTER_NAME(FW_BYTES_RXD),
        ETH_COUNTER_NAME(FW_BYTES_RXD_OK),
        ETH_COUNTER_NAME(FW_BYTES_RXD_BADFCS),
        ETH_COUNTER_NAME(FW_BYTES_RXD_DROPPED),
        ETH_COUNTER_NAME(FW_CORR_CW),
        ETH_COUNTER_NAME(FW_UNCORR_CW),
        ETH_COUNTER_NAME(FW_TXQ_RESEND_CNT),
        ETH_COUNTER_NAME(FW_RXQ_PKT_DROP),
        ETH_COUNTER_NAME(FW_CRC_ERR),
    };
#undef ETH_COUNTER_NAME
    for (const auto& [value, name] : kNames) {
        if (value == counter) {
            return name;
        }
    }
    return "UNDEF";
}

namespace {

bool enabled(const tt::llrt::RunTimeOptions& rtoptions) { return rtoptions.get_profiler_eth_counters_enabled(); }

// Never destroyed: a context closes at exit, after the statics of this file are gone.
host_capture::StateMap<DeviceState>& g_states = *new host_capture::StateMap<DeviceState>();

void begin_run(MetalContext& ctx, IDevice& device) {
    DeviceState& st = g_states.of(host_capture::context_id(ctx), device.id());
    try {
        if (prepare(ctx, device, st)) {
            start_run(ctx, device.id(), st);
        }
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

void after_firmware_start(MetalContext& ctx, IDevice& device, std::string_view when) {
    DeviceState& st = g_states.of(host_capture::context_id(ctx), device.id());
    try {
        if (prepare(ctx, device, st)) {
            ensure_calibrated(ctx, device.id(), st, when);
        }
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

void end_run(MetalContext& ctx, IDevice& device) {
    const ChipId chip = device.id();
    DeviceState* state = g_states.find(host_capture::context_id(ctx), chip);
    if (state == nullptr) {
        return;
    }
    DeviceState& st = *state;
    try {
        if (!st.disabled && st.run_start) {
            const Reading now = read_all(ctx, chip, st);
            advance(st, now);
            write_run(st, chip, *st.run_start, now);
        }
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

void begin(MetalContext& ctx, ChipId chip, const host_capture::Launch&) {
    DeviceState& st = g_states.of(host_capture::context_id(ctx), chip);
    if (st.disabled || !st.prepared) {
        return;
    }
    try {
        Reading now = read_all(ctx, chip, st);
        advance(st, now);
        st.before = std::move(now);
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

void end(MetalContext& ctx, ChipId chip, const host_capture::Launch& launch, host_capture::Close) {
    DeviceState* state = g_states.find(host_capture::context_id(ctx), chip);
    if (state == nullptr || !state->before) {
        return;
    }
    DeviceState& st = *state;
    const Reading before = std::move(*st.before);
    st.before.reset();
    try {
        const Reading now = read_all(ctx, chip, st);
        advance(st, now);
        write_launch(st, chip, launch, before, now);
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

}  // namespace

const host_capture::Family& family() {
    static const host_capture::Family eth = {
        "TT_METAL_PROFILE_ETH_COUNTERS",
        enabled,
        begin,
        end,
        [](int context) { g_states.release(context); },
        begin_run,
        after_firmware_start,
        end_run,
        "TT_METAL_PROFILE_ETH_COUNTERS measures slow dispatch programs one by one: with fast dispatch only the totals "
        "from device open to device close are written."};
    return eth;
}

}  // namespace tt::tt_metal::eth_counters
