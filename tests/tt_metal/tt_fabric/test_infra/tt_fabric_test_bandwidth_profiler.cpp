// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "tests/tt_metal/tt_fabric/test_infra/tt_fabric_test_bandwidth_profiler.hpp"

#include <algorithm>
#include <numeric>
#include <tuple>
#include <limits>
#include <tt-logger/tt-logger.hpp>
#include "impl/context/metal_context.hpp"
#include "tests/tt_metal/tt_fabric/test_infra/tt_fabric_test_constants.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace {

// Summary of a stream sender's lap-time histogram (LapHistogram in kernels/tt_fabric_test_kernels_utils.hpp), in
// cycles. When every lap fits in the raw lap log, percentiles are exact order statistics of the log (linear
// between neighbours); otherwise they interpolate linearly inside a histogram bin, and underflow and overflow laps
// count at the range edges.
struct LapTimeStats {
    uint32_t laps = 0;
    uint32_t min = 0;
    uint32_t max = 0;
    double mean = 0;
    double p50 = 0;
    double p90 = 0;
    double p99 = 0;
    double p999 = 0;
    uint32_t underflow = 0;
    uint32_t overflow = 0;
    uint32_t overruns = 0;  // paced laps whose work took longer than the lap period
    bool from_log = false;
    uint32_t start = 0;         // wall clock low word when lap 0 started
    std::vector<uint32_t> log;  // raw lap durations, first min(laps, LAP_LOG_CAPACITY) laps
};

LapTimeStats lap_time_stats(const std::vector<uint32_t>& words) {
    namespace ft = tt::tt_fabric::fabric_tests;
    LapTimeStats stats;
    const size_t base = ft::LAP_HIST_BASE_WORD_INDEX;
    if (words.size() < base + ft::LAP_HIST_HEADER_WORDS + ft::LAP_HIST_BINS || words[base] == 0) {
        return stats;
    }
    stats.laps = words[base];
    stats.min = words[base + 1];
    stats.max = words[base + 2];
    const uint64_t sum = static_cast<uint64_t>(words[base + 4]) << 32 | words[base + 3];
    stats.mean = static_cast<double>(sum) / stats.laps;
    stats.underflow = words[base + 5];
    stats.overflow = words[base + 6];
    stats.overruns = words[base + 7];
    if (words.size() > ft::LAP_START_WORD_INDEX) {
        stats.start = words[ft::LAP_START_WORD_INDEX];
    }
    const size_t logged = std::min<size_t>(stats.laps, ft::LAP_LOG_CAPACITY);
    if (words.size() >= ft::LAP_LOG_BASE_WORD_INDEX + logged) {
        const auto first = words.begin() + ft::LAP_LOG_BASE_WORD_INDEX;
        stats.log.assign(first, first + logged);
    }
    if (stats.log.size() == stats.laps) {
        std::vector<uint32_t> sorted = stats.log;
        std::sort(sorted.begin(), sorted.end());
        const auto exact = [&](double q) {
            const double rank = q * static_cast<double>(sorted.size() - 1);
            const size_t low = static_cast<size_t>(rank);
            const size_t high = std::min(low + 1, sorted.size() - 1);
            return sorted[low] + (rank - static_cast<double>(low)) * (static_cast<double>(sorted[high]) - sorted[low]);
        };
        stats.from_log = true;
        stats.p50 = exact(0.50);
        stats.p90 = exact(0.90);
        stats.p99 = exact(0.99);
        stats.p999 = exact(0.999);
        return stats;
    }
    const uint32_t* bins = words.data() + base + ft::LAP_HIST_HEADER_WORDS;
    const auto bin_low = [](uint32_t bin) {
        const uint32_t exponent = ft::LAP_HIST_MIN_EXP + (bin >> ft::LAP_HIST_MANTISSA_BITS);
        const uint32_t mantissa = bin & ((1u << ft::LAP_HIST_MANTISSA_BITS) - 1);
        return std::ldexp(1.0 + static_cast<double>(mantissa) / (1u << ft::LAP_HIST_MANTISSA_BITS), exponent);
    };
    const auto percentile = [&](double q) {
        const double target = q * stats.laps;
        double seen = stats.underflow;
        if (target <= seen) {
            return static_cast<double>(stats.min);
        }
        for (uint32_t bin = 0; bin < ft::LAP_HIST_BINS; bin++) {
            if (bins[bin] == 0) {
                continue;
            }
            if (target <= seen + bins[bin]) {
                const double low = bin_low(bin);
                const double high = bin + 1 < ft::LAP_HIST_BINS ? bin_low(bin + 1) : 2 * low;
                const double value = low + (high - low) * (target - seen) / bins[bin];
                return std::clamp(value, static_cast<double>(stats.min), static_cast<double>(stats.max));
            }
            seen += bins[bin];
        }
        return static_cast<double>(stats.max);
    };
    stats.p50 = percentile(0.50);
    stats.p90 = percentile(0.90);
    stats.p99 = percentile(0.99);
    stats.p999 = percentile(0.999);
    return stats;
}

}  // namespace

BandwidthProfiler::BandwidthProfiler(
    IDeviceInfoProvider& device_info, IRouteManager& route_manager, TestFixture& fixture) :
    device_info_(device_info), route_manager_(route_manager), fixture_(fixture) {}

void BandwidthProfiler::profile_results(
    const TestConfig& config,
    const std::unordered_map<MeshCoordinate, TestDevice>& test_devices,
    const SenderMemoryMap& sender_memory_map) {
    // Clear per-test state
    latest_results_.clear();
    latest_result_ = BandwidthResult{};
    latest_summary_ = BandwidthResultSummary{};
    outgoing_traffic_.clear();
    outgoing_load_.clear();
    device_direction_cycles_.clear();
    device_core_cycles_.clear();

    calculate_outgoing_traffics_through_device_boundaries(test_devices);
    read_performance_results(test_devices, sender_memory_map);
    convert_core_cycles_to_direction_cycles(test_devices);
    calculate_bandwidth(config, test_devices);
}

void BandwidthProfiler::set_telemetry_bandwidth(double min, double avg, double max) {
    telemetry_bw_min_ = min;
    telemetry_bw_avg_ = avg;
    telemetry_bw_max_ = max;
}

void BandwidthProfiler::reset() {
    latest_result_ = BandwidthResult{};
    latest_summary_ = BandwidthResultSummary{};
    latest_results_.clear();
    outgoing_traffic_.clear();
    outgoing_load_.clear();
    device_direction_cycles_.clear();
    device_core_cycles_.clear();
    telemetry_bw_min_.reset();
    telemetry_bw_avg_.reset();
    telemetry_bw_max_.reset();
}

std::map<FabricNodeId, std::map<RoutingDirection, uint32_t>>
BandwidthProfiler::calculate_outgoing_traffics_through_device_boundaries(
    const std::unordered_map<MeshCoordinate, TestDevice>& test_devices) {
    outgoing_traffic_.clear();  // Clear previous data
    outgoing_load_.clear();

    log_debug(tt::LogTest, "Calculating outgoing traffic through device boundaries");

    // Process each test device and its sender configurations
    for (const auto& [device_coord, test_device] : test_devices) {
        const auto& src_node_id = test_device.get_node_id();

        // Process regular senders only (ignore sync senders)
        for (const auto& [core_coord, sender] : test_device.get_senders()) {
            (void)core_coord;
            for (const auto& [config, _] : sender.get_configs()) {
                uint32_t link_id = config.link_id;
                if (link_id == 0) {
                    trace_traffic_path(src_node_id, config);
                }
            }
        }
    }
    return outgoing_traffic_;
}

void BandwidthProfiler::trace_traffic_path(const FabricNodeId& src_node_id, const TestTrafficSenderConfig& config) {
    // Configs addressed by node id (inter-mesh traffic) have no hops
    if (!config.hops.has_value()) {
        trace_node_id_traffic_path(src_node_id, config);
    } else if (fixture_.get_topology() == Topology::Ring) {
        // Ring topology - use ring traversal logic with boundary turning
        trace_ring_traffic_path(src_node_id, config);
    } else {
        // Regular hop-based tracing for linear/mesh topologies
        trace_line_or_mesh_traffic_path(src_node_id, config);
    }
}

void BandwidthProfiler::trace_ring_traffic_path(
    const FabricNodeId& src_node_id, const TestTrafficSenderConfig& config) {
    const auto& hops = config.hops;

    // Find the initial direction and total hops for ring traversal
    for (const auto& [initial_direction, hop_count] : *hops) {
        if (hop_count == 0) {
            continue;
        }

        // Use the appropriate ring traversal helper based on mesh type
        std::vector<std::pair<FabricNodeId, RoutingDirection>> ring_path;

        // Check if this is a wrap-around mesh
        bool is_wrap_around = fixture_.wrap_around_mesh(src_node_id);

        if (is_wrap_around) {
            // Use the existing wrap-around mesh logic
            ring_path = fixture_.trace_wrap_around_mesh_ring_path(src_node_id, initial_direction, hop_count);
        } else {
            // Use the new non wrap-around mesh logic
            ring_path = fixture_.trace_ring_path(src_node_id, initial_direction, hop_count);
        }

        // Count traffic at each device boundary
        // ring_path contains (destination_node, direction_to_reach_it)
        // We need to record traffic from the SOURCE node that sent in that direction
        FabricNodeId source_node = src_node_id;
        for (const auto& [destination_node, direction] : ring_path) {
            outgoing_traffic_[source_node][direction]++;
            auto& load = outgoing_load_[source_node][direction];
            load.bytes += static_cast<uint64_t>(config.parameters.payload_size_bytes) * config.parameters.num_packets;
            load.packets += config.parameters.num_packets;
            source_node = destination_node;  // Move to next source for the next hop
        }
    }
}

void BandwidthProfiler::trace_line_or_mesh_traffic_path(
    const FabricNodeId& src_node_id, const TestTrafficSenderConfig& config) {
    // Use the centralized trace_traffic_per_boundary which correctly handles:
    // - Unicast: dimension-order routing
    // - Multicast: trunk-and-spine pattern
    auto traffic =
        route_manager_.trace_traffic_per_boundary(src_node_id, config.hops.value(), config.parameters.chip_send_type);

    // Merge results into outgoing_traffic_
    for (const auto& [device_id, direction_map] : traffic) {
        for (const auto& [direction, count] : direction_map) {
            outgoing_traffic_[device_id][direction] += count;
            auto& load = outgoing_load_[device_id][direction];
            load.bytes +=
                static_cast<uint64_t>(config.parameters.payload_size_bytes) * config.parameters.num_packets * count;
            load.packets += static_cast<uint64_t>(config.parameters.num_packets) * count;
        }
    }
}

// A unicast addressed by node id (inter-mesh traffic: the routing tables pick the path, so the config has no hops):
// follow the control plane's forwarding direction from node to node. Where a direction has several neighbors (links
// into other meshes), the next node is the destination, else one in the destination's mesh, else one in this node's
// mesh; if none of those exists the trace stops there and only the boundaries up to it are counted.
void BandwidthProfiler::trace_node_id_traffic_path(
    const FabricNodeId& src_node_id, const TestTrafficSenderConfig& config) {
    TT_FATAL(
        config.parameters.chip_send_type == tt::tt_fabric::ChipSendType::CHIP_UNICAST &&
            config.dst_node_ids.size() == 1,
        "Bandwidth profiling of a config without hops needs a unicast to one destination (from {})",
        src_node_id);
    const FabricNodeId dst_node_id = config.dst_node_ids[0];
    constexpr uint32_t max_hops = 64;
    FabricNodeId node = src_node_id;
    for (uint32_t hop = 0; node != dst_node_id; hop++) {
        TT_FATAL(hop < max_hops, "No path from {} to {} within {} hops", src_node_id, dst_node_id, max_hops);
        const RoutingDirection direction = route_manager_.get_forwarding_direction(node, dst_node_id);
        outgoing_traffic_[node][direction]++;
        auto& load = outgoing_load_[node][direction];
        load.bytes += static_cast<uint64_t>(config.parameters.payload_size_bytes) * config.parameters.num_packets;
        load.packets += config.parameters.num_packets;

        const auto neighbors = route_manager_.get_all_neighbor_node_ids(node, direction);
        auto pick = [&](auto&& pred) { return std::find_if(neighbors.begin(), neighbors.end(), pred); };
        auto next = pick([&](const FabricNodeId& n) { return n == dst_node_id; });
        if (next == neighbors.end()) {
            next = pick([&](const FabricNodeId& n) { return n.mesh_id == dst_node_id.mesh_id; });
        }
        if (next == neighbors.end()) {
            next = pick([&](const FabricNodeId& n) { return n.mesh_id == node.mesh_id; });
        }
        if (next == neighbors.end()) {
            log_warning(
                tt::LogTest,
                "Bandwidth profiler: no next node from {} in direction {} toward {}; counted {} boundaries",
                node,
                direction,
                dst_node_id,
                hop + 1);
            return;
        }
        node = *next;
    }
}

// The direction a config's traffic leaves its source in: from its hops, or for a config addressed by node id, from the
// routing tables.
RoutingDirection BandwidthProfiler::first_hop_direction(
    const FabricNodeId& src_node_id, const TestTrafficSenderConfig& config) const {
    if (config.hops.has_value()) {
        return route_manager_.get_forwarding_direction(*config.hops);
    }
    return route_manager_.get_forwarding_direction(src_node_id, config.dst_node_ids.at(0));
}

void BandwidthProfiler::read_performance_results(
    const std::unordered_map<MeshCoordinate, TestDevice>& test_devices, const SenderMemoryMap& sender_memory_map) {
    // Clear previous data
    device_core_cycles_.clear();

    log_debug(tt::LogTest, "Reading performance results from sender cores");

    // Fixed group size for concurrent reads
    constexpr uint32_t MAX_CONCURRENT_DEVICES = 16;

    // Prepare read operation tracking
    struct DeviceReadInfo {
        MeshCoordinate device_coord;
        FabricNodeId device_node_id;
        std::vector<CoreCoord> sender_cores;
        TestFixture::ReadBufferOperation read_op;
    };

    // Collect all devices that need reading
    std::vector<DeviceReadInfo> all_devices;
    for (const auto& [device_coord, test_device] : test_devices) {
        const auto& device_node_id = test_device.get_node_id();

        // Get sender cores (excluding sync cores)
        std::vector<CoreCoord> sender_cores;
        sender_cores.reserve(test_device.get_senders().size());
        for (const auto& [core, _] : test_device.get_senders()) {
            sender_cores.push_back(core);
        }

        if (!sender_cores.empty()) {
            all_devices.push_back({device_coord, device_node_id, sender_cores, {}});
        }
    }

    // Process devices in groups
    for (size_t group_start = 0; group_start < all_devices.size(); group_start += MAX_CONCURRENT_DEVICES) {
        size_t group_end = std::min(group_start + MAX_CONCURRENT_DEVICES, all_devices.size());

        log_debug(
            tt::LogTest, "Processing device group {}-{} of {}", group_start, group_end - 1, all_devices.size() - 1);

        // First loop: Initiate non-blocking reads for group
        for (size_t i = group_start; i < group_end; ++i) {
            auto& device = all_devices[i];
            device.read_op = fixture_.initiate_read_buffer_from_cores(
                device.device_coord,
                device.sender_cores,
                sender_memory_map.get_result_buffer_address(),
                sender_memory_map.get_result_buffer_size());
        }

        // Barrier to wait for all reads in this group to complete
        fixture_.barrier_reads();

        // Second loop: Process completed results
        for (size_t i = group_start; i < group_end; ++i) {
            auto& device = all_devices[i];
            auto data = fixture_.complete_read_buffer_from_cores(device.read_op);

            // Extract cycles from each core and store in map
            for (const auto& [core, core_data] : data) {
                // Cycles are stored as 64-bit value split across two 32-bit words
                uint32_t cycles_low = core_data[TT_FABRIC_CYCLES_INDEX];
                uint32_t cycles_high = core_data[TT_FABRIC_CYCLES_INDEX + 1];
                uint64_t total_cycles = static_cast<uint64_t>(cycles_high) << 32 | cycles_low;

                device_core_cycles_[device.device_node_id][core] = total_cycles;

                // Every benchmark send loop counts the packets that wrote a header into their router slot,
                // the packets that found the router's slots full, and its own busy cycles outside those
                // waits. If the worker almost never found the slots full, the router kept up with it, so
                // the run measured the worker rather than the router.
                const auto& sender = test_devices.at(device.device_coord).get_senders().at(core);
                const uint64_t packets = static_cast<uint64_t>(core_data[TT_FABRIC_WORD_CNT_INDEX + 1]) << 32 |
                                         core_data[TT_FABRIC_WORD_CNT_INDEX];
                const uint32_t header_writes = core_data[tt::tt_fabric::fabric_tests::STREAM_HEADER_COPIES_WORD_INDEX];
                const uint32_t waits = core_data[tt::tt_fabric::fabric_tests::STREAM_SLOT_WAITS_WORD_INDEX];
                constexpr uint32_t busy_index = tt::tt_fabric::fabric_tests::STREAM_BUSY_CYCLES_WORD_INDEX;
                const uint64_t busy_cycles =
                    static_cast<uint64_t>(core_data[busy_index + 1]) << 32 | core_data[busy_index];
                const auto percent = [&](uint64_t count) {
                    return packets == 0 ? 0.0 : 100.0 * static_cast<double>(count) / static_cast<double>(packets);
                };
                const std::string counters = fmt::format(
                    "Sender on device {} core {}: {} of {} packets wrote a header into their router slot ({:.1f}%), "
                    "{} found the router's slots full ({:.1f}%), worker busy {:.1f} cycles/packet outside slot waits",
                    device.device_node_id,
                    core,
                    header_writes,
                    packets,
                    percent(header_writes),
                    waits,
                    percent(waits),
                    packets == 0 ? 0.0 : static_cast<double>(busy_cycles) / static_cast<double>(packets));
                if (sender.stream_.has_value()) {
                    log_info(tt::LogTest, "{}", counters);
                    // One grep-able line per stream sender: lap = one pass through the stream (open loop).
                    const LapTimeStats lap = lap_time_stats(core_data);
                    if (lap.laps > 0) {
                        const double mhz = device_info_.get_device_frequency_mhz(device.device_node_id);
                        const auto us = [&](double cycles) { return cycles / mhz; };
                        log_info(
                            tt::LogTest,
                            "LAPHIST device={} core={} laps={} mhz={:.0f} min_us={:.3f} p50_us={:.3f} p90_us={:.3f} "
                            "p99_us={:.3f} p999_us={:.3f} max_us={:.3f} mean_us={:.3f} underflow={} overflow={} "
                            "src={} period_us={:.3f} overruns={}",
                            device.device_node_id,
                            core,
                            lap.laps,
                            mhz,
                            us(lap.min),
                            us(lap.p50),
                            us(lap.p90),
                            us(lap.p99),
                            us(lap.p999),
                            us(lap.max),
                            us(lap.mean),
                            lap.underflow,
                            lap.overflow,
                            lap.from_log ? "log" : "hist",
                            us(sender.stream_->lap_period),
                            lap.overruns);
                        // Raw lap durations in cycles, for offline analysis (exact means, time series).
                        std::string cycles;
                        cycles.reserve(lap.log.size() * 7);
                        for (const uint32_t c : lap.log) {
                            if (!cycles.empty()) {
                                cycles += ',';
                            }
                            cycles += std::to_string(c);
                        }
                        log_info(
                            tt::LogTest,
                            "LAPLOG device={} core={} n={} cycles={} start={}",
                            device.device_node_id,
                            core,
                            lap.log.size(),
                            cycles,
                            lap.start);
                    }
                    // D1 (experiment 07): the monitored segment's per-lap stamps (wall clock low word), keyed by
                    // the flow id its receivers' DLOGR lines carry; and a gated stream's block length.
                    namespace ft = tt::tt_fabric::fabric_tests;
                    if (sender.stream_->monitor_segment.has_value()) {
                        const uint32_t segment = sender.stream_->monitor_segment.value();
                        const uint32_t laps = std::min<uint32_t>(sender.stream_->repeat, ft::DLOG_DATA_CAPACITY / 2);
                        std::string first;
                        std::string last;
                        first.reserve(laps * 11);
                        last.reserve(laps * 11);
                        for (uint32_t k = 0; k < laps; k++) {
                            const char* sep = k == 0 ? "" : ",";
                            first += sep + std::to_string(core_data[ft::DLOG_DATA_WORD_INDEX + 2 * k]);
                            last += sep + std::to_string(core_data[ft::DLOG_DATA_WORD_INDEX + 2 * k + 1]);
                        }
                        log_info(
                            tt::LogTest,
                            "DLOGS device={} core={} flow={} segment={} laps={} first={} last={}",
                            device.device_node_id,
                            core,
                            sender.get_configs().at(segment).first.flow_uid,
                            segment,
                            laps,
                            first,
                            last);
                    }
                    if (sender.stream_->gate_block > 0) {
                        log_info(
                            tt::LogTest,
                            "DGATE device={} core={} block={} laps={}",
                            device.device_node_id,
                            core,
                            sender.stream_->gate_block,
                            sender.stream_->repeat);
                    }
                } else {
                    log_debug(tt::LogTest, "{}", counters);
                }
                // Only stream senders write these counters; other send paths leave them zero.
                if (sender.stream_.has_value() && packets > 0 && waits * 100 < packets) {
                    log_warning(
                        tt::LogTest,
                        "Sender on device {} core {} was worker-bound: fewer than 1% of its packets found the "
                        "router's slots full, so this test's bandwidth measures the sending worker, not the router",
                        device.device_node_id,
                        core);
                }
            }
        }
    }
}

void BandwidthProfiler::convert_core_cycles_to_direction_cycles(
    const std::unordered_map<MeshCoordinate, TestDevice>& test_devices) {
    // Clear previous data
    device_direction_cycles_.clear();

    log_debug(tt::LogTest, "Converting core cycles to direction cycles");

    for (const auto& [device_coord, test_device] : test_devices) {
        (void)device_coord;
        const auto& device_node_id = test_device.get_node_id();

        // Process each sender core
        for (const auto& [core, sender] : test_device.get_senders()) {
            // Get cycles for this core (if available)
            if (!device_core_cycles_.contains(device_node_id) || !device_core_cycles_[device_node_id].contains(core)) {
                continue;
            }

            uint64_t core_cycles = device_core_cycles_[device_node_id][core];

            // Get unique (direction, link_id) pairs this core sends traffic to
            std::set<std::pair<RoutingDirection, uint32_t>> core_direction_links;
            for (const auto& [config, _] : sender.get_configs()) {
                RoutingDirection direction = first_hop_direction(device_node_id, config);
                uint32_t link_id = config.link_id;
                core_direction_links.insert({direction, link_id});
            }

            // Add cycles to each (direction, link_id) pair this core sends to. Several cores may share a link (e.g. a
            // VC0 and a VC2 sender on the same chip and direction): the link is busy until its last sender finishes, so
            // it gets the longest sender's cycles (bytes and packets are summed over every flow on the link below), and
            // each sharing core's own cycles and packets are logged so per-sender rates can be computed.
            uint64_t core_packets = 0;
            uint32_t core_vc = 0;
            for (const auto& [config, _] : sender.get_configs()) {
                core_packets += config.parameters.num_packets;
                core_vc = config.vc_id;
            }
            for (const auto& [direction, link_id] : core_direction_links) {
                auto& link_cycles = device_direction_cycles_[device_node_id][direction];
                if (link_cycles.contains(link_id)) {
                    log_info(
                        tt::LogTest,
                        "Shared link: device {} direction {} link {}: another sender core {} (VC{}) with {} packets "
                        "in {} cycles (link cycles so far {})",
                        device_node_id.chip_id,
                        direction,
                        link_id,
                        core.str(),
                        core_vc,
                        core_packets,
                        core_cycles,
                        link_cycles[link_id]);
                    link_cycles[link_id] = std::max(link_cycles[link_id], core_cycles);
                } else {
                    log_info(
                        tt::LogTest,
                        "Sender core {} (VC{}) on device {} direction {} link {}: {} packets in {} cycles",
                        core.str(),
                        core_vc,
                        device_node_id.chip_id,
                        direction,
                        link_id,
                        core_packets,
                        core_cycles);
                    link_cycles[link_id] = core_cycles;
                }
            }
        }
    }
}

void BandwidthProfiler::calculate_bandwidth(
    const TestConfig& config, const std::unordered_map<MeshCoordinate, TestDevice>& test_devices) {
    log_debug(tt::LogTest, "Calculating bandwidth (GB/s) by direction:");

    // Clear previous bandwidth results
    latest_results_.clear();

    uint64_t max_cycles = 0;
    // Calculate total bytes and packets sent in this direction from this device
    uint64_t total_bytes = 0;
    uint64_t total_packets = 0;
    uint32_t total_traffic_count = 0;
    // The summary reports the busiest link: most bytes, then most packets, then most cycles.
    uint64_t busiest_bytes = 0;
    uint64_t busiest_packets = 0;
    uint64_t busiest_cycles = 0;
    uint32_t packet_size = 0;
    uint32_t num_packets = 0;
    uint32_t device_freq = std::numeric_limits<uint32_t>::max();
    std::set<uint32_t> num_devices_set;

    // Pre-compute topology information (moved outside inner loop)
    const auto mesh_shape = fixture_.get_mesh_shape();
    const auto topology = fixture_.get_topology();
    // Pre-compute sender config lookup cache to avoid O(n³) search in inner loop
    std::unordered_map<std::string, std::tuple<uint32_t, uint32_t, uint32_t>> config_cache;
    for (const auto& [device_coord, test_device] : test_devices) {
        (void)device_coord;
        const auto& device_id = test_device.get_node_id();
        for (const auto& [core, sender] : test_device.get_senders()) {
            (void)core;
            for (const auto& [sender_config, _] : sender.get_configs()) {
                RoutingDirection config_direction = first_hop_direction(device_id, sender_config);
                uint32_t config_link_id = sender_config.link_id;

                // Create cache key: device_id + direction + link_id
                std::string cache_key = std::to_string(device_id.chip_id) + "_" +
                                        std::to_string(static_cast<int>(config_direction)) + "_" +
                                        std::to_string(config_link_id);

                config_cache[cache_key] = std::make_tuple(
                    sender_config.parameters.payload_size_bytes,
                    sender_config.parameters.num_packets,
                    sender_config.parameters.payload_size_bytes  // packet_size
                );
            }
        }
    }

    for (const auto& [device_id, direction_map] : device_direction_cycles_) {
        for (const auto& [direction, link_map] : direction_map) {
            // Calculate num_devices once per direction (moved outside link loop)
            uint32_t num_devices = 0;
            if (topology == Topology::Linear) {
                if (direction == RoutingDirection::N or direction == RoutingDirection::S) {
                    num_devices = mesh_shape[0];
                } else {
                    num_devices = mesh_shape[1];
                }
            } else if (topology == Topology::Ring) {
                num_devices = 2 * (mesh_shape[0] - 1 + mesh_shape[1] - 1);
            } else if (topology == Topology::Mesh || topology == Topology::Torus) {
                num_devices = mesh_shape[0] * mesh_shape[1];
            }

            for (const auto& [link_id, cycles] : link_map) {
                if (cycles == 0) {
                    continue;  // Skip to avoid division by zero
                }

                // Get traffic count for this device and direction
                if (outgoing_traffic_.contains(device_id) && outgoing_traffic_[device_id].contains(direction)) {
                    total_traffic_count = outgoing_traffic_[device_id][direction];
                }

                // calculate the max for summary info
                max_cycles = std::max(max_cycles, cycles);

                // Use cache lookup instead of triply nested loop (O(1) vs O(n³))
                std::string cache_key = std::to_string(device_id.chip_id) + "_" +
                                        std::to_string(static_cast<int>(direction)) + "_" + std::to_string(link_id);

                TT_FATAL(
                    config_cache.contains(cache_key),
                    "Config not found in cache for device {} direction {} link {}",
                    device_id.chip_id,
                    static_cast<int>(direction),
                    link_id);
                auto [payload_size_bytes, num_packets_val, packet_size_val] = config_cache.at(cache_key);
                num_packets = num_packets_val;
                packet_size = packet_size_val;
                total_bytes = static_cast<uint64_t>(payload_size_bytes) * num_packets * total_traffic_count;
                total_packets = static_cast<uint64_t>(num_packets) * total_traffic_count;

                // Total over every flow that crosses this boundary. For a link whose flows all share
                // one size and count this equals the product above; for mixed flows it is the true sum.
                // num_packets is then the mean per flow and packet_size the mean payload per packet.
                if (outgoing_load_.contains(device_id) && outgoing_load_[device_id].contains(direction)) {
                    const auto& load = outgoing_load_[device_id][direction];
                    total_bytes = load.bytes;
                    total_packets = load.packets;
                    if (total_traffic_count > 0) {
                        num_packets = static_cast<uint32_t>(total_packets / total_traffic_count);
                    }
                    if (total_packets > 0) {
                        packet_size = static_cast<uint32_t>((total_bytes + total_packets / 2) / total_packets);
                    }
                }

                if (std::tie(total_bytes, total_packets, cycles) >
                    std::tie(busiest_bytes, busiest_packets, busiest_cycles)) {
                    busiest_bytes = total_bytes;
                    busiest_packets = total_packets;
                    busiest_cycles = cycles;
                }

                // Calculate bandwidth in Bytes/cycle and convert to GB/s
                const auto device_frequency_mhz = device_info_.get_device_frequency_mhz(device_id);
                uint32_t device_frequency_hz = device_frequency_mhz * 1e6;
                // use min frequency (in real scenario we will have the same freq)
                device_freq = std::min(device_freq, device_frequency_hz);
                const auto duration_seconds = static_cast<double>(cycles) / static_cast<double>(device_frequency_hz);

                double bandwidth_bytes_per_cycle = static_cast<double>(total_bytes) / static_cast<double>(cycles);
                double bandwidth_GB_s = (bandwidth_bytes_per_cycle * device_frequency_mhz) / 1e3;
                double packets_per_second = static_cast<double>(total_packets) / duration_seconds;

                // save all possible num devices
                num_devices_set.insert(num_devices);

                auto bw_result = BandwidthResult{
                    .num_devices = num_devices,
                    .device_id = device_id.chip_id,
                    .direction = direction,
                    .total_traffic_count = total_traffic_count,
                    .num_packets = num_packets,
                    .packet_size = packet_size,
                    .cycles = cycles,
                    .bandwidth_GB_s = bandwidth_GB_s,
                    .packets_per_second = packets_per_second};

                if (telemetry_bw_min_.has_value()) {
                    bw_result.telemetry_bw_GB_s_min = telemetry_bw_min_;
                    bw_result.telemetry_bw_GB_s_avg = telemetry_bw_avg_;
                    bw_result.telemetry_bw_GB_s_max = telemetry_bw_max_;
                }

                // Store result for CSV generation (using GB/s)
                latest_results_.emplace_back(bw_result);
            }
        }
    }

    // Pick last result as latest_result_ for compatibility with previous behavior
    if (!latest_results_.empty()) {
        latest_result_ = latest_results_.back();
    }

    // Calculate and store a summary of this test: the busiest link's load over the slowest sender's
    // time. For tests whose flows all share one size and count, the busiest link is the one crossed
    // by the most flows.
    double bandwidth_bytes_per_cycle = static_cast<double>(busiest_bytes) / static_cast<double>(max_cycles);
    double bandwidth_GB_s = (bandwidth_bytes_per_cycle * device_freq) / 1e9;

    // Calculate packets per second
    double duration_seconds = static_cast<double>(max_cycles) / static_cast<double>(device_freq);
    double packets_per_second = static_cast<double>(busiest_packets) / duration_seconds;

    // Build summary entry
    const TrafficSummaryLabel label = fetch_traffic_summary_label(config);

    // Create a new entry that represents all iterations of the same test (per call we handle single iteration)
    // Get max_packet_size from FabricContext (already accounts for user override and topology)
    uint32_t max_pkt_size = tt::tt_metal::MetalContext::instance()
                                .get_control_plane()
                                .get_fabric_context()
                                .get_fabric_max_payload_size_bytes();

    latest_summary_ = BandwidthResultSummary{
        .test_name = config.name,
        .num_iterations = 1,
        .ftype = label.ftype,
        .ntype = label.ntype,
        .topology = std::string(enchantum::to_string(config.fabric_setup.topology)),
        .num_links = config.fabric_setup.num_links,
        .num_packets = label.num_packets,
        .num_devices = std::vector<uint32_t>(num_devices_set.begin(), num_devices_set.end()),
        .packet_size = label.packet_size,
        .cycles_vector = {static_cast<double>(max_cycles)},
        .bandwidth_vector_GB_s = {bandwidth_GB_s},
        .packets_per_second_vector = {packets_per_second},
        .max_packet_size = max_pkt_size,
    };
}
