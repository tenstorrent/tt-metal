// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "tt_fabric_test_config.hpp"
#include "tt_fabric_test_constants.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <set>
#include <variant>
#include "tt_fabric_test_common_types.hpp"
#include "tt-metalium/vocabulary/core_coord.hpp"

namespace tt::tt_fabric::fabric_tests {

// Helper function to get supported pattern names from the mapper
std::vector<std::string> get_supported_high_level_patterns() {
    std::vector<std::string> patterns;
    patterns.reserve(detail::high_level_traffic_pattern_mapper.to_enum.size());
    for (const auto& [pattern_name, _] : detail::high_level_traffic_pattern_mapper.to_enum) {
        patterns.push_back(pattern_name);
    }
    return patterns;
}

bool is_core_sweep_config(std::optional<CoreConfig> core) {
    // Previously validated a string option is 'all'. If the variant is a string, it's core sweep
    return (core.has_value() && std::holds_alternative<std::string>(core.value()));
}

ParsedYamlConfig YamlConfigParser::parse_file(const std::string& yaml_config_path) {
    std::ifstream yaml_config(yaml_config_path);
    TT_FATAL(not yaml_config.fail(), "Failed to open file: {}", yaml_config_path);

    YAML::Node yaml = YAML::LoadFile(yaml_config_path);

    ParsedYamlConfig result;

    if (yaml["physical_mesh"]) {
        result.physical_mesh_config = parse_physical_mesh_config(yaml["physical_mesh"]);
    }

    if (yaml["allocation_policies"]) {
        result.allocation_policies = parse_allocator_policies(yaml["allocation_policies"]);
    }

    const auto& tests_yaml = yaml["Tests"];
    TT_FATAL(tests_yaml.IsSequence(), "Expected 'Tests' to be a sequence at the root of the YAML file.");
    result.test_configs.reserve(tests_yaml.size());
    for (const auto& test_yaml : tests_yaml) {
        TT_FATAL(test_yaml.IsMap(), "Expected each test in Tests to be a map");

        result.test_configs.emplace_back(parse_test_config(test_yaml));
    }
    return result;
}

DeviceIdentifier YamlConfigParser::parse_device_identifier(const YAML::Node& node) {
    if (node.IsScalar()) {
        ChipId chip_id = parse_scalar<ChipId>(node);
        return chip_id;
    }
    if (node.IsSequence() && node.size() == 2) {
        MeshId mesh_id = parse_mesh_id(node[0]);
        if (node[1].IsScalar()) {
            // Format: [mesh_id, chip_id]
            ChipId chip_id = parse_scalar<ChipId>(node[1]);
            return std::make_pair(mesh_id, chip_id);
        }
        if (node[1].IsSequence()) {
            // Format: [mesh_id, [row, col]]
            MeshCoordinate mesh_coord = parse_mesh_coord(node[1]);
            return std::make_pair(mesh_id, mesh_coord);
        }
    }
    TT_THROW(
        "Unsupported device identifier format. Expected scalar chip_id, sequence [mesh_id, chip_id], or sequence "
        "[mesh_id, [row, col]].");
}

ParsedDestinationConfig YamlConfigParser::parse_destination_config(const YAML::Node& dest_yaml) {
    ParsedDestinationConfig config;
    if (dest_yaml["device"]) {
        config.device = parse_device_identifier(dest_yaml["device"]);
    }
    if (dest_yaml["core"]) {
        config.core = parse_core_coord(dest_yaml["core"]);
    }
    if (dest_yaml["hops"]) {
        if (dest_yaml["hops"].IsScalar()) {
            TT_FATAL(
                parse_scalar<std::string>(dest_yaml["hops"]) == "full_mcast",
                "Scalar 'hops' only supports the value 'full_mcast'.");
            config.full_mcast_hops = true;
        } else {
            TT_FATAL(dest_yaml["hops"].IsMap(), "Expected 'hops' to be a map or the scalar 'full_mcast'.");
            std::unordered_map<RoutingDirection, uint32_t> hops_map;
            for (const auto& it : dest_yaml["hops"]) {
                std::string dir_str = parse_scalar<std::string>(it.first);
                RoutingDirection dir = detail::routing_direction_mapper.from_string(dir_str, "RoutingDirection");
                uint32_t num_hops =
                    (parse_scalar<std::string>(it.second) == "max") ? kHopsMax : parse_scalar<uint32_t>(it.second);
                hops_map[dir] = num_hops;
            }
            config.hops = hops_map;
        }
    }
    if (dest_yaml["target_address"]) {
        config.target_address = parse_scalar<uint32_t>(dest_yaml["target_address"]);
    }
    if (dest_yaml["atomic_inc_address"]) {
        config.atomic_inc_address = parse_scalar<uint32_t>(dest_yaml["atomic_inc_address"]);
    }
    if (dest_yaml["domain"]) {
        config.domain = parse_scalar<uint32_t>(dest_yaml["domain"]);
    }
    if (dest_yaml["exit_plane"]) {
        config.exit_plane = parse_scalar<uint32_t>(dest_yaml["exit_plane"]);
    }
    if (dest_yaml["exit_chip"]) {
        config.exit_chip = parse_scalar<uint32_t>(dest_yaml["exit_chip"]);
    }
    return config;
}

ParsedTrafficPatternConfig YamlConfigParser::parse_traffic_pattern_config(const YAML::Node& pattern_yaml) {
    TT_FATAL(pattern_yaml.IsMap(), "Expected pattern to be a map");

    ParsedTrafficPatternConfig config;
    if (pattern_yaml["ftype"]) {
        config.ftype =
            detail::chip_send_type_mapper.from_string(parse_scalar<std::string>(pattern_yaml["ftype"]), "ftype");
    }
    if (pattern_yaml["ntype"]) {
        config.ntype = parse_noc_send_type_spec(pattern_yaml["ntype"]);
    }
    if (pattern_yaml["size"]) {
        config.size = parse_scalar<uint32_t>(pattern_yaml["size"]);
    }
    if (pattern_yaml["num_packets"]) {
        config.num_packets = parse_scalar<uint32_t>(pattern_yaml["num_packets"]);
    }
    if (pattern_yaml["destination"]) {
        config.destination = parse_destination_config(pattern_yaml["destination"]);
    }
    if (pattern_yaml["atomic_inc_val"]) {
        config.atomic_inc_val = parse_scalar<uint32_t>(pattern_yaml["atomic_inc_val"]);
    }
    if (pattern_yaml["flush"]) {
        config.flush = parse_scalar<bool>(pattern_yaml["flush"]);
    }
    if (pattern_yaml["mcast_start_hops"]) {
        config.mcast_start_hops = parse_scalar<uint32_t>(pattern_yaml["mcast_start_hops"]);
    }
    if (pattern_yaml["vc_id"]) {
        config.vc_id = parse_scalar<uint8_t>(pattern_yaml["vc_id"]);
        TT_FATAL(
            config.vc_id.value() == 0 || config.vc_id.value() == 2,
            "vc_id must be 0 or 2, got {}",
            config.vc_id.value());
    }
    if (pattern_yaml["source"]) {
        config.source =
            detail::traffic_source_mapper.from_string(parse_scalar<std::string>(pattern_yaml["source"]), "source");
    }
    if (pattern_yaml["stream"]) {
        config.stream = parse_stream(pattern_yaml["stream"]);
    }
    if (pattern_yaml["repeat"]) {
        config.repeat = parse_scalar<uint32_t>(pattern_yaml["repeat"]);
        TT_FATAL(config.repeat.value() > 0, "'repeat' must be at least 1");
    }
    if (pattern_yaml["lap_period"]) {
        config.lap_period = parse_scalar<uint32_t>(pattern_yaml["lap_period"]);
        TT_FATAL(config.lap_period.value() > 0, "'lap_period' must be at least 1 cycle");
    }
    if (pattern_yaml["start_delay"]) {
        config.start_delay = parse_scalar<uint32_t>(pattern_yaml["start_delay"]);
    }
    if (pattern_yaml["gate_block"]) {
        config.gate_block = parse_scalar<uint32_t>(pattern_yaml["gate_block"]);
        TT_FATAL(config.gate_block.value() > 0, "'gate_block' must be at least 1 lap");
    }
    // Experiment 09: a scheduled host RDMA flow. Its request count follows from the schedule.
    if (pattern_yaml["schedule"]) {
        const YAML::Node& node = pattern_yaml["schedule"];
        TT_FATAL(
            node.IsMap(),
            "'schedule' is a map of poster, laps, lap_period, burst, burst_period, gate_block, beacon, stamp_every");
        HostRdmaSchedule schedule;
        for (const auto& field : node) {
            const auto key = field.first.as<std::string>();
            if (key == "poster") {
                const auto poster = parse_scalar<std::string>(field.second);
                TT_FATAL(poster == "host" || poster == "tensix", "'schedule.poster' is host or tensix, got {}", poster);
                schedule.poster = poster == "host" ? RdmaPoster::Host : RdmaPoster::Tensix;
            } else if (key == "laps") {
                schedule.laps = parse_scalar<uint32_t>(field.second);
            } else if (key == "lap_period") {
                schedule.lap_period = parse_scalar<uint32_t>(field.second);
            } else if (key == "burst") {
                schedule.burst = parse_scalar<uint32_t>(field.second);
            } else if (key == "burst_period") {
                schedule.burst_period = parse_scalar<uint32_t>(field.second);
            } else if (key == "gate_block") {
                schedule.gate_block = parse_scalar<uint32_t>(field.second);
            } else if (key == "phases") {
                schedule.phases = parse_scalar<uint32_t>(field.second);
            } else if (key == "beacon") {
                schedule.beacon = field.second.as<bool>();
            } else if (key == "stamp_every") {
                schedule.stamp_every = parse_scalar<uint32_t>(field.second);
            } else if (key == "service_core") {
                const auto xy = field.second.as<std::vector<uint32_t>>();
                TT_FATAL(xy.size() == 2, "'schedule.service_core' is a Tensix logical core [x, y]");
                schedule.service_core = std::make_pair(xy[0], xy[1]);
            } else {
                TT_THROW("Unsupported 'schedule' field '{}'", key);
            }
        }
        TT_FATAL(
            schedule.laps > 0 && schedule.lap_period > 0 && schedule.burst > 0 && schedule.burst_period > 0,
            "'schedule' needs laps, lap_period, burst and burst_period of at least 1");
        TT_FATAL(schedule.bursts() > 0, "'schedule' posts no burst in its {} laps", schedule.laps);
        TT_FATAL(
            schedule.stamp_every >= 1 && schedule.bursts() % schedule.stamp_every == 0,
            "'schedule.stamp_every' {} must divide the flow's {} bursts",
            schedule.stamp_every,
            schedule.bursts());
        TT_FATAL(
            schedule.beacon || schedule.gate_block == 0,
            "'schedule.beacon: false' with a gate: the gate's blocks follow the model's laps (exp 09), set beacon");
        TT_FATAL(
            schedule.phases >= 1 && schedule.phases <= schedule.lap_period,
            "'schedule.phases' is between 1 and lap_period, got {}",
            schedule.phases);
        TT_FATAL(
            schedule.phases == 1 || schedule.poster == RdmaPoster::Tensix,
            "'schedule.phases' > 1 needs the Tensix poster (the host cannot place sub-lap offsets)");
        TT_FATAL(
            static_cast<uint64_t>(schedule.laps) * schedule.lap_period < (1ull << 31),
            "'schedule' runs {} x {} cycles: the poster's 32-bit lap grid needs under 2^31",
            schedule.laps,
            schedule.lap_period);
        config.rdma_schedule = schedule;
        config.num_packets = schedule.bursts() * schedule.burst;
    }

    return config;
}

std::vector<ParsedStreamSegment> YamlConfigParser::parse_stream(const YAML::Node& stream_yaml) {
    TT_FATAL(stream_yaml.IsSequence(), "Expected 'stream' to be a sequence of segments");
    TT_FATAL(stream_yaml.size() > 0, "'stream' needs at least one segment");
    TT_FATAL(
        stream_yaml.size() <= kMaxStreamSegments,
        "'stream' has {} segments; at most {} are supported",
        stream_yaml.size(),
        kMaxStreamSegments);

    std::vector<ParsedStreamSegment> segments;
    segments.reserve(stream_yaml.size());
    for (const auto& segment_yaml : stream_yaml) {
        ParsedStreamSegment segment;
        if (segment_yaml.IsScalar()) {
            // A bare string is shorthand for {ntype: <string>}
            segment.ntype = parse_noc_send_type_spec(segment_yaml);
            segments.push_back(segment);
            continue;
        }

        TT_FATAL(segment_yaml.IsMap(), "Expected each stream segment to be an ntype string or a map");
        if (segment_yaml["idle"]) {
            // An idle segment: the worker waits this many cycles and sends nothing.
            TT_FATAL(
                segment_yaml.size() == 1,
                "An idle stream segment ({{idle: <cycles>}}) sets no other field; packet fields go on their own "
                "segments");
            segment.idle = parse_scalar<uint32_t>(segment_yaml["idle"]);
            segments.push_back(segment);
            continue;
        }
        for (const auto& field : segment_yaml) {
            const auto key = parse_scalar<std::string>(field.first);
            if (key == "ntype") {
                segment.ntype = parse_noc_send_type_spec(field.second);  // a name, or a map with its options
            } else if (key == "size") {
                segment.size = parse_scalar<uint32_t>(field.second);
            } else if (key == "atomic_inc_val") {
                segment.atomic_inc_val = parse_scalar<uint32_t>(field.second);
            } else if (key == "flush") {
                segment.flush = parse_scalar<bool>(field.second);
            } else if (key == "count") {
                segment.count = parse_scalar<uint32_t>(field.second);
                TT_FATAL(segment.count > 0, "A stream segment's 'count' must be at least 1");
            } else if (key == "ftype") {
                segment.ftype =
                    detail::chip_send_type_mapper.from_string(parse_scalar<std::string>(field.second), "ftype");
            } else if (key == "destination") {
                segment.destination = parse_destination_config(field.second);
            } else if (key == "monitor") {
                segment.monitor = parse_scalar<bool>(field.second);
            } else if (key == "monitor_inject") {
                segment.monitor_inject = parse_scalar<uint32_t>(field.second);
            } else if (key == "monitor_block") {
                segment.monitor_block = parse_scalar<uint32_t>(field.second);
                TT_FATAL(
                    segment.monitor_block.value() > 0, "A stream segment's 'monitor_block' must be at least 1 lap");
            } else {
                TT_THROW(
                    "Unsupported stream segment field '{}'. A segment sets ntype, size, atomic_inc_val, flush, "
                    "count, ftype and destination (all its packets must leave through the stream's one router), and "
                    "monitor, monitor_inject, monitor_block; mcast_start_hops, lap_period, gate_block and the packet "
                    "count (repeat) apply to the whole stream",
                    key);
            }
        }
        segments.push_back(segment);
    }
    return segments;
}

ParsedSenderConfig YamlConfigParser::parse_sender_config(
    const YAML::Node& sender_yaml, const ParsedTrafficPatternConfig& defaults) {
    TT_FATAL(sender_yaml.IsMap(), "Expected sender to be a map");
    TT_FATAL(sender_yaml["device"] && sender_yaml["patterns"], "Sender config missing required keys");

    ParsedSenderConfig config;
    config.device = parse_device_identifier(sender_yaml["device"]);
    if (sender_yaml["core"]) {
        config.core = parse_core_coord(sender_yaml["core"]);
    }
    if (sender_yaml["noc_id"]) {
        config.noc_id = static_cast<tt::tt_metal::NOC>(parse_scalar<uint8_t>(sender_yaml["noc_id"]));
        TT_FATAL(
            config.noc_id == 0 || config.noc_id == 1,
            "Expected NOC ID 0 or 1, got: {}",
            static_cast<uint8_t>(config.noc_id.value()));
    }
    if (sender_yaml["link_id"]) {
        config.link_id = parse_scalar<uint32_t>(sender_yaml["link_id"]);
    }
    if (sender_yaml["vc_id"]) {
        config.vc_id = parse_scalar<uint8_t>(sender_yaml["vc_id"]);
        TT_FATAL(
            config.vc_id.value() == 0 || config.vc_id.value() == 2,
            "vc_id must be 0 or 2, got {}",
            config.vc_id.value());
    }
    if (sender_yaml["domain"]) {
        config.domain = parse_scalar<uint32_t>(sender_yaml["domain"]);
    }
    if (sender_yaml["source"]) {
        config.source =
            detail::traffic_source_mapper.from_string(parse_scalar<std::string>(sender_yaml["source"]), "source");
    }

    const auto& patterns_yaml = sender_yaml["patterns"];
    TT_FATAL(patterns_yaml.IsSequence(), "Expected patterns to be a sequence");
    config.patterns.reserve(patterns_yaml.size());
    for (const auto& pattern_node : patterns_yaml) {
        ParsedTrafficPatternConfig specific_pattern = parse_traffic_pattern_config(pattern_node);
        config.patterns.push_back(merge_patterns(defaults, specific_pattern));
    }
    return config;
}
static void validate_latency_test_config(const ParsedTestConfig& test_config) {
    // Special case for sequential high level patterns, which are allowed
    if (test_config.patterns.has_value()) {
        auto iterator = std::find_if_not(
            test_config.patterns.value().begin(), test_config.patterns.value().end(), [](const auto& config) {
                return config.is_sequential;
            });
        TT_FATAL(
            // If no config which is NOT sequential was found (all configs were sequential), we can proceed
            // Otherwise, print the first non-sequential high-level pattern returned from std::find_if_not
            iterator == test_config.patterns.value().end(),
            "Test '{}': latency_test_mode does not support non-sequential high-level pattern: {}",
            test_config.name,
            iterator->type);
    } else {
        TT_FATAL(
            test_config.senders.size() == 1,
            "Test '{}': latency_test_mode requires exactly one sender, got {}",
            test_config.name,
            test_config.senders.size());
        TT_FATAL(
            test_config.senders[0].patterns.size() == 1,
            "Test '{}': latency_test_mode requires exactly one pattern per sender, got {}",
            test_config.name,
            test_config.senders[0].patterns.size());
        TT_FATAL(
            test_config.senders[0].patterns[0].ftype == ChipSendType::CHIP_UNICAST,
            "Test '{}': latency_test_mode only supports unicast",
            test_config.name);
    }
}

static void validate_core_sweep_config(const ParsedTestConfig& test_config) {
    bool has_sender_sweep =
        std::any_of(test_config.senders.begin(), test_config.senders.end(), [](const ParsedSenderConfig& cfg) {
            return is_core_sweep_config(cfg.core);
        });

    // If any destinations are sweeping, make sure its the only one
    bool has_dest_sweep = false;
    for (const auto& sender : test_config.senders) {
        if (std::any_of(
                sender.patterns.begin(), sender.patterns.end(), [](const ParsedTrafficPatternConfig& traffic_pattern) {
                    return (
                        traffic_pattern.destination.has_value() &&
                        is_core_sweep_config(traffic_pattern.destination.value().core));
                })) {
            has_dest_sweep = true;
            break;
        }
    }

    if (has_sender_sweep || has_dest_sweep) {
        TT_FATAL(
            test_config.senders.size() == 1,
            "Test '{}': core sweep option requires exactly one sender, got {}",
            test_config.name,
            test_config.senders.size());

        TT_FATAL(
            test_config.senders[0].patterns.size() == 1,
            "Test '{}': core sweep option requires exactly one pattern per sender, got {}",
            test_config.name,
            test_config.senders[0].patterns.size());
    }
}

ParsedTestConfig YamlConfigParser::parse_test_config(const YAML::Node& test_yaml) {
    ParsedTestConfig test_config;

    test_config.name = parse_scalar<std::string>(test_yaml["name"]);
    log_info(tt::LogTest, "Parsing test: {}", test_config.name);

    TT_FATAL(test_yaml["fabric_setup"], "No fabric setup specified for test: {}", test_config.name);
    test_config.fabric_setup = parse_fabric_setup(test_yaml["fabric_setup"]);

    if (test_yaml["top_level_iterations"]) {
        test_config.num_top_level_iterations = parse_scalar<uint32_t>(test_yaml["top_level_iterations"]);
        if (test_config.num_top_level_iterations == 0) {
            TT_THROW("top_level_iterations must be greater than 0");
        }
    }

    if (test_yaml["parametrization_params"]) {
        test_config.parametrization_params = parse_parametrization_params(test_yaml["parametrization_params"]);
    }

    if (test_yaml["on_missing_param_policy"]) {
        test_config.on_missing_param_policy = parse_scalar<std::string>(test_yaml["on_missing_param_policy"]);
    }

    if (test_yaml["defaults"]) {
        test_config.defaults = parse_traffic_pattern_config(test_yaml["defaults"]);
    }

    if (test_yaml["patterns"]) {
        const auto& patterns_yaml = test_yaml["patterns"];
        TT_FATAL(patterns_yaml.IsSequence(), "Expected 'patterns' to be a sequence.");
        std::vector<HighLevelPatternConfig> high_level_patterns;
        high_level_patterns.reserve(patterns_yaml.size());
        for (const auto& pattern_node : patterns_yaml) {
            high_level_patterns.push_back(parse_high_level_pattern_config(pattern_node));
        }
        test_config.patterns = high_level_patterns;
    }

    if (test_yaml["skip"]) {
        const auto& skip_yaml = test_yaml["skip"];
        TT_FATAL(skip_yaml.IsSequence(), "Expected 'skip' to be a sequence of platform strings.");
        std::vector<std::string> skips;
        for (const auto& s : skip_yaml) {
            skips.push_back(parse_scalar<std::string>(s));
        }
        test_config.skip = std::move(skips);
    }

    if (test_yaml["senders"]) {
        const auto& senders_yaml = test_yaml["senders"];
        TT_FATAL(senders_yaml.IsSequence(), "Expected senders to be a sequence");
        test_config.senders.reserve(senders_yaml.size());
        for (const auto& sender_node : senders_yaml) {
            test_config.senders.push_back(
                parse_sender_config(sender_node, test_config.defaults.value_or(ParsedTrafficPatternConfig{})));
        }
    }

    validate_core_sweep_config(test_config);

    if (test_yaml["bw_calc_func"]) {
        test_config.bw_calc_func = parse_scalar<std::string>(test_yaml["bw_calc_func"]);
    }

    // Parse performance test mode (replaces benchmark_mode and latency_test_mode)
    if (test_yaml["benchmark_mode"]) {
        bool benchmark_mode = parse_scalar<bool>(test_yaml["benchmark_mode"]);
        if (benchmark_mode) {
            test_config.performance_test_mode = PerformanceTestMode::BANDWIDTH;
        }
    }

    if (test_yaml["latency_test_mode"]) {
        bool latency_test_mode = parse_scalar<bool>(test_yaml["latency_test_mode"]);
        if (latency_test_mode) {
            TT_FATAL(
                test_config.performance_test_mode == PerformanceTestMode::NONE,
                "Test '{}': benchmark_mode and latency_test_mode are mutually exclusive",
                test_config.name);
            test_config.performance_test_mode = PerformanceTestMode::LATENCY;
        }
    }

    // Validate latency test mode requirements
    if (test_config.performance_test_mode == PerformanceTestMode::LATENCY) {
        validate_latency_test_config(test_config);
    }

    if (test_yaml["sync"]) {
        test_config.global_sync = parse_scalar<bool>(test_yaml["sync"]);
    }

    if (test_yaml["enable_flow_control"]) {
        test_config.enable_flow_control = parse_scalar<bool>(test_yaml["enable_flow_control"]);
    }

    if (test_yaml["skip_packet_validation"]) {
        test_config.skip_packet_validation = parse_scalar<bool>(test_yaml["skip_packet_validation"]);
    }

    return test_config;
}

AllocatorPolicies YamlConfigParser::parse_allocator_policies(const YAML::Node& policies_yaml) {
    TT_FATAL(policies_yaml.IsMap(), "Expected 'allocation_policies' to be a map.");

    std::optional<CoreAllocationConfig> sender_config;
    if (policies_yaml["sender"]) {
        sender_config = parse_core_allocation_config(
            policies_yaml["sender"], CoreAllocationConfig::get_default_sender_allocation_config());
    }

    std::optional<CoreAllocationConfig> receiver_config;
    if (policies_yaml["receiver"]) {
        receiver_config = parse_core_allocation_config(
            policies_yaml["receiver"], CoreAllocationConfig::get_default_receiver_allocation_config());
    }

    std::optional<uint32_t> default_payload_chunk_size;
    if (policies_yaml["default_payload_chunk_size"]) {
        default_payload_chunk_size = parse_scalar<uint32_t>(policies_yaml["default_payload_chunk_size"]);
    }

    return AllocatorPolicies(sender_config, receiver_config, default_payload_chunk_size);
}

CoreAllocationConfig YamlConfigParser::parse_core_allocation_config(
    const YAML::Node& config_yaml, CoreAllocationConfig base_config) {
    CoreAllocationConfig config = base_config;
    if (config_yaml["policy"]) {
        config.policy = detail::core_allocation_policy_mapper.from_string(
            parse_scalar<std::string>(config_yaml["policy"]), "CoreAllocationPolicy");
    }
    if (config_yaml["max_configs_per_core"]) {
        config.max_configs_per_core = parse_scalar<uint32_t>(config_yaml["max_configs_per_core"]);
    }
    if (config_yaml["initial_pool_size"]) {
        config.initial_pool_size = parse_scalar<uint32_t>(config_yaml["initial_pool_size"]);
    }
    if (config_yaml["pool_refill_size"]) {
        config.pool_refill_size = parse_scalar<uint32_t>(config_yaml["pool_refill_size"]);
    }
    return config;
}

TestFabricSetup YamlConfigParser::parse_fabric_setup(const YAML::Node& fabric_setup_yaml) {
    TT_FATAL(fabric_setup_yaml.IsMap() || fabric_setup_yaml.IsNull(), "Expected fabric setup to be a map");
    TestFabricSetup fabric_setup;

    // No topology -> hand FabricConfig::MGD_DEFAULT to SetFabricConfig and let the control plane resolve this rank's
    // config from its mesh's dim_types. apply_mgd_default_fabric_setup then fills in topology/torus_config per rank
    // (from the resolved config) for the test's own traffic logic.
    if (!fabric_setup_yaml["topology"]) {
        fabric_setup.fabric_config_from_mgd = true;
    } else {
        auto topology_str = parse_scalar<std::string>(fabric_setup_yaml["topology"]);
        fabric_setup.topology = detail::topology_mapper.from_string(topology_str, "Topology");
    }

    if (fabric_setup_yaml["fabric_tensix_config"]) {
        auto fabric_type_str = parse_scalar<std::string>(fabric_setup_yaml["fabric_tensix_config"]);
        fabric_setup.fabric_tensix_config =
            detail::fabric_tensix_type_mapper.from_string(fabric_type_str, "FabricTensixConfig");
    } else {
        log_info(tt::LogTest, "No fabric tensix config specified, defaulting to DISABLED");
        fabric_setup.fabric_tensix_config = FabricTensixConfig::DISABLED;
    }

    if (fabric_setup_yaml["fabric_reliability_mode"]) {
        auto reliability_mode_str = parse_scalar<std::string>(fabric_setup_yaml["fabric_reliability_mode"]);
        fabric_setup.fabric_reliability_mode =
            detail::fabric_reliability_mode_mapper.from_string(reliability_mode_str, "FabricReliabilityMode");
    } else {
        log_info(tt::LogTest, "No fabric reliability mode specified, defaulting to STRICT_SYSTEM_HEALTH_SETUP_MODE");
        fabric_setup.fabric_reliability_mode = FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
    }

    if (fabric_setup_yaml["num_links"]) {
        if (parse_scalar<std::string>(fabric_setup_yaml["num_links"]) == "max") {
            fabric_setup.num_links_max = true;
        } else {
            fabric_setup.num_links = parse_scalar<uint32_t>(fabric_setup_yaml["num_links"]);
            // 0 is reserved as the kNumLinksAll sentinel; reject it as an explicit value.
            TT_FATAL(fabric_setup.num_links >= 1, "num_links must be >= 1, got {}.", fabric_setup.num_links);
        }
    } else {
        fabric_setup.num_links = 1;
    }

    if (fabric_setup_yaml["max_packet_size"]) {
        fabric_setup.max_packet_size = parse_scalar<uint32_t>(fabric_setup_yaml["max_packet_size"]);
    }

    // Handle torus_config for Torus topology
    if (fabric_setup.topology == Topology::Torus) {
        if (fabric_setup_yaml["torus_config"]) {
            fabric_setup.torus_config = parse_scalar<std::string>(fabric_setup_yaml["torus_config"]);
        } else {
            // Default to "XY" when topology is Torus but no torus_config is specified
            fabric_setup.torus_config = "XY";
        }

        // Validate torus_config value
        const auto& config = fabric_setup.torus_config.value();
        TT_FATAL(
            config == "X" || config == "Y" || config == "XY",
            "Invalid torus_config '{}'. Supported values are: 'X', 'Y', 'XY'",
            config);
    }

    if (fabric_setup_yaml["enable_channel_trimming"]) {
        fabric_setup.enable_channel_trimming = parse_scalar<bool>(fabric_setup_yaml["enable_channel_trimming"]);
    }

    if (fabric_setup_yaml["use_vc2"]) {
        fabric_setup.use_vc2 = parse_scalar<bool>(fabric_setup_yaml["use_vc2"]);
    }

    if (fabric_setup_yaml["host_rdma"]) {
        fabric_setup.host_rdma = parse_scalar<bool>(fabric_setup_yaml["host_rdma"]);
    }

    return fabric_setup;
}

std::vector<ParsedTestConfig> expand_channel_trimming(std::vector<ParsedTestConfig> configs) {
    std::vector<ParsedTestConfig> expanded;
    expanded.reserve(configs.size() * 2);

    for (auto& config : configs) {
        if (config.fabric_setup.enable_channel_trimming.value_or(false)) {
            auto capture_config = config;
            capture_config.channel_trimming_mode = ChannelTrimmingMode::CAPTURE;
            capture_config.parametrized_name = config.name + "_capture";

            auto replay_config = config;
            replay_config.channel_trimming_mode = ChannelTrimmingMode::REPLAY;
            replay_config.parametrized_name = config.name + "_replay";

            expanded.push_back(std::move(capture_config));
            expanded.push_back(std::move(replay_config));
        } else {
            expanded.push_back(std::move(config));
        }
    }
    return expanded;
}

PhysicalMeshConfig YamlConfigParser::parse_physical_mesh_config(const YAML::Node& physical_mesh_yaml) {
    TT_FATAL(physical_mesh_yaml.IsMap(), "Expected physical mesh config to be a map");
    TT_FATAL(
        physical_mesh_yaml["mesh_descriptor_path"].IsDefined() && physical_mesh_yaml["eth_coord_mapping"].IsDefined(),
        "physical_mesh config must contain both 'mesh_descriptor_path' and 'eth_coord_mapping'");

    PhysicalMeshConfig physical_mesh_config;
    physical_mesh_config.mesh_descriptor_path = parse_scalar<std::string>(physical_mesh_yaml["mesh_descriptor_path"]);
    physical_mesh_config.eth_coord_mapping = parse_2d_array<EthCoord>(physical_mesh_yaml["eth_coord_mapping"]);

    return physical_mesh_config;
}

// CmdlineParser methods
CmdlineParser::CmdlineParser(const std::vector<std::string>& input_args) : input_args_(input_args) {
    if (test_args::has_command_option(input_args_, "--filter")) {
        auto filter = test_args::get_command_option(input_args_, "--filter", "");
        auto splitter = filter.find('.');
        filter_type = filter.substr(0, splitter);
        filter_value = filter.substr(splitter + 1);
    }
}

std::optional<std::string> CmdlineParser::get_yaml_config_path() {
    std::string yaml_config = test_args::get_command_option(input_args_, "--test_config", "");

    if (!yaml_config.empty()) {
        std::filesystem::path fpath(yaml_config);
        if (!fpath.is_absolute()) {
            const auto& fname = fpath.filename();
            fpath = std::filesystem::path(tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir()) /
                    "tests/tt_metal/tt_fabric/test_infra/test_yamls/" / fname;
            log_warning(tt::LogTest, "Relative fpath for config provided, using absolute path: {}", fpath);
        }
        return fpath.string();
    }

    return std::nullopt;
}

// Returns true if the fine-grained parametrization params contain `value` for `key`.
static bool fine_grained_contains_uint(const ParsedTestConfig& test_config, const std::string& key, uint32_t value) {
    if (!test_config.parametrization_params.has_value() || test_config.parametrization_params.value().empty()) {
        return false;
    }
    const auto& params = test_config.parametrization_params.value();
    auto it = params.find(key);
    if (it == params.end() || !std::holds_alternative<std::vector<uint32_t>>(it->second)) {
        return false;
    }
    const auto& vec = std::get<std::vector<uint32_t>>(it->second);
    return std::find(vec.begin(), vec.end(), value) != vec.end();
}

// Returns true if the fine-grained parametrization params contain `value` for `key`.
static bool fine_grained_contains_string(
    const ParsedTestConfig& test_config, const std::string& key, const std::string& value) {
    if (!test_config.parametrization_params.has_value() || test_config.parametrization_params.value().empty()) {
        return false;
    }
    const auto& params = test_config.parametrization_params.value();
    auto it = params.find(key);
    if (it == params.end() || !std::holds_alternative<std::vector<std::string>>(it->second)) {
        return false;
    }
    const auto& vec = std::get<std::vector<std::string>>(it->second);
    return std::find(vec.begin(), vec.end(), value) != vec.end();
}

// Returns true if the fine-grained ntype parametrization contains `ntype`.
static bool fine_grained_contains_ntype(const ParsedTestConfig& test_config, const NocSendTypeSpec& ntype) {
    if (!test_config.parametrization_params.has_value() || test_config.parametrization_params.value().empty()) {
        return false;
    }
    const auto& params = test_config.parametrization_params.value();
    auto it = params.find("ntype");
    if (it == params.end() || !std::holds_alternative<std::vector<NocSendTypeSpec>>(it->second)) {
        return false;
    }
    const auto& vec = std::get<std::vector<NocSendTypeSpec>>(it->second);
    return std::find(vec.begin(), vec.end(), ntype) != vec.end();
}

static bool check_topology_filter(const ParsedTestConfig& test_config, const std::optional<std::string>& filter_value) {
    if (filter_value == "TorusX") {
        return test_config.fabric_setup.topology == tt::tt_fabric::Topology::Torus &&
               test_config.fabric_setup.torus_config == "X";
    }
    if (filter_value == "TorusY") {
        return test_config.fabric_setup.topology == tt::tt_fabric::Topology::Torus &&
               test_config.fabric_setup.torus_config == "Y";
    }
    if (filter_value == "TorusXY") {
        return test_config.fabric_setup.topology == tt::tt_fabric::Topology::Torus &&
               test_config.fabric_setup.torus_config == "XY";
    }
    auto topo = tt::tt_fabric::Topology::Linear;
    if (filter_value == "Ring") {
        topo = tt::tt_fabric::Topology::Ring;
    } else if (filter_value == "Linear") {
        topo = tt::tt_fabric::Topology::Linear;
    } else if (filter_value == "Mesh") {
        topo = tt::tt_fabric::Topology::Mesh;
    } else if (filter_value == "Torus") {
        topo = tt::tt_fabric::Topology::Torus;
    } else {
        log_info(
            tt::LogTest,
            "Unsupported topology filter value: '{}'. Supported values are: Ring, Linear, Mesh, Torus, TorusX, TorusY, "
            "TorusXY",
            filter_value);
        return false;
    }
    return test_config.fabric_setup.topology == topo;
}

static bool check_benchmark_mode_filter(
    const ParsedTestConfig& test_config, const std::optional<std::string>& filter_value) {
    if (filter_value == "true") {
        return test_config.performance_test_mode == PerformanceTestMode::BANDWIDTH;
    }
    if (filter_value == "false") {
        return test_config.performance_test_mode != PerformanceTestMode::BANDWIDTH;
    }
    log_info(tt::LogTest, "Unsupported benchmark filter value: '{}'. Supported values are: true, false", filter_value);
    return false;
}

static bool check_sync_filter(const ParsedTestConfig& test_config, const std::optional<std::string>& filter_value) {
    if (filter_value == "true") {
        return test_config.global_sync;
    }
    if (filter_value == "false") {
        return !test_config.global_sync;
    }
    log_info(tt::LogTest, "Unsupported sync filter value: '{}'. Supported values are: true, false", filter_value);
    return false;
}

static bool check_num_links_filter(
    const ParsedTestConfig& test_config, const std::optional<std::string>& filter_value, bool fine_grained) {
    if (fine_grained) {
        // num_links: max / all are resolved during build-time expansion; defer to the post-expansion
        // filter, which compares against the resolved value.
        if (test_config.fabric_setup.num_links_max ||
            fine_grained_contains_uint(test_config, "num_links", kNumLinksAll)) {
            return true;
        }
        if (fine_grained_contains_uint(test_config, "num_links", stoi(filter_value.value()))) {
            return true;
        }
    }
    return test_config.fabric_setup.num_links == stoi(filter_value.value());
}

// A stream pattern takes ntype and size per segment, falling back to the pattern's own value. These
// helpers apply a field filter to every segment, so a stream matches when any segment does.
template <typename GetField>
static auto pattern_field_values(const ParsedTrafficPatternConfig& pattern, GetField get_field) {
    std::vector<decltype(get_field(pattern))> values;
    if (!pattern.stream.has_value()) {
        values.push_back(get_field(pattern));
        return values;
    }
    for (const auto& segment : pattern.stream.value()) {
        if (segment.idle.has_value()) {
            continue;  // an idle segment sends nothing
        }
        const auto value = get_field(segment);
        values.push_back(value.has_value() ? value : get_field(pattern));
    }
    return values;
}

template <typename GetField, typename T>
static bool pattern_field_matches(const ParsedTrafficPatternConfig& pattern, GetField get_field, const T& wanted) {
    const auto values = pattern_field_values(pattern, get_field);
    return std::any_of(
        values.begin(), values.end(), [&](const auto& value) { return value.has_value() && value.value() == wanted; });
}

// True when every value is known and none matches, so the pattern can be dropped by the filter.
template <typename GetField, typename T>
static bool pattern_field_excludes(const ParsedTrafficPatternConfig& pattern, GetField get_field, const T& wanted) {
    const auto values = pattern_field_values(pattern, get_field);
    return std::all_of(
        values.begin(), values.end(), [&](const auto& value) { return value.has_value() && value.value() != wanted; });
}

static bool check_ntype_filter(
    ParsedTestConfig& test_config, const std::optional<std::string>& filter_value, bool fine_grained) {
    // A filter value is a plain ntype name, so it matches that type without options.
    const NocSendTypeSpec filter_ntype{.type = detail::noc_send_type_mapper.from_string(filter_value.value(), "ntype")};
    if (fine_grained && fine_grained_contains_ntype(test_config, filter_ntype)) {
        return true;
    }
    // soft filter
    // A stream matches when any of its segments does (pattern_field_values).
    const auto get_ntype = [](const auto& shape) { return shape.ntype; };
    bool checker = false;
    for (const auto& sender : test_config.senders) {
        for (const auto& pattern : sender.patterns) {
            if (pattern_field_matches(pattern, get_ntype, filter_ntype)) {
                checker = true;
                break;
            }
        }
    }
    if (checker) {
        for (auto& sender : test_config.senders) {
            sender.patterns.erase(
                std::remove_if(
                    sender.patterns.begin(),
                    sender.patterns.end(),
                    [&](const auto& pattern) { return pattern_field_excludes(pattern, get_ntype, filter_ntype); }),
                sender.patterns.end());
        }
    }
    if (!checker && test_config.defaults.has_value()) {
        checker = pattern_field_matches(test_config.defaults.value(), get_ntype, filter_ntype);
    }
    return checker;
}

static bool check_ftype_filter(
    ParsedTestConfig& test_config, const std::optional<std::string>& filter_value, bool fine_grained) {
    // soft filter
    if (fine_grained && fine_grained_contains_string(test_config, "ftype", filter_value.value())) {
        return true;
    }
    std::optional<tt::tt_fabric::ChipSendType> ftype =
        detail::chip_send_type_mapper.from_string(filter_value.value(), "ftype");
    bool checker = false;
    for (const auto& sender : test_config.senders) {
        for (const auto& pattern : sender.patterns) {
            if (pattern.ftype.has_value() && pattern.ftype.value() == ftype.value()) {
                checker = true;
                break;
            }
        }
    }
    if (checker) {
        for (auto& sender : test_config.senders) {
            sender.patterns.erase(
                std::remove_if(
                    sender.patterns.begin(),
                    sender.patterns.end(),
                    [&](const auto& pattern) {
                        return pattern.ftype.has_value() && pattern.ftype.value() != ftype.value();
                    }),
                sender.patterns.end());
        }
    }
    if (!checker && test_config.defaults.has_value() && test_config.defaults.value().ftype.has_value()) {
        checker = test_config.defaults.value().ftype.value() == ftype.value();
    }
    return checker;
}

static bool check_num_packets_filter(
    ParsedTestConfig& test_config, const std::optional<std::string>& filter_value, bool fine_grained) {
    uint32_t num_packets = stoi(filter_value.value());
    if (fine_grained && fine_grained_contains_uint(test_config, "num_packets", num_packets)) {
        return true;
    }
    // soft filter
    bool checker = false;
    for (const auto& sender : test_config.senders) {
        for (const auto& pattern : sender.patterns) {
            if (pattern.num_packets.has_value() && pattern.num_packets.value() == num_packets) {
                checker = true;
                break;
            }
        }
    }
    if (checker) {
        for (auto& sender : test_config.senders) {
            sender.patterns.erase(
                std::remove_if(
                    sender.patterns.begin(),
                    sender.patterns.end(),
                    [&](const auto& pattern) {
                        return pattern.num_packets.has_value() && pattern.num_packets.value() != num_packets;
                    }),
                sender.patterns.end());
        }
    }
    if (!checker && test_config.defaults.has_value() && test_config.defaults.value().num_packets.has_value()) {
        checker = test_config.defaults.value().num_packets.value() == num_packets;
    }
    return checker;
}

static bool check_size_filter(
    ParsedTestConfig& test_config, const std::optional<std::string>& filter_value, bool fine_grained) {
    uint32_t size = stoi(filter_value.value());
    if (fine_grained && fine_grained_contains_uint(test_config, "size", size)) {
        return true;
    }
    const auto get_size = [](const auto& shape) { return shape.size; };
    bool checker = false;
    for (const auto& sender : test_config.senders) {
        for (const auto& pattern : sender.patterns) {
            if (pattern_field_matches(pattern, get_size, size)) {
                checker = true;
                break;
            }
        }
    }
    if (checker) {
        for (auto& sender : test_config.senders) {
            sender.patterns.erase(
                std::remove_if(
                    sender.patterns.begin(),
                    sender.patterns.end(),
                    [&](const auto& pattern) { return pattern_field_excludes(pattern, get_size, size); }),
                sender.patterns.end());
        }
    }
    if (!checker && test_config.defaults.has_value()) {
        checker = pattern_field_matches(test_config.defaults.value(), get_size, size);
    }
    return checker;
}

static bool check_pattern_filter(const ParsedTestConfig& test_config, const std::optional<std::string>& filter_value) {
    if (!test_config.patterns.has_value()) {
        return false;
    }
    for (const auto& high_level_pattern : test_config.patterns.value()) {
        if (high_level_pattern.type == filter_value.value()) {
            return true;
        }
    }
    return false;
}

static bool check_mesh_scope_filter(ParsedTestConfig& test_config, const std::optional<std::string>& filter_value) {
    TT_FATAL(
        detail::mesh_scope_mapper.to_enum.contains(filter_value.value()),
        "Unsupported mesh_scope filter value: '{}'. Supported values are: all, intra_mesh, inter_mesh.",
        filter_value.value());
    const MeshTrafficScope mesh_scope = detail::mesh_scope_mapper.to_enum.at(filter_value.value());
    bool checker = false;
    if (test_config.patterns.has_value()) {
        auto& patterns = test_config.patterns.value();
        for (const auto& high_level_pattern : patterns) {
            if (high_level_pattern.mesh_scope == mesh_scope) {
                checker = true;
                break;
            }
        }
        if (checker) {
            patterns.erase(
                std::remove_if(
                    patterns.begin(), patterns.end(), [&](const auto& p) { return p.mesh_scope != mesh_scope; }),
                patterns.end());
        }
    }
    return checker;
}

// gtest-style glob match: '*' matches any (possibly empty) sequence, '?' matches any single
// character. Used for --filter name.<glob> when the value contains a '*'; otherwise callers do an
// exact string comparison so e.g. `name.Mesh` never silently matches `MeshLooped_short`.
static bool name_glob_match(const std::string& pattern, const std::string& str) {
    size_t p = 0, s = 0;
    size_t star = std::string::npos, s_after_star = 0;
    while (s < str.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == str[s])) {
            ++p;
            ++s;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            s_after_star = s;
        } else if (star != std::string::npos) {
            p = star + 1;
            s = ++s_after_star;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') {
        ++p;
    }
    return p == pattern.size();
}

bool CmdlineParser::check_filter(ParsedTestConfig& test_config, bool fine_grained) {
    if (!filter_type.has_value()) {
        return true;
    }
    const std::string& type = filter_type.value();
    if (type == "name" || type == "Name") {
        // Exact match unless the filter value contains an explicit '*' (gtest-style glob).
        const std::string& value = filter_value.value();
        if (value.find('*') != std::string::npos) {
            return name_glob_match(value, test_config.name);
        }
        return test_config.name == value;
    }
    if (type == "topology" || type == "Topology") {
        return check_topology_filter(test_config, filter_value);
    }
    if (type == "benchmark_mode" || type == "Benchmark_Mode") {
        return check_benchmark_mode_filter(test_config, filter_value);
    }
    if (type == "sync" || type == "Sync") {
        return check_sync_filter(test_config, filter_value);
    }
    if (type == "num_links" || type == "Num_Links") {
        return check_num_links_filter(test_config, filter_value, fine_grained);
    }
    if (type == "ntype") {
        return check_ntype_filter(test_config, filter_value, fine_grained);
    }
    if (type == "ftype") {
        return check_ftype_filter(test_config, filter_value, fine_grained);
    }
    if (type == "num_packets") {
        return check_num_packets_filter(test_config, filter_value, fine_grained);
    }
    if (type == "size") {
        return check_size_filter(test_config, filter_value, fine_grained);
    }
    if (type == "pattern") {
        return check_pattern_filter(test_config, filter_value);
    }
    if (type == "mesh_scope") {
        return check_mesh_scope_filter(test_config, filter_value);
    }
    log_info(
        tt::LogTest,
        "Unsupported filter type: '{}'. Supported types are: name, topology, benchmark_mode, "
        "sync, num_links, ntype, ftype, num_packets, size, pattern, mesh_scope",
        type);
    return false;
}

void CmdlineParser::apply_overrides(std::vector<ParsedTestConfig>& test_configs) {
    bool is_default_test = (test_configs.size() == 1 && test_configs[0].name == "DefaultCommandLineTest");

    if (!is_default_test) {
        if (test_args::has_command_option(input_args_, "--pattern") ||
            test_args::has_command_option(input_args_, "--chip-ids") ||
            test_args::has_command_option(input_args_, "--iterations") ||
            test_args::has_command_option(input_args_, "--src-device") ||
            test_args::has_command_option(input_args_, "--dst-device") ||
            test_args::has_command_option(input_args_, "--topology")) {
            log_warning(
                LogTest,
                "Ignoring structural command-line arguments (--pattern, --chip-ids, --topology, etc.) as a YAML "
                "configuration is being used. Only value overrides (--num-packets, --payload-size, etc.) are applied.");
        }
    }

    if (test_args::has_command_option(input_args_, "--num-packets")) {
        uint32_t num_packets_override = test_args::get_command_option_uint32(input_args_, "--num-packets", 1);
        log_info(LogTest, "Overriding num_packets for all patterns with: {}", num_packets_override);
        for (auto& config : test_configs) {
            if (!config.defaults.has_value()) {
                config.defaults = ParsedTrafficPatternConfig{};
            }
            config.defaults->num_packets = num_packets_override;
        }
    }

    if (test_args::has_command_option(input_args_, "--payload-size")) {
        uint32_t payload_size_override = test_args::get_command_option_uint32(input_args_, "--payload-size", 64);
        log_info(LogTest, "Overriding payload_size for all patterns with: {}", payload_size_override);
        for (auto& config : test_configs) {
            if (!config.defaults.has_value()) {
                config.defaults = ParsedTrafficPatternConfig{};
            }
            config.defaults->size = payload_size_override;
        }
    }
}

std::optional<uint32_t> CmdlineParser::get_master_seed() {
    if (test_args::has_command_option(input_args_, "--master-seed")) {
        uint32_t master_seed = test_args::get_command_option_uint32(input_args_, "--master-seed", 0);
        log_info(tt::LogTest, "Using master seed from command line: {}", master_seed);
        return std::make_optional(master_seed);
    }

    log_info(LogTest, "No master seed provided. Use --master-seed to reproduce.");
    return std::nullopt;
}

bool CmdlineParser::dump_built_tests() { return test_args::has_command_option(input_args_, "--dump-built-tests"); }

std::string CmdlineParser::get_built_tests_dump_file_name(const std::string& default_file_name) {
    auto dump_file = test_args::get_command_option(input_args_, "--built-tests-dump-file", default_file_name);
    return dump_file;
}

bool CmdlineParser::has_help_option() { return test_args::has_command_option(input_args_, "--help"); }

void CmdlineParser::print_help() {
    log_info(LogTest, "Usage: test_tt_fabric --test_config <path> [options]");
    log_info(LogTest, "[This test needs a yaml configuration file to run, see test_features.yaml for examples]");
    log_info(LogTest, "");
    log_info(LogTest, "General Options:");
    log_info(LogTest, "  --help                                       Print this help message.");
    log_info(
        LogTest,
        "  --master-seed <seed>                         Master seed for all random operations to ensure "
        "reproducibility.");
    log_info(LogTest, "");
    log_info(LogTest, "Value Overrides:");
    log_info(
        LogTest,
        "  --num-packets <N>                            Override the number of packets for all traffic "
        "patterns.");
    log_info(
        LogTest,
        "  --payload-size <bytes>                       Override the payload size in bytes for all "
        "traffic patterns.");
    log_info(LogTest, "");
    log_info(LogTest, "Debugging and Output Options:");
    log_info(
        LogTest,
        "  --dump-built-tests                           Dump the fully-expanded test configurations to a YAML file.");
    log_info(
        LogTest,
        "  --built-tests-dump-file <filename>           Specify the filename for the dumped tests. Default: "
        "built_tests.yaml.");
    log_info(
        LogTest,
        "  --filter <type>.<value>                      Filter tests, e.g. name.LinearLooped_short, "
        "topology.Mesh. For 'name', <value> is an exact match unless it contains a '*' (gtest-style "
        "glob), e.g. name.'*_short', name.'FlowControl*'.");
    log_info(LogTest, "");
    log_info(LogTest, "Display Options:");
    log_info(
        LogTest,
        "  --show-workers                               Log active senders/receivers per device before each test.");
    log_info(LogTest, "");
    log_info(LogTest, "Progress Monitoring Options:");
    log_info(LogTest, "  --show-progress                              Enable real-time progress monitoring.");
    log_info(
        LogTest,
        "  --show-progress-detail                       Enable per-endpoint granular monitoring (implies "
        "--show-progress).");
    log_info(LogTest, "  --progress-interval <seconds>                Poll interval (default: 2).");
    log_info(LogTest, "  --hung-threshold <seconds>                   Hung detection threshold (default: 30).");
    log_info(
        LogTest,
        "  --hung-confirmation-rounds <N>               Consecutive stall rounds before confirming hung (default: "
        "3).");
    log_info(
        LogTest,
        "  --wait-on-hang                               Block indefinitely on confirmed hang (interactive bringup "
        "mode).");
    log_info(
        LogTest,
        "  --validation-summary-file <path>              Summary report file path (default: "
        "pairwise_validation_summary.log).");
    log_info(
        LogTest,
        "  --validation-detail-file <path>               Detailed report file path (default: "
        "pairwise_validation_detailed.log).");
}

// Display methods
bool CmdlineParser::show_workers() { return test_args::has_command_option(input_args_, "--show-workers"); }

// Progress monitoring methods
bool CmdlineParser::show_progress() {
    return test_args::has_command_option(input_args_, "--show-progress") ||
           test_args::has_command_option(input_args_, "--show-progress-detail");
}

bool CmdlineParser::show_progress_detail() {
    return test_args::has_command_option(input_args_, "--show-progress-detail");
}

uint32_t CmdlineParser::get_progress_interval() {
    return test_args::get_command_option_uint32(input_args_, "--progress-interval", 2);
}

uint32_t CmdlineParser::get_hung_threshold() {
    return test_args::get_command_option_uint32(input_args_, "--hung-threshold", 30);
}

uint32_t CmdlineParser::get_hung_confirmation_rounds() {
    return test_args::get_command_option_uint32(input_args_, "--hung-confirmation-rounds", 3);
}

bool CmdlineParser::wait_on_hang() { return test_args::has_command_option(input_args_, "--wait-on-hang"); }

std::string CmdlineParser::get_validation_summary_file() {
    return test_args::get_command_option(
        input_args_, "--validation-summary-file", std::string(DEFAULT_VALIDATION_SUMMARY_FILE));
}

std::string CmdlineParser::get_validation_detail_file() {
    return test_args::get_command_option(
        input_args_, "--validation-detail-file", std::string(DEFAULT_VALIDATION_DETAIL_FILE));
}

// YamlConfigParser private helpers
CoreConfig YamlConfigParser::parse_core_coord(const YAML::Node& node) {
    if (node.IsSequence()) {
        TT_FATAL(node.size() == 2, "Expected core coordinates to be a sequence of [x, y]");
        return tt::tt_metal::CoreCoord(parse_scalar<size_t>(node[0]), parse_scalar<size_t>(node[1]));
    }
    if (node.IsScalar()) {
        std::string field = parse_scalar<std::string>(node);
        TT_FATAL(
            field == "all",
            "Core field was not provided as a coordinate, thus must be string option 'all' to indicate core sweep. "
            "Instead got string: '{}'",
            field);
        return field;
    }

    TT_THROW("Expected core coordinates to be a sequence of [x, y], or 'all'.");
}

MeshCoordinate YamlConfigParser::parse_mesh_coord(const YAML::Node& node) {
    TT_FATAL(node.IsSequence() && node.size() == 2, "Expected mesh coordinates to be a sequence of [row, col]");
    std::vector<uint32_t> coords = {parse_scalar<uint32_t>(node[0]), parse_scalar<uint32_t>(node[1])};
    return MeshCoordinate(coords);
}

MeshId YamlConfigParser::parse_mesh_id(const YAML::Node& yaml_node) {
    uint32_t mesh_id = yaml_node.as<uint32_t>();
    return MeshId{mesh_id};
}

ParametrizationOptionsMap YamlConfigParser::parse_parametrization_params(const YAML::Node& params_yaml) {
    ParametrizationOptionsMap options;
    TT_FATAL(params_yaml.IsMap(), "Expected 'parametrization_params' to be a map.");

    for (const auto& it : params_yaml) {
        std::string key = parse_scalar<std::string>(it.first);
        const auto& node = it.second;

        // num_links: all expands to [1 .. platform max] at build time. The IsScalar() check
        // routes the scalar form here; the sequence form (e.g. [1, 2, 4]) falls through below.
        if (key == "num_links" && node.IsScalar()) {
            const auto value = parse_scalar<std::string>(node);
            TT_FATAL(
                value == "all",
                "Parametrization option 'num_links' scalar value must be 'all', got '{}'. Use a sequence "
                "(e.g. [1, 2, 4]) for explicit values.",
                value);
            options[key] = std::vector<uint32_t>{kNumLinksAll};
            continue;
        }

        TT_FATAL(node.IsSequence(), "Parametrization option '{}' must be a sequence of values.", key);

        if (key == "ftype") {
            options[key] = parse_scalar_sequence<std::string>(node);
        } else if (key == "ntype") {
            std::vector<NocSendTypeSpec> values;
            for (const auto& entry : node) {
                for (auto& spec : parse_noc_send_type_specs(entry)) {
                    TT_FATAL(
                        std::find(values.begin(), values.end(), spec) == values.end(),
                        "Parametrization option 'ntype' lists ntype '{}' more than once.",
                        noc_send_type_label(spec));
                    values.push_back(std::move(spec));
                }
            }
            options[key] = std::move(values);
        } else if (key == "size" || key == "num_packets" || key == "num_links") {
            auto values = parse_scalar_sequence<uint32_t>(node);
            if (key == "num_links") {
                // 0 is reserved as the kNumLinksAll sentinel; reject it as an explicit value so a
                // literal [0] cannot silently collide with the "all" marker.
                for (uint32_t value : values) {
                    TT_FATAL(value >= 1, "Parametrization option 'num_links' values must be >= 1, got {}.", value);
                }
            }
            options[key] = std::move(values);
        } else {
            TT_THROW("Unsupported parametrization parameter: {}", key);
        }
    }
    return options;
}

// An ntype option given as a list of values sweeps over them. 'chunk_weights' is a list itself, so it sweeps only
// when given as a list of lists.
static bool is_ntype_option_sweep(const std::string& key, const YAML::Node& value) {
    if (!value.IsSequence()) {
        return false;
    }
    return key != "chunk_weights" || (value.size() > 0 && value[0].IsSequence());
}

std::vector<NocSendTypeSpec> YamlConfigParser::parse_noc_send_type_specs(const YAML::Node& ntype_yaml) {
    if (!ntype_yaml.IsMap()) {
        return {parse_noc_send_type_spec(ntype_yaml)};
    }

    // Expand every option given as a list into one map per combination of values
    std::vector<YAML::Node> combinations{YAML::Node(YAML::NodeType::Map)};
    for (const auto& it : ntype_yaml) {
        const auto key = parse_scalar<std::string>(it.first);
        std::vector<YAML::Node> values;
        if (key != "type" && is_ntype_option_sweep(key, it.second)) {
            TT_FATAL(it.second.size() > 0, "ntype option '{}' lists no values.", key);
            for (const auto& value : it.second) {
                values.push_back(static_cast<const YAML::Node&>(value));
            }
        } else {
            values.push_back(it.second);
        }

        std::vector<YAML::Node> expanded;
        expanded.reserve(combinations.size() * values.size());
        for (const auto& combination : combinations) {
            for (const auto& value : values) {
                YAML::Node next = YAML::Clone(combination);
                next[key] = value;
                expanded.push_back(std::move(next));
            }
        }
        combinations = std::move(expanded);
    }

    std::vector<NocSendTypeSpec> specs;
    specs.reserve(combinations.size());
    for (const auto& combination : combinations) {
        specs.push_back(parse_noc_send_type_spec(combination));
    }
    return specs;
}

NocSendTypeSpec YamlConfigParser::parse_noc_send_type_spec(const YAML::Node& ntype_yaml) {
    if (ntype_yaml.IsScalar()) {
        return NocSendTypeSpec{
            .type = detail::noc_send_type_mapper.from_string(parse_scalar<std::string>(ntype_yaml), "ntype")};
    }
    TT_FATAL(
        ntype_yaml.IsMap() && ntype_yaml["type"],
        "An ntype must be a name or a map with a 'type' key, e.g. {{type: unicast_scatter_write, atomic_inc: true}}.");
    for (const auto& it : ntype_yaml) {
        const auto key = parse_scalar<std::string>(it.first);
        TT_FATAL(
            !is_ntype_option_sweep(key, it.second),
            "ntype option '{}' lists several values; lists of option values are only supported in a "
            "parametrization_params ntype sweep.",
            key);
    }

    const auto type_name = parse_scalar<std::string>(ntype_yaml["type"]);
    NocSendTypeSpec spec{.type = detail::noc_send_type_mapper.from_string(type_name, "ntype")};
    const auto unsupported = [&](const std::string& key) {
        TT_THROW("ntype option '{}' is not supported for ntype '{}'.", key, type_name);
    };

    if (spec.type == NocSendType::NOC_UNICAST_SCATTER_WRITE) {
        ScatterWriteOptions options;
        std::optional<uint32_t> chunks;
        for (const auto& it : ntype_yaml) {
            const auto key = parse_scalar<std::string>(it.first);
            if (key == "type") {
                continue;
            }
            if (key == "atomic_inc") {
                options.atomic_inc = parse_scalar<bool>(it.second);
            } else if (key == "flush") {
                options.flush = parse_scalar<bool>(it.second);
            } else if (key == "chunks") {
                chunks = parse_scalar<uint32_t>(it.second);
            } else if (key == "chunk_weights") {
                TT_FATAL(it.second.IsSequence(), "ntype '{}': 'chunk_weights' must be a list.", type_name);
                options.chunk_weights = parse_scalar_sequence<uint32_t>(it.second);
            } else {
                unsupported(key);
            }
        }

        TT_FATAL(
            !chunks.has_value() || options.chunk_weights.empty(),
            "ntype '{}': set either 'chunks' or 'chunk_weights', not both.",
            type_name);
        if (chunks.has_value()) {
            TT_FATAL(
                chunks.value() >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunks.value() <= NOC_SCATTER_WRITE_MAX_CHUNKS,
                "ntype '{}': a scatter write has {} to {} chunks, got {}.",
                type_name,
                NOC_SCATTER_WRITE_MIN_CHUNKS,
                NOC_SCATTER_WRITE_MAX_CHUNKS,
                chunks.value());
            options.chunk_weights.assign(chunks.value(), 1);
        }
        const auto num_chunks =
            options.chunk_weights.empty() ? kDefaultScatterWriteChunks : options.chunk_weights.size();
        TT_FATAL(
            num_chunks >= NOC_SCATTER_WRITE_MIN_CHUNKS && num_chunks <= NOC_SCATTER_WRITE_MAX_CHUNKS,
            "ntype '{}': a scatter write has {} to {} chunks, got {}.",
            type_name,
            NOC_SCATTER_WRITE_MIN_CHUNKS,
            NOC_SCATTER_WRITE_MAX_CHUNKS,
            num_chunks);
        TT_FATAL(
            std::all_of(
                options.chunk_weights.begin(), options.chunk_weights.end(), [](uint32_t weight) { return weight > 0; }),
            "ntype '{}': 'chunk_weights' must be positive.",
            type_name);
        // The fused header carries exactly two write chunks before the increment.
        TT_FATAL(
            !options.atomic_inc || num_chunks == NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS,
            "ntype '{}': 'atomic_inc' supports exactly {} write chunks, got {}.",
            type_name,
            NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS,
            num_chunks);
        // The scatter flush applies to the trailing semaphore increment, so there is nothing to flush without it.
        TT_FATAL(!options.flush || options.atomic_inc, "ntype '{}': 'flush' requires 'atomic_inc: true'.", type_name);

        // The default chunk count with equal weights is the plain ntype, so it compares equal to it.
        const bool equal_weights =
            std::all_of(options.chunk_weights.begin(), options.chunk_weights.end(), [&](uint32_t weight) {
                return weight == options.chunk_weights.front();
            });
        if (equal_weights) {
            options.chunk_weights.assign(num_chunks == kDefaultScatterWriteChunks ? 0 : num_chunks, 1);
        }
        if (options != ScatterWriteOptions{}) {
            spec.options = std::move(options);
        }
    } else if (spec.type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC) {
        FusedAtomicIncOptions options;
        for (const auto& it : ntype_yaml) {
            const auto key = parse_scalar<std::string>(it.first);
            if (key == "type") {
                continue;
            }
            if (key == "flush") {
                options.flush = parse_scalar<bool>(it.second);
            } else {
                unsupported(key);
            }
        }
        if (options != FusedAtomicIncOptions{}) {
            spec.options = options;
        }
    } else {
        for (const auto& it : ntype_yaml) {
            const auto key = parse_scalar<std::string>(it.first);
            if (key != "type") {
                unsupported(key);
            }
        }
    }
    return spec;
}

HighLevelPatternConfig YamlConfigParser::parse_high_level_pattern_config(const YAML::Node& pattern_yaml) {
    HighLevelPatternConfig config;
    TT_FATAL(pattern_yaml["type"], "High-level pattern must have a 'type' key.");
    config.type = parse_scalar<std::string>(pattern_yaml["type"]);

    TT_FATAL(
        detail::high_level_traffic_pattern_mapper.to_enum.contains(config.type),
        "Unsupported pattern type: '{}'. Supported types are: {}",
        config.type,
        get_supported_high_level_patterns());

    // Above ensures the config type is supported before checking if it is sequential
    config.is_sequential =
        high_level_pattern_is_sequential(detail::high_level_traffic_pattern_mapper.to_enum.at(config.type));

    if (pattern_yaml["iterations"]) {
        config.iterations = parse_scalar<uint32_t>(pattern_yaml["iterations"]);
    }

    if (pattern_yaml["mesh_scope"]) {
        const auto mesh_scope_str = parse_scalar<std::string>(pattern_yaml["mesh_scope"]);
        TT_FATAL(
            detail::mesh_scope_mapper.to_enum.contains(mesh_scope_str),
            "Unsupported mesh_scope: '{}'. Supported values are: all, intra_mesh, inter_mesh.",
            mesh_scope_str);
        config.mesh_scope = detail::mesh_scope_mapper.to_enum.at(mesh_scope_str);
    }

    if (pattern_yaml["vc_id"]) {
        config.vc_id = parse_scalar<uint8_t>(pattern_yaml["vc_id"]);
        TT_FATAL(
            config.vc_id.value() == 0 || config.vc_id.value() == 2,
            "vc_id must be 0 or 2, got {}",
            config.vc_id.value());
    }

    return config;
}

// TestConfigBuilder methods
std::vector<TestConfig> TestConfigBuilder::build_tests(
    const std::vector<ParsedTestConfig>& raw_configs, CmdlineParser& cmdline_parser) {
    std::vector<TestConfig> built_tests;

    for (const auto& raw_config : raw_configs) {
        std::vector<ParsedTestConfig> parametrized_configs = this->expand_parametrizations(raw_config);

        // For each newly generated parametrized config, expand its high-level patterns
        for (auto& p_config : parametrized_configs) {
            if (!cmdline_parser.check_filter(p_config, false)) {
                log_info(LogTest, "Skipping part of test '{}' due to filter criteria.", p_config.name);
                continue;
            }
            auto expanded_tests = this->expand_high_level_patterns(p_config);
            built_tests.insert(
                built_tests.end(),
                std::make_move_iterator(expanded_tests.begin()),
                std::make_move_iterator(expanded_tests.end()));
        }
    }

    return built_tests;
}

bool TestConfigBuilder::should_skip_test_on_platform(const ParsedTestConfig& test_config) const {
    // Skip if the test declares platforms to skip and this platform matches
    if (test_config.skip.has_value()) {
        // Determine current platform identifiers
        auto arch_name = tt::tt_metal::hal::get_arch_name();
        auto cluster_type = tt::tt_metal::MetalContext::instance().get_cluster().get_cluster_type();
        std::string cluster_name = std::string(enchantum::to_string(cluster_type));
        for (const auto& token : test_config.skip.value()) {
            if (token == arch_name || token == cluster_name) {
                log_info(LogTest, "Skipping test '{}' on architecture or platform '{}'", test_config.name, token);
                return true;
            }
        }
    }
    if (device_info_provider_.is_multi_mesh() && (test_config.fabric_setup.topology == Topology::Linear ||
                                                  test_config.fabric_setup.topology == Topology::Ring)) {
        log_info(
            LogTest,
            "Skipping test '{}' - {} topology is not compatible with a multi-mesh fabric",
            test_config.name,
            enchantum::to_string(test_config.fabric_setup.topology));
        return true;
    }
    return false;
}

bool TestConfigBuilder::should_skip_test_on_topology(const ParsedTestConfig& test_config) const {
    if (test_config.fabric_setup.topology == Topology::Ring) {
        uint32_t num_devices = device_info_provider_.get_local_node_ids().size();
        if (num_devices < MIN_RING_TOPOLOGY_DEVICES) {
            log_info(
                LogTest,
                "Skipping test '{}' - Ring topology requires at least {} devices, but only {} devices available",
                test_config.name,
                MIN_RING_TOPOLOGY_DEVICES,
                num_devices);
            return true;
        }
    }
    return false;
}

TestConfig TestConfigBuilder::resolve_test_config(const ParsedTestConfig& parsed_test, uint32_t iteration_number) {
    TestConfig resolved_test;
    resolved_test.name = parsed_test.name;
    resolved_test.parametrized_name = parsed_test.parametrized_name;
    resolved_test.iteration_number = iteration_number;
    resolved_test.fabric_setup = parsed_test.fabric_setup;
    resolved_test.on_missing_param_policy = parsed_test.on_missing_param_policy;
    resolved_test.parametrization_params = parsed_test.parametrization_params;
    resolved_test.patterns = parsed_test.patterns;
    resolved_test.bw_calc_func = parsed_test.bw_calc_func;
    resolved_test.seed = parsed_test.seed;
    resolved_test.sync_configs = parsed_test.sync_configs;
    resolved_test.performance_test_mode = parsed_test.performance_test_mode;
    resolved_test.global_sync = parsed_test.global_sync;
    resolved_test.enable_flow_control = parsed_test.enable_flow_control;
    resolved_test.skip_packet_validation = parsed_test.skip_packet_validation;
    resolved_test.from_sequential_pattern = parsed_test.from_sequential_pattern;
    resolved_test.channel_trimming_mode = parsed_test.channel_trimming_mode;

    if (parsed_test.defaults.has_value()) {
        resolved_test.defaults = resolve_traffic_pattern(parsed_test.defaults.value());
    }

    // Resolve senders
    resolved_test.senders.reserve(parsed_test.senders.size());
    for (const auto& parsed_sender : parsed_test.senders) {
        resolved_test.senders.push_back(resolve_sender_config(parsed_sender));
    }

    return resolved_test;
}

SenderConfig TestConfigBuilder::resolve_sender_config(const ParsedSenderConfig& parsed_sender) {
    // Note: core: "all" expansion is handled earlier in expand_high_level_patterns.
    // By this point, core should be either a specific CoreCoord or omitted (for allocator assignment).
    SenderConfig resolved_sender;
    resolved_sender.device = resolve_device_identifier(parsed_sender.device, device_info_provider_);
    resolved_sender.noc_id = parsed_sender.noc_id;
    resolved_sender.link_id = parsed_sender.link_id.value_or(0);
    resolved_sender.vc_id = parsed_sender.vc_id;
    resolved_sender.source = parsed_sender.source;
    resolved_sender.stream = parsed_sender.stream;
    resolved_sender.domain = parsed_sender.domain;

    resolve_core_config(parsed_sender, resolved_sender);

    resolved_sender.patterns.reserve(parsed_sender.patterns.size());
    for (const auto& parsed_pattern : parsed_sender.patterns) {
        resolved_sender.patterns.push_back(resolve_traffic_pattern(parsed_pattern));
    }

    return resolved_sender;
}

TrafficPatternConfig TestConfigBuilder::resolve_traffic_pattern(const ParsedTrafficPatternConfig& parsed_pattern) {
    // Note: destination.core: "all" expansion is handled earlier in expand_high_level_patterns.
    // By this point, core should be either a specific CoreCoord or omitted (for allocator assignment).
    TrafficPatternConfig resolved_pattern;
    resolved_pattern.ftype = parsed_pattern.ftype;
    resolved_pattern.ntype = parsed_pattern.ntype;
    resolved_pattern.size = parsed_pattern.size;
    resolved_pattern.num_packets = parsed_pattern.num_packets;
    resolved_pattern.atomic_inc_val = parsed_pattern.atomic_inc_val;
    resolved_pattern.flush = parsed_pattern.flush;
    resolved_pattern.mcast_start_hops = parsed_pattern.mcast_start_hops;
    resolved_pattern.rdma_schedule = parsed_pattern.rdma_schedule;
    resolved_pattern.sender_credit_info = std::nullopt;
    resolved_pattern.credit_return_batch_size = std::nullopt;

    if (parsed_pattern.destination.has_value()) {
        resolved_pattern.destination = resolve_destination_config(parsed_pattern.destination.value());
    }

    return resolved_pattern;
}

DestinationConfig TestConfigBuilder::resolve_destination_config(const ParsedDestinationConfig& parsed_dest) {
    DestinationConfig resolved_dest;
    if (parsed_dest.device.has_value()) {
        resolved_dest.device = resolve_device_identifier(parsed_dest.device.value(), device_info_provider_);
    }
    resolve_core_config(parsed_dest, resolved_dest);

    resolved_dest.hops = parsed_dest.hops;
    resolved_dest.target_address = parsed_dest.target_address;
    resolved_dest.atomic_inc_address = parsed_dest.atomic_inc_address;
    resolved_dest.domain = parsed_dest.domain;
    resolved_dest.exit_plane = parsed_dest.exit_plane;
    resolved_dest.exit_chip = parsed_dest.exit_chip;

    return resolved_dest;
}

std::vector<TestConfig> TestConfigBuilder::expand_high_level_patterns(ParsedTestConfig& p_config) {
    std::vector<TestConfig> expanded_tests;

    p_config.parametrization_params.reset();  // Clear now-used params before final expansion

    uint32_t max_iterations = 1;

    std::vector<CoreCoord> all_cores = device_info_provider_.get_available_worker_cores();
    uint32_t total_cores = static_cast<uint32_t>(all_cores.size());

    // Check for sender core sweep
    uint32_t sender_core_sweep_iterations = calculate_sender_core_sweep_iterations(p_config.senders, total_cores);
    uint32_t dest_core_sweep_iterations = calculate_dest_core_sweep_iterations(p_config.senders, total_cores);

    // Calculate total iterations from core sweeps
    // If both are present: sender_iterations × dest_iterations different pairs
    // If only one: all to one/one to all cfg
    // If neither: 1 (point to point)
    uint32_t core_sweep_iterations =
        calculate_core_sweep_iterations(p_config, sender_core_sweep_iterations, dest_core_sweep_iterations);
    max_iterations = std::max(max_iterations, core_sweep_iterations);

    if (p_config.patterns) {
        for (const auto& p : p_config.patterns.value()) {
            if (p.iterations.has_value()) {
                max_iterations = std::max(max_iterations, p.iterations.value());
                // Edge Case: If both iterations and all_to_one are supplied, iterations will override the number of
                // iterations set by all_to_one
                if (p.type == "all_to_one") {
                    log_warning(
                        tt::LogTest,
                        "'iterations' specified alongside 'all_to_one' test, `iterations` will be followed instead "
                        "of auto-generating iterations based on number of devices");
                }
            } else if (p.type == "all_to_one") {
                // Dynamically calculate iterations for all_to_one patterns based on number of devices
                uint32_t num_devices = static_cast<uint32_t>(device_info_provider_.get_global_node_ids().size());
                max_iterations = std::max(max_iterations, num_devices);
                log_info(
                    LogTest,
                    "Auto-detected {} iterations for all_to_one pattern in test '{}'",
                    num_devices,
                    p_config.name);
            } else if (p.type == "sequential_all_to_all") {
                // Dynamically calculate iterations for sequential_all_to_all patterns based on the
                // device pairs that survive the requested intra/inter-mesh filter.
                auto all_pairs =
                    this->filter_pairs_by_mesh_scope(this->route_manager_.get_all_to_all_unicast_pairs(), p.mesh_scope);
                uint32_t num_pairs = static_cast<uint32_t>(all_pairs.size());
                max_iterations = std::max(max_iterations, num_pairs);
                log_info(
                    LogTest,
                    "Auto-detected {} iterations for sequential_all_to_all pattern in test '{}'",
                    num_pairs,
                    p_config.name);
            } else if (p.type == "sequential_neighbor_exchange") {
                auto neighbor_pairs =
                    this->filter_pairs_by_mesh_scope(this->route_manager_.get_neighbor_exchange_pairs(), p.mesh_scope);
                uint32_t num_pairs = static_cast<uint32_t>(neighbor_pairs.size());
                max_iterations = std::max(max_iterations, num_pairs);
                log_info(
                    LogTest,
                    "Auto-detected {} iterations for sequential_neighbor_exchange pattern in test '{}'",
                    num_pairs,
                    p_config.name);
            } else if (p.type == "sequential_mesh_passthrough") {
                // One pass per mesh: each mesh takes a turn as the sole sender mesh.
                uint32_t num_meshes = static_cast<uint32_t>(device_info_provider_.get_ordered_mesh_ids().size());
                max_iterations = std::max(max_iterations, num_meshes);
                log_info(
                    LogTest,
                    "Auto-detected {} iterations for sequential_mesh_passthrough pattern in test '{}'",
                    num_meshes,
                    p_config.name);
            }
        }
    }

    if (max_iterations > 1 && p_config.patterns.has_value() && p_config.patterns.value().size() > 1) {
        log_warning(
            LogTest,
            "Test '{}' has multiple high-level patterns and specifies iterations. All patterns will be "
            "expanded "
            "together in each iteration. This may lead to a very large number of connections.",
            p_config.name);
    }

    expanded_tests.reserve(max_iterations);
    for (uint32_t i = 0; i < max_iterations; ++i) {
        ParsedTestConfig iteration_test = p_config;
        iteration_test.patterns.reset();  // Will be expanded into concrete senders.

        // Expand core sweep tests
        const auto [sender_core_idx, dest_core_idx] =
            calculate_core_indices(sender_core_sweep_iterations, dest_core_sweep_iterations, i);

        // If sender core sweep is active, expand sender to one specific core for this iteration based on calculated idx
        // The check for restriction on one sender/receiver was validated before
        std::vector<ParsedSenderConfig> expanded_senders = p_config.senders;
        if (sender_core_sweep_iterations > 0 && sender_core_idx < all_cores.size()) {
            // Core sweep only has one sender
            expanded_senders = expand_sender_core_sweep(expanded_senders[0], all_cores, sender_core_idx);
        }

        // If destination core sweep is active, expand destination to one specific core for this iteration
        if (dest_core_sweep_iterations > 0 && dest_core_idx < all_cores.size()) {
            expanded_senders = expand_dest_core_sweep(expanded_senders[0], all_cores, dest_core_idx);
        }

        iteration_test.senders = expanded_senders;

        // Initialize parametrized_name with original name if empty
        if (iteration_test.parametrized_name.empty()) {
            iteration_test.parametrized_name = iteration_test.name;
        }

        iteration_test.seed = std::uniform_int_distribution<uint32_t>()(this->gen_);

        // Mark core sweep iterations as sequential-like for latency test support
        // This allows latency tests to not err out for too many iterations.
        if (sender_core_sweep_iterations > 0 || dest_core_sweep_iterations > 0) {
            iteration_test.from_sequential_pattern = true;
        }

        // Add line sync pattern expansion if enabled
        if (iteration_test.global_sync) {
            expand_sync_patterns(iteration_test);
        }

        if (p_config.patterns.has_value()) {
            if (!p_config.senders.empty()) {
                TT_FATAL(
                    false,
                    "Test '{}' has both concrete 'senders' and high-level 'patterns' specified. This is ambiguous. "
                    "Please specify one or the other.",
                    p_config.name);
            }

            // If we are in latency test mode, all high-level patterns need to be sequential
            if (p_config.performance_test_mode == PerformanceTestMode::LATENCY) {
                // This is a redundant check; also performed in `validate_latency_test_config`
                bool all_sequential = std::all_of(
                    p_config.patterns.value().begin(), p_config.patterns.value().end(), [](const auto& pattern) {
                        return pattern.is_sequential;
                    });

                // Need to remember this field so we can allow multiple iterations on a latency test in the sequential
                // case
                iteration_test.from_sequential_pattern = all_sequential;
            }

            expand_patterns_into_test(iteration_test, p_config.patterns.value(), i);
        } else if (p_config.defaults.has_value()) {
            // if we have concrete senders, we still need to apply the defaults to them
            for (auto& sender : iteration_test.senders) {
                for (auto& pattern : sender.patterns) {
                    pattern = merge_patterns(p_config.defaults.value(), pattern);
                }
            }
        }

        // The traffic source is a property of the whole sender: one a pattern (or the test defaults) names applies to
        // the sender that pattern belongs to.
        for (auto& sender : iteration_test.senders) {
            for (const auto& pattern : sender.patterns) {
                if (!sender.source.has_value() && pattern.source.has_value()) {
                    sender.source = pattern.source;
                }
            }
            if (!sender.source.has_value() && p_config.defaults.has_value()) {
                sender.source = p_config.defaults->source;
            }
        }

        // Resolve destination hop sentinels (max / full_mcast) from the global mesh shape now that the
        // cluster is available, before any step that reads concrete hop values.
        resolve_hop_sentinels(iteration_test);

        // After patterns are expanded, duplicate senders for different links if specified
        if (!expand_link_duplicates(iteration_test)) {
            // Test was skipped due to insufficient routing planes, continue to next iteration
            continue;
        }

        // After patterns are expanded, resolve any missing params based on policy
        resolve_missing_params(iteration_test);

        // Streams become one ordinary pattern per segment, so every later pass sees plain patterns.
        expand_streams(iteration_test);

        // After expansion and resolution, apply universal transformations like mcast splitting.
        split_all_unicast_or_multicast_patterns(iteration_test);

        // In benchmark mode, ensure each sender feeds exactly one fabric connection
        // by splitting senders with patterns going to different routing directions.
        split_senders_by_direction_for_benchmark(iteration_test);

        // Convert to resolved TestConfig
        TestConfig resolved_test = resolve_test_config(iteration_test, i);

        validate_test(resolved_test);
        expanded_tests.push_back(resolved_test);
    }
    return expanded_tests;
}

std::vector<ParsedSenderConfig> TestConfigBuilder::expand_sender_core_sweep(
    const ParsedSenderConfig& input_sender,
    const std::vector<tt::tt_metal::CoreCoord>& all_cores,
    uint32_t sender_core_idx) {
    ParsedSenderConfig expanded_sender = input_sender;
    if (is_core_sweep_config(input_sender.core)) {
        expanded_sender.core = all_cores[sender_core_idx];
    }
    return {expanded_sender};
}

std::vector<ParsedSenderConfig> TestConfigBuilder::expand_dest_core_sweep(
    const ParsedSenderConfig& input_sender,
    const std::vector<tt::tt_metal::CoreCoord>& all_cores,
    uint32_t dest_core_idx) {
    // Use the already-expanded senders if sender sweep was active, else use original
    ParsedSenderConfig expanded_sender = input_sender;
    auto& target_pattern = expanded_sender.patterns[0];

    bool is_sweep_target = false;
    if (target_pattern.destination.has_value()) {
        const auto& dest_config = target_pattern.destination.value();
        if (dest_config.core.has_value()) {
            if (is_core_sweep_config(dest_config.core)) {
                is_sweep_target = true;
            }
        }
    }

    if (is_sweep_target) {
        target_pattern.destination->core = all_cores[dest_core_idx];
    }

    return {expanded_sender};
}

std::pair<uint32_t, uint32_t> TestConfigBuilder::calculate_core_indices(
    uint32_t sender_core_sweep_iterations, uint32_t dest_core_sweep_iterations, uint32_t test_iteration) {
    std::pair<uint32_t, uint32_t> core_indices{0, 0};
    if (sender_core_sweep_iterations > 0 && dest_core_sweep_iterations > 0) {
        // Both sweeps: outer loop is sender, inner loop is destination
        core_indices.first = test_iteration / dest_core_sweep_iterations;
        core_indices.second = test_iteration % dest_core_sweep_iterations;
    } else if (sender_core_sweep_iterations > 0) {
        core_indices.first = test_iteration;
    } else if (dest_core_sweep_iterations > 0) {
        core_indices.second = test_iteration;
    }
    return core_indices;
}

uint32_t TestConfigBuilder::calculate_sender_core_sweep_iterations(
    const std::vector<ParsedSenderConfig>& senders, uint32_t total_cores) {
    uint32_t sender_core_sweep_iterations = 0;
    for (const auto& sender : senders) {
        if (is_core_sweep_config(sender.core)) {
            sender_core_sweep_iterations = total_cores;
            log_info(LogTest, "Sender core sweep detected: {} cores (core: all)", total_cores);
            break;
        }
    }
    return sender_core_sweep_iterations;
}

uint32_t TestConfigBuilder::calculate_dest_core_sweep_iterations(
    const std::vector<ParsedSenderConfig>& senders, uint32_t total_cores) {
    uint32_t dest_core_sweep_iterations = 0;
    for (const auto& sender : senders) {
        for (const auto& pattern : sender.patterns) {
            if (pattern.destination.has_value() && is_core_sweep_config(pattern.destination->core)) {
                dest_core_sweep_iterations = total_cores;
                log_info(LogTest, "Destination core sweep detected: {} cores (core: all)", total_cores);
                break;
            }
        }
        if (dest_core_sweep_iterations > 0) {
            break;
        }
    }
    return dest_core_sweep_iterations;
}

uint32_t TestConfigBuilder::calculate_core_sweep_iterations(
    const ParsedTestConfig& p_config, uint32_t sender_core_sweep_iterations, uint32_t dest_core_sweep_iterations) {
    uint32_t core_sweep_iterations = 1;

    bool sender_core_sweep = false, dest_core_sweep = false;
    if (sender_core_sweep_iterations > 0) {
        sender_core_sweep = true;
    }
    if (dest_core_sweep_iterations > 0) {
        dest_core_sweep = true;
    }

    if (sender_core_sweep && dest_core_sweep) {
        core_sweep_iterations = sender_core_sweep_iterations * dest_core_sweep_iterations;
    } else if (sender_core_sweep) {
        core_sweep_iterations = sender_core_sweep_iterations;
    } else if (dest_core_sweep) {
        core_sweep_iterations = dest_core_sweep_iterations;
    }

    log_info(LogTest, "Test '{}': Total core sweep iterations: {}", p_config.name, core_sweep_iterations);
    return core_sweep_iterations;
}

std::vector<ParsedTestConfig> TestConfigBuilder::expand_parametrizations(const ParsedTestConfig& raw_config) {
    std::vector<ParsedTestConfig> parametrized_configs;
    parametrized_configs.push_back(raw_config);

    // Resolve fabric_setup.num_links: max now that the cluster is available.
    if (parametrized_configs.back().fabric_setup.num_links_max) {
        parametrized_configs.back().fabric_setup.num_links = route_manager_.get_max_num_links();
    }

    if (raw_config.parametrization_params.has_value()) {
        // Resolve parametrization_params.num_links: all to [1 .. platform max] now that the cluster is available.
        ParametrizationOptionsMap resolved_params = raw_config.parametrization_params.value();
        if (auto it = resolved_params.find("num_links"); it != resolved_params.end()) {
            auto& values = std::get<std::vector<uint32_t>>(it->second);
            if (values.size() == 1 && values.front() == kNumLinksAll) {
                values.clear();
                for (uint32_t n = 1; n <= route_manager_.get_max_num_links(); ++n) {
                    values.push_back(n);
                }
            }
        }
        for (const auto& [param_name, values_variant] : resolved_params) {
            std::vector<ParsedTestConfig> next_level_configs;

            // Pre-calculate total size to avoid reallocations
            size_t total_new_configs = 0;
            if (std::holds_alternative<std::vector<std::string>>(values_variant)) {
                const auto& values = std::get<std::vector<std::string>>(values_variant);
                total_new_configs = parametrized_configs.size() * values.size();
            } else if (std::holds_alternative<std::vector<uint32_t>>(values_variant)) {
                const auto& values = std::get<std::vector<uint32_t>>(values_variant);
                total_new_configs = parametrized_configs.size() * values.size();
            }
            next_level_configs.reserve(total_new_configs);

            for (const auto& current_config : parametrized_configs) {
                // Handle string-based parameters
                if (std::holds_alternative<std::vector<std::string>>(values_variant)) {
                    const auto& values = std::get<std::vector<std::string>>(values_variant);
                    for (const auto& value : values) {
                        next_level_configs.emplace_back(current_config);
                        auto& next_config = next_level_configs.back();
                        // Explicitly preserve performance_test_mode
                        next_config.performance_test_mode = current_config.performance_test_mode;

                        // Initialize parametrized_name with original name if empty
                        if (next_config.parametrized_name.empty()) {
                            next_config.parametrized_name = next_config.name;
                        }
                        // Update parametrized name to include parameter name and value
                        detail::append_with_separator(next_config.parametrized_name, "_", param_name, value);

                        ParsedTrafficPatternConfig param_default;
                        if (param_name == "ftype") {
                            param_default.ftype = detail::chip_send_type_mapper.from_string(value, "ftype");
                        }
                        next_config.defaults = merge_patterns(
                            current_config.defaults.value_or(ParsedTrafficPatternConfig{}), param_default);
                    }
                }
                // Handle ntype parameters (plain names or maps with options)
                else if (std::holds_alternative<std::vector<NocSendTypeSpec>>(values_variant)) {
                    const auto& values = std::get<std::vector<NocSendTypeSpec>>(values_variant);
                    for (const auto& value : values) {
                        next_level_configs.emplace_back(current_config);
                        auto& next_config = next_level_configs.back();
                        // Explicitly preserve performance_test_mode
                        next_config.performance_test_mode = current_config.performance_test_mode;

                        // Initialize parametrized_name with original name if empty
                        if (next_config.parametrized_name.empty()) {
                            next_config.parametrized_name = next_config.name;
                        }
                        // Update parametrized name to include parameter name and value
                        detail::append_with_separator(
                            next_config.parametrized_name, "_", param_name, detail::noc_send_type_spec_name(value));

                        ParsedTrafficPatternConfig param_default;
                        param_default.ntype = value;
                        next_config.defaults = merge_patterns(
                            current_config.defaults.value_or(ParsedTrafficPatternConfig{}), param_default);
                    }
                }
                // Handle integer-based parameters
                else if (std::holds_alternative<std::vector<uint32_t>>(values_variant)) {
                    const auto& values = std::get<std::vector<uint32_t>>(values_variant);
                    for (const auto& value : values) {
                        next_level_configs.emplace_back(current_config);
                        auto& next_config = next_level_configs.back();
                        // Explicitly preserve performance_test_mode
                        next_config.performance_test_mode = current_config.performance_test_mode;

                        // Initialize parametrized_name with original name if empty
                        if (next_config.parametrized_name.empty()) {
                            next_config.parametrized_name = next_config.name;
                        }
                        // Update parametrized name to include parameter name and value
                        detail::append_with_separator(
                            next_config.parametrized_name, "_", param_name, std::to_string(value));

                        if (param_name == "num_links") {
                            // num_links is part of fabric_setup, not traffic pattern defaults
                            next_config.fabric_setup.num_links = value;
                        } else {
                            ParsedTrafficPatternConfig param_default;
                            if (param_name == "size") {
                                param_default.size = value;
                            } else if (param_name == "num_packets") {
                                param_default.num_packets = value;
                            }
                            next_config.defaults = merge_patterns(
                                current_config.defaults.value_or(ParsedTrafficPatternConfig{}), param_default);
                        }
                    }
                }
            }
            // Move the newly generated configs to be the input for the next parameter loop.
            parametrized_configs = std::move(next_level_configs);
        }
    }
    return parametrized_configs;
}

void TestConfigBuilder::validate_pattern(
    const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const {
    // 1. Validate destination ambiguity
    TT_FATAL(
        pattern.destination.has_value(),
        "Test '{}': Pattern is missing a destination. This should have been resolved by the builder.",
        test.name);
    const auto& dest = pattern.destination.value();
    TT_FATAL(
        !(dest.device.has_value() && dest.hops.has_value()),
        "Test '{}': A pattern's destination cannot have both 'device' and 'hops' specified.",
        test.name);
    TT_FATAL(
        dest.device.has_value() || dest.hops.has_value(),
        "Test '{}': A pattern's destination must specify either a 'device' or 'hops'.",
        test.name);

    // 2. Validate atomic-related fields
    if (pattern.ntype.has_value() && pattern.ntype->type == NocSendType::NOC_UNICAST_WRITE) {
        TT_FATAL(
            !pattern.atomic_inc_val.has_value(),
            "Test '{}': 'atomic_inc_val' should not be specified for 'unicast_write' ntype.",
            test.name);
        TT_FATAL(
            !pattern.flush.has_value(),
            "Test '{}': 'flush' should not be specified for 'unicast_write' ntype.",
            test.name);
    }
    if (pattern.ntype.has_value()) {
        const auto& ntype = pattern.ntype.value();
        const bool options_match_type = std::holds_alternative<std::monostate>(ntype.options) ||
                                        (std::holds_alternative<ScatterWriteOptions>(ntype.options) &&
                                         ntype.type == NocSendType::NOC_UNICAST_SCATTER_WRITE) ||
                                        (std::holds_alternative<FusedAtomicIncOptions>(ntype.options) &&
                                         ntype.type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC);
        TT_FATAL(
            options_match_type,
            "Test '{}': ntype options '{}' do not belong to ntype {}.",
            test.name,
            noc_send_type_label(ntype),
            ntype.type);
    }
    const bool fused_write_atomic_inc =
        pattern.ntype.has_value() && (pattern.ntype->type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC ||
                                      (pattern.ntype->type == NocSendType::NOC_UNICAST_SCATTER_WRITE &&
                                       pattern.ntype->options_or_default<ScatterWriteOptions>().atomic_inc));
    if (fused_write_atomic_inc && pattern.atomic_inc_val.has_value()) {
        // The receiver validates a packet once the semaphore reaches its expected value, which a zero increment
        // satisfies before any payload arrives.
        TT_FATAL(
            pattern.atomic_inc_val.value() > 0,
            "Test '{}': 'atomic_inc_val' must be positive for a fused write + atomic inc.",
            test.name);
    }
    if (pattern.ntype.has_value() && pattern.ntype->type == NocSendType::NOC_UNICAST_SCATTER_WRITE &&
        pattern.ntype->options_or_default<ScatterWriteOptions>().atomic_inc && pattern.atomic_inc_val.has_value()) {
        // The fused scatter header carries the increment in a 16-bit chunk-size field.
        TT_FATAL(
            pattern.atomic_inc_val.value() <= std::numeric_limits<uint16_t>::max(),
            "Test '{}': 'atomic_inc_val' {} does not fit the 16-bit increment of a scatter write with 'atomic_inc'.",
            test.name,
            pattern.atomic_inc_val.value());
    }

    // 3. Validate payload size. The host_rdma service splits a request into packets itself.
    if (sender.is_host_rdma()) {
        validate_host_rdma_pattern(pattern, sender, test);
    } else if (pattern.size.has_value()) {
        const uint32_t max_payload_size = this->device_info_provider_.get_max_payload_size_bytes();
        TT_FATAL(
            pattern.size.value() <= max_payload_size,
            "Test '{}': Payload size {} exceeds the maximum of {} bytes",
            test.name,
            pattern.size.value(),
            max_payload_size);
    }
}

void TestConfigBuilder::validate_host_rdma_pattern(
    const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const {
    TT_FATAL(
        test.fabric_setup.host_rdma,
        "Test '{}': 'source: host_rdma' on device {} needs 'host_rdma: true' in fabric_setup.",
        test.name,
        sender.device);
    TT_FATAL(
        pattern.ftype.has_value() && pattern.ftype.value() == ChipSendType::CHIP_UNICAST,
        "Test '{}': 'source: host_rdma' on device {} supports 'ftype: unicast' only.",
        test.name,
        sender.device);
    // One request is one receiver packet: a write whose completion adds to the receiver's counter.
    TT_FATAL(
        pattern.ntype.has_value() && pattern.ntype->type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC,
        "Test '{}': 'source: host_rdma' on device {} supports 'ntype: fused_atomic_inc' only.",
        test.name,
        sender.device);
    TT_FATAL(
        pattern.size.has_value() && pattern.size.value() > 0 && pattern.size.value() % 16 == 0,
        "Test '{}': a host_rdma request size must be a positive multiple of 16 bytes, got {}.",
        test.name,
        pattern.size.value_or(0));
    // A scheduled flow (exp 09) runs in benchmark mode: the host posts on the schedule, not on the receiver's checks.
    // An unscheduled flow runs in validation mode; 'skip_packet_validation' is supported there: it builds the receiver
    // without its payload check and measures nothing.
    TT_FATAL(
        pattern.rdma_schedule.has_value() ? test.performance_test_mode == PerformanceTestMode::BANDWIDTH
                                          : test.performance_test_mode == PerformanceTestMode::NONE,
        "Test '{}': unscheduled 'source: host_rdma' runs in validation mode only, and a 'schedule' in benchmark mode "
        "only.",
        test.name);
    // Sync gates device sender kernels only; a host_rdma flow's stimulus/poster core is not one, and its receiver
    // counts itself in the start gate like any receiver (exp 09 pre-phase-B review). A scheduled flow is held by the
    // beacon instead. Unscheduled (validation) flows stay sync-free, as tested on the branch.
    TT_FATAL(
        !test.global_sync || pattern.rdma_schedule.has_value(),
        "Test '{}': unscheduled 'source: host_rdma' is not supported with 'sync: true'.",
        test.name);
    TT_FATAL(!sender.use_vc2(), "Test '{}': 'source: host_rdma' requests travel on VC0, not 'vc_id: 2'.", test.name);
    // The service picks the router toward a destination itself, so a flow cannot be put on a chosen link.
    TT_FATAL(
        test.fabric_setup.num_links == 1 && sender.link_id == 0,
        "Test '{}': 'source: host_rdma' supports 'num_links: 1' and link 0 only (got num_links {}, link {}).",
        test.name,
        test.fabric_setup.num_links,
        sender.link_id);
    // The host counts completed requests in the receiver's 32-bit counter, which every request adds atomic_inc_val
    // to (1 when unset).
    const uint32_t atomic_inc_val = pattern.atomic_inc_val.value_or(1);
    const uint64_t total_increment = static_cast<uint64_t>(pattern.num_packets.value_or(0)) * atomic_inc_val;
    TT_FATAL(
        total_increment <= std::numeric_limits<uint32_t>::max(),
        "Test '{}': {} host_rdma requests with 'atomic_inc_val: {}' overflow the receiver's 32-bit counter.",
        test.name,
        pattern.num_packets.value_or(0),
        atomic_inc_val);
}

void TestConfigBuilder::validate_chip_unicast(
    const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const {
    TT_FATAL(
        pattern.destination.has_value() &&
            (pattern.destination->device.has_value() || pattern.destination->hops.has_value()),
        "Test '{}': Unicast pattern for sender on device {} is missing a destination device or hops.",
        test.name,
        sender.device);

    // exp 14: a destination in another domain may have the sender's coordinates (each domain numbers its own chips).
    const bool same_domain =
        pattern.destination->domain.value_or(sender.domain.value_or(0)) == sender.domain.value_or(0);
    if (pattern.destination->device.has_value() && same_domain) {
        TT_FATAL(
            sender.device != pattern.destination->device.value(),
            "Test '{}': Sender on device {} cannot have itself as a destination.",
            test.name,
            sender.device);
    }

    TT_FATAL(
        !pattern.mcast_start_hops.has_value(),
        "Test '{}': 'mcast_start_hops' cannot be specified for a 'unicast' ftype pattern.",
        test.name);
}

void TestConfigBuilder::validate_chip_multicast(
    const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const {
    TT_FATAL(
        pattern.destination.has_value() && pattern.destination->hops.has_value(),
        "Test '{}': Multicast pattern for sender on device {} must have a destination specified by 'hops'.",
        test.name,
        sender.device);
    TT_FATAL(
        test.fabric_setup.topology != tt::tt_fabric::Topology::NeighborExchange,
        "Test '{}': Multicast pattern is not supported for NeighborExchange topology.",
        test.name);
}

void TestConfigBuilder::validate_sync_pattern(
    const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const {
    TT_FATAL(
        pattern.destination.has_value() && pattern.destination->hops.has_value(),
        "Test '{}': Line sync pattern for sender on device {} must have destination specified by 'hops'.",
        test.name,
        sender.device);

    // Z-link sync packets are CHIP_UNICAST regardless of topology because Z is an
    // inter-mesh hop that cannot be combined with N/S/E/W multicast trees.
    const auto& hops = pattern.destination->hops.value();
    const auto z_it = hops.find(RoutingDirection::Z);
    const bool is_z_sync = (z_it != hops.end()) && (z_it->second > 0);

    if (test.fabric_setup.topology == tt::tt_fabric::Topology::NeighborExchange || is_z_sync) {
        TT_FATAL(
            pattern.ftype.has_value() && pattern.ftype.value() == ChipSendType::CHIP_UNICAST,
            "Test '{}': Line sync pattern for sender on device {} must use CHIP_UNICAST for NeighborExchange "
            "topology (or for Z-link sync packets).",
            test.name,
            sender.device);
    } else {
        TT_FATAL(
            pattern.ftype.has_value() && pattern.ftype.value() == ChipSendType::CHIP_MULTICAST,
            "Test '{}': Line sync pattern for sender on device {} must use CHIP_MULTICAST.",
            test.name,
            sender.device);
    }

    TT_FATAL(
        pattern.ntype.has_value() && pattern.ntype->type == NocSendType::NOC_UNICAST_ATOMIC_INC,
        "Test '{}': Line sync pattern for sender on device {} must use NOC_UNICAST_ATOMIC_INC.",
        test.name,
        sender.device);

    TT_FATAL(
        pattern.size.has_value() && pattern.size.value() == 0,
        "Test '{}': Line sync pattern for sender on device {} must have size 0 (no payload).",
        test.name,
        sender.device);

    TT_FATAL(
        pattern.num_packets.has_value() && pattern.num_packets.value() == 1,
        "Test '{}': Line sync pattern for sender on device {} must have num_packets 1.",
        test.name,
        sender.device);
}

void TestConfigBuilder::validate_test(const TestConfig& test) const {
    for (const auto& sender : test.senders) {
        for (const auto& pattern : sender.patterns) {
            validate_pattern(pattern, sender, test);

            if (pattern.ftype.value() == ChipSendType::CHIP_UNICAST) {
                validate_chip_unicast(pattern, sender, test);
            } else if (pattern.ftype.value() == ChipSendType::CHIP_MULTICAST) {
                validate_chip_multicast(pattern, sender, test);
            }
        }
    }

    // Validate line sync patterns if present
    if (test.global_sync) {
        for (const auto& sync_config : test.sync_configs) {
            const auto& sync_sender = sync_config.sender_config;
            for (const auto& sync_pattern : sync_sender.patterns) {
                validate_sync_pattern(sync_pattern, sync_sender, test);
            }
        }
    }

    if (test.fabric_setup.topology == tt::tt_fabric::Topology::Linear) {
        for (const auto& sender : test.senders) {
            for (const auto& pattern : sender.patterns) {
                if (pattern.destination->device.has_value()) {
                    TT_FATAL(
                        this->route_manager_.are_devices_linear({sender.device, pattern.destination->device.value()}),
                        "For a 'Linear' topology, all specified devices must be in the same row or column. Test: "
                        "{}",
                        test.name);
                }
            }
        }
    }

    validate_stream_senders(test);
}

void TestConfigBuilder::validate_stream_senders(const TestConfig& test) const {
    const bool has_stream = std::any_of(
        test.senders.begin(), test.senders.end(), [](const auto& sender) { return sender.stream.has_value(); });
    if (!has_stream) {
        return;
    }

    TT_FATAL(
        test.performance_test_mode != PerformanceTestMode::LATENCY,
        "Test '{}': streams don't support latency_test_mode",
        test.name);

    for (const auto& sender : test.senders) {
        if (sender.stream.has_value()) {
            TT_FATAL(
                sender.stream->counts.size() == sender.patterns.size(),
                "Test '{}': stream program has {} entries for {} patterns",
                test.name,
                sender.stream->counts.size(),
                sender.patterns.size());
            TT_FATAL(
                sender.stream->idle_after.empty() || sender.stream->idle_after.size() == sender.patterns.size(),
                "Test '{}': stream program has {} idle entries for {} patterns",
                test.name,
                sender.stream->idle_after.size(),
                sender.patterns.size());
        }
    }

    // The benchmark send path drives the router adapter directly, so it can't go through a mux.
    const bool benchmark_mode =
        test.performance_test_mode == PerformanceTestMode::BANDWIDTH || test.skip_packet_validation;
    if (!benchmark_mode) {
        return;
    }
    TT_FATAL(
        !test.enable_flow_control,
        "Test '{}': streams can't combine benchmark mode with enable_flow_control, because flow control puts a mux "
        "in front of the router",
        test.name);

    // A router has one worker channel, and without a mux only one sender core can feed it.
    const auto routers_of = [&](const SenderConfig& sender) {
        std::set<std::pair<RoutingDirection, uint32_t>> routers;
        for (const auto& pattern : sender.patterns) {
            const auto& dest = pattern.destination.value();
            const RoutingDirection direction =
                dest.hops.has_value() ? route_manager_.get_forwarding_direction(dest.hops.value())
                                      : route_manager_.get_forwarding_direction(sender.device, dest.device.value());
            routers.insert({direction, sender.link_id});
        }
        return routers;
    };
    for (size_t i = 0; i < test.senders.size(); ++i) {
        const auto& stream_sender = test.senders[i];
        if (!stream_sender.stream.has_value()) {
            continue;
        }
        const auto stream_routers = routers_of(stream_sender);
        for (size_t j = 0; j < test.senders.size(); ++j) {
            const auto& other = test.senders[j];
            // A host_rdma flow is sent by the service through the router's own host_rdma channel, not the worker
            // channel, and runs on a core of its own (allocated, not pinned). exp 25 (ISSUES #25): each domain numbers
            // its own chips, so senders in different domains never share a router or a core.
            if (j == i || other.device != stream_sender.device || other.is_host_rdma() ||
                other.domain.value_or(0) != stream_sender.domain.value_or(0)) {
                continue;
            }
            const bool same_core = stream_sender.core.has_value() && other.core == stream_sender.core;
            TT_FATAL(
                !same_core,
                "Test '{}': a stream sender on device {} shares core {} with another sender",
                test.name,
                stream_sender.device,
                stream_sender.core.value());
            for (const auto& router : routers_of(other)) {
                TT_FATAL(
                    !stream_routers.contains(router),
                    "Test '{}': in benchmark mode two senders on device {} use the same router (direction {}, link "
                    "{}). A router has one worker channel; load it from one sender, or add forwarded traffic from "
                    "another chip.",
                    test.name,
                    stream_sender.device,
                    router.first,
                    router.second);
            }
        }
    }
}

void TestConfigBuilder::expand_patterns_into_test(
    ParsedTestConfig& test, const std::vector<HighLevelPatternConfig>& patterns, uint32_t iteration_idx) {
    const auto& test_defaults = test.defaults.value_or(ParsedTrafficPatternConfig{});

    for (const auto& pattern : patterns) {
        if (pattern.iterations.has_value() && iteration_idx >= pattern.iterations.value()) {
            continue;
        }

        // Fold per-pattern overrides into the config passed to expanders.
        ParsedTrafficPatternConfig defaults = test_defaults;
        if (pattern.vc_id.has_value()) {
            defaults.vc_id = pattern.vc_id;
        }

        if (pattern.type == "all_to_all") {
            if (defaults.ftype == ChipSendType::CHIP_UNICAST) {
                expand_one_or_all_to_all_unicast(test, defaults, HighLevelTrafficPattern::AllToAll, pattern.mesh_scope);
            } else {
                expand_one_or_all_to_all_multicast(
                    test, defaults, HighLevelTrafficPattern::AllToAll, pattern.mesh_scope);
            }
        } else if (pattern.type == "one_to_all") {
            if (defaults.ftype == ChipSendType::CHIP_UNICAST) {
                expand_one_or_all_to_all_unicast(test, defaults, HighLevelTrafficPattern::OneToAll, pattern.mesh_scope);
            } else {
                expand_one_or_all_to_all_multicast(
                    test, defaults, HighLevelTrafficPattern::OneToAll, pattern.mesh_scope);
            }
        } else if (pattern.type == "all_to_one") {
            expand_all_to_one_unicast(test, defaults, iteration_idx);
        } else if (pattern.type == "all_to_one_random") {
            expand_all_to_one_random_unicast(test, defaults);
        } else if (pattern.type == "full_device_random_pairing") {
            expand_full_device_random_pairing(test, defaults);
        } else if (pattern.type == "unidirectional_linear") {
            expand_unidirectional_linear_unicast_or_multicast(test, defaults);
        } else if (pattern.type == "full_ring" || pattern.type == "half_ring") {
            HighLevelTrafficPattern pattern_type =
                detail::high_level_traffic_pattern_mapper.from_string(pattern.type, "HighLevelTrafficPattern");
            expand_full_or_half_ring_unicast_or_multicast(test, defaults, pattern_type);
        } else if (pattern.type == "all_devices_uniform_pattern") {
            expand_all_devices_uniform_pattern(test, defaults);
        } else if (pattern.type == "neighbor_exchange") {
            expand_neighbor_exchange(test, defaults, pattern.mesh_scope);
        } else if (pattern.type == "sequential_all_to_all") {
            expand_sequential_all_to_all_unicast(test, defaults, iteration_idx, pattern.mesh_scope);
        } else if (pattern.type == "sequential_mesh_passthrough") {
            expand_sequential_mesh_passthrough(test, defaults, iteration_idx, pattern.mesh_scope);
        } else if (pattern.type == "sequential_neighbor_exchange") {
            expand_sequential_neighbor_exchange(test, defaults, iteration_idx, pattern.mesh_scope);
        } else {
            TT_THROW("Unsupported pattern type: {}", pattern.type);
        }
    }
}

std::vector<std::pair<FabricNodeId, FabricNodeId>> TestConfigBuilder::filter_pairs_by_mesh_scope(
    const std::vector<std::pair<FabricNodeId, FabricNodeId>>& all_pairs, MeshTrafficScope mesh_scope) const {
    // On single-mesh systems every pair is intra-mesh, so adjacency filtering does not apply.
    if (!device_info_provider_.is_multi_mesh()) {
        if (mesh_scope == MeshTrafficScope::INTER_MESH) {
            log_warning(
                LogTest, "mesh_scope 'inter_mesh' requested on a single-mesh system; no inter-mesh pairs exist.");
            return {};
        }
        return all_pairs;
    }

    const auto mesh_adjacency_map = device_info_provider_.get_mesh_adjacency_map();
    std::vector<std::pair<FabricNodeId, FabricNodeId>> filtered_pairs;
    filtered_pairs.reserve(all_pairs.size());
    for (const auto& pair : all_pairs) {
        const MeshId src_mesh_id = pair.first.mesh_id;
        const MeshId dst_mesh_id = pair.second.mesh_id;
        const bool same_mesh = (src_mesh_id == dst_mesh_id);
        bool dst_is_adjacent = false;
        auto it = mesh_adjacency_map.find(src_mesh_id);
        if (it != mesh_adjacency_map.end()) {
            dst_is_adjacent = it->second.contains(dst_mesh_id);
        }

        bool keep = false;
        switch (mesh_scope) {
            case MeshTrafficScope::INTRA_MESH: keep = same_mesh; break;
            case MeshTrafficScope::INTER_MESH: keep = (!same_mesh && dst_is_adjacent); break;
            case MeshTrafficScope::ALL:
            default: keep = (same_mesh || dst_is_adjacent); break;
        }
        if (keep) {
            filtered_pairs.push_back(pair);
        }
    }
    return filtered_pairs;
}

void TestConfigBuilder::expand_one_or_all_to_all_unicast(
    ParsedTestConfig& test,
    const ParsedTrafficPatternConfig& base_pattern,
    HighLevelTrafficPattern pattern_type,
    MeshTrafficScope mesh_scope) {
    log_debug(
        LogTest,
        "Expanding {}_unicast pattern for test: {}",
        (pattern_type == HighLevelTrafficPattern::OneToAll) ? "one_to_all" : "all_to_all",
        test.name);
    std::vector<std::pair<FabricNodeId, FabricNodeId>> all_pairs = this->route_manager_.get_all_to_all_unicast_pairs();

    if (pattern_type == HighLevelTrafficPattern::OneToAll) {
        TT_FATAL(!all_pairs.empty(), "Cannot expand one_to_all_unicast because no device pairs were found.");

        // Get the first device as the single sender
        FabricNodeId first_device = all_pairs[0].first;

        // Filter pairs to only include those with the first device as sender
        std::vector<std::pair<FabricNodeId, FabricNodeId>> filtered_pairs;
        for (const auto& pair : all_pairs) {
            if (pair.first == first_device) {
                filtered_pairs.push_back(pair);
            }
        }
        filtered_pairs = this->filter_pairs_by_mesh_scope(filtered_pairs, mesh_scope);
        add_senders_from_pairs(test, filtered_pairs, base_pattern);
    } else {
        auto filtered_pairs = this->filter_pairs_by_mesh_scope(all_pairs, mesh_scope);
        if (device_info_provider_.is_multi_mesh() || mesh_scope != MeshTrafficScope::ALL) {
            log_info(
                LogTest,
                "all_to_all (mesh_scope={}): filtered {} pairs to {} pairs",
                detail::mesh_scope_mapper.to_string(mesh_scope, "MeshTrafficScope"),
                all_pairs.size(),
                filtered_pairs.size());
        }
        add_senders_from_pairs(test, filtered_pairs, base_pattern);
    }
}

void TestConfigBuilder::expand_all_to_one_unicast(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern, uint32_t iteration_idx) {
    log_debug(LogTest, "Expanding all_to_one_unicast pattern for test: {} (iteration {})", test.name, iteration_idx);
    auto filtered_pairs = this->route_manager_.get_all_to_one_unicast_pairs(iteration_idx);
    if (!filtered_pairs.empty()) {
        add_senders_from_pairs(test, filtered_pairs, base_pattern);
    }
}

void TestConfigBuilder::expand_all_to_one_random_unicast(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern) {
    log_debug(LogTest, "Expanding all_to_one_unicast pattern for test: {}", test.name);
    uint32_t index = get_random_in_range(0, device_info_provider_.get_global_node_ids().size() - 1);
    auto filtered_pairs = this->route_manager_.get_all_to_one_unicast_pairs(index);
    add_senders_from_pairs(test, filtered_pairs, base_pattern);
}

void TestConfigBuilder::expand_full_device_random_pairing(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern) {
    log_debug(LogTest, "Expanding full_device_random_pairing pattern for test: {}", test.name);
    auto random_pairs = this->route_manager_.get_full_device_random_pairs(this->gen_);
    add_senders_from_pairs(test, random_pairs, base_pattern);
}

void TestConfigBuilder::expand_sequential_all_to_all_unicast(
    ParsedTestConfig& test,
    const ParsedTrafficPatternConfig& base_pattern,
    uint32_t iteration_idx,
    MeshTrafficScope mesh_scope) {
    log_debug(
        LogTest,
        "Expanding sequential_all_to_all_unicast pattern for test: {} (iteration {})",
        test.name,
        iteration_idx);

    auto all_pairs = this->filter_pairs_by_mesh_scope(this->route_manager_.get_all_to_all_unicast_pairs(), mesh_scope);

    if (all_pairs.empty()) {
        log_warning(LogTest, "No valid pairs found for sequential_all_to_all pattern");
        return;
    }

    // Select only the pair for this iteration
    if (iteration_idx < all_pairs.size()) {
        std::vector<std::pair<FabricNodeId, FabricNodeId>> single_pair = {all_pairs[iteration_idx]};
        add_senders_from_pairs(test, single_pair, base_pattern);
    } else {
        TT_THROW(
            "Iteration index {} exceeds number of available device pairs {} for sequential_all_to_all pattern",
            iteration_idx,
            all_pairs.size());
    }
}

void TestConfigBuilder::expand_sequential_mesh_passthrough(
    ParsedTestConfig& test,
    const ParsedTrafficPatternConfig& base_pattern,
    uint32_t iteration_idx,
    MeshTrafficScope mesh_scope) {
    log_debug(
        LogTest,
        "Expanding sequential_mesh_passthrough pattern (mesh_scope={}) for test: {} (iteration {})",
        detail::mesh_scope_mapper.to_string(mesh_scope, "MeshTrafficScope"),
        test.name,
        iteration_idx);

    if (!device_info_provider_.is_multi_mesh()) {
        log_warning(
            LogTest, "sequential_mesh_passthrough requires a multi-mesh system; no inter-mesh traffic to generate.");
        return;
    }

    const auto ordered_meshes = device_info_provider_.get_ordered_mesh_ids();
    if (iteration_idx >= ordered_meshes.size()) {
        TT_THROW(
            "Iteration index {} exceeds number of meshes {} for sequential_mesh_passthrough pattern",
            iteration_idx,
            ordered_meshes.size());
    }
    const tt::tt_fabric::MeshId sender_mesh = ordered_meshes[iteration_idx];

    // Keep only pairs whose source is in the sender mesh for this pass, then apply mesh_scope on the
    // destination side. INTER_MESH/ALL deliberately include non-adjacent meshes (unlike
    // filter_pairs_by_mesh_scope) so far meshes are reached via pass-through hops.
    const auto all_pairs = this->route_manager_.get_all_to_all_unicast_pairs();
    std::vector<std::pair<FabricNodeId, FabricNodeId>> sender_mesh_pairs;
    sender_mesh_pairs.reserve(all_pairs.size());
    for (const auto& pair : all_pairs) {
        if (pair.first.mesh_id != sender_mesh) {
            continue;
        }
        const bool same_mesh = (pair.second.mesh_id == sender_mesh);
        bool keep = false;
        switch (mesh_scope) {
            case MeshTrafficScope::INTRA_MESH: keep = same_mesh; break;
            case MeshTrafficScope::INTER_MESH: keep = !same_mesh; break;
            case MeshTrafficScope::ALL:
            default: keep = true; break;
        }
        if (keep) {
            sender_mesh_pairs.push_back(pair);
        }
    }

    if (sender_mesh_pairs.empty()) {
        log_warning(
            LogTest,
            "No pairs found for sender mesh {} (mesh_scope={}) in sequential_mesh_passthrough pattern",
            sender_mesh,
            detail::mesh_scope_mapper.to_string(mesh_scope, "MeshTrafficScope"));
        return;
    }

    log_info(
        LogTest,
        "sequential_mesh_passthrough iteration {}: sender mesh {} (mesh_scope={}) -> {} pairs",
        iteration_idx,
        sender_mesh,
        detail::mesh_scope_mapper.to_string(mesh_scope, "MeshTrafficScope"),
        sender_mesh_pairs.size());

    add_senders_from_pairs(test, sender_mesh_pairs, base_pattern);
}

bool TestConfigBuilder::should_skip_test_for_disabled_mesh_passthrough(const ParsedTestConfig& test_config) const {
    if (!test_config.patterns.has_value()) {
        return false;
    }
    const bool uses_passthrough =
        std::any_of(test_config.patterns.value().begin(), test_config.patterns.value().end(), [](const auto& pattern) {
            return pattern.type == "sequential_mesh_passthrough";
        });
    if (!uses_passthrough) {
        return false;
    }
    // Experimental VC1 pass-through must be explicitly enabled; otherwise far-mesh destinations are
    // unreachable and the pattern does not exercise pass-through, so skip the test group.
    return !tt::tt_metal::MetalContext::instance().rtoptions().get_enable_fabric_mesh_pass_through();
}

void TestConfigBuilder::expand_all_devices_uniform_pattern(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern) {
    log_debug(LogTest, "Expanding all_devices_uniform_pattern for test: {}", test.name);
    std::vector<FabricNodeId> devices = device_info_provider_.get_global_node_ids();
    TT_FATAL(!devices.empty(), "Cannot expand all_devices_uniform_pattern because no devices were found.");

    for (const auto& src_node : devices) {
        // Apply the base pattern (from defaults) to each device
        test.senders.emplace_back(ParsedSenderConfig{.device = src_node, .patterns = {base_pattern}});
    }
}

void TestConfigBuilder::expand_one_or_all_to_all_multicast(
    ParsedTestConfig& test,
    const ParsedTrafficPatternConfig& base_pattern,
    HighLevelTrafficPattern pattern_type,
    MeshTrafficScope mesh_scope) {
    const char* pattern_name = (pattern_type == HighLevelTrafficPattern::OneToAll) ? "one_to_all" : "all_to_all";
    log_debug(LogTest, "Expanding {}_multicast pattern for test: {}", pattern_name, test.name);
    if (mesh_scope == MeshTrafficScope::INTER_MESH) {
        log_warning(
            LogTest,
            "{}_multicast requested with mesh_scope 'inter_mesh'; multicast cannot cross mesh boundaries, so no "
            "traffic will be generated.",
            pattern_name);
        return;
    }

    std::vector<FabricNodeId> devices = device_info_provider_.get_global_node_ids();
    TT_FATAL(!devices.empty(), "Cannot expand {}_multicast because no devices were found.", pattern_name);

    // Determine which devices should be senders
    std::vector<FabricNodeId> sender_devices;
    if (pattern_type == HighLevelTrafficPattern::OneToAll) {
        sender_devices = {devices[0]};  // Only first device
    } else {
        sender_devices = devices;  // All devices
    }

    for (const auto& src_node : sender_devices) {
        auto hops = this->route_manager_.get_full_mcast_hops(src_node);

        ParsedTrafficPatternConfig specific_pattern;
        specific_pattern.destination = ParsedDestinationConfig{.hops = hops};
        specific_pattern.ftype = ChipSendType::CHIP_MULTICAST;

        auto merged_pattern = merge_patterns(base_pattern, specific_pattern);

        auto it = std::find_if(test.senders.begin(), test.senders.end(), [&](const ParsedSenderConfig& s) {
            // Compare FabricNodeId with DeviceIdentifier
            if (std::holds_alternative<FabricNodeId>(s.device)) {
                return std::get<FabricNodeId>(s.device) == src_node;
            }
            return false;
        });

        if (it != test.senders.end()) {
            it->patterns.emplace_back(std::move(merged_pattern));
        } else {
            test.senders.emplace_back(ParsedSenderConfig{.device = src_node, .patterns = {merged_pattern}});
        }
    }
}

void TestConfigBuilder::expand_unidirectional_linear_unicast_or_multicast(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern) {
    log_debug(LogTest, "Expanding unidirectional_linear pattern for test: {}", test.name);
    std::vector<FabricNodeId> devices = device_info_provider_.get_local_node_ids();
    TT_FATAL(!devices.empty(), "Cannot expand unidirectional_linear because no devices were found.");

    for (const auto& src_node : devices) {
        // instantiate N/S E/W traffic on separate senders to avoid bottlenecking on sender.
        for (uint32_t dim = 0; dim < this->route_manager_.get_num_mesh_dims(); ++dim) {
            // Skip dimensions with only one device
            if (this->route_manager_.get_mesh_shape()[dim] < 2) {
                continue;
            }

            auto hops = this->route_manager_.get_unidirectional_linear_mcast_hops(src_node, dim);

            ParsedTrafficPatternConfig specific_pattern;
            specific_pattern.destination = ParsedDestinationConfig{.hops = hops};

            auto merged_pattern = merge_patterns(base_pattern, specific_pattern);
            test.senders.push_back(ParsedSenderConfig{.device = src_node, .patterns = {merged_pattern}});
        }
    }
}

void TestConfigBuilder::expand_neighbor_exchange(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern, MeshTrafficScope mesh_scope) {
    log_debug(LogTest, "Expanding neighbor_exchange pattern for test: {}", test.name);
    auto neighbor_pairs = this->route_manager_.get_neighbor_exchange_pairs();
    // Restrict to intra-/inter-mesh neighbor pairs when requested. With mesh_scope: inter_mesh this
    // keeps only neighbor pairs that cross a mesh boundary, so the exchange exercises inter-mesh links.
    neighbor_pairs = filter_pairs_by_mesh_scope(neighbor_pairs, mesh_scope);
    if (!neighbor_pairs.empty()) {
        add_senders_from_pairs(test, neighbor_pairs, base_pattern);
    }
}

void TestConfigBuilder::expand_sequential_neighbor_exchange(
    ParsedTestConfig& test,
    const ParsedTrafficPatternConfig& base_pattern,
    uint32_t iteration_idx,
    MeshTrafficScope mesh_scope) {
    log_debug(
        LogTest,
        "Expanding sequential_neighbor_exchange pattern for test: {} (iteration {})",
        test.name,
        iteration_idx);
    auto neighbor_pairs = this->route_manager_.get_neighbor_exchange_pairs();
    // Restrict to intra-/inter-mesh neighbor pairs before selecting this iteration's pair. The
    // iteration count is driven by the filtered pair list, so each iteration maps to one in-scope pair.
    neighbor_pairs = filter_pairs_by_mesh_scope(neighbor_pairs, mesh_scope);

    if (neighbor_pairs.empty()) {
        log_warning(LogTest, "No valid pairs found for sequential_neighbor_exchange pattern");
        return;
    }

    // Select only the pair for this iteration
    if (iteration_idx < neighbor_pairs.size()) {
        const auto& pair = neighbor_pairs[iteration_idx];

        std::vector<std::pair<FabricNodeId, FabricNodeId>> single_pair = {pair};
        add_senders_from_pairs(test, single_pair, base_pattern);
    } else {
        TT_THROW(
            "Iteration index {} exceeds number of available device pairs {} for sequential_neighbor_exchange pattern",
            iteration_idx,
            neighbor_pairs.size());
    }
}

void TestConfigBuilder::expand_full_or_half_ring_unicast_or_multicast(
    ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern, HighLevelTrafficPattern pattern_type) {
    log_debug(LogTest, "Expanding full_or_half_ring pattern for test: {}", test.name);
    std::vector<FabricNodeId> devices = device_info_provider_.get_local_node_ids();
    TT_FATAL(!devices.empty(), "Cannot expand full_or_half_ring because no devices were found.");

    bool wrap_around_mesh = this->route_manager_.wrap_around_mesh(devices.front());

    std::unordered_map<RoutingDirection, uint32_t> hops;
    for (const auto& src_node : devices) {
        if (wrap_around_mesh) {
            // Get ring neighbors - returns nullopt for non-perimeter devices
            auto ring_neighbors = this->route_manager_.get_wrap_around_mesh_ring_neighbors(src_node, devices);

            // Check if the result is valid (has value)
            if (!ring_neighbors.has_value()) {
                // Skip this device as it's not on the perimeter and can't participate in ring multicast
                log_debug(LogTest, "Skipping device {} as it's not on the perimeter ring", src_node.chip_id);
                continue;
            }

            // Extract the valid ring neighbors
            auto [dst_node_forward, dst_node_backward] = ring_neighbors.value();

            hops = this->route_manager_.get_wrap_around_mesh_full_or_half_ring_mcast_hops(
                src_node, dst_node_forward, dst_node_backward, pattern_type);

            ParsedTrafficPatternConfig specific_pattern;
            specific_pattern.destination = ParsedDestinationConfig{.hops = hops};

            auto merged_pattern = merge_patterns(base_pattern, specific_pattern);

            auto it = std::find_if(test.senders.begin(), test.senders.end(), [&](const ParsedSenderConfig& s) {
                // Compare FabricNodeId with DeviceIdentifier
                if (std::holds_alternative<FabricNodeId>(s.device)) {
                    return std::get<FabricNodeId>(s.device) == src_node;
                }
                return false;
            });

            if (it != test.senders.end()) {
                it->patterns.push_back(merged_pattern);
            } else {
                test.senders.push_back(ParsedSenderConfig{.device = src_node, .patterns = {merged_pattern}});
            }
        } else {
            for (uint32_t dim = 0; dim < this->route_manager_.get_num_mesh_dims(); ++dim) {
                // A collapsed torus axis has no distinct wrap peer, so it cannot carry a ring multicast.
                if (this->route_manager_.get_mesh_shape()[dim] < 2 ||
                    this->route_manager_.is_degenerate_torus_axis(dim)) {
                    continue;
                }

                hops = this->route_manager_.get_full_or_half_ring_mcast_hops(src_node, pattern_type, dim);

                ParsedTrafficPatternConfig specific_pattern;
                specific_pattern.destination = ParsedDestinationConfig{.hops = hops};

                auto merged_pattern = merge_patterns(base_pattern, specific_pattern);
                test.senders.push_back(ParsedSenderConfig{.device = src_node, .patterns = {merged_pattern}});
            }
        }
    }
}

void TestConfigBuilder::expand_sync_patterns(ParsedTestConfig& test) {
    log_debug(
        LogTest,
        "Expanding line sync patterns for test: {} with topology: {}",
        test.name,
        static_cast<int>(test.fabric_setup.topology));

    std::vector<FabricNodeId> all_devices = device_info_provider_.get_global_node_ids();
    TT_FATAL(!all_devices.empty(), "Cannot expand line sync patterns because no devices were found.");

    // Create sync patterns based on topology - returns multiple patterns per device for mcast
    for (const auto& src_device : all_devices) {
        const auto& sync_patterns_and_sync_val_pair =
            create_sync_patterns_for_topology(src_device, all_devices, test.fabric_setup.topology);

        const auto& sync_patterns = sync_patterns_and_sync_val_pair.first;
        const auto& sync_val = sync_patterns_and_sync_val_pair.second;

        log_debug(
            LogTest,
            "Generated {} sync patterns for device {}, with sync value {}",
            sync_patterns.size(),
            src_device.chip_id,
            sync_val);

        // Create sender config with all split sync patterns
        // Sync always uses link 0 (no override allowed)
        SenderConfig sync_sender = {.device = src_device, .patterns = sync_patterns, .link_id = 0};

        // Generate a SyncConfig for this device
        SyncConfig sync_config = {.sync_val = sync_val, .sender_config = std::move(sync_sender)};
        test.sync_configs.push_back(std::move(sync_config));
    }

    log_debug(LogTest, "Generated {} line sync configurations", test.sync_configs.size());
}

std::pair<std::vector<TrafficPatternConfig>, uint32_t> TestConfigBuilder::create_sync_patterns_for_topology(
    const FabricNodeId& src_device, const std::vector<FabricNodeId>& devices, tt::tt_fabric::Topology topology) {
    std::vector<TrafficPatternConfig> sync_patterns;
    uint32_t sync_val = 0;

    // Common sync pattern characteristics
    TrafficPatternConfig base_sync_pattern;
    // Edge case: NeighborExchange topology does not support multicast sync patterns, so we create unicast sync
    // patterns separately
    base_sync_pattern.ftype = topology == tt::tt_fabric::Topology::NeighborExchange
                                  ? ChipSendType::CHIP_UNICAST
                                  : ChipSendType::CHIP_MULTICAST;  // Global sync across devices
    // Sync signal via atomic increment
    base_sync_pattern.ntype = NocSendTypeSpec{.type = NocSendType::NOC_UNICAST_ATOMIC_INC};
    base_sync_pattern.size = 0;            // No payload, just sync signal
    base_sync_pattern.num_packets = 1;     // Single sync signal
    base_sync_pattern.atomic_inc_val = 1;  // Increment by 1

    // Cardinal-direction sync (N/S/E/W). Z-link sync is appended below because
    // the cardinal hop map is keyed by direction and would collapse multi-Z.
    auto [multi_directional_hops, multi_directional_sync_val] =
        this->route_manager_.get_sync_hops_and_val(src_device, devices);

    sync_val = multi_directional_sync_val;

    // Split multi-directional hops into single-directional patterns
    auto split_hops_vec = this->route_manager_.split_multicast_hops(multi_directional_hops);

    log_debug(
        LogTest,
        "Splitting sync pattern for device {} from 1 multi-directional to {} single-directional patterns",
        src_device.chip_id,
        split_hops_vec.size());
    // Create separate sync pattern for each mcast direction. This is required since test infra only handle
    // mcast for one direction. Ex, mcast to E/W will split into EAST and WEST patterns.
    sync_patterns.reserve(split_hops_vec.size());
    for (const auto& single_direction_hops : split_hops_vec) {
        TrafficPatternConfig sync_pattern = base_sync_pattern;
        sync_pattern.destination = DestinationConfig{.hops = single_direction_hops};
        sync_patterns.push_back(std::move(sync_pattern));
    }

    // Z-link neighbor sync. Only emitted for NeighborExchange because the other topologies
    // sync via full mcast across the mesh, which does not currently extend across Z-links.
    // For NeighborExchange this is a no-op on non-Z systems (control plane returns empty)
    // and on Z systems emits a single CHIP_UNICAST {Z:1} pattern when any Z neighbor
    // exists. Multi-Z fan-out would require one pattern per partner (the hop map can't
    // distinguish among multiple Z partners), which today's chips don't need on the
    // supported rev-C galaxy multi-mesh; see the log_warning below for the case where
    // someone exercises a topology with more than one Z neighbor per chip.
    if (topology == tt::tt_fabric::Topology::NeighborExchange) {
        const auto z_neighbors = this->route_manager_.get_all_neighbor_node_ids(src_device, RoutingDirection::Z);
        if (z_neighbors.size() > 1) {
            log_warning(
                LogTest,
                "Device {} has {} Z-link neighbors; sync currently sends a single {{Z:1}} packet "
                "which the fabric will deliver to only one Z partner. Each chip in the supported "
                "rev-C galaxy multi-mesh has exactly one Z neighbor; if you hit this on a different "
                "topology, extend create_sync_patterns_for_topology to fan out by device.",
                src_device,
                z_neighbors.size());
        }
        if (!z_neighbors.empty()) {
            TrafficPatternConfig z_sync = base_sync_pattern;
            z_sync.ftype = ChipSendType::CHIP_UNICAST;
            z_sync.destination =
                DestinationConfig{.hops = std::unordered_map<RoutingDirection, uint32_t>{{RoutingDirection::Z, 1}}};
            sync_patterns.push_back(std::move(z_sync));
            sync_val += 1;
        }
    }

    return {sync_patterns, sync_val};
}

void TestConfigBuilder::add_senders_from_pairs(
    ParsedTestConfig& test,
    const std::vector<std::pair<FabricNodeId, FabricNodeId>>& pairs,
    const ParsedTrafficPatternConfig& base_pattern) {
    std::map<FabricNodeId, std::vector<ParsedTrafficPatternConfig>> generated_senders;

    for (const auto& pair : pairs) {
        const auto& src_node = pair.first;
        const auto& dst_node = pair.second;

        ParsedTrafficPatternConfig specific_pattern;
        specific_pattern.destination = ParsedDestinationConfig{.device = dst_node};
        specific_pattern.ftype = ChipSendType::CHIP_UNICAST;

        // Use try_emplace to avoid creating empty vectors unnecessarily
        auto [it, inserted] = generated_senders.try_emplace(src_node);
        it->second.emplace_back(merge_patterns(base_pattern, specific_pattern));
    }

    test.senders.reserve(test.senders.size() + generated_senders.size());
    for (const auto& [src_node, patterns] : generated_senders) {
        test.senders.emplace_back(
            ParsedSenderConfig{.device = src_node, .patterns = patterns, .vc_id = base_pattern.vc_id});
    }
}

void TestConfigBuilder::split_all_unicast_or_multicast_patterns(ParsedTestConfig& test) {
    // This function iterates through all sender patterns and splits any multi-direction
    // multicast hops.
    for (auto& sender : test.senders) {
        std::vector<ParsedTrafficPatternConfig> new_patterns;
        bool sender_was_modified = false;

        for (size_t i = 0; i < sender.patterns.size(); ++i) {
            const auto& pattern = sender.patterns[i];

            // Determine if this specific pattern needs to be split.
            bool needs_split = false;
            std::vector<std::unordered_map<RoutingDirection, uint32_t>> split_hops_vec;
            if (pattern.destination.has_value() && pattern.destination.value().hops.has_value()) {
                const auto& hops = pattern.destination.value().hops.value();
                split_hops_vec = this->route_manager_.split_multicast_hops(hops);
                if (split_hops_vec.size() > 1) {
                    needs_split = true;
                }
            }

            if (needs_split) {
                if (!sender_was_modified) {
                    sender_was_modified = true;
                    // This is the first split for this sender.
                    // Lazily allocate and copy the patterns processed so far.
                    new_patterns.reserve(sender.patterns.size() + split_hops_vec.size() - 1);
                    new_patterns.insert(new_patterns.end(), sender.patterns.begin(), sender.patterns.begin() + i);
                }
                // Add the newly split patterns.
                for (const auto& split_hop : split_hops_vec) {
                    ParsedTrafficPatternConfig new_pattern = pattern;
                    new_pattern.destination->hops = split_hop;
                    new_patterns.emplace_back(std::move(new_pattern));
                }
            } else if (sender_was_modified) {
                // We are in copy-mode because a previous pattern was split.
                new_patterns.emplace_back(pattern);
            }
        }

        if (sender_was_modified) {
            sender.patterns = std::move(new_patterns);
        }
    }
}

void TestConfigBuilder::split_senders_by_direction_for_benchmark(ParsedTestConfig& test) {
    if (test.performance_test_mode != PerformanceTestMode::BANDWIDTH) {
        return;
    }

    std::vector<ParsedSenderConfig> new_senders;
    new_senders.reserve(test.senders.size());

    for (const auto& sender : test.senders) {
        // exp 14: a pattern into another domain has no direction between this domain's chips (the destination's
        // coordinates are the peer's); such a sender is a host_rdma one, which feeds no router worker channel.
        const bool crosses_domains = std::any_of(sender.patterns.begin(), sender.patterns.end(), [&](const auto& p) {
            return p.destination.has_value() &&
                   p.destination->domain.value_or(sender.domain.value_or(0)) != sender.domain.value_or(0);
        });
        if (sender.patterns.size() <= 1 || crosses_domains) {
            new_senders.push_back(sender);
            continue;
        }

        // Resolve the sender device to FabricNodeId for direction lookups
        FabricNodeId src_node = resolve_device_identifier(sender.device, device_info_provider_);

        // Group patterns by their outgoing routing direction
        std::map<RoutingDirection, std::vector<ParsedTrafficPatternConfig>> direction_groups;
        for (const auto& pattern : sender.patterns) {
            RoutingDirection dir;
            if (pattern.destination.has_value() && pattern.destination->hops.has_value()) {
                dir = route_manager_.get_forwarding_direction(pattern.destination->hops.value());
            } else if (pattern.destination.has_value() && pattern.destination->device.has_value()) {
                FabricNodeId dst_node =
                    resolve_device_identifier(pattern.destination->device.value(), device_info_provider_);
                dir = route_manager_.get_forwarding_direction(src_node, dst_node);
            } else {
                TT_THROW("Cannot determine routing direction for pattern without destination hops or device");
            }
            direction_groups[dir].push_back(pattern);
        }

        if (direction_groups.size() <= 1) {
            // All patterns go the same direction — no split needed
            new_senders.push_back(sender);
        } else {
            log_debug(
                LogTest,
                "Benchmark mode: splitting sender on device {} into {} senders (one per direction)",
                src_node,
                direction_groups.size());
            for (auto& [dir, patterns] : direction_groups) {
                ParsedSenderConfig split_sender;
                split_sender.device = sender.device;
                split_sender.core = sender.core;
                split_sender.noc_id = sender.noc_id;
                split_sender.link_id = sender.link_id;
                split_sender.vc_id = sender.vc_id;
                split_sender.source = sender.source;
                split_sender.domain = sender.domain;
                split_sender.patterns = std::move(patterns);
                new_senders.push_back(std::move(split_sender));
            }
        }
    }

    test.senders = std::move(new_senders);
}

void TestConfigBuilder::resolve_hop_sentinels(ParsedTestConfig& test) {
    for (auto& sender : test.senders) {
        FabricNodeId src_node = resolve_device_identifier(sender.device, device_info_provider_);
        for (auto& pattern : sender.patterns) {
            if (!pattern.destination.has_value()) {
                continue;
            }
            auto& dest = pattern.destination.value();
            if (dest.full_mcast_hops) {
                dest.hops = route_manager_.get_full_mcast_hops(src_node);
                dest.full_mcast_hops = false;
            } else if (dest.hops.has_value()) {
                for (auto& [dir, count] : dest.hops.value()) {
                    if (count == kHopsMax) {
                        TT_FATAL(
                            dir == RoutingDirection::N || dir == RoutingDirection::S || dir == RoutingDirection::E ||
                                dir == RoutingDirection::W,
                            "destination.hops: 'max' is only supported for N/S/E/W (got {})",
                            enchantum::to_string(dir));
                        count = route_manager_.get_full_line_mcast_hops(dir);
                    }
                }
            }
        }
    }
}

bool TestConfigBuilder::expand_link_duplicates(ParsedTestConfig& test) {
    uint32_t num_links = test.fabric_setup.num_links;
    // Validate that num_links doesn't exceed available routing planes for any device
    if (!route_manager_.validate_num_links_supported(num_links)) {
        return false;  // Indicate test should be skipped
    }

    // If num_links is 1, no duplication needed
    if (num_links <= 1) {
        return true;  // Success - no expansion needed
    }

    log_debug(LogTest, "Expanding link duplicates for test '{}' with {} links", test.name, num_links);

    std::vector<ParsedSenderConfig> new_senders;
    new_senders.reserve(test.senders.size() * num_links);

    for (const auto& sender : test.senders) {
        for (uint32_t link_id = 0; link_id < num_links; ++link_id) {
            ParsedSenderConfig duplicated_sender = sender;
            duplicated_sender.link_id = link_id;  // Assign link ID
            new_senders.push_back(duplicated_sender);
        }
    }

    test.senders = std::move(new_senders);
    return true;  // Success
}

void TestConfigBuilder::resolve_missing_params(ParsedTestConfig& test) {
    if (test.on_missing_param_policy.has_value() && test.on_missing_param_policy.value() == "randomize") {
        for (auto& sender : test.senders) {
            for (auto& pattern : sender.patterns) {
                if (!pattern.ftype.has_value()) {
                    pattern.ftype =
                        get_random_choice<ChipSendType>({ChipSendType::CHIP_UNICAST, ChipSendType::CHIP_MULTICAST});
                }
                if (!pattern.ntype.has_value()) {
                    pattern.ntype = NocSendTypeSpec{
                        .type = get_random_choice<NocSendType>(
                            {NocSendType::NOC_UNICAST_WRITE, NocSendType::NOC_UNICAST_ATOMIC_INC})};
                }
                if (!pattern.size.has_value()) {
                    pattern.size = get_random_in_range(64, 2048);
                }
                // A stream's packet count comes from repeat, so expand_streams can tell a user-set
                // num_packets apart from a default.
                if (!pattern.num_packets.has_value() && !pattern.stream.has_value()) {
                    pattern.num_packets = get_random_in_range(10, 1000);
                }

                if (!pattern.destination.has_value()) {
                    if (pattern.ftype.value() == ChipSendType::CHIP_UNICAST) {
                        // Need to resolve sender.device to FabricNodeId for route manager
                        FabricNodeId sender_node = resolve_device_identifier(sender.device, device_info_provider_);
                        FabricNodeId dst_node =
                            this->route_manager_.get_random_unicast_destination(sender_node, this->gen_);
                        pattern.destination = ParsedDestinationConfig{.device = dst_node};
                    } else if (pattern.ftype.value() == ChipSendType::CHIP_MULTICAST) {
                        // For multicast, the random default is an mcast to all devices.
                        FabricNodeId sender_node = resolve_device_identifier(sender.device, device_info_provider_);
                        auto hops = this->route_manager_.get_full_mcast_hops(sender_node);
                        pattern.destination = ParsedDestinationConfig{.hops = hops};
                    }
                }
            }
        }
    } else {
        // Not 'randomize', so fill with sane defaults.
        for (auto& sender : test.senders) {
            for (auto& pattern : sender.patterns) {
                if (!pattern.ftype.has_value()) {
                    pattern.ftype = ChipSendType::CHIP_UNICAST;
                }
                if (!pattern.ntype.has_value()) {
                    pattern.ntype = NocSendTypeSpec{.type = NocSendType::NOC_UNICAST_WRITE};
                }
                if (!pattern.size.has_value()) {
                    pattern.size = 1024;  // Default from cmdline parser
                }
                if (!pattern.num_packets.has_value() && !pattern.stream.has_value()) {
                    pattern.num_packets = 10;  // A reasonable default
                }
            }
        }
    }
}

void TestConfigBuilder::expand_streams(ParsedTestConfig& test) {
    for (auto& sender : test.senders) {
        const bool has_stream = std::any_of(sender.patterns.begin(), sender.patterns.end(), [](const auto& pattern) {
            return pattern.stream.has_value();
        });
        if (!has_stream) {
            continue;
        }

        TT_FATAL(
            sender.patterns.size() == 1,
            "Test '{}': a sender with a stream can't have other patterns (found {}). High-level patterns that give "
            "a sender several flows, such as all-to-all, can't carry a stream yet.",
            test.name,
            sender.patterns.size());

        const ParsedTrafficPatternConfig stream_pattern = sender.patterns[0];
        TT_FATAL(
            !stream_pattern.num_packets.has_value(),
            "Test '{}': a stream pattern can't have num_packets ({}); its packet count is repeat x the lap length. "
            "num_packets may come from the pattern, 'defaults' or parametrization; in a test that mixes stream and "
            "plain senders, set num_packets on the plain patterns instead of in 'defaults'.",
            test.name,
            stream_pattern.num_packets.value());

        // One stream feeds one router. A multicast whose hops name several directions needs a
        // connection per direction (checked per segment below, since a segment may set its own flow).
        const auto check_single_direction_mcast = [&](const ParsedTrafficPatternConfig& pattern) {
            if (pattern.ftype == ChipSendType::CHIP_MULTICAST && pattern.destination.has_value() &&
                pattern.destination->hops.has_value()) {
                TT_FATAL(
                    route_manager_.split_multicast_hops(pattern.destination->hops.value()).size() == 1,
                    "Test '{}': a stream's multicast hops must name one direction, since a stream uses one router. "
                    "Use one sender per direction.",
                    test.name);
            }
        };
        check_single_direction_mcast(stream_pattern);

        const uint32_t repeat = stream_pattern.repeat.value_or(1);
        StreamProgram program{.repeat = repeat};
        std::vector<ParsedTrafficPatternConfig> segment_patterns;
        segment_patterns.reserve(stream_pattern.stream->size());
        // Idle segments become waits after the packet segment before them: idle_after[i] follows pattern i's packets
        // in each lap. Idle at the start of the stream waits at the end of each lap instead (the same sequence, minus
        // the very first wait). Consecutive idle segments add up.
        std::vector<uint64_t> idle_after;
        uint64_t leading_idle = 0;
        for (const auto& segment : stream_pattern.stream.value()) {
            if (segment.idle.has_value()) {
                if (segment_patterns.empty()) {
                    leading_idle += segment.idle.value();
                } else {
                    idle_after.back() += segment.idle.value();
                }
                continue;
            }
            ParsedTrafficPatternConfig pattern = stream_pattern;
            pattern.stream.reset();
            pattern.repeat.reset();
            pattern.lap_period.reset();
            pattern.gate_block.reset();
            if (segment.ftype.has_value()) {
                pattern.ftype = segment.ftype;
            }
            if (segment.destination.has_value()) {
                pattern.destination = segment.destination;  // replaces the stream's destination for this segment
            }
            check_single_direction_mcast(pattern);

            if (segment.ntype.has_value()) {
                pattern.ntype = segment.ntype;
            }
            if (segment.size.has_value()) {
                pattern.size = segment.size;
            }

            // Which segments send an atomic increment (a scatter write only with its atomic_inc option), and which
            // take the flush override (atomic_inc and fused_atomic_inc; a scatter write has the ntype option flush).
            const auto type = pattern.ntype.has_value() ? std::optional(pattern.ntype->type) : std::nullopt;
            const bool is_write_only = type == NocSendType::NOC_UNICAST_WRITE ||
                                       (type == NocSendType::NOC_UNICAST_SCATTER_WRITE &&
                                        !pattern.ntype->options_or_default<ScatterWriteOptions>().atomic_inc);
            const bool takes_flush =
                type == NocSendType::NOC_UNICAST_ATOMIC_INC || type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC;
            if (segment.atomic_inc_val.has_value()) {
                TT_FATAL(
                    !is_write_only,
                    "Test '{}': a stream segment sets atomic_inc_val but its ntype sends no atomic increment",
                    test.name);
                pattern.atomic_inc_val = segment.atomic_inc_val;
            } else if (is_write_only) {
                // An atomic_inc_val set on the pattern is meant for the stream's atomic segments.
                pattern.atomic_inc_val.reset();
            }
            if (segment.flush.has_value()) {
                TT_FATAL(
                    takes_flush,
                    "Test '{}': a stream segment sets flush, which applies to atomic_inc and fused_atomic_inc "
                    "segments (a scatter write takes the ntype option flush)",
                    test.name);
                pattern.flush = segment.flush;
            } else if (!takes_flush) {
                // Like atomic_inc_val, a flush set on the pattern is meant for the stream's atomic segments.
                pattern.flush.reset();
            }

            // atomic_inc carries no payload, so it counts as zero bytes in bandwidth results.
            if (type == NocSendType::NOC_UNICAST_ATOMIC_INC) {
                pattern.size = 0;
            }

            const uint64_t num_packets = static_cast<uint64_t>(repeat) * segment.count;
            TT_FATAL(
                num_packets <= std::numeric_limits<uint32_t>::max(),
                "Test '{}': repeat {} x count {} overflows a segment's packet count",
                test.name,
                repeat,
                segment.count);
            pattern.num_packets = static_cast<uint32_t>(num_packets);

            TT_FATAL(
                segment.monitor || (!segment.monitor_inject.has_value() && !segment.monitor_block.has_value()),
                "Test '{}': monitor_inject and monitor_block apply to a monitored segment (monitor: true)",
                test.name);
            if (segment.monitor) {
                TT_FATAL(
                    !program.monitor_segment.has_value(),
                    "Test '{}': a stream monitors at most one segment",
                    test.name);
                TT_FATAL(
                    type == NocSendType::NOC_UNICAST_ATOMIC_INC || type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC,
                    "Test '{}': a monitored segment must send an atomic increment (atomic_inc or fused_atomic_inc); "
                    "its receivers watch that counter",
                    test.name);
                program.monitor_segment = static_cast<uint32_t>(segment_patterns.size());
                program.monitor_inject = segment.monitor_inject.value_or(0);
                program.monitor_block = segment.monitor_block.value_or(1);
            }

            segment_patterns.push_back(std::move(pattern));
            program.counts.push_back(segment.count);
            idle_after.push_back(0);
        }
        TT_FATAL(
            !segment_patterns.empty(), "Test '{}': a stream needs at least one segment that sends packets", test.name);
        program.gate_block = stream_pattern.gate_block.value_or(0);
        program.start_delay = stream_pattern.start_delay.value_or(0);
        if (stream_pattern.lap_period.has_value()) {
            // Paced laps: the leading idle runs at the start of every lap, on the lap grid.
            TT_FATAL(
                leading_idle <= std::numeric_limits<uint32_t>::max(),
                "Test '{}': a stream's leading idle adds up to {} cycles; at most 2^32 - 1",
                test.name,
                leading_idle);
            program.lap_period = stream_pattern.lap_period.value();
            program.lead_idle = static_cast<uint32_t>(leading_idle);
        } else {
            idle_after.back() += leading_idle;
        }
        if (program.lap_period > 0 ||
            std::any_of(idle_after.begin(), idle_after.end(), [](uint64_t cycles) { return cycles != 0; })) {
            for (const uint64_t cycles : idle_after) {
                TT_FATAL(
                    cycles <= std::numeric_limits<uint32_t>::max(),
                    "Test '{}': a stream's idle segments add up to {} cycles in one place; at most 2^32 - 1",
                    test.name,
                    cycles);
                program.idle_after.push_back(static_cast<uint32_t>(cycles));
            }
        }

        // The sender kernel counts a stream's packets in 32 bits.
        uint64_t lap_length = 0;
        for (const uint32_t count : program.counts) {
            lap_length += count;
        }
        TT_FATAL(
            lap_length * repeat <= std::numeric_limits<uint32_t>::max(),
            "Test '{}': a stream sends {} x {} packets, more than the sender kernel can count",
            test.name,
            repeat,
            lap_length);

        sender.patterns = std::move(segment_patterns);
        sender.stream = std::move(program);
    }
}

uint32_t TestConfigBuilder::get_random_in_range(uint32_t min, uint32_t max) {
    if (min > max) {
        std::swap(min, max);
    }
    std::uniform_int_distribution<uint32_t> distrib(min, max);
    return distrib(this->gen_);
}

// YamlTestConfigSerializer methods
void YamlTestConfigSerializer::dump(const PhysicalMeshConfig& physical_mesh_config, std::ofstream& fout) {
    YAML::Emitter out;
    out << YAML::BeginMap;

    out << YAML::Key << "physical_mesh";
    out << YAML::Value;
    to_yaml(out, physical_mesh_config);

    out << YAML::EndMap;

    fout << out.c_str() << std::endl;
}

void YamlTestConfigSerializer::dump(const AllocatorPolicies& policies, std::ofstream& fout) {
    YAML::Emitter out;
    out << YAML::BeginMap;

    out << YAML::Key << "allocation_policies";
    out << YAML::Value;
    to_yaml(out, policies);

    out << YAML::EndMap;

    fout << out.c_str() << std::endl;
}

void YamlTestConfigSerializer::dump(const std::vector<TestConfig>& test_configs, std::ofstream& fout) {
    YAML::Emitter out;
    out << YAML::BeginMap;

    out << YAML::Key << "Test";
    out << YAML::Value;

    out << YAML::BeginSeq;
    for (const auto& test_config : test_configs) {
        to_yaml(out, test_config);
    }
    out << YAML::EndSeq;

    out << YAML::EndMap;

    fout << out.c_str() << std::endl;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const FabricNodeId& id) {
    out << YAML::Flow;
    out << YAML::BeginSeq << *id.mesh_id << id.chip_id << YAML::EndSeq;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const CoreCoord& core) {
    out << YAML::Flow;
    out << YAML::BeginSeq << core.x << core.y << YAML::EndSeq;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const DestinationConfig& config) {
    out << YAML::BeginMap;
    if (config.device) {
        out << YAML::Key << "device";
        out << YAML::Value;
        to_yaml(out, config.device.value());
    }
    if (config.core) {
        out << YAML::Key << "core";
        out << YAML::Value;
        to_yaml(out, config.core.value());
    }
    if (config.hops) {
        out << YAML::Key << "hops";
        out << YAML::Value;
        out << YAML::BeginMap;
        for (const auto& [dir, count] : config.hops.value()) {
            out << YAML::Key << to_string(dir);
            out << YAML::Value << count;
        }
        out << YAML::EndMap;
    }
    if (config.target_address) {
        out << YAML::Key << "target_address";
        out << YAML::Value << config.target_address.value();
    }
    if (config.atomic_inc_address) {
        out << YAML::Key << "atomic_inc_address";
        out << YAML::Value << config.atomic_inc_address.value();
    }
    out << YAML::EndMap;
}

std::string YamlTestConfigSerializer::to_string(ChipSendType ftype) {
    return detail::chip_send_type_mapper.to_string(ftype, "ChipSendType");
}

std::string YamlTestConfigSerializer::to_string(NocSendType ntype) {
    return detail::noc_send_type_mapper.to_string(ntype, "NocSendType");
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const NocSendTypeSpec& spec) {
    if (std::holds_alternative<std::monostate>(spec.options)) {
        out << to_string(spec.type);
        return;
    }
    out << YAML::Flow << YAML::BeginMap;
    out << YAML::Key << "type" << YAML::Value << to_string(spec.type);
    if (const auto* scatter = std::get_if<ScatterWriteOptions>(&spec.options)) {
        if (!scatter->chunk_weights.empty()) {
            out << YAML::Key << "chunk_weights" << YAML::Value << YAML::Flow << scatter->chunk_weights;
        }
        if (scatter->atomic_inc) {
            out << YAML::Key << "atomic_inc" << YAML::Value << true;
        }
        if (scatter->flush) {
            out << YAML::Key << "flush" << YAML::Value << true;
        }
    } else if (const auto* fused = std::get_if<FusedAtomicIncOptions>(&spec.options)) {
        if (fused->flush) {
            out << YAML::Key << "flush" << YAML::Value << true;
        }
    }
    out << YAML::EndMap;
}

std::string YamlTestConfigSerializer::to_string(RoutingDirection dir) {
    return detail::routing_direction_mapper.to_string(dir, "RoutingDirection");
}

std::string YamlTestConfigSerializer::to_string(FabricTensixConfig ftype) {
    return detail::fabric_tensix_type_mapper.to_string(ftype, "FabricTensixConfig");
}

std::string YamlTestConfigSerializer::to_string(FabricReliabilityMode mode) {
    return detail::fabric_reliability_mode_mapper.to_string(mode, "FabricReliabilityMode");
}

std::string YamlTestConfigSerializer::to_string(tt::tt_fabric::Topology topology) {
    return detail::topology_mapper.to_string(topology, "Topology");
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const TrafficPatternConfig& config) {
    out << YAML::BeginMap;

    if (config.ftype) {
        out << YAML::Key << "ftype";
        out << YAML::Value << to_string(config.ftype.value());
    }
    if (config.ntype) {
        out << YAML::Key << "ntype";
        out << YAML::Value;
        to_yaml(out, config.ntype.value());
    }
    if (config.size) {
        out << YAML::Key << "size";
        out << YAML::Value << config.size.value();
    }
    if (config.num_packets) {
        out << YAML::Key << "num_packets";
        out << YAML::Value << config.num_packets.value();
    }
    if (config.destination) {
        out << YAML::Key << "destination";
        out << YAML::Value;
        to_yaml(out, config.destination.value());
    }
    if (config.atomic_inc_val) {
        out << YAML::Key << "atomic_inc_val";
        out << YAML::Value << config.atomic_inc_val.value();
    }
    if (config.flush) {
        out << YAML::Key << "flush";
        out << YAML::Value << config.flush.value();
    }
    if (config.mcast_start_hops) {
        out << YAML::Key << "mcast_start_hops";
        out << YAML::Value << config.mcast_start_hops.value();
    }

    out << YAML::EndMap;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const SenderConfig& config) {
    out << YAML::BeginMap;
    out << YAML::Key << "device";
    out << YAML::Value;
    to_yaml(out, config.device);

    if (config.core) {
        out << YAML::Key << "core";
        out << YAML::Value;
        to_yaml(out, config.core.value());
    }

    out << YAML::Key << "link_id";
    out << YAML::Value << config.link_id;

    if (config.vc_id.has_value() && config.vc_id.value() != 0) {
        out << YAML::Key << "vc_id" << YAML::Value << static_cast<int>(config.vc_id.value());
    }

    if (config.is_host_rdma()) {
        out << YAML::Key << "source" << YAML::Value
            << detail::traffic_source_mapper.to_string(TrafficSource::HostRdma, "TrafficSource");
    }

    out << YAML::Key << "patterns";
    out << YAML::Value;
    out << YAML::BeginSeq;
    for (const auto& pattern : config.patterns) {
        to_yaml(out, pattern);
    }
    out << YAML::EndSeq;

    if (config.stream.has_value()) {
        // Send order built from a stream: each lap sends counts[i] packets of patterns[i].
        out << YAML::Key << "stream_program";
        out << YAML::Value << YAML::BeginMap;
        out << YAML::Key << "repeat" << YAML::Value << config.stream->repeat;
        out << YAML::Key << "counts" << YAML::Value << YAML::Flow << config.stream->counts;
        if (!config.stream->idle_after.empty()) {
            // Cycles the worker waits after patterns[i]'s packets in each lap (idle segments).
            out << YAML::Key << "idle_after" << YAML::Value << YAML::Flow << config.stream->idle_after;
        }
        out << YAML::EndMap;
    }

    out << YAML::EndMap;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const TestConfig& config) {
    out << YAML::BeginMap;
    out << YAML::Key << "name";
    out << YAML::Value << config.parametrized_name;  // Use parametrized name for readability

    // Optionally include original base name as metadata if different
    if (!config.name.empty() && config.name != config.parametrized_name) {
        out << YAML::Key << "base_name";
        out << YAML::Value << config.name;  // Original name for reference
    }

    if (config.seed != 0) {
        out << YAML::Key << "seed";
        out << YAML::Value << config.seed;
    }

    if (config.performance_test_mode == PerformanceTestMode::BANDWIDTH) {
        out << YAML::Key << "benchmark_mode";
        out << YAML::Value << true;
    } else if (config.performance_test_mode == PerformanceTestMode::LATENCY) {
        out << YAML::Key << "latency_test_mode";
        out << YAML::Value << true;
    }

    if (config.global_sync) {
        out << YAML::Key << "sync";
        out << YAML::Value << config.global_sync;
    }

    out << YAML::Key << "fabric_setup";
    out << YAML::Value;
    to_yaml(out, config.fabric_setup);

    // We only dump concrete senders, not the high-level patterns or randomization policies
    // as they have already been resolved into the sender list.
    out << YAML::Key << "senders";
    out << YAML::Value;
    out << YAML::BeginSeq;
    for (const auto& sender : config.senders) {
        to_yaml(out, sender);
    }
    out << YAML::EndSeq;
    out << YAML::EndMap;
}

std::string YamlTestConfigSerializer::to_string(CoreAllocationPolicy policy) {
    return detail::core_allocation_policy_mapper.to_string(policy, "CoreAllocationPolicy");
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const CoreAllocationConfig& config) {
    out << YAML::BeginMap;
    out << YAML::Key << "policy";
    out << YAML::Value << to_string(config.policy);
    out << YAML::Key << "max_configs_per_core";
    out << YAML::Value << config.max_configs_per_core;
    out << YAML::Key << "initial_pool_size";
    out << YAML::Value << config.initial_pool_size;
    out << YAML::Key << "pool_refill_size";
    out << YAML::Value << config.pool_refill_size;
    out << YAML::EndMap;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const PhysicalMeshConfig& config) {
    out << YAML::BeginMap;
    out << YAML::Key << "mesh_descriptor_path";
    out << YAML::Value << config.mesh_descriptor_path;
    out << YAML::Key << "eth_coord_mapping";
    out << YAML::Value;
    to_yaml(out, config.eth_coord_mapping);
    out << YAML::EndMap;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const std::vector<std::vector<EthCoord>>& mapping) {
    out << YAML::BeginSeq;
    for (const auto& row : mapping) {
        out << YAML::BeginSeq;
        for (const auto& coord : row) {
            out << YAML::Flow << YAML::BeginSeq << coord.cluster_id << coord.x << coord.y << coord.rack << coord.shelf
                << YAML::EndSeq;
        }
        out << YAML::EndSeq;
    }
    out << YAML::EndSeq;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const AllocatorPolicies& policies) {
    out << YAML::BeginMap;
    out << YAML::Key << "sender";
    out << YAML::Value;
    to_yaml(out, policies.sender_config);
    out << YAML::Key << "receiver";
    out << YAML::Value;
    to_yaml(out, policies.receiver_config);
    // Only a yaml-set chunk size round-trips: a computed one would pin the rings on re-read instead of filling L1.
    if (policies.payload_chunk_size_from_yaml) {
        out << YAML::Key << "default_payload_chunk_size";
        out << YAML::Value << policies.default_payload_chunk_size;
    }
    out << YAML::EndMap;
}

void YamlTestConfigSerializer::to_yaml(YAML::Emitter& out, const TestFabricSetup& config) {
    out << YAML::BeginMap;
    out << YAML::Key << "topology";
    out << YAML::Value << to_string(config.topology);
    if (config.fabric_tensix_config.has_value()) {
        out << YAML::Key << "fabric_tensix_config";
        out << YAML::Value << to_string(config.fabric_tensix_config.value());
    }
    if (config.fabric_reliability_mode.has_value()) {
        out << YAML::Key << "fabric_reliability_mode";
        out << YAML::Value << to_string(config.fabric_reliability_mode.value());
    }
    if (config.topology == Topology::Torus && config.torus_config.has_value()) {
        out << YAML::Key << "torus_config";
        out << YAML::Value << config.torus_config.value();
    }
    out << YAML::Key << "num_links";
    out << YAML::Value << config.num_links;
    if (config.enable_channel_trimming.has_value()) {
        out << YAML::Key << "enable_channel_trimming" << YAML::Value << *config.enable_channel_trimming;
    }
    if (config.use_vc2) {
        out << YAML::Key << "use_vc2" << YAML::Value << true;
    }
    if (config.host_rdma) {
        out << YAML::Key << "host_rdma" << YAML::Value << true;
    }
    out << YAML::EndMap;
}

}  // namespace tt::tt_fabric::fabric_tests
