// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include <string>
#include <fstream>
#include <unordered_map>
#include <yaml-cpp/yaml.h>
#include <variant>
#include <random>
#include <algorithm>
#include <numeric>

#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>

#include "impl/context/metal_context.hpp"

#include "tests/tt_metal/test_utils/test_common.hpp"

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "tt_metal/fabric/routing_table_generator.hpp"
#include <tt-umd/types/cluster_descriptor_types.hpp>

#include "tt_fabric_test_interfaces.hpp"
#include "tt_fabric_test_common_types.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <llrt/tt_cluster.hpp>

namespace tt::tt_fabric::fabric_tests {

// Helper template for static_assert in visitor - must be defined before use
template <class>
inline constexpr bool always_false_v = false;

// Helper functions and mappings for converting between string representations in YAML
// and their corresponding enum types.
namespace detail {
template <typename T>
struct StringEnumMapper {
    std::unordered_map<std::string, T> to_enum;
    std::unordered_map<T, std::string> to_string_map;

    StringEnumMapper(const std::initializer_list<std::pair<const char*, T>>& mapping_data) {
        for (const auto& pair : mapping_data) {
            to_enum[pair.first] = pair.second;
            to_string_map[pair.second] = pair.first;
        }
    }

    const std::string& to_string(T value, const std::string& type_name) const {
        auto it = to_string_map.find(value);
        if (it == to_string_map.end()) {
            TT_THROW("Unknown enum value for {}", type_name);
        }
        return it->second;
    }

    T from_string(const std::string& s, const std::string& type_name) const {
        auto it = to_enum.find(s);
        if (it == to_enum.end()) {
            TT_THROW("Unsupported string value '{}' for {}", s, type_name);
        }
        return it->second;
    }
};

static const StringEnumMapper<ChipSendType> chip_send_type_mapper({
    {"mcast", ChipSendType::CHIP_MULTICAST},
    {"unicast", ChipSendType::CHIP_UNICAST},
});

static const StringEnumMapper<NocSendType> noc_send_type_mapper({
    {"unicast_write", NocSendType::NOC_UNICAST_WRITE},
    {"atomic_inc", NocSendType::NOC_UNICAST_ATOMIC_INC},
    {"fused_atomic_inc", NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC},
    {"unicast_scatter_write", NocSendType::NOC_UNICAST_SCATTER_WRITE},
});

// Name used in parametrized test names: the YAML ntype name, plus each non-default option
// (e.g. "unicast_scatter_write_atomic_inc_flush", "unicast_scatter_write_chunks_4").
inline std::string noc_send_type_spec_name(const NocSendTypeSpec& spec) {
    std::string name = noc_send_type_mapper.to_string(spec.type, "NocSendType");
    for (const auto& tag : noc_send_type_option_tags(spec)) {
        name += "_" + tag;
    }
    return name;
}

static const StringEnumMapper<RoutingDirection> routing_direction_mapper({
    {"N", RoutingDirection::N},
    {"S", RoutingDirection::S},
    {"E", RoutingDirection::E},
    {"W", RoutingDirection::W},
    {"Z", RoutingDirection::Z},
});

static const StringEnumMapper<Topology> topology_mapper({
    {"Ring", Topology::Ring},
    {"Linear", Topology::Linear},
    {"Mesh", Topology::Mesh},
    {"Torus", Topology::Torus},
    {"NeighborExchange", Topology::NeighborExchange},
});

static const StringEnumMapper<FabricTensixConfig> fabric_tensix_type_mapper({
    {"Default", FabricTensixConfig::DISABLED},
    {"Mux", FabricTensixConfig::MUX},
});

static const StringEnumMapper<FabricReliabilityMode> fabric_reliability_mode_mapper({
    {"STRICT_SYSTEM_HEALTH_SETUP_MODE", FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE},
    {"RELAXED_SYSTEM_HEALTH_SETUP_MODE", FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE},
    {"DYNAMIC_RECONFIGURATION_SETUP_MODE", FabricReliabilityMode::DYNAMIC_RECONFIGURATION_SETUP_MODE},
});

static const StringEnumMapper<CoreAllocationPolicy> core_allocation_policy_mapper({
    {"RoundRobin", CoreAllocationPolicy::RoundRobin},
    {"ExhaustFirst", CoreAllocationPolicy::ExhaustFirst},
});

static const StringEnumMapper<HighLevelTrafficPattern> high_level_traffic_pattern_mapper({
    {"all_to_all", HighLevelTrafficPattern::AllToAll},
    {"one_to_all", HighLevelTrafficPattern::OneToAll},
    {"all_to_one", HighLevelTrafficPattern::AllToOne},
    {"all_to_one_random", HighLevelTrafficPattern::AllToOneRandom},
    {"full_device_random_pairing", HighLevelTrafficPattern::FullDeviceRandomPairing},
    {"unidirectional_linear", HighLevelTrafficPattern::UnidirectionalLinear},
    {"full_ring", HighLevelTrafficPattern::FullRing},
    {"half_ring", HighLevelTrafficPattern::HalfRing},
    {"all_devices_uniform_pattern", HighLevelTrafficPattern::AllDevicesUniformPattern},
    {"neighbor_exchange", HighLevelTrafficPattern::NeighborExchange},
    {"sequential_neighbor_exchange", HighLevelTrafficPattern::SequentialNeighborExchange},
    {"sequential_all_to_all", HighLevelTrafficPattern::SequentialAllToAll},
    {"sequential_mesh_passthrough", HighLevelTrafficPattern::SequentialMeshPassthrough},
});

static const StringEnumMapper<MeshTrafficScope> mesh_scope_mapper({
    {"all", MeshTrafficScope::ALL},
    {"intra_mesh", MeshTrafficScope::INTRA_MESH},
    {"inter_mesh", MeshTrafficScope::INTER_MESH},
});

static const StringEnumMapper<TrafficSource> traffic_source_mapper({
    {"device", TrafficSource::Device},
    {"host_rdma", TrafficSource::HostRdma},
});

// Optimized string concatenation utility to avoid multiple allocations
template <typename... Args>
void append_with_separator(std::string& target, std::string_view separator, const Args&... args) {
    // Calculate total size needed
    size_t total_size = target.size();
    auto add_size = [&total_size, &separator](const auto& arg) {
        if constexpr (std::is_arithmetic_v<std::decay_t<decltype(arg)>>) {
            // For numeric types, estimate string length (conservative estimate)
            total_size += separator.size() + 20;  // 20 chars should handle most numeric types
        } else {
            // For string types
            total_size += separator.size() + std::string(arg).size();
        }
    };

    // fold expression: calls add_size for each argument to calculate total size
    // For args (a, b, c), this expands to: add_size(a), add_size(b), add_size(c)
    (add_size(args), ...);

    // Reserve space to avoid reallocations
    target.reserve(total_size);

    // Append each argument with separator
    auto append_arg = [&target, &separator](const auto& arg) {
        target += separator;
        if constexpr (std::is_arithmetic_v<std::decay_t<decltype(arg)>>) {
            target += std::to_string(arg);
        } else {
            target += std::string(arg);
        }
    };

    // fold expression: calls append_arg for each argument in sequence
    // For args (a, b, c), this expands to: append_arg(a), append_arg(b), append_arg(c)
    (append_arg(args), ...);
}

}  // namespace detail

inline bool high_level_pattern_is_sequential(HighLevelTrafficPattern pattern) {
    switch (pattern) {
        case HighLevelTrafficPattern::SequentialNeighborExchange: [[fallthrough]];
        case HighLevelTrafficPattern::SequentialAllToAll: [[fallthrough]];
        case HighLevelTrafficPattern::SequentialMeshPassthrough: return true;
        case HighLevelTrafficPattern::AllToAll: [[fallthrough]];
        case HighLevelTrafficPattern::OneToAll: [[fallthrough]];
        case HighLevelTrafficPattern::AllToOne: [[fallthrough]];
        case HighLevelTrafficPattern::AllToOneRandom: [[fallthrough]];
        case HighLevelTrafficPattern::FullDeviceRandomPairing: [[fallthrough]];
        case HighLevelTrafficPattern::UnidirectionalLinear: [[fallthrough]];
        case HighLevelTrafficPattern::FullRing: [[fallthrough]];
        case HighLevelTrafficPattern::HalfRing: [[fallthrough]];
        case HighLevelTrafficPattern::AllDevicesUniformPattern: [[fallthrough]];
        case HighLevelTrafficPattern::NeighborExchange: [[fallthrough]];
        default: return false;
    }
}

// Helper function to resolve DeviceIdentifier to FabricNodeId
inline FabricNodeId resolve_device_identifier(const DeviceIdentifier& device_id, const IDeviceInfoProvider& provider) {
    return std::visit(
        [&provider](const auto& id) -> FabricNodeId {
            using T = std::decay_t<decltype(id)>;
            if constexpr (std::is_same_v<T, FabricNodeId>) {
                return id;  // Already resolved
            } else if constexpr (std::is_same_v<T, ChipId>) {
                return provider.get_fabric_node_id(id);
            } else if constexpr (std::is_same_v<T, std::pair<MeshId, ChipId>>) {
                return FabricNodeId{id.first, id.second};
            } else if constexpr (std::is_same_v<T, std::pair<MeshId, MeshCoordinate>>) {
                return provider.get_fabric_node_id(id.first, id.second);
            } else {
                static_assert(always_false_v<T>, "Unsupported DeviceIdentifier type");
            }
        },
        device_id);
}

bool is_core_sweep_config(std::optional<CoreConfig> core);

// Helper to resolve CoreConfig to CoreCoord
template <typename T, typename U>
inline void resolve_core_config(const T& parsed_config, U& resolved_config) {
    // Extract CoreCoord if present
    if (is_core_sweep_config(parsed_config.core)) {
        TT_THROW("Unexpected core variant: core sweep expansion was not applied");
    }

    if (parsed_config.core.has_value()) {
        if (std::holds_alternative<tt::tt_metal::CoreCoord>(parsed_config.core.value())) {
            resolved_config.core = std::get<tt::tt_metal::CoreCoord>(parsed_config.core.value());
        }
    }
}

struct ParsedYamlConfig {
    std::vector<ParsedTestConfig> test_configs;
    std::optional<AllocatorPolicies> allocation_policies;
    std::optional<PhysicalMeshConfig> physical_mesh_config;
};

// Expands configs with enable_channel_trimming into consecutive CAPTURE + REPLAY pairs.
std::vector<ParsedTestConfig> expand_channel_trimming(std::vector<ParsedTestConfig> configs);

template <typename TrafficPatternType>
inline TrafficPatternType merge_patterns(const TrafficPatternType& base, const TrafficPatternType& specific) {
    TrafficPatternType merged;

    merged.ftype = specific.ftype.has_value() ? specific.ftype : base.ftype;
    merged.ntype = specific.ntype.has_value() ? specific.ntype : base.ntype;
    merged.size = specific.size.has_value() ? specific.size : base.size;
    merged.num_packets = specific.num_packets.has_value() ? specific.num_packets : base.num_packets;
    merged.atomic_inc_val = specific.atomic_inc_val.has_value() ? specific.atomic_inc_val : base.atomic_inc_val;
    merged.flush = specific.flush.has_value() ? specific.flush : base.flush;
    merged.mcast_start_hops = specific.mcast_start_hops.has_value() ? specific.mcast_start_hops : base.mcast_start_hops;
    merged.vc_id = specific.vc_id.has_value() ? specific.vc_id : base.vc_id;
    merged.source = specific.source.has_value() ? specific.source : base.source;
    if constexpr (requires { merged.stream; }) {
        // Segments are not merged here; expand_streams merges each one over the final pattern.
        merged.stream = specific.stream.has_value() ? specific.stream : base.stream;
        merged.repeat = specific.repeat.has_value() ? specific.repeat : base.repeat;
        merged.lap_period = specific.lap_period.has_value() ? specific.lap_period : base.lap_period;
        merged.gate_block = specific.gate_block.has_value() ? specific.gate_block : base.gate_block;
        merged.start_delay = specific.start_delay.has_value() ? specific.start_delay : base.start_delay;
    }
    merged.rdma_schedule = specific.rdma_schedule.has_value() ? specific.rdma_schedule : base.rdma_schedule;

    // Special handling for nested destination
    if (specific.destination.has_value()) {
        if (base.destination.has_value()) {
            // Both have destinations, merge them.
            auto merged_dest = base.destination.value();  // Start with base as default
            const auto& spec_dest = specific.destination.value();

            // Override with specific values if they exist
            if (spec_dest.device.has_value()) {
                merged_dest.device = spec_dest.device;
            }
            if (spec_dest.core.has_value()) {
                merged_dest.core = spec_dest.core;
            }
            if (spec_dest.hops.has_value()) {
                merged_dest.hops = spec_dest.hops;
            }
            if (spec_dest.target_address.has_value()) {
                merged_dest.target_address = spec_dest.target_address;
            }
            if (spec_dest.atomic_inc_address.has_value()) {
                merged_dest.atomic_inc_address = spec_dest.atomic_inc_address;
            }

            merged.destination = merged_dest;
        } else {
            // Only specific has a destination, use it directly.
            merged.destination = specific.destination;
        }
    } else {
        // Specific has no destination, use the base one.
        merged.destination = base.destination;
    }

    return merged;
}

class YamlConfigParser {
public:
    YamlConfigParser() = default;

    ParsedYamlConfig parse_file(const std::string& yaml_config_path);

private:
    DeviceIdentifier parse_device_identifier(const YAML::Node& node);
    ParsedDestinationConfig parse_destination_config(const YAML::Node& dest_yaml);
    ParsedTrafficPatternConfig parse_traffic_pattern_config(const YAML::Node& pattern_yaml);
    std::vector<ParsedStreamSegment> parse_stream(const YAML::Node& stream_yaml);
    ParsedSenderConfig parse_sender_config(const YAML::Node& sender_yaml, const ParsedTrafficPatternConfig& defaults);
    TestFabricSetup parse_fabric_setup(const YAML::Node& fabric_setup_yaml);
    ParsedTestConfig parse_test_config(const YAML::Node& test_yaml);
    AllocatorPolicies parse_allocator_policies(const YAML::Node& policies_yaml);
    CoreAllocationConfig parse_core_allocation_config(const YAML::Node& config_yaml, CoreAllocationConfig base_config);
    PhysicalMeshConfig parse_physical_mesh_config(const YAML::Node& physical_mesh_yaml);

    // Parsing helpers
    std::variant<tt::tt_metal::CoreCoord, std::string> parse_core_coord(const YAML::Node& node);
    MeshCoordinate parse_mesh_coord(const YAML::Node& node);
    MeshId parse_mesh_id(const YAML::Node& yaml_node);
    template <typename T>
    T parse_scalar(const YAML::Node& yaml_node);
    template <typename T>
    std::vector<T> parse_scalar_sequence(const YAML::Node& yaml_node);
    template <typename T>
    std::vector<std::vector<T>> parse_2d_array(const YAML::Node& yaml_node);
    template <typename T1, typename T2>
    std::pair<T1, T2> parse_pair(const YAML::Node& yaml_sequence);
    template <typename T1, typename T2>
    std::vector<std::pair<T1, T2>> parse_pair_sequence(const YAML::Node& yaml_node);
    template <typename T>
    std::vector<T> get_elements_in_range(T start, T end);
    ParametrizationOptionsMap parse_parametrization_params(const YAML::Node& params_yaml);
    NocSendTypeSpec parse_noc_send_type_spec(const YAML::Node& ntype_yaml);
    std::vector<NocSendTypeSpec> parse_noc_send_type_specs(const YAML::Node& ntype_yaml);
    HighLevelPatternConfig parse_high_level_pattern_config(const YAML::Node& pattern_yaml);
};

class CmdlineParser {
public:
    CmdlineParser(const std::vector<std::string>& input_args);

    std::optional<std::string> get_yaml_config_path();
    bool check_filter(ParsedTestConfig& test_config, bool fine_grained);
    void apply_overrides(std::vector<ParsedTestConfig>& test_configs);
    std::optional<uint32_t> get_master_seed();
    bool dump_built_tests();
    std::string get_built_tests_dump_file_name(const std::string& default_file_name);
    bool has_help_option();
    void print_help();

    // Display options
    bool show_workers();

    // Progress monitoring options
    bool show_progress();
    bool show_progress_detail();
    uint32_t get_progress_interval();
    uint32_t get_hung_threshold();
    uint32_t get_hung_confirmation_rounds();
    bool wait_on_hang();
    std::string get_validation_summary_file();
    std::string get_validation_detail_file();

private:
    const std::vector<std::string>& input_args_;
    std::optional<std::string> filter_type;
    std::optional<std::string> filter_value;
};

const std::string no_default_test_yaml_config;

template <typename T>
inline T YamlConfigParser::parse_scalar(const YAML::Node& yaml_node) {
    TT_FATAL(yaml_node.IsScalar(), "Expected yaml node to be a scalar value");
    if constexpr (std::is_same_v<T, MeshId>) {
        return parse_mesh_id(yaml_node);
    } else {
        return yaml_node.as<T>();
    }
}

template <typename T>
inline std::vector<T> YamlConfigParser::parse_scalar_sequence(const YAML::Node& yaml_node) {
    std::vector<T> sequence;
    sequence.reserve(yaml_node.size());
    for (const auto& entry : yaml_node) {
        sequence.push_back(parse_scalar<T>(entry));
    }

    return sequence;
}

template <typename T1, typename T2>
inline std::pair<T1, T2> YamlConfigParser::parse_pair(const YAML::Node& yaml_sequence) {
    TT_FATAL(yaml_sequence.size() == 2, "Expected only 2 entries for the pair");
    return {parse_scalar<T1>(yaml_sequence[0]), parse_scalar<T2>(yaml_sequence[1])};
}

template <typename T1, typename T2>
inline std::vector<std::pair<T1, T2>> YamlConfigParser::parse_pair_sequence(const YAML::Node& yaml_node) {
    std::vector<std::pair<T1, T2>> pair_sequence;
    pair_sequence.reserve(yaml_node.size());
    for (const auto& entry : yaml_node) {
        TT_FATAL(entry.IsSequence(), "Expected each entry to be sequence");
        pair_sequence.push_back(parse_pair<T1, T2>(entry));
    }

    return pair_sequence;
}

template <typename T>
inline std::vector<std::vector<T>> YamlConfigParser::parse_2d_array(const YAML::Node& yaml_node) {
    std::vector<std::vector<T>> array;
    TT_FATAL(yaml_node.IsSequence(), "Expected a sequence for 2D array");

    for (const auto& row : yaml_node) {
        TT_FATAL(row.IsSequence(), "Expected each row to be a sequence");
        std::vector<T> row_vector;
        row_vector.reserve(row.size());
        for (const auto& entry : row) {
            // only deals with ethernet core case
            if constexpr (std::is_same_v<T, EthCoord>) {
                TT_FATAL(entry.size() == 5, "Expected ethernet core coordinates to be a sequence of 5 elements");
                row_vector.push_back(EthCoord{
                    parse_scalar<uint32_t>(entry[0]),
                    parse_scalar<uint32_t>(entry[1]),
                    parse_scalar<uint32_t>(entry[2]),
                    parse_scalar<uint32_t>(entry[3]),
                    parse_scalar<uint32_t>(entry[4])});
            } else {
                TT_THROW("Unsupported entry type in 2D array for type: {}", entry.Type());
            }
        }
        array.push_back(std::move(row_vector));
    }

    return array;
}

template <typename T>
inline std::vector<T> YamlConfigParser::get_elements_in_range(T start, T end) {
    std::vector<T> range(end - start + 1);
    std::iota(range.begin(), range.end(), start);
    return range;
}

class TestConfigBuilder {
public:
    TestConfigBuilder(IDeviceInfoProvider& device_info_provider, IRouteManager& route_manager, std::mt19937& gen) :
        device_info_provider_(device_info_provider), route_manager_(route_manager), gen_(gen) {}

    std::vector<TestConfig> build_tests(
        const std::vector<ParsedTestConfig>& raw_configs, CmdlineParser& cmdline_parser);

    // Helper function to check if a test should be skipped based on architecture, cluster type, or
    // being on a multi-mesh system.
    bool should_skip_test_on_platform(const ParsedTestConfig& test_config) const;

    // Helper function to check if a test should be skipped based on topology incompatibilities.
    bool should_skip_test_on_topology(const ParsedTestConfig& test_config) const;

    // Returns true if the test uses the experimental sequential_mesh_passthrough pattern but the
    // TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH runtime option is not set. The pattern is meaningless
    // (and far-mesh destinations are unreachable) without VC1 pass-through enabled, so we skip it.
    bool should_skip_test_for_disabled_mesh_passthrough(const ParsedTestConfig& test_config) const;

private:
    static constexpr uint32_t MIN_RING_TOPOLOGY_DEVICES = 4;

    // Convert ParsedTestConfig to TestConfig by resolving device identifiers
    TestConfig resolve_test_config(const ParsedTestConfig& parsed_test, uint32_t iteration_number);
    SenderConfig resolve_sender_config(const ParsedSenderConfig& parsed_sender);
    TrafficPatternConfig resolve_traffic_pattern(const ParsedTrafficPatternConfig& parsed_pattern);
    DestinationConfig resolve_destination_config(const ParsedDestinationConfig& parsed_dest);

    std::vector<TestConfig> expand_high_level_patterns(ParsedTestConfig& p_config);

    std::vector<ParsedSenderConfig> expand_sender_core_sweep(
        const ParsedSenderConfig& input_senders,
        const std::vector<tt::tt_metal::CoreCoord>& all_cores,
        uint32_t sender_core_idx);

    std::vector<ParsedSenderConfig> expand_dest_core_sweep(
        const ParsedSenderConfig& input_senders,
        const std::vector<tt::tt_metal::CoreCoord>& all_cores,
        uint32_t dest_core_idx);

    std::pair<uint32_t, uint32_t> calculate_core_indices(
        uint32_t sender_core_sweep_iterations, uint32_t dest_core_sweep_iterations, uint32_t test_iteration);

    uint32_t calculate_sender_core_sweep_iterations(
        const std::vector<ParsedSenderConfig>& senders, uint32_t total_cores);

    uint32_t calculate_dest_core_sweep_iterations(const std::vector<ParsedSenderConfig>& senders, uint32_t total_cores);

    uint32_t calculate_core_sweep_iterations(
        const ParsedTestConfig& p_config, uint32_t sender_core_sweep_iterations, uint32_t dest_core_sweep_iterations);

    std::vector<ParsedTestConfig> expand_parametrizations(const ParsedTestConfig& raw_config);

    void validate_pattern(
        const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const;
    void validate_host_rdma_pattern(
        const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const;
    void validate_chip_unicast(
        const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const;
    void validate_chip_multicast(
        const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const;
    void validate_sync_pattern(
        const TrafficPatternConfig& pattern, const SenderConfig& sender, const TestConfig& test) const;
    void validate_test(const TestConfig& test) const;

    void expand_patterns_into_test(
        ParsedTestConfig& test, const std::vector<HighLevelPatternConfig>& patterns, uint32_t iteration_idx);

    void expand_one_or_all_to_all_unicast(
        ParsedTestConfig& test,
        const ParsedTrafficPatternConfig& base_pattern,
        HighLevelTrafficPattern pattern_type,
        MeshTrafficScope mesh_scope = MeshTrafficScope::ALL);

    // Filters device pairs to intra/inter-mesh subsets based on the requested scope.
    // On single-mesh systems all pairs are intra-mesh; INTER_MESH yields an empty set.
    std::vector<std::pair<FabricNodeId, FabricNodeId>> filter_pairs_by_mesh_scope(
        const std::vector<std::pair<FabricNodeId, FabricNodeId>>& all_pairs, MeshTrafficScope mesh_scope) const;

    void expand_all_to_one_unicast(
        ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern, uint32_t iteration_idx);

    void expand_all_to_one_random_unicast(ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern);

    void expand_full_device_random_pairing(ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern);

    void expand_sequential_all_to_all_unicast(
        ParsedTestConfig& test,
        const ParsedTrafficPatternConfig& base_pattern,
        uint32_t iteration_idx,
        MeshTrafficScope mesh_scope = MeshTrafficScope::ALL);

    // Sequential inter-mesh pass-through: one iteration per mesh, where that mesh is the sole sender.
    // In iteration k, every device in the k-th mesh sends to the destinations selected by mesh_scope:
    //   ALL (default) -> every other device (same mesh + all other meshes),
    //   INTER_MESH    -> only devices in *other* meshes (adjacent or not; far meshes via pass-through),
    //   INTRA_MESH    -> only devices in the sender mesh.
    // Unlike filter_pairs_by_mesh_scope, INTER_MESH/ALL here are NOT restricted to adjacent meshes,
    // since reaching non-adjacent meshes via pass-through hops is the point of this pattern.
    // Restricting to a single sender mesh per pass avoids the cyclic cross-mesh VC1 dependency that
    // makes simultaneous all-mesh inter-mesh traffic deadlock-prone (VC1 pass-through is not
    // deadlock-safe). Requires a multi-mesh system.
    void expand_sequential_mesh_passthrough(
        ParsedTestConfig& test,
        const ParsedTrafficPatternConfig& base_pattern,
        uint32_t iteration_idx,
        MeshTrafficScope mesh_scope = MeshTrafficScope::ALL);

    void expand_all_devices_uniform_pattern(ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern);

    void expand_one_or_all_to_all_multicast(
        ParsedTestConfig& test,
        const ParsedTrafficPatternConfig& base_pattern,
        HighLevelTrafficPattern pattern_type,
        MeshTrafficScope mesh_scope = MeshTrafficScope::ALL);

    void expand_unidirectional_linear_unicast_or_multicast(
        ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern);

    void expand_neighbor_exchange(
        ParsedTestConfig& test,
        const ParsedTrafficPatternConfig& base_pattern,
        MeshTrafficScope mesh_scope = MeshTrafficScope::ALL);

    void expand_sequential_neighbor_exchange(
        ParsedTestConfig& test,
        const ParsedTrafficPatternConfig& base_pattern,
        uint32_t iteration_idx,
        MeshTrafficScope mesh_scope = MeshTrafficScope::ALL);

    void expand_full_or_half_ring_unicast_or_multicast(
        ParsedTestConfig& test, const ParsedTrafficPatternConfig& base_pattern, HighLevelTrafficPattern pattern_type);

    void expand_sync_patterns(ParsedTestConfig& test);

    std::pair<std::vector<TrafficPatternConfig>, uint32_t> create_sync_patterns_for_topology(
        const FabricNodeId& src_device, const std::vector<FabricNodeId>& devices, tt::tt_fabric::Topology topology);

    void add_senders_from_pairs(
        ParsedTestConfig& test,
        const std::vector<std::pair<FabricNodeId, FabricNodeId>>& pairs,
        const ParsedTrafficPatternConfig& base_pattern);

    void split_all_unicast_or_multicast_patterns(ParsedTestConfig& test);

    // In benchmark mode, split senders that would require multiple fabric connections
    // into separate senders (one per routing direction) so each worker feeds exactly
    // one fabric connection. This prevents the worker from becoming the bottleneck.
    void split_senders_by_direction_for_benchmark(ParsedTestConfig& test);

    void resolve_hop_sentinels(ParsedTestConfig& test);

    bool expand_link_duplicates(ParsedTestConfig& test);

    void resolve_missing_params(ParsedTestConfig& test);

    // Turns each stream segment into its own pattern and records the send order on the sender.
    void expand_streams(ParsedTestConfig& test);

    // Build-time checks for senders that carry a stream.
    void validate_stream_senders(const TestConfig& test) const;

    IDeviceInfoProvider& device_info_provider_;
    IRouteManager& route_manager_;
    std::mt19937& gen_;
    // Randomization helpers
    template <typename T>
    T get_random_choice(const std::vector<T>& choices) {
        if (choices.empty()) {
            TT_THROW("Cannot make a random choice from an empty list.");
        }
        std::uniform_int_distribution<> distrib(0, choices.size() - 1);
        return choices[distrib(this->gen_)];
    }

    uint32_t get_random_in_range(uint32_t min, uint32_t max);
};

// ======================================================================================
// Serialization to YAML
// ======================================================================================

class YamlTestConfigSerializer {
public:
    static void dump(const PhysicalMeshConfig& physical_mesh_config, std::ofstream& fout);
    static void dump(const AllocatorPolicies& policies, std::ofstream& fout);
    static void dump(const std::vector<TestConfig>& test_configs, std::ofstream& fout);

private:
    static void to_yaml(YAML::Emitter& out, const FabricNodeId& id);
    static void to_yaml(YAML::Emitter& out, const CoreCoord& core);
    static void to_yaml(YAML::Emitter& out, const DestinationConfig& config);

    static std::string to_string(ChipSendType ftype);
    static std::string to_string(NocSendType ntype);
    static void to_yaml(YAML::Emitter& out, const NocSendTypeSpec& spec);
    static std::string to_string(RoutingDirection dir);
    static std::string to_string(FabricTensixConfig ftype);
    static std::string to_string(FabricReliabilityMode mode);
    static std::string to_string(tt::tt_fabric::Topology topology);

    static void to_yaml(YAML::Emitter& out, const TrafficPatternConfig& config);
    static void to_yaml(YAML::Emitter& out, const SenderConfig& config);
    static void to_yaml(YAML::Emitter& out, const TestConfig& config);

    static std::string to_string(CoreAllocationPolicy policy);

    static void to_yaml(YAML::Emitter& out, const CoreAllocationConfig& config);
    static void to_yaml(YAML::Emitter& out, const PhysicalMeshConfig& config);
    static void to_yaml(YAML::Emitter& out, const std::vector<std::vector<EthCoord>>& mapping);
    static void to_yaml(YAML::Emitter& out, const AllocatorPolicies& policies);
    static void to_yaml(YAML::Emitter& out, const TestFabricSetup& config);
};

}  // namespace tt::tt_fabric::fabric_tests
