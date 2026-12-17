// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <variant>
#include <optional>
#include <cstdint>
#include <limits>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "tt_metal/fabric/routing_table_generator.hpp"
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include <tt-metalium/utils/math.hpp>

namespace tt::tt_fabric::fabric_tests {

static constexpr uint8_t default_worker_vc_id = 0;
static constexpr uint8_t vc2_worker_vc_id = 2;

// Who issues a sender's traffic: a sender kernel on the device, or the host through the host_rdma service.
enum class TrafficSource : uint8_t { Device, HostRdma };

// Performance test mode - replaces separate latency_test_mode and benchmark_mode booleans
enum class PerformanceTestMode {
    NONE,       // No performance testing (functional test only)
    BANDWIDTH,  // Bandwidth/throughput test mode (formerly benchmark_mode)
    LATENCY     // Latency measurement test mode (formerly latency_test_mode)
};

// Device identifier that can be resolved later (used during parsing)
using DeviceIdentifier = std::variant<
    FabricNodeId,                      // Already resolved
    ChipId,                            // Physical chip ID
    std::pair<MeshId, ChipId>,         // [mesh_id, chip_id]
    std::pair<MeshId, MeshCoordinate>  // [mesh_id, [row, col]]
    >;

using CoreConfig = std::variant<tt::tt_metal::CoreCoord, std::string>;

// Write chunks of a unicast_scatter_write without chunk options, split equally.
inline constexpr uint32_t kDefaultScatterWriteChunks = 2;

// Options of a unicast_scatter_write. The test infra defaults flush to false (the fabric header API defaults to true).
struct ScatterWriteOptions {
    // Relative size of each write chunk (2-4 entries, scaled to the payload size). Empty means
    // kDefaultScatterWriteChunks equal chunks.
    std::vector<uint32_t> chunk_weights;
    bool atomic_inc = false;  // A semaphore increment follows the write chunks (fused scatter write + atomic inc)
    bool flush = false;       // Flush the write chunks before the increment (requires atomic_inc)

    bool operator==(const ScatterWriteOptions&) const = default;
};

// Options of a fused_atomic_inc. The test infra defaults flush to false (the fabric header API defaults to true).
struct FusedAtomicIncOptions {
    bool flush = false;  // Flush the write before the increment

    bool operator==(const FusedAtomicIncOptions&) const = default;
};

// The options of an ntype. std::monostate stands for an ntype without options and for one whose options are all
// defaults, so a spec parsed from a plain name compares equal to one parsed from a map that sets only defaults.
using NocSendTypeOptions = std::variant<std::monostate, ScatterWriteOptions, FusedAtomicIncOptions>;

// A YAML ntype: either a plain name ("unicast_write") or a map with the name and its options
// ({type: unicast_scatter_write, atomic_inc: true}). The options are part of the value, so they always travel
// (merge, parametrize, serialize) together with the type.
struct NocSendTypeSpec {
    NocSendType type;
    NocSendTypeOptions options;

    // The options as T, or T's defaults when none are set.
    template <typename T>
    T options_or_default() const {
        const auto* set_options = std::get_if<T>(&options);
        return set_options != nullptr ? *set_options : T{};
    }

    bool operator==(const NocSendTypeSpec&) const = default;
};

// Sizes of the write chunks of a scatter write with the given options: the chunk weights scaled to the payload,
// each rounded down to `alignment`, with the last chunk taking the remainder.
std::vector<uint32_t> scatter_chunk_sizes(
    const ScatterWriteOptions& options, uint32_t payload_size_bytes, uint32_t alignment);

// The non-default options of an ntype as short tags (e.g. {"atomic_inc", "flush"}, {"chunks_4"},
// {"weights_1_2_4_1"}), for test names and result labels.
std::vector<std::string> noc_send_type_option_tags(const NocSendTypeSpec& spec);

// Label used in the results CSVs: the NocSendType name, plus each non-default option (e.g.
// "NOC_UNICAST_SCATTER_WRITE+atomic_inc+flush").
std::string noc_send_type_label(const NocSendTypeSpec& spec);

// A map to hold various parametrization options parsed from the YAML.
using ParametrizationValues =
    std::variant<std::vector<std::string>, std::vector<uint32_t>, std::vector<NocSendTypeSpec>>;
using ParametrizationOptionsMap = std::unordered_map<std::string, ParametrizationValues>;

// Sentinel for a per-direction hop count of "max": resolved to (axis_dim - 1) from the global mesh
// shape at build time. UINT32_MAX is never a real hop count, so it is safe as a marker.
inline constexpr uint32_t kHopsMax = std::numeric_limits<uint32_t>::max();
// Sentinel stored for parametrization_params.num_links: all. Resolved to [1 .. max links] at build
// time (when the cluster is available). 0 is never a valid num_links, so it is safe as a marker.
inline constexpr uint32_t kNumLinksAll = 0;

// Parsed structures (before resolution) - use DeviceIdentifier
struct ParsedDestinationConfig {
    std::optional<DeviceIdentifier> device;
    std::optional<CoreConfig> core;
    std::optional<std::unordered_map<RoutingDirection, uint32_t>> hops;
    bool full_mcast_hops = false;  // hops: full_mcast -> resolved to get_full_mcast_hops(src) at build time
    std::optional<uint32_t> target_address;
    std::optional<uint32_t> atomic_inc_address;
    // exp 14 (two domains, measurement only): the domain the destination is in (default: the sender's) and the routing
    // plane of the sender chip's cable it leaves by (default 0). Only in a two-domain run (InterDomainSession).
    std::optional<uint32_t> domain;
    std::optional<uint32_t> exit_plane;
    // exp 22: the chip (in the sender's domain) whose cable it leaves by; default the sender's own chip.
    std::optional<uint32_t> exit_chip;
};

// One entry of a traffic stream: a packet shape and how many packets of it each lap sends, or an idle gap.
// Unset fields are inherited from the pattern that carries the stream.
struct ParsedStreamSegment {
    std::optional<NocSendTypeSpec> ntype;
    std::optional<uint32_t> size;
    std::optional<uint32_t> atomic_inc_val;
    // atomic_inc / fused_atomic_inc segments: whether the receiving router flushes earlier writes before the atomic.
    // Unset keeps the per-type default (atomic_inc: true, fused_atomic_inc: false).
    std::optional<bool> flush;
    uint32_t count = 1;
    // An idle segment ({idle: <cycles>}) sends nothing: the worker waits this many cycles before its next packet,
    // which models compute between bursts. It sets no other field.
    std::optional<uint32_t> idle;
    // Per-segment flow (replaces the stream pattern's ftype / destination for this segment's packets), so one
    // sender can carry several flows. Every segment must still leave through the stream's one router.
    std::optional<ChipSendType> ftype;
    std::optional<ParsedDestinationConfig> destination;
    // Delivery metric (D1, experiment 07): monitor this segment. The sender stamps it each lap and each of its receiver
    // cores stamps the lap's last arrival. At most one per stream; benchmark mode; the segment must send an atomic
    // increment. monitor_inject / monitor_block are for calibration only: the receivers hold their stamp
    // monitor_inject cycles in laps where (lap / monitor_block) is odd.
    bool monitor = false;
    std::optional<uint32_t> monitor_inject;
    std::optional<uint32_t> monitor_block;
};

// Experiment 09: a host RDMA flow on a schedule (benchmark mode), posted by the host or by a Tensix kernel. `burst`
// requests at the start of every `burst_period`-th lap of `lap_period` cycles, for `laps` laps; with a gate, only in
// laps where (lap / gate_block) is odd. Laps follow a paced stream sender's lap beacon on the source chip when there
// is one, else the poster's own clock.
enum class RdmaPoster : uint8_t { Host, Tensix };
// exp 14 (two domains, measurement only): a host_rdma flow's ends. Local: both in this domain. Out: from this domain
// into the peer's. In: from the peer domain into this one.
enum class XdRole : uint8_t { Local, Out, In };

struct HostRdmaSchedule {
    RdmaPoster poster = RdmaPoster::Host;
    uint32_t laps = 0;
    uint32_t lap_period = 0;
    uint32_t burst = 1;
    uint32_t burst_period = 1;
    uint32_t gate_block = 0;
    // Tensix poster: lap k's burst is due (k mod phases) x (lap_period / phases) cycles after lap k starts (exp 09).
    uint32_t phases = 1;
    // The service's core: unset = a DRAM core (as in tt-d-gen); set = this Tensix logical core, in the test's program.
    std::optional<std::pair<uint32_t, uint32_t>> service_core;
    // fabric_domains_perf exp 103: false = keep the poster on its own clock even when paced stream senders share its
    // source chip (a backlogged flow that runs before, during and after a model block); true = follow their beacon.
    bool beacon = true;
    // fabric_domains_perf exp 105: the receiver stamps every `stamp_every`-th burst's completion (its 4088 stamps then
    // cover stamp_every times as many bursts: a smoothly paced flow of many small bursts).
    uint32_t stamp_every = 1;
    bool posts_in(uint32_t lap) const {
        return lap % burst_period == 0 && (gate_block == 0 || ((lap / gate_block) & 1u) != 0);
    }
    uint32_t bursts() const {
        uint32_t n = 0;
        for (uint32_t lap = 0; lap < laps; lap++) {
            n += posts_in(lap) ? 1 : 0;
        }
        return n;
    }
};

// Upper bound on segments in one stream. Each segment becomes its own traffic config on the sender.
inline constexpr uint32_t kMaxStreamSegments = 64;

struct ParsedTrafficPatternConfig {
    std::optional<ChipSendType> ftype;
    std::optional<NocSendTypeSpec> ntype;
    std::optional<uint32_t> size;
    std::optional<uint32_t> num_packets;
    std::optional<ParsedDestinationConfig> destination;
    std::optional<uint32_t> atomic_inc_val;
    std::optional<bool> flush;  // see ParsedStreamSegment::flush
    std::optional<uint32_t> mcast_start_hops;
    std::optional<uint8_t> vc_id;  // VC selection: 0=VC0 (default), 2=VC2. Forwarded to generated senders.
    std::optional<TrafficSource> source;  // Default Device. Forwarded to the sender.
    // Ordered packet shapes sent in laps; expand_streams turns each segment into its own pattern.
    std::optional<std::vector<ParsedStreamSegment>> stream;
    std::optional<uint32_t> repeat;  // Number of laps through the stream (default 1)
    // Paced laps: each lap starts lap_period cycles after the previous one (or at once if it overran), so
    // senders with different laps stay in phase. The lap metric is then each lap's work time, without the pad.
    std::optional<uint32_t> lap_period;
    // Cycles the stream sender waits once before its first lap, outside its timed loop (exp 29: lets a measured stream
    // start after flows that launch late, so the two overlap for the stream's whole run).
    std::optional<uint32_t> start_delay;
    // Gated stream (D1 interferer): lap k sends only when (k / gate_block) is odd, so a run starts and ends OFF.
    std::optional<uint32_t> gate_block;
    std::optional<HostRdmaSchedule> rdma_schedule;  // `schedule:` of a source: host_rdma pattern (exp 09)
};

// Send order for a sender built from a stream: each lap sends counts[i] packets of pattern i, in
// pattern order, and the sender runs `repeat` laps. With idle segments, idle_after[i] is how many cycles the worker
// waits after pattern i's packets in each lap (empty when the stream has no idle segments).
struct StreamProgram {
    uint32_t repeat = 1;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> idle_after;
    // Paced laps (lap_period > 0): idle_after is always sent, and lead_idle (the stream's leading idle segments)
    // is waited at the start of every lap instead of after its last packet.
    uint32_t lap_period = 0;
    uint32_t lead_idle = 0;
    // Cycles waited once before the first lap, not timed (see ParsedTrafficPatternConfig::start_delay).
    uint32_t start_delay = 0;
    // D1: the monitored segment (an index into counts) and its receivers' calibration hold; the gate's block length
    // (0: not gated).
    std::optional<uint32_t> monitor_segment;
    uint32_t monitor_inject = 0;
    uint32_t monitor_block = 1;
    uint32_t gate_block = 0;
};

struct ParsedSenderConfig {
    DeviceIdentifier device = FabricNodeId(MeshId{0}, 0);
    std::optional<CoreConfig> core;
    std::optional<tt::tt_metal::NOC> noc_id;
    std::vector<ParsedTrafficPatternConfig> patterns;
    std::optional<uint32_t> link_id;  // Link ID for multi-link tests
    std::optional<uint8_t> vc_id;     // VC selection: 0=VC0 (default), 2=VC2
    std::optional<TrafficSource> source;  // Default Device
    std::optional<StreamProgram> stream;  // Set by expand_streams
    std::optional<uint32_t> domain;       // exp 14: the sender's domain in a two-domain run (default 0)
};

// Resolved structures (after resolution) - use FabricNodeId
struct DestinationConfig {
    std::optional<FabricNodeId> device;
    std::optional<tt::tt_metal::CoreCoord> core;
    std::optional<std::unordered_map<RoutingDirection, uint32_t>> hops;
    std::optional<uint32_t> target_address;
    std::optional<uint32_t> atomic_inc_address;
    // exp 14 (two domains, measurement only): the domain the destination is in (default: the sender's) and the routing
    // plane of the sender chip's cable it leaves by (default 0). Only in a two-domain run (InterDomainSession).
    std::optional<uint32_t> domain;
    std::optional<uint32_t> exit_plane;
    // exp 22: the chip (in the sender's domain) whose cable it leaves by; default the sender's own chip.
    std::optional<uint32_t> exit_chip;
};

// Credit flow structures for bidirectional sender-receiver communication
struct SenderCreditInfo {
    uint32_t expected_receiver_count{};        // How many receivers to wait for
    uint32_t credit_reception_address_base{};  // Base L1 address for credit chunk (mcast support)
    uint32_t initial_credits{};                // Initial credit capacity (based on receiver buffer size)
};

struct TrafficPatternConfig {
    std::optional<ChipSendType> ftype;
    std::optional<NocSendTypeSpec> ntype;
    std::optional<uint32_t> size;
    std::optional<uint32_t> num_packets;
    std::optional<DestinationConfig> destination;
    std::optional<uint32_t> atomic_inc_val;
    std::optional<bool> flush;  // see ParsedStreamSegment::flush
    std::optional<uint32_t> mcast_start_hops;
    std::optional<uint8_t> vc_id;  // VC selection: 0=VC0 (default), 2=VC2
    std::optional<TrafficSource> source;  // Default Device. Read from the sender, not from here.
    std::optional<HostRdmaSchedule> rdma_schedule;  // exp 09
    uint32_t xd_pattern_index = 0;                  // exp 14: index in its sender before the domain filter

    // Credit info
    std::optional<SenderCreditInfo> sender_credit_info;  // For sender
    std::optional<uint32_t> credit_return_batch_size;    // For receivers
};

// Whether the receiver of this pattern needs an atomic counter allocated.
inline bool pattern_needs_atomic_inc(const TrafficPatternConfig& pattern) {
    const auto& ntype = pattern.ntype.value();
    return ntype.type == NocSendType::NOC_UNICAST_ATOMIC_INC ||
           ntype.type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC ||
           (ntype.type == NocSendType::NOC_UNICAST_SCATTER_WRITE &&
            ntype.options_or_default<ScatterWriteOptions>().atomic_inc);
}

struct SenderConfig {
    FabricNodeId device = FabricNodeId(MeshId{0}, 0);
    std::optional<tt::tt_metal::CoreCoord> core;
    std::optional<tt::tt_metal::NOC> noc_id;
    std::vector<TrafficPatternConfig> patterns;
    uint32_t link_id = 0;          // Link ID for multi-link tests
    std::optional<uint8_t> vc_id;  // VC selection: 0=VC0 (default), 2=VC2
    std::optional<TrafficSource> source;  // Default Device
    // Number of sender cores this sender's flows were split across, 1 if not split (split_senders_to_fit_core_limits).
    uint32_t split_into = 1;
    bool use_vc2() const { return vc_id.value_or(0) == 2; }
    // exp 14: the sender's domain in a two-domain run (default 0). xd_key: the sender's index in the built test, set
    // before the domain filter, so both domains name a flow alike (sender index << 16 | pattern index).
    std::optional<uint32_t> domain;
    uint32_t xd_index = 0;
    bool is_host_rdma() const { return source.value_or(TrafficSource::Device) == TrafficSource::HostRdma; }
    std::optional<StreamProgram> stream;  // Present when the patterns were built from a stream
};

// Sync configuration for a single device
struct SyncConfig {
    uint32_t sync_val = 0;       // Sync value for this device
    SenderConfig sender_config;  // Sync messages sent by this device
};

enum class HighLevelTrafficPattern {
    AllToAll,
    OneToAll,
    AllToOne,
    AllToOneRandom,
    FullDeviceRandomPairing,
    UnidirectionalLinear,
    FullRing,
    HalfRing,
    AllDevicesUniformPattern,
    NeighborExchange,
    SequentialNeighborExchange,
    SequentialAllToAll,
    SequentialMeshPassthrough,
};

// Mesh scope filter for high-level traffic patterns on multi-mesh systems.
// Unicast pair-based expansions apply all three scopes. Multicast cannot cross mesh boundaries:
// INTRA_MESH and ALL stay within the sender's mesh, while INTER_MESH produces no traffic.
// For unicast, ALL includes intra-mesh pairs plus inter-mesh pairs to adjacent meshes (default),
// INTRA_MESH keeps only same-mesh pairs, and INTER_MESH keeps only adjacent inter-mesh pairs.
// Note: distinct from tt::tt_fabric::MeshScope (LOCAL/GLOBAL), which describes mesh ownership.
enum class MeshTrafficScope { ALL, INTRA_MESH, INTER_MESH };

// Channel trimming mode for test config expansion
enum class ChannelTrimmingMode { NONE, CAPTURE, REPLAY };

// Trimming rtoptions a test group's fabric is built with (see TestFixture::resolve_channel_trimming_settings)
struct ChannelTrimmingSettings {
    ChannelTrimmingMode mode = ChannelTrimmingMode::NONE;
    bool capture_enabled = false;
    std::string profile_path;

    bool operator==(const ChannelTrimmingSettings&) const = default;
};

struct TestFabricSetup {
    tt::tt_fabric::Topology topology{0};
    std::optional<tt_fabric::FabricTensixConfig> fabric_tensix_config;
    std::optional<tt_fabric::FabricReliabilityMode> fabric_reliability_mode;
    uint32_t num_links{};
    bool num_links_max = false;               // When true, resolve num_links to the platform max at build time
    std::optional<std::string> torus_config;  // For Torus topology: "X", "Y", or "XY"
    std::optional<uint32_t> max_packet_size;  // Custom max packet size for router
    // Tri-state channel trimming intent:
    //   true  → test is expanded into CAPTURE + REPLAY phases
    //   false → capture explicitly disabled for this test (overrides trimming env vars)
    //   nullopt (key absent) → obey TT_METAL_ENABLE_CHANNEL_TRIMMING_CAPTURE / TT_METAL_FABRIC_TRIMMING_PROFILE
    std::optional<bool> enable_channel_trimming;
    bool use_vc2 = false;    // When true, use private VC2 connection API instead of public API
    bool host_rdma = false;  // When true, build the routers with the host_rdma sender channel
    // When true (set when the yaml omits topology), hand FabricConfig::MGD_DEFAULT to SetFabricConfig so the control
    // plane resolves this rank's config from its mesh's dim_types. topology/torus_config above are still the resolved
    // concrete values the test's own traffic logic needs (filled in by apply_mgd_default_fabric_setup).
    bool fabric_config_from_mgd = false;
};

struct HighLevelPatternConfig {
    std::string type;
    std::optional<uint32_t> iterations;
    bool is_sequential = false;
    MeshTrafficScope mesh_scope = MeshTrafficScope::ALL;
    std::optional<uint8_t> vc_id;  // VC selection: 0=VC0 (default), 2=VC2. Overrides the test defaults.
};

struct ParsedTestConfig {
    std::string name;               // Original base name for golden lookup
    std::string parametrized_name;  // Enhanced name for debugging and logging
    TestFabricSetup fabric_setup;
    std::optional<std::vector<std::string>> skip;  // Platforms on which this test should be skipped
    std::optional<std::string> on_missing_param_policy;
    std::optional<ParsedTrafficPatternConfig> defaults;
    std::optional<ParametrizationOptionsMap> parametrization_params;
    // A test can be defined by either a concrete list of senders or a high-level pattern.
    std::optional<std::vector<HighLevelPatternConfig>> patterns;
    // add sync sender configs here, each config contains current device and the patterns
    std::vector<SyncConfig> sync_configs;
    std::vector<ParsedSenderConfig> senders;
    std::optional<std::string> bw_calc_func;
    PerformanceTestMode performance_test_mode =
        PerformanceTestMode::NONE;   // Performance testing mode (NONE, BANDWIDTH, or LATENCY)
    bool telemetry_enabled = false;  // Enable telemetry for performance testing
    bool global_sync = false;  // Enable sync for device synchronization. Typically used for benchmarking to minimize
                               // cross-chip start-skew effects
    bool enable_flow_control = false;     // Enable flow control for all patterns in this test
    bool skip_packet_validation = false;  // Enable benchmark mode in sender and receiver kernels (skips validation)
    uint32_t seed{};
    uint32_t num_top_level_iterations = 1;  // Number of times to repeat a built test
    bool from_sequential_pattern = false;   // True if this test was expanded from a sequential high-level pattern
    ChannelTrimmingMode channel_trimming_mode = ChannelTrimmingMode::NONE;
};

// Whether any sender of `test` will send through the host_rdma service, by the precedence the builder resolves a
// sender's source with: the sender's own, else its first pattern's (a pattern without one takes the test defaults').
// Senders generated from high-level patterns take the defaults'.
inline bool has_host_rdma_traffic(const ParsedTestConfig& test) {
    const std::optional<TrafficSource> default_source =
        test.defaults.has_value() ? test.defaults->source : std::nullopt;
    if (test.senders.empty()) {
        return default_source == TrafficSource::HostRdma;
    }
    for (const auto& sender : test.senders) {
        std::optional<TrafficSource> source = sender.source;
        for (const auto& pattern : sender.patterns) {
            if (source.has_value()) {
                break;
            }
            source = pattern.source.has_value() ? pattern.source : default_source;
        }
        if (source.value_or(default_source.value_or(TrafficSource::Device)) == TrafficSource::HostRdma) {
            return true;
        }
    }
    return false;
}

struct TestConfig {
    std::string name;               // Original base name for golden lookup
    std::string parametrized_name;  // Enhanced name for debugging and logging
    uint32_t iteration_number = 0;  // For multi-iteration tests, notes the specific iteration of this test
    TestFabricSetup fabric_setup;
    std::optional<std::string> on_missing_param_policy;
    std::optional<TrafficPatternConfig> defaults;
    std::optional<ParametrizationOptionsMap> parametrization_params;
    // A test can be defined by either a concrete list of senders or a high-level pattern.
    std::optional<std::vector<HighLevelPatternConfig>> patterns;
    // add sync sender configs here, each config contains current device and the patterns
    std::vector<SyncConfig> sync_configs;
    std::vector<SenderConfig> senders;
    std::optional<std::string> bw_calc_func;
    PerformanceTestMode performance_test_mode =
        PerformanceTestMode::NONE;  // Performance testing mode (NONE, BANDWIDTH, or LATENCY)
    bool telemetry_enabled = false;
    bool global_sync = false;  // Enable sync for device synchronization. Typically used for benchmarking to minimize
                               // cross-chip start-skew effects
    bool enable_flow_control = false;     // Enable flow control for all patterns in this test
    bool skip_packet_validation = false;  // Enable benchmark mode in sender and receiver kernels (skips validation)
    uint32_t seed{};
    bool from_sequential_pattern = false;  // True if this test was expanded from a sequential high-level pattern
    ChannelTrimmingMode channel_trimming_mode = ChannelTrimmingMode::NONE;
};

// Latency test results structure (parallel to bandwidth results)
struct LatencyResults {
    std::string test_name;
    uint32_t num_samples;
    uint32_t message_size_bytes;
    std::vector<uint64_t> latencies_cycles;  // raw cycle counts
    std::vector<double> latencies_ns;        // converted to ns
    uint64_t min_latency_cycles;
    uint64_t max_latency_cycles;
    double avg_latency_ns;
    double p50_latency_ns;
    double p99_latency_ns;
};

// ======================================================================================
// Allocation Policies
// ======================================================================================
namespace detail {
constexpr uint32_t DEFAULT_MAX_SENDER_CONFIGS_PER_CORE = 1;
constexpr uint32_t DEFAULT_MAX_RECEIVER_CONFIGS_PER_CORE = 2;
constexpr uint32_t DEFAULT_SENDER_INITIAL_POOL_SIZE = 1;
constexpr uint32_t DEFAULT_SENDER_POOL_REFILL_SIZE = 1;
}  // namespace detail

enum class CoreType {
    SENDER,
    RECEIVER,
};

constexpr size_t SENDER_TYPE_IDX = static_cast<size_t>(CoreType::SENDER);
constexpr size_t RECEIVER_TYPE_IDX = static_cast<size_t>(CoreType::RECEIVER);

enum class CoreAllocationPolicy {
    RoundRobin,    // Cycle through available cores to distribute load.
    ExhaustFirst,  // Fill one core with workers before moving to the next.
};

struct CoreAllocationConfig {
    CoreAllocationPolicy policy = CoreAllocationPolicy::RoundRobin;
    uint32_t max_configs_per_core = 1;

    // Size of the initial pool of active cores to cycle through.
    uint32_t initial_pool_size = 0;
    // When the pool is exhausted, how many new cores to add to the active set.
    uint32_t pool_refill_size = 1;

    static CoreAllocationConfig get_default_sender_allocation_config() {
        // Default sender policy: one sender per core.
        return CoreAllocationConfig{
            .policy = CoreAllocationPolicy::ExhaustFirst,
            .max_configs_per_core = detail::DEFAULT_MAX_SENDER_CONFIGS_PER_CORE,
            .initial_pool_size = 1,  // ExhaustFirst is equivalent to a pool size of 1.
            .pool_refill_size = detail::DEFAULT_SENDER_POOL_REFILL_SIZE,
        };
    }

    static CoreAllocationConfig get_default_receiver_allocation_config() {
        // Default receiver policy: reuse a core until it's full.
        return CoreAllocationConfig{
            .policy = CoreAllocationPolicy::ExhaustFirst,
            .max_configs_per_core = detail::DEFAULT_MAX_RECEIVER_CONFIGS_PER_CORE,
            // No default pool sizes for receivers. The pool will be populated with all remaining cores
            // after senders have been allocated.
        };
    }
};

struct AllocatorPolicies {
    CoreAllocationConfig sender_config;
    CoreAllocationConfig receiver_config;
    // Bytes of each receive config's ring. Unless the yaml sets it, the test context sizes the rings to fill the
    // receiver core's L1 (TestContext::size_receiver_rings_to_fill_l1).
    uint32_t default_payload_chunk_size = 0;
    // The yaml set default_payload_chunk_size, so receive rings keep that size instead of filling the receiver's L1.
    bool payload_chunk_size_from_yaml = false;

    AllocatorPolicies(
        std::optional<CoreAllocationConfig> sender_config = std::nullopt,
        std::optional<CoreAllocationConfig> receiver_config = std::nullopt,
        std::optional<uint32_t> default_payload_chunk_size = std::nullopt) {
        if (sender_config.has_value()) {
            this->sender_config = sender_config.value();
        } else {
            this->sender_config = CoreAllocationConfig::get_default_sender_allocation_config();
        }

        if (receiver_config.has_value()) {
            this->receiver_config = receiver_config.value();
        } else {
            this->receiver_config = CoreAllocationConfig::get_default_receiver_allocation_config();
        }

        if (default_payload_chunk_size.has_value()) {
            this->default_payload_chunk_size = default_payload_chunk_size.value();
            this->payload_chunk_size_from_yaml = true;
        }
    }
};

struct PhysicalMeshConfig {
    std::string mesh_descriptor_path;
    std::vector<std::vector<EthCoord>> eth_coord_mapping;

    PhysicalMeshConfig() : eth_coord_mapping({}) {
        // Default path to the mesh descriptor.
    }
};

// Format a fabric node id with Tray/Node info, e.g. "(0,5) [T0/N5]"
std::string format_device_label(const FabricNodeId& node_id);

// Helper functions for fetching pattern parameters
TrafficPatternConfig fetch_first_traffic_pattern(const TestConfig& config);

std::string fetch_pattern_test_type(const TrafficPatternConfig& pattern, auto lambda_test_type);

std::string fetch_pattern_ftype(const TrafficPatternConfig& pattern);

std::string fetch_pattern_ntype(const TrafficPatternConfig& pattern);

uint32_t fetch_pattern_int(const TrafficPatternConfig& pattern, auto lambda_parameter);

uint32_t fetch_pattern_num_packets(const TrafficPatternConfig& pattern);

uint32_t fetch_pattern_packet_size(const TrafficPatternConfig& pattern);

// Labels a test's traffic for result rows, from its first sender. A plain sender reports its first
// pattern. A stream sender reports the whole stream: ntype is "STREAM" when the segments differ,
// num_packets is the stream's total, and packet_size is the mean payload per packet.
struct TrafficSummaryLabel {
    std::string ftype;
    std::string ntype;
    uint32_t num_packets = 0;
    uint32_t packet_size = 0;
};
TrafficSummaryLabel fetch_traffic_summary_label(const TestConfig& config);

}  // namespace tt::tt_fabric::fabric_tests
