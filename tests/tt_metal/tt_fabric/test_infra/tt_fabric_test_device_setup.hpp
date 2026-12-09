// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include <map>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <string_view>
#include <memory>
#include <optional>
#include <tuple>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_metal/fabric/erisc_datamover_builder.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>

#include "impl/context/metal_context.hpp"

#include "tt_fabric_test_traffic.hpp"
#include "tt_fabric_test_interfaces.hpp"
#include "tt_fabric_test_common.hpp"
#include "tt_fabric_test_memory_map.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"

const std::string default_sender_kernel_src = "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_sender.cpp";
const std::string default_receiver_kernel_src =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_receiver.cpp";
const std::string default_stimulus_kernel_src =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_rdma_stimulus.cpp";
const std::string default_rdma_poster_kernel_src =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_rdma_poster.cpp";
const std::string default_sync_kernel_src = "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_sync.cpp";
const std::string default_mux_kernel_src = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp";
const std::string default_payload_gen_kernel_src =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_payload_gen.cpp";
const std::string default_payload_verify_kernel_src =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_test_payload_verify.cpp";

using MeshCoordinate = tt::tt_metal::distributed::MeshCoordinate;
using FabricMuxConfig = tt::tt_fabric::FabricMuxConfig;

namespace tt::tt_fabric::fabric_tests {

// Maximum E/W/N/S/Z outputs from one multicast root.
inline constexpr std::size_t MAX_MCAST_INJECTIONS = 5;

// Identifies one physical first-hop fabric connection.
struct ConnectionKey {
    RoutingDirection direction;
    uint32_t link_idx;
    uint8_t vc_id = 0;  // 0=VC0, 2=VC2
    chan_id_t eth_chan = 0;

    bool use_vc2() const { return vc_id == 2; }

    bool operator==(const ConnectionKey& other) const {
        return direction == other.direction && link_idx == other.link_idx && vc_id == other.vc_id &&
               eth_chan == other.eth_chan;
    }

    bool operator<(const ConnectionKey& other) const {
        return std::tie(direction, link_idx, vc_id, eth_chan) <
               std::tie(other.direction, other.link_idx, other.vc_id, other.eth_chan);
    }
};

// Hash function for ConnectionKey to enable unordered_map.
// (direction, link_idx) already determines eth_chan, but we hash all fields for clarity.
struct ConnectionKeyHash {
    std::size_t operator()(const ConnectionKey& key) const {
        std::size_t h = std::hash<int>()(static_cast<int>(key.direction));
        h ^= std::hash<uint32_t>()(key.link_idx) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint8_t>()(key.vc_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<chan_id_t>()(key.eth_chan) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

// Worker type enum - defines different types of cores that can use fabric connections
enum class TestWorkerType : uint8_t { SENDER, RECEIVER, SYNC, MUX, STIMULUS };

struct Connection {
    // Peer used to build this connection's runtime arguments.
    FabricNodeId next_hop_dst{MeshId{0}, 0};

    std::set<tt::tt_metal::CoreCoord> sender_cores;                       // Data senders (full-size channels)
    std::set<tt::tt_metal::CoreCoord> receiver_cores;                     // Credit senders (header-only channels)
    std::set<tt::tt_metal::CoreCoord> sync_cores;                         // Sync senders (header-only channels)
    std::map<tt::tt_metal::CoreCoord, uint32_t> channel_map;              // Core -> channel assignment
    std::map<tt::tt_metal::CoreCoord, TestWorkerType> core_worker_types;  // Core -> worker type mapping
    bool needs_mux = false;
};

// forward declarations
struct TestDevice;

// LocalDeviceCoreAllocator: Simple utility to manage pristine cores for local allocation
// Takes ownership of pristine cores and pops them on-demand
class LocalDeviceCoreAllocator {
public:
    explicit LocalDeviceCoreAllocator(std::vector<tt::tt_metal::CoreCoord>&& available_cores) :
        available_cores_(std::move(available_cores)) {}

    std::optional<tt::tt_metal::CoreCoord> allocate_core() {
        if (available_cores_.empty()) {
            return std::nullopt;
        }
        tt::tt_metal::CoreCoord allocated = available_cores_.back();
        available_cores_.pop_back();
        return allocated;
    }

private:
    std::vector<tt::tt_metal::CoreCoord> available_cores_;
};

// FabricConnectionManager: Centralized connection tracking and management
// Handles connection registration, mux detection, channel assignment, and argument generation
// This is a standalone utility class that can be used independently of TestDevice
class FabricConnectionManager {
public:
    FabricConnectionManager() = default;

    // Helper: Determine required channel type for a worker type
    static FabricMuxChannelType get_required_channel_type(TestWorkerType worker_type) {
        switch (worker_type) {
            case TestWorkerType::SENDER: return FabricMuxChannelType::FULL_SIZE_CHANNEL;  // Full payload packets
            case TestWorkerType::RECEIVER:                                                // Credit return packets
            case TestWorkerType::SYNC:                                                    // Atomic inc sync packets
                return FabricMuxChannelType::HEADER_ONLY_CHANNEL;
            default:
                TT_FATAL(
                    false,
                    "Invalid TestWorkerType for channel type determination: {}. "
                    "MUX channel type must be determined from its clients, not directly.",
                    worker_type);
        }
    }

    // Register a connection for a core. The ConnectionKey identifies the physical fabric
    // link (eth_chan + vc_id); next_hop_dst is the first-hop neighbor through that link
    // and is recorded once on the Connection on first registration (it must be invariant
    // for a given key).
    void register_client(
        const tt::tt_metal::CoreCoord& core,
        TestWorkerType worker_type,
        const ConnectionKey& key,
        const FabricNodeId& next_hop_dst);

    // Processing: Call once at start of create_kernels()
    // local_alloc: allocator for on-demand mux core allocation
    // Creates mux configs for all connections that need mux
    void process(
        LocalDeviceCoreAllocator& local_alloc,
        TestDevice* test_device_ptr,
        const std::shared_ptr<IDeviceInfoProvider>& device_info_provider);

    // Get all used fabric links (for telemetry/result reading)
    // Returns map of direction -> set of link indices that have been registered
    std::unordered_map<RoutingDirection, std::set<uint32_t>> get_used_fabric_links() const;

    // Get all connection keys for a specific core (fast lookup via reverse map)
    std::vector<ConnectionKey> get_connection_keys_for_core(
        const tt::tt_metal::CoreCoord& core, TestWorkerType worker_type) const;

    // Get number of fabric connections for a specific core
    size_t get_connection_count_for_core(const tt::tt_metal::CoreCoord& core, TestWorkerType worker_type) const;

    // Get the array index for a connection key in the core's connection list
    uint32_t get_connection_array_index_for_key(
        const tt::tt_metal::CoreCoord& core, TestWorkerType worker_type, const ConnectionKey& key) const;

    // Check if a core is a mux client
    bool is_mux_client(const tt::tt_metal::CoreCoord& core) const;

    // Get the number of muxes to terminate (for compile-time arg)
    uint32_t get_num_muxes_to_terminate() const { return static_cast<uint32_t>(mux_configs_.size()); }

    // Generate mux termination local args for a core
    // Returns empty vector if core is not a mux client
    std::vector<uint32_t> generate_mux_termination_local_args_for_core(
        const tt::tt_metal::CoreCoord& core, const std::shared_ptr<IDeviceInfoProvider>& device_info_provider) const;

    // Generate all fabric connection args for a specific core
    // Returns rt_args to append (includes is_mux flag + connection args for each connection)
    // Parameters are passed in from TestDevice since it has all the context
    std::vector<uint32_t> generate_connection_args_for_core(
        const tt::tt_metal::CoreCoord& core,
        TestWorkerType worker_type,
        const std::shared_ptr<IDeviceInfoProvider>& device_info_provider,
        const FabricNodeId& fabric_node_id,
        tt::tt_metal::Program& program_handle) const;

private:
    std::unordered_map<ConnectionKey, Connection, ConnectionKeyHash> connections_;
    std::unordered_map<tt::tt_metal::CoreCoord, std::set<ConnectionKey>> sender_core_to_keys_;
    std::unordered_map<tt::tt_metal::CoreCoord, std::set<ConnectionKey>> receiver_core_to_keys_;
    std::unordered_map<tt::tt_metal::CoreCoord, std::set<ConnectionKey>> sync_core_to_keys_;
    std::unordered_map<tt::tt_metal::CoreCoord, ConnectionKey> mux_core_to_key_;

    // Mux state (populated during process())
    // One mux per connection key (each fabric link has its own mux)
    std::unordered_map<ConnectionKey, tt::tt_metal::CoreCoord, ConnectionKeyHash>
        mux_cores_;  // connection key -> mux core location
    std::unordered_map<tt::tt_metal::CoreCoord, std::unique_ptr<FabricMuxConfig>>
        mux_configs_;  // mux core -> mux config (1:1 with mux_cores_)

    // Mux termination state (populated during process())
    std::set<tt::tt_metal::CoreCoord> all_mux_client_cores_;  // All cores that use mux connections
    tt::tt_metal::CoreCoord global_termination_master_;       // First mux client (in deterministic order)

    // Times a mux services its full-size (sender data) channels per pass over its header-only (receiver credit)
    // channels; the mux default is 1. A mux in these tests mostly serves receivers returning credits, so at 1 a sender
    // gets one packet through per pass over every credit channel.
    static constexpr uint32_t MUX_FULL_SIZE_CHANNEL_ITERS = 8;

    // Helper method to assign and validate mux channels for a connection
    void assign_and_validate_channels(Connection& conn, const ConnectionKey& key);
};

struct TestWorker {
public:
    virtual ~TestWorker() = default;
    TestWorker(
        tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src);
    void set_kernel_src(const std::string_view& kernel_src);
    void create_kernel(
        const MeshCoordinate& device_coord,
        const std::vector<uint32_t>& ct_args,
        const std::vector<uint32_t>& rt_args,
        const std::vector<uint32_t>& local_args,
        uint32_t local_args_address,
        uint32_t local_args_capacity_bytes,
        const std::vector<std::pair<size_t, size_t>>& addresses_and_size_to_clear,
        tt::tt_metal::NOC noc_id = tt::tt_metal::NOC::RISCV_0_default,
        const std::map<std::string, std::string>& extra_defines = {}) const;
    void collect_results();
    virtual bool validate_results(std::vector<uint32_t>& data) const = 0;
    void dump_results();

protected:
    tt::tt_metal::CoreCoord logical_core_;
    uint32_t worker_id_{};
    std::string kernel_src_;
    TestDevice* test_device_ptr_;
};

struct TestSender : TestWorker {
public:
    ~TestSender() override = default;
    TestSender(
        tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src);
    void add_config(TestTrafficSenderConfig config);
    bool validate_results(std::vector<uint32_t>& data) const override;

    const std::vector<std::pair<TestTrafficSenderConfig, std::vector<ConnectionKey>>>& get_configs() const {
        return configs_;
    }

    // Accessors for progress monitoring
    tt::tt_metal::CoreCoord get_core() const { return logical_core_; }
    uint64_t get_total_packets() const;  // Defined out-of-line

    // Multi-output 2D multicast configs carry one key per canonical root output.
    std::vector<std::pair<TestTrafficSenderConfig, std::vector<ConnectionKey>>> configs_;

    // Set when this core's configs come from a stream; counts index configs_ in order.
    std::optional<StreamProgram> stream_;
};

struct TestReceiver : TestWorker {
public:
    TestReceiver(
        tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src);
    void add_config(TestTrafficReceiverConfig config);
    bool validate_results(std::vector<uint32_t>& data) const override;

    // stores traffic config and the optional credit connection key (if flow control enabled)
    // Managed by TestDevice::connection_manager_
    std::vector<std::pair<TestTrafficReceiverConfig, std::optional<ConnectionKey>>> configs_;
};

// Source side of host RDMA flows: generates their payloads on a sender core, which the host has the host_rdma service
// send. It has no fabric connection of its own.
struct TestStimulus : TestWorker {
public:
    // Payload bytes a flow's ring is sized toward. The core's flows share its payload region equally, so a ring is
    // smaller on a core with many flows; it always holds at least one request.
    static constexpr uint32_t RING_TARGET_BYTES = 0x10000;

    TestStimulus(
        tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src);
    // Returns the flow's index on this core.
    uint32_t add_flow(const TestStimulusFlowConfig& config);
    // Where flow `flow_idx` lives in the core's L1. It depends on how many flows the core has: call it once every
    // flow of the test has been added.
    StimulusFlowLayout flow_layout(uint32_t flow_idx) const;
    bool validate_results(std::vector<uint32_t>& data) const override;

    std::vector<TestStimulusFlowConfig> flows_;
};

struct TestSync : TestWorker {
public:
    TestSync(
        tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src);
    void add_config(TestTrafficSyncConfig config);
    bool validate_results(std::vector<uint32_t>& data) const override;

    std::vector<std::pair<TestTrafficSyncConfig, std::vector<ConnectionKey>>> configs_;
};

struct TestMux : TestWorker {
public:
    TestMux(
        tt::tt_metal::CoreCoord logical_core, TestDevice* test_device_ptr, std::optional<std::string_view> kernel_src);
    void set_config(FabricMuxConfig* config, ConnectionKey connection_key, FabricNodeId next_hop_dst);
    bool validate_results(std::vector<uint32_t>& /*data*/) const override { return true; }  // Mux doesn't validate

    FabricMuxConfig* config_ = nullptr;
    ConnectionKey connection_key_{};
    FabricNodeId next_hop_dst_{MeshId{0}, 0};
};

struct TestDevice {
    static constexpr uint32_t MAX_LATENCY_SAMPLES = 1024;

    // Friend declarations for tight coupling with worker structs
    friend struct TestSender;
    friend struct TestReceiver;
    friend struct TestSync;
    friend struct TestMux;
    friend struct TestStimulus;

public:
    TestDevice(
        const MeshCoordinate& coord,
        tt::tt_metal::distributed::MeshDevice& mesh_device,
        std::shared_ptr<IDeviceInfoProvider> device_info_provider,
        std::shared_ptr<IRouteManager> route_manager,
        const SenderMemoryMap* sender_memory_map = nullptr,
        const ReceiverMemoryMap* receiver_memory_map = nullptr);
    tt::tt_metal::Program& get_program_handle();
    const FabricNodeId& get_node_id() const;
    void add_sender_traffic_config(tt::tt_metal::CoreCoord logical_core, TestTrafficSenderConfig config);
    void set_sender_stream(tt::tt_metal::CoreCoord logical_core, const StreamProgram& stream);
    void add_sender_sync_config(tt::tt_metal::CoreCoord logical_core, TestTrafficSyncConfig sync_config);
    // Returns the config's index on its receiver core.
    uint32_t add_receiver_traffic_config(tt::tt_metal::CoreCoord logical_core, const TestTrafficReceiverConfig& config);
    // Adds a host RDMA flow's source side to the stimulus kernel on `logical_core`, a sender core no device sender uses.
    // Returns the flow's index on its stimulus core. Its layout is known once every flow of the test has been added.
    uint32_t add_stimulus_flow(tt::tt_metal::CoreCoord logical_core, const TestStimulusFlowConfig& config);
    StimulusFlowLayout get_stimulus_flow_layout(tt::tt_metal::CoreCoord logical_core, uint32_t flow_idx) const;
    void add_mux_worker_config(
        tt::tt_metal::CoreCoord logical_core,
        FabricMuxConfig* config,
        ConnectionKey connection_key,
        FabricNodeId next_hop_dst);
    void create_kernels();

    // Latency tests: what this chip's latency kernel needs, all known before the build (from the test config, the
    // fixture's core coordinates and the static sender memory map).
    struct LatencySenderSetup {
        tt::tt_metal::CoreCoord core;
        FabricNodeId responder_node;
        uint32_t payload_size = 0;
        uint32_t num_samples = 0;
        NocSendType noc_send_type{};
        tt::tt_metal::CoreCoord responder_virtual_core;
    };
    struct LatencyResponderSetup {
        tt::tt_metal::CoreCoord core;
        FabricNodeId sender_node;
        uint32_t payload_size = 0;
        uint32_t num_samples = 0;
        NocSendType noc_send_type{};
        uint32_t sender_send_buffer_address = 0;
        uint32_t sender_receive_buffer_address = 0;
        tt::tt_metal::CoreCoord sender_virtual_core;
    };
    void set_latency_sender(const LatencySenderSetup& setup) { latency_sender_ = setup; }
    void set_latency_responder(const LatencyResponderSetup& setup) { latency_responder_ = setup; }

    void set_benchmark_mode(bool benchmark_mode) { benchmark_mode_ = benchmark_mode; }
    void set_global_sync(bool global_sync) { global_sync_ = global_sync; }
    void set_progress_monitoring_enabled(bool enabled) { progress_monitoring_enabled_ = enabled; }
    void set_pristine_cores(std::vector<tt::tt_metal::CoreCoord>&& cores) { pristine_cores_ = std::move(cores); }

    // Set kernel source for specific workers (used by latency tests to override default kernels)
    void set_sender_kernel_src(tt::tt_metal::CoreCoord core, const std::string& kernel_src);
    void set_receiver_kernel_src(tt::tt_metal::CoreCoord core, const std::string& kernel_src);

    RoutingDirection get_forwarding_direction(const std::unordered_map<RoutingDirection, uint32_t>& hops) const;
    RoutingDirection get_forwarding_direction(const FabricNodeId& src_node_id, const FabricNodeId& dst_node_id) const;
    std::vector<uint32_t> get_forwarding_link_indices_in_direction(const RoutingDirection& direction) const;
    std::vector<uint32_t> get_forwarding_link_indices_in_direction(
        const FabricNodeId& src_node_id, const FabricNodeId& dst_node_id, const RoutingDirection& direction) const;
    // Validation read operations struct for non-blocking reads
    struct ValidationReadOps {
        TestFixture::ReadBufferOperation sender_op;
        TestFixture::ReadBufferOperation receiver_op;
        TestFixture::ReadBufferOperation stimulus_op;
        bool has_senders = false;
        bool has_receivers = false;
        bool has_stimuli = false;
    };

    // New split validation methods for non-blocking operation
    ValidationReadOps initiate_results_readback() const;
    void validate_results_after_readback(const ValidationReadOps& ops) const;
    void log_sender_core_perf(
        const tt::tt_metal::CoreCoord& core,
        const TestSender& sender,
        const std::vector<uint32_t>& words,
        uint32_t aiclk_mhz) const;

    // Original validation method for backward compatibility
    void validate_results() const;
    void set_sync_core(tt::tt_metal::CoreCoord coord) { sync_core_coord_ = coord; };
    void set_local_runtime_args_for_core(
        const MeshCoordinate& device_coord,
        tt::tt_metal::CoreCoord logical_core,
        uint32_t local_args_address,
        const std::vector<uint32_t>& args) const;

    void set_use_unified_connection_manager(bool use_unified_connection_manager) {
        use_unified_connection_manager_ = use_unified_connection_manager;
    }

    // Method to access sender and receiver configurations for traffic analysis
    const std::unordered_map<tt::tt_metal::CoreCoord, TestSender>& get_senders() const { return senders_; }
    const std::unordered_map<tt::tt_metal::CoreCoord, TestReceiver>& get_receivers() const { return receivers_; }
    const std::unordered_map<tt::tt_metal::CoreCoord, TestStimulus>& get_stimuli() const { return stimuli_; }

    // Cores running the sync kernel (one per device in a sync test, none otherwise)
    std::vector<tt::tt_metal::CoreCoord> get_sync_kernel_cores() const {
        std::vector<tt::tt_metal::CoreCoord> cores;
        if (global_sync_) {
            for (const auto& [core, _] : sync_workers_) {
                cores.push_back(core);
            }
        }
        return cores;
    }

    std::unordered_map<RoutingDirection, std::set<uint32_t>> get_used_fabric_connections() const {
        return connection_manager_.get_used_fabric_links();
    }

    const FabricConnectionManager& get_sync_connection_manager() const {
        if (use_unified_connection_manager_) {
            return connection_manager_;
        }
        return sync_connection_manager_;
    }

    FabricConnectionManager& get_sync_connection_manager() {
        if (use_unified_connection_manager_) {
            return connection_manager_;
        }
        return sync_connection_manager_;
    }

    // Connection managers: separate instances for regular and sync connections
    // Regular: persistent connections (open for duration of test)
    FabricConnectionManager connection_manager_;

    // Sync: ephemeral connections (open/close per sync, can reuse same physical links as regular)
    FabricConnectionManager sync_connection_manager_;

    std::shared_ptr<IDeviceInfoProvider> get_device_info_provider() const { return device_info_provider_; }

    // Shared kernels: kernels are collected per key and created by create_shared_kernels(), one kernel per key over all
    // of the key's cores, with each core's own runtime args.
    struct SharedKernelKey {
        std::string src;
        bool compute = false;
        tt::tt_metal::NOC noc = tt::tt_metal::NOC::RISCV_0_default;
        std::vector<uint32_t> ct_args;
        std::map<std::string, std::string> defines;
        bool operator<(const SharedKernelKey& other) const {
            return std::tie(src, compute, noc, ct_args, defines) <
                   std::tie(other.src, other.compute, other.noc, other.ct_args, other.defines);
        }
    };

    // Host writes from kernel setup (local args, zeroing): recorded while the programs are built on parallel threads
    // and issued in device order by flush_deferred_host_writes(), or issued right away when the build is serial.
    void set_defer_host_writes(bool defer) { defer_host_writes_ = defer; }
    void write_local_args(
        const MeshCoordinate& device_coord,
        tt::tt_metal::CoreCoord logical_core,
        uint32_t address,
        const std::vector<uint32_t>& args);
    void zero_core_region(
        const MeshCoordinate& device_coord, tt::tt_metal::CoreCoord logical_core, uint32_t address, uint32_t num_bytes);
    void flush_deferred_host_writes();
    void add_shared_kernel_core(SharedKernelKey key, tt::tt_metal::CoreCoord core, std::vector<uint32_t> rt_args);

    // The traffic configs of the kernels last created on this device, and how many of them take the core's compute
    // engine (payload generation and verification) rather than the sender or receiver.
    struct SfpuCoverage {
        uint32_t sender_configs = 0;
        uint32_t generated = 0;
        uint32_t receiver_configs = 0;
        uint32_t verified = 0;
    };
    const SfpuCoverage& get_sfpu_coverage() const { return sfpu_coverage_; }

    // A latency sender's send and receive buffers, after its result buffer.
    static size_t get_latency_send_buffer_address(const SenderMemoryMap& sender_memory_map);
    static size_t get_latency_receive_buffer_address(const SenderMemoryMap& sender_memory_map, uint32_t payload_size);

private:
    // Latency test kernels, created by create_kernels() from latency_sender_ / latency_responder_.
    // Uses static memory map addresses for semaphores (same as bandwidth tests)
    void create_latency_sender_kernel(
        tt::tt_metal::CoreCoord core,
        FabricNodeId dest_node,
        uint32_t payload_size,
        uint32_t num_samples,
        NocSendType noc_send_type,
        tt::tt_metal::CoreCoord responder_virtual_core);

    void create_latency_responder_kernel(
        tt::tt_metal::CoreCoord core,
        FabricNodeId sender_node,
        uint32_t payload_size,
        uint32_t num_samples,
        NocSendType noc_send_type,
        uint32_t sender_send_buffer_address,
        uint32_t sender_receive_buffer_address,
        tt::tt_metal::CoreCoord sender_virtual_core);

    void add_worker(TestWorkerType worker_type, tt::tt_metal::CoreCoord logical_core);
    void create_sender_kernels();
    // Sets up the sender core's compute engine to generate the payloads of the configs flagged in sfpu_configs (see
    // tt_fabric_test_payload_gen.cpp) and returns the base of the payload page ring, which caps the sender's own L1
    // use.
    uint32_t create_sfpu_payload_generator(
        const tt::tt_metal::CoreCoord& core, const TestSender& sender, const std::vector<bool>& sfpu_configs);
    // Sets up the receiver core's compute engine to verify the payloads of the configs flagged in sfpu_configs (see
    // tt_fabric_test_payload_verify.cpp).
    void create_sfpu_payload_verifier(
        const tt::tt_metal::CoreCoord& core, const TestReceiver& receiver, const std::vector<bool>& sfpu_configs);
    // Gives cores without a payload generator or verifier the CBs one would have (tt_fabric_test_pattern.hpp), as
    // placeholders at address, so their kernels build the same as on cores with one.
    void create_sfpu_placeholder_cbs(
        const std::vector<tt::tt_metal::CoreCoord>& cores,
        uint32_t address,
        const std::vector<std::pair<uint8_t, tt::DataFormat>>& cbs);
    void create_receiver_kernels();
    void create_stimulus_kernels();
    void validate_sender_results() const;
    void validate_receiver_results() const;
    void create_sync_kernel();
    void create_mux_kernels();
    void create_shared_kernels();

    // Registers a connection and resolves its physical channel and peer.
    ConnectionKey register_fabric_connection(
        tt::tt_metal::CoreCoord logical_core,
        TestWorkerType worker_type,
        FabricConnectionManager& connection_mgr,
        RoutingDirection outgoing_direction,
        uint32_t link_idx,
        uint8_t vc_id = 0);

    MeshCoordinate coord_;
    std::shared_ptr<IDeviceInfoProvider> device_info_provider_;
    std::shared_ptr<IRouteManager> route_manager_;
    const SenderMemoryMap* sender_memory_map_;
    const ReceiverMemoryMap* receiver_memory_map_;

    FabricNodeId fabric_node_id_ = FabricNodeId(MeshId{0}, 0);

    tt_metal::Program program_handle_;

    std::unordered_map<tt::tt_metal::CoreCoord, TestSender> senders_;
    std::unordered_map<tt::tt_metal::CoreCoord, TestReceiver> receivers_;
    std::unordered_map<tt::tt_metal::CoreCoord, TestStimulus> stimuli_;   // Host RDMA sources (sender cores)
    std::unordered_map<tt::tt_metal::CoreCoord, TestSync> sync_workers_;  // Separate sync cores
    std::unordered_map<tt::tt_metal::CoreCoord, TestMux> muxes_;          // Mux workers

    bool benchmark_mode_ = false;
    bool global_sync_ = false;
    tt::tt_metal::CoreCoord sync_core_coord_;
    bool progress_monitoring_enabled_ = false;

    std::optional<LatencySenderSetup> latency_sender_;
    std::optional<LatencyResponderSetup> latency_responder_;

    struct DeferredHostWrite {
        MeshCoordinate device_coord;
        tt::tt_metal::CoreCoord logical_core;
        uint32_t address = 0;
        uint32_t zero_bytes = 0;     // > 0: zero this many bytes
        std::vector<uint32_t> args;  // otherwise: write these words
    };
    bool defer_host_writes_ = false;
    std::vector<DeferredHostWrite> deferred_host_writes_;
    std::map<SharedKernelKey, std::vector<std::pair<tt::tt_metal::CoreCoord, std::vector<uint32_t>>>>
        shared_kernel_cores_;

    // Pristine cores for mux allocation (transferred from allocator)
    std::vector<tt::tt_metal::CoreCoord> pristine_cores_;

    bool use_unified_connection_manager_ = false;

    // Backing buffers for the fixed-address payload page rings; must outlive the program.
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> sfpu_payload_buffers_;
    SfpuCoverage sfpu_coverage_;
};

}  // namespace tt::tt_fabric::fabric_tests
