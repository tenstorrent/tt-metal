// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>

#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include <hostdevcommon/fabric_common.h>
#include <hostdevcommon/fabric_router_shape.h>
#include <optional>
#include <cstdint>
#include <vector>
#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include "builder/fabric_channel_allocator.hpp"
#include "builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/connection_writer_adapter.hpp"
#include "tt_metal/fabric/builder/fabric_master_router_selection.hpp"
#include "tt_metal/fabric/channel_trimming_import.hpp"
#include "tt_metal/fabric/fabric_datamover_builder_base.hpp"

namespace tt {
class Cluster;
}  // namespace tt

namespace tt::tt_metal {
class Hal;
}  // namespace tt::tt_metal

namespace tt::tt_fabric {

struct FabricRiscConfig;
class FabricContext;
class FabricRouterBuilder;
class ComputeMeshRouterBuilder;

class FabricEriscDatamoverBuilder;
class FabricTensixDatamoverBuilder;

enum class FabricEriscDatamoverContextSwitchType : uint8_t {
    // Context switch at the interval only if idle for a certain number of cycles
    WAIT_FOR_IDLE = 0,
    // Context switch every interval
    INTERVAL = 1,
};

/*
Receiver channel side registers are defined here to receive free-slot credits from downstream sender channels.

                                North Router
                        ┌───────────────────────────────────┐
                        │                                   │
                        │  ┌────┐ ┌────┐ ┌────┐ ┌────┐      │
                        │  │    │ │    │ │    │ │    │      │
                        │  │    │ │    │ │    │ │    │      │
                        │  └────┘ └────┘ └────┘ └────┘      │
                        │  ┌────┐ ┌────┐ ┌────┐ ┌────┐      │
                        │  │    │ │    │ │    │ │    │      │
                        │  │    │ │    │ │    │ │    │      │
                        │  │    │ │    │ │    │ │    │      │
                        │  │    │ │    │ │    │ │    │      │
                        │  └────┘ └─┬──┘ └────┘ └────┘      │
    West Router         └───────────┼───────────────────────┘        East Router
 ┌─────────────────────┐            │                             ┌────────────────────────────┐
 │                     │            │                             │                            │
 │                     │            │                             │                            │
 │               ┌────┐│ (increment)│    Acks From East           │┌──────────────┐ ┌────┐     │
 │   Free Slots  │    ◄┼────────────┼───────────────────┐         ││              │ │    │ E   │
 │     East      │    ││            │                   │         ││              │ │    │     │
 │               └────┘│            │                   │         │└──────────────┘ └────┘     │
 │                 12  │            │                   │         │                            │
 │               ┌────┐│            │                   │         │┌──────────────┐ ┌────┐     │
 │   Free Slots  │    ││            │                   │         ││              │ │    │ W   │
 │     West      │    ││            │                   └─────────┼┼              │ │    │     │
 │               └────┘│            │                             │└──────────────┘ └────┘     │
 │                 13  │            │                             │                            │
 │               ┌────┐│ (increment)│                             │┌──────────────┐ ┌────┐     │
 │   Free Slots  │    │◄────────────┘                             ││              │ │    │ N   │
 │     North     │    ││  Acks From North                         ││              │ │    │     │
 │               └────┘│                                          │└──────────────┘ └────┘     │
 │                 14  │                                          │                            │
 │               ┌────┐│  Acks From South                         │┌──────────────┐ ┌────┐     │
 │   Free Slots  │    │◄────────────────┐                         ││              │ │    │ S   │
 │     South     │    ││ (increment)    │                         ││              │ │    │     │
 │               └────┘│                │                         │└──────────────┘ └────┘     │
 │                 15  │                │                         │                            │
 │                     │                │                         │                            │
 │                     │                │                         │                            │
 └─────────────────────┘  ┌─────────────┼───────────────────┐     └────────────────────────────┘
                          │   ┌────┐ ┌──┼─┐ ┌────┐ ┌────┐   │
                          │   │    │ │    │ │    │ │    │   │
                          │   │    │ │    │ │    │ │    │   │
                          │   │    │ │    │ │    │ │    │   │
                          │   │    │ │    │ │    │ │    │   │
                          │   │    │ │    │ │    │ │    │   │
                          │   │    │ │    │ │    │ │    │   │
                          │   └────┘ └────┘ └────┘ └────┘   │
                          │   ┌────┐ ┌────┐ ┌────┐ ┌────┐   │
                          │   │    │ │    │ │    │ │    │   │
                          │   │    │ │    │ │    │ │    │   │
                          │   └────┘ └────┘ └────┘ └────┘   │
                          │                                 │
                          └─────────────────────────────────┘
                                   South Router
*/
/**
 * Unified view of all diagnostic/instrumentation buffer locations in router L1.
 * Produced from FabricEriscDatamoverConfig; queryable via FabricBuilderContext.
 */
struct FabricRouterDiagnosticBufferMap {
    struct BufferRegion {
        size_t l1_address = 0;
        size_t size_bytes = 0;

        bool is_enabled() const { return l1_address != 0; }
    };

    BufferRegion perf_telemetry;
    BufferRegion code_profiling;
    BufferRegion channel_trimming_capture;
    BufferRegion channel_progress_log;
};

struct FabricEriscDatamoverConfig {
    // The NoC command buffer a router uses for a kind of transfer.
    enum class NocCmdBuf : uint32_t {
        WR_CMD_BUF = 0,      // for large writes
        RD_CMD_BUF = 1,      // for all reads
        WR_REG_CMD_BUF = 2,  // for small writes (e.g., registers, semaphores)
        AT_CMD_BUF = 3,      // for atomics
    };
    static constexpr uint32_t DEFAULT_NOC_VC = 2;
    static constexpr uint32_t NUM_EDM_NOC_VCS = 2;

    static constexpr uint32_t DEFAULT_RECEIVER_FORWARDING_NOC = 1;
    static constexpr uint32_t DEFAULT_RECEIVER_LOCAL_WRITE_NOC = 1;
    static constexpr uint32_t DEFAULT_SENDER_ACK_NOC = 0;
    static constexpr uint32_t BLACKHOLE_SINGLE_ERISC_MODE_RECEIVER_FORWARDING_NOC = 1;
    static constexpr uint32_t BLACKHOLE_SINGLE_ERISC_MODE_RECEIVER_LOCAL_WRITE_NOC = 1;
    static constexpr uint32_t BLACKHOLE_SINGLE_ERISC_MODE_SENDER_ACK_NOC = 1;

    static constexpr std::size_t field_size = 16;
    static constexpr std::size_t buffer_alignment = 32;
    static constexpr std::size_t eth_word_l1_alignment = 16;
    static constexpr uint32_t default_iterations_between_ctx_switch_and_teardown_checks = 32;
    // Longer rounds on Blackhole compute routers to reduce latency jitter from the per-round overhead.
    static constexpr uint32_t blackhole_iterations_between_ctx_switch_and_teardown_checks = 512;
    static_assert(((buffer_alignment - 1) & buffer_alignment) == 0);

    // Global
    static constexpr std::size_t eth_channel_sync_size = 16;
    std::size_t handshake_addr = 0;
    std::size_t inter_domain_ctrl_address = 0;
    // the control block's size, from the HAL (fabric_telemetry::InterDomainRouterControl); 0 without inter-domain
    std::size_t inter_domain_ctrl_size = 0;
    std::size_t edm_channel_ack_addr = 0;
    std::size_t termination_signal_address = 0;  // pad extra bytes to match old EDM so handshake logic will still work
    std::size_t edm_local_sync_address = 0;
    std::size_t edm_local_tensix_sync_address = 0;
    std::size_t edm_status_address = 0;
    std::size_t notify_worker_of_read_counter_update_src_address = 0;

    // Performance telemetry buffer address (16B aligned)
    std::size_t perf_telemetry_buffer_address = 0;
    static constexpr std::size_t perf_telemetry_buffer_size = 32;

    // Code profiling buffer address (16B aligned)
    std::size_t code_profiling_buffer_address = 0;

    std::vector<FabricRiscConfig> risc_configs;
    // ----------- Sender Channels
    std::array<std::size_t, builder_config::num_max_sender_channels> sender_channels_buffer_index_address = {};
    // Connection info layout:
    // 0: buffer_index_rdptr -> Tells EDM the address in worker L1 to update EDM's copy of channel rdptr
    // 1: worker_teardown_semaphore_address -> Tells EDM where to signal connection teardown completion in worker's L1
    // 2: WorkerXY (as uint32_t)
    // 3: Hold's EDM's rdptr for the buffer index in the channel
    std::array<std::size_t, builder_config::num_max_sender_channels> sender_channels_worker_conn_info_base_address = {};
    std::array<std::size_t, builder_config::num_max_sender_channels>
        sender_channels_local_flow_control_semaphore_address = {};
    std::array<std::size_t, builder_config::num_max_sender_channels>
        sender_channels_producer_terminate_connection_address = {};
    // persistent mode field
    std::array<std::size_t, builder_config::num_max_sender_channels> sender_channels_connection_semaphore_address = {};
    // persistent mode field
    std::array<std::size_t, builder_config::num_max_sender_channels> sender_channels_buffer_index_semaphore_address =
        {};

    static_assert(sizeof(tt::tt_fabric::EDMChannelWorkerLocationInfo) % field_size == 0);
    // sender_channels_buffer_index_semaphore_address is the field_size-strided block allocated per
    // sender channel; the producer reads and writes it as a whole SenderChannelProducerCursor, so the
    // struct *is* the block -- assert equality, not just that it fits.
    static_assert(sizeof(tt::tt_fabric::SenderChannelProducerCursor) == field_size);

    // ----------- Receiver Channels
    // persistent mode field
    std::array<std::size_t, builder_config::max_downstream_edms>
        receiver_channels_downstream_teardown_semaphore_address = {};

    // Conditionally used fields. BlackHole with 2-erisc uses these fields for sending credits back to sender.
    // We use/have these fields because we can't send reg-writes over Ethernet on both TXQs. Therefore,
    // use use a different crediting scheme.
    size_t to_sender_channel_remote_ack_counters_base_addr = 0;
    size_t to_sender_channel_remote_completion_counters_base_addr = 0;
    size_t receiver_channel_remote_ack_counters_base_addr = 0;
    size_t receiver_channel_remote_completion_counters_base_addr = 0;
    size_t router_buffer_clear_size_words = 1;
    // Every sender channel's connection info and semaphores, [start, end): zeroed at fabric init.
    size_t sender_channels_bookkeeping_start = 0;
    size_t sender_channels_bookkeeping_end = 0;

    // ----------- Local Tensix Relay Connection (UDM mode only)
    // Connection buffer index for the local tensix relay interface
    size_t tensix_relay_connection_buffer_index_id = 0;

    size_t datapath_usage_l1_address = 0;
    size_t datapath_usage_buffer_size = 0;

    // The channel progress log block base addr. 0 when the log is off.
    size_t channel_progress_log_l1_address = 0;

    /** Returns a consolidated view of all diagnostic buffer locations in this config's L1 layout. */
    FabricRouterDiagnosticBufferMap get_telemetry_and_metadata_buffer_map() const;

    // Channel Allocations
    std::size_t max_l1_loading_size = 0;
    // One past the last byte of this router's bottom-up channel buffers.
    std::size_t channel_buffers_end_address = 0;
    std::vector<MemoryRegion> available_buffer_memory_regions;

    // The unused L1 between the channel buffers and max_l1_loading_size (size 0 when none).
    MemoryRegion get_unallocated_l1_region() const;

    FabricEriscDatamoverConfig(
        const FabricContext& fabric_context,
        std::size_t channel_buffer_size_bytes,
        Topology topology,
        FabricEriscDatamoverOptions options,
        const std::array<std::size_t, builder_config::MAX_NUM_VCS>& sender_channels_per_vc,
        const std::array<std::size_t, builder_config::MAX_NUM_VCS>& receiver_channels_per_vc);

    std::size_t channel_buffer_size_bytes = 0;

    std::size_t num_used_sender_channels = 0;    // Total across all VCs (duplicate in allocator... don't modify)
    std::size_t num_used_receiver_channels = 0;  // Total across all VCs (duplicate in allocator... don't modify)
    std::array<std::size_t, builder_config::MAX_NUM_VCS> num_used_sender_channels_per_vc =
        {};  // Per-VC sender channel counts
    std::array<std::size_t, builder_config::MAX_NUM_VCS> num_used_receiver_channels_per_vc =
        {};  // Per-VC receiver channel counts
    std::size_t num_fwd_paths = 0;
    std::size_t sender_txq_id = 0;
    std::size_t receiver_txq_id = 0;
    // Senders and receivers transmit on separate Ethernet TX queues, which two-ERISC mode enables. The kernel derives
    // the same flag from SENDER_TXQ_ID and RECEIVER_TXQ_ID.
    bool multi_txq_enabled() const { return sender_txq_id != receiver_txq_id; }
    std::size_t num_riscv_cores = 0;
    tt::ARCH arch = tt::ARCH::Invalid;

    Topology topology = Topology::Linear;

    // When a kernel is created on erisc0 and 2-erisc mode is disabled, the physical processor is erisc1 while
    // erisc0 runs base firmware. Base firmware may occasionally use noc0, so fabric on "erisc0" is forced onto
    // noc1. When 2-erisc mode is enabled, erisc index == noc index is enforced in tt_metal.cpp.
    bool requires_forced_assignment_to_noc1() const { return arch == tt::ARCH::BLACKHOLE && num_riscv_cores == 1; }

    // add the noc-usage and cmd_buf-usage here
    std::array<std::size_t, builder_config::num_max_receiver_channels> receiver_channel_forwarding_noc_ids = {};
    std::array<NocCmdBuf, builder_config::num_max_receiver_channels> receiver_channel_forwarding_data_cmd_buf_ids = {};
    std::array<NocCmdBuf, builder_config::num_max_receiver_channels> receiver_channel_forwarding_sync_cmd_buf_ids = {};
    std::array<std::size_t, builder_config::num_max_receiver_channels> receiver_channel_local_write_noc_ids = {};
    std::array<NocCmdBuf, builder_config::num_max_receiver_channels> receiver_channel_local_write_cmd_buf_ids = {};

    std::array<std::size_t, builder_config::num_max_sender_channels> sender_channel_ack_noc_ids = {};
    std::array<NocCmdBuf, builder_config::num_max_sender_channels> sender_channel_ack_cmd_buf_ids = {};

    // The router's pair of EDM NoC VCs: forwards to the next router go out on one, writes to its own chip on the other.
    std::size_t edm_noc_vc_forward = 0;
    std::size_t edm_noc_vc_local_write = 0;
    // Sets the pair from the forward VC: local writes take the next EDM VC, wrapping around.
    void set_edm_noc_vcs(std::size_t forward_vc) {
        edm_noc_vc_forward = forward_vc;
        edm_noc_vc_local_write = DEFAULT_NOC_VC + ((forward_vc - DEFAULT_NOC_VC + 1) % NUM_EDM_NOC_VCS);
    }

    // Fabric channel allocator for L1 memory management
    // Points to the primary allocator (typically static allocator for single-pool configs)
    // The fabric-wide allocation. None in a router builder's config: its channels are its layout's
    // (get_channel_layout).
    std::shared_ptr<FabricChannelAllocator> channel_allocator;

private:
    FabricEriscDatamoverConfig(const FabricContext& fabric_context, Topology topology);
};

struct FabricRiscConfig {
    FabricRiscConfig(uint32_t risc_id, tt::ARCH arch, size_t num_riscv_cores, bool enable_2_erisc_mode);
    bool enable_handshake() const { return enable_handshake_; };
    bool enable_context_switch() const { return enable_context_switch_; };
    bool enable_interrupts() const { return enable_interrupts_; };
    size_t iterations_between_ctx_switch_and_teardown_checks() const {
        return iterations_between_ctx_switch_and_teardown_checks_;
    };
    tt::tt_metal::NOC get_configured_noc() const { return noc_; };

    void set_configured_noc(tt::tt_metal::NOC noc) { noc_ = noc; };
    void set_iterations_between_ctx_switch_and_teardown_checks(size_t iterations) {
        iterations_between_ctx_switch_and_teardown_checks_ = iterations;
    }
    bool telemetry_enabled() const { return telemetry_enabled_; }
    void set_telemetry_enabled(bool enabled) { telemetry_enabled_ = enabled; }
    uint8_t telemetry_stats_mask() const { return telemetry_stats_mask_; }
    void set_telemetry_stats_mask(uint8_t mask) { telemetry_stats_mask_ = mask; }

private:
    tt::tt_metal::NOC noc_ = tt::tt_metal::NOC::NOC_0;
    size_t iterations_between_ctx_switch_and_teardown_checks_ = 0;
    bool enable_handshake_ = false;
    bool enable_context_switch_ = false;
    bool enable_interrupts_ = false;
    bool telemetry_enabled_ = true;
    uint8_t telemetry_stats_mask_ = 0xFF;
};

struct edm_termination_info_t {
    uint32_t distance = 0;
    uint32_t edm_noc_x = 0;
    uint32_t edm_noc_y = 0;
    uint32_t termination_addr = 0;
};

void get_runtime_args_for_edm_termination_infos(
    const std::vector<edm_termination_info_t>& edm_termination_infos, std::vector<uint32_t>& args_out);
void append_worker_to_fabric_edm_sender_rt_args(
    const SenderWorkerAdapterSpec& connection,
    size_t sender_worker_flow_control_semaphore_id,
    size_t sender_worker_terminate_semaphore_id,
    size_t sender_worker_buffer_index_semaphore_id,
    std::vector<uint32_t>& args_out);

void append_worker_to_fabric_edm_sender_rt_args(
    tt::tt_fabric::chan_id_t eth_channel,
    size_t sender_worker_terminate_semaphore_id,
    size_t sender_worker_buffer_index_semaphore_id,
    std::vector<uint32_t>& args_out);

// TODO: will be deprecated
void append_worker_to_fabric_edm_sender_rt_args(
    const tt::Cluster& cluster,
    const tt::tt_metal::Hal& hal,
    const SenderWorkerAdapterSpec& connection,
    ChipId chip_id,
    const tt::tt_metal::CoreRangeSet& worker_cores,
    size_t sender_worker_terminate_semaphore_id,
    size_t sender_worker_buffer_index_semaphore_id,
    std::vector<uint32_t>& args_out);
size_t log_worker_to_fabric_edm_sender_rt_args(const std::vector<uint32_t>& args, size_t starting_arg_idx = 0);

// What a fabric graph already knows about a router, handed in instead of worked out by the builder.
// Sender vectors are by flat sender channel (VC0's, then VC1's, then VC2's).
// VC2 routes over the domain's mesh, which may span several of the workload's meshes.
struct Vc2DomainInputs {
    uint32_t y = 0, x = 0, rows = 0, cols = 0;                // this chip in the domain's mesh
    eth_chan_directions facing = eth_chan_directions::COUNT;  // COUNT: off the domain's edges, or landing
    // by domain direction: the router on this chip facing it, COUNT if none
    std::array<eth_chan_directions, 4> routers{
        eth_chan_directions::COUNT, eth_chan_directions::COUNT, eth_chan_directions::COUNT, eth_chan_directions::COUNT};
    bool translates = false;  // a landing that maps the workload's chip ids onto the domain's
};

struct RouterGraphInputs {
    RouterChannelLayout layout;       // this router's channels
    std::vector<bool> injection;      // acquires a protected ring (bubble flow control)
    std::vector<bool> serviced;       // a channel, or a slot stock services anyway
    bool inter_domain = false;
    bool on_domain_edge = false;
    std::optional<Vc2DomainInputs> vc2_domain;
    std::optional<std::pair<FabricNodeId, chan_id_t>> link_peer;  // a link the control plane does not know
    // per VC with eth edges here, whether they carry first-level ACKs
    std::array<std::optional<bool>, builder_config::MAX_NUM_VCS> first_level_ack{};
    // per VC, the downstream entries (compact, one bit each) a trimming profile took out
    std::array<uint32_t, builder_config::MAX_NUM_VCS> trimmed_downstreams{};
};

/*
 * The `FabricEriscDatamoverBuilder` is a general class that is used to build fabric router erisc kernels.
 * It is instantiated per fabric (erisc) router. It works closely with the `FabricEriscDatamoverConfig` class.
 *
 * Note on 2-ERISC enablement (Blackhole):
 *   Builder logic may enable an effective "fabric 2-ERISC" mode by default when the platform exposes
 *   two ERISCs on the Ethernet core and Fabric Tensix MUX is enabled. Decisions such as ERISC count and
 *   TXQ selection are derived from this effective mode. A presence-based disable env exists to force-disable.
 */
class FabricEriscDatamoverBuilder : public FabricDatamoverBuilderBase {
    friend class FabricRouterBuilder;
    friend class ComputeMeshRouterBuilder;

public:
    static constexpr size_t default_firmware_context_switch_interval = 10000;
    static constexpr auto default_firmware_context_switch_type = FabricEriscDatamoverContextSwitchType::WAIT_FOR_IDLE;

    // Default packet payload sizes (optimized for 4 tiles of Bfp8_b)
    // Users can configure larger sizes up to architecture-specific maximums
    // via FabricRouterConfig in SetFabricConfig()
    // payload only, no header
    static constexpr size_t default_packet_payload_size_bytes = tt::tile_size(tt::DataFormat::Bfp8_b) * 4;
    static constexpr size_t default_mesh_packet_payload_size_bytes = tt::tile_size(tt::DataFormat::Bfp8_b) * 4;

    // Architecture-specific maximum packet payload size limits
    //
    // Calculated from NoC constraints:
    //   max_payload = floor((max_noc_packet_size - max_packet_header_size) / tile_size) * tile_size
    //
    // Where:
    //   - Max NoC packet size: Wormhole = 8192 bytes, Blackhole = 16384 bytes
    //   - Max packet header size: 144 bytes (UDMHybridMeshPacketHeader)
    //   - Tile size (Bfp8_b): 1088 bytes
    //
    // Payload is rounded down to tile boundaries for efficient tile-aligned transfers.
    //
    // Wormhole:  (8192 - 144) / 1088 = 7.39 tiles -> 7 tiles = 7616 bytes
    // Blackhole: (16384 - 144) / 1088 = 14.93 tiles -> 14 tiles = 15232 bytes
    static constexpr size_t max_packet_payload_size_bytes_wormhole =
        tt::tile_size(tt::DataFormat::Bfp8_b) * 7;  // 7616 bytes
    static constexpr size_t max_packet_payload_size_bytes_blackhole =
        tt::tile_size(tt::DataFormat::Bfp8_b) * 14;  // 15232 bytes

    static_assert(default_packet_payload_size_bytes == 4352, "Packet size must be 4352 bytes");
    static_assert(default_mesh_packet_payload_size_bytes == 4352, "Mesh packet size must be 4352 bytes");

    // Get architecture-specific maximum packet payload size
    static size_t get_max_packet_payload_size_for_arch(tt::ARCH arch);

    FabricEriscDatamoverBuilder(
        const FabricContext& fabric_context,
        CoreType dispatch_core_type,
        const tt::tt_metal::CoreCoord& my_eth_core_logical,
        size_t my_noc_x,
        size_t my_noc_y,
        const FabricNodeId& local_fabric_node_id,
        const FabricNodeId& peer_fabric_node_id,

        const std::array<std::optional<size_t>, builder_config::max_downstream_edms>&
            receiver_channels_downstream_flow_control_semaphore_id,
        const std::array<std::optional<size_t>, builder_config::max_downstream_edms>&
            receiver_channels_downstream_teardown_semaphore_id,
        const std::array<size_t, builder_config::num_max_sender_channels>& sender_channels_flow_control_semaphore_id,
        const std::array<size_t, builder_config::num_max_sender_channels>& sender_channels_connection_semaphore_id,
        const std::array<size_t, builder_config::num_max_sender_channels>& sender_channels_buffer_index_semaphore_id,

        const FabricEriscDatamoverConfig& config,
        eth_chan_directions direction,
        std::vector<bool>&& sender_channel_injection_flags,
        bool deadlock_avoidance,
        bool build_in_worker_connection_mode = false,
        bool has_tensix_extension = false,
        std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_sender_channels_per_vc =
            std::nullopt,
        std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_receiver_channels_per_vc =
            std::nullopt,
        std::optional<ChannelTrimmingOverrides> channel_trimming_overrides = std::nullopt,
        std::optional<Vc0TrimFastPathInfo> vc0_trim_fast_path_info = std::nullopt,
        const RouterGraphInputs* graph_inputs = nullptr,
        std::optional<uint32_t> host_rdma_channel = std::nullopt);

    // fabric_context must outlive the returned builder.
    static FabricEriscDatamoverBuilder build(
        const FabricContext& fabric_context,
        CoreType dispatch_core_type,
        tt::tt_metal::IDevice* device,
        tt::tt_metal::Program& program,
        const tt::tt_metal::CoreCoord& ethernet_core,
        const FabricNodeId& local_fabric_node_id,
        const FabricNodeId& peer_fabric_node_id,
        const FabricEriscDatamoverConfig& config,
        std::vector<bool>&& sender_channel_injection_flags,
        bool deadlock_avoidance,
        bool build_in_worker_connection_mode = false,
        eth_chan_directions direction = eth_chan_directions::EAST,
        bool has_tensix_extension = false,
        std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_sender_channels_per_vc =
            std::nullopt,
        std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_receiver_channels_per_vc =
            std::nullopt,
        std::optional<ChannelTrimmingOverrides> channel_trimming_overrides = std::nullopt,
        std::optional<Vc0TrimFastPathInfo> vc0_trim_fast_path_info = std::nullopt,
        const RouterGraphInputs* graph_inputs = nullptr,
        std::optional<uint32_t> host_rdma_channel = std::nullopt);

    [[nodiscard]] SenderWorkerAdapterSpec build_connection_to_worker_channel() const;
    // Overload that accepts VC, absolute channel ID, and VC-relative channel ID
    [[nodiscard]] SenderWorkerAdapterSpec build_connection_to_fabric_channel(
        uint32_t vc, uint32_t absolute_channel_id, uint32_t vc_relative_channel_id) const;
    // Base class override (for backward compatibility, treats channel_id as VC0-relative)
    [[nodiscard]] SenderWorkerAdapterSpec build_connection_to_fabric_channel(uint32_t channel_id) const override;
    [[nodiscard]] SenderWorkerAdapterSpec build_connection_to_fabric_channel(uint32_t vc, uint32_t ds_edm) const;

    // The router kernel's compile-time args.
    [[nodiscard]] std::unordered_map<std::string, uint32_t> get_compile_time_args(uint32_t risc_id) const;

    // The length of each VC's downstream arrays in the kernel (VC0_DOWNSTREAM_EDM_SIZE and VC1_DOWNSTREAM_EDM_SIZE).
    // Note: This is only valid once the router's downstream connections are made.
    [[nodiscard]] std::array<uint32_t, 2> get_downstream_edm_array_sizes() const;

    // Creates the master routercandidate type that describes the router's downstream connections. Only valid once the
    // router's downstream connections are made.
    [[nodiscard]] MasterRouterCandidate describe_master_router_candidate() const;

    // Helper for `get_compile_time_args`
    void get_telemetry_compile_time_args(uint32_t risc_id, std::unordered_map<std::string, uint32_t>& named_args) const;

    // The router's shape (hostdevcommon/fabric_router_shape.h): get_compile_time_args emits it as args, the kernel
    // reads it back from them, and it sizes the router's runtime args.
    [[nodiscard]] RouterShape get_router_shape() const;

    // The roles of ERISC risc_id, as the kernel derives them from the IS_SENDER_CHANNEL_<i>_SERVICED /
    // IS_RECEIVER_CHANNEL_<i>_SERVICED args get_compile_time_args emits.
    [[nodiscard]] RouterRoles get_router_roles(uint32_t risc_id) const;

    // Every runtime-arg value, before packing. The counts say how much of each block is packed.
    [[nodiscard]] RouterRuntimeArgValues get_runtime_arg_values() const;

    // The runtime args of the router on ERISC risc_id as words, in the order it reads them: only the blocks its roles
    // read.
    [[nodiscard]] std::vector<uint32_t> get_runtime_args(uint32_t risc_id) const;

    void connect_to_downstream_edm(FabricDatamoverBuilderBase* downstream_builder);

    size_t get_configured_risc_count() const;

    // The unused L1 between this router's channel buffers and config.max_l1_loading_size (size 0 when none).
    MemoryRegion get_unallocated_l1_region() const { return config.get_unallocated_l1_region(); }

    // This router's channel buffers, as its link peer and the routers feeding it address them.
    const RouterChannelLayout& get_channel_layout() const { return layout_; }

    // Returns the resolved kernel build optimization level for this router.
    // This opt-level is per-builder/router, and should not be shared across builders.
    [[nodiscard]] tt::tt_metal::KernelBuildOptLevel get_kernel_opt_level() const;

    void dump_to_log() const {
        // TODO
    }

    void teardown_from_host(
        tt::tt_metal::IDevice* d,
        tt::tt_fabric::TerminationSignal termination_signal =
            tt::tt_fabric::TerminationSignal::IMMEDIATELY_TERMINATE) const;

    void set_firmware_context_switch_interval(size_t interval);
    void set_firmware_context_switch_type(FabricEriscDatamoverContextSwitchType type);
    // Ethernet TX queue keepalive period in cycles (ETH_TXQ_LOCAL_SEQ_UPDATE_TIMEOUT), set by the router while it
    // runs. 0 leaves the firmware's value.
    void set_eth_txq_seq_update_timeout(uint32_t cycles);
    // EXPERIMENTAL (Blackhole): bypass the link's RX FEC decoder while the router runs, and set the TX queues' resend
    // timeout (ETH_TXQ_REMOTE_SEQ_TIMEOUT); both restored at teardown. 0 keeps the firmware's timeout.
    void set_eth_fec_decoder_bypass(bool bypass, uint32_t txq_resend_timeout_cycles);
    void set_wait_for_host_signal(bool wait_for_host_signal);

    bool is_first_level_ack_enabled() const { return this->enable_first_level_ack; }
    // The channel trimming profile entry that turned off this router's unused channels, if one was applied.
    const std::optional<ChannelTrimmingOverrides>& get_channel_trimming_overrides() const {
        return channel_trimming_overrides_;
    }
    // Whether the fabric's Tensix mux carries sender channel `channel` (its flat index) instead of this router.
    bool is_sender_channel_carried_by_mux(size_t channel) const;

    //    protected:
    const FabricContext& fabric_context_;
    CoreType dispatch_core_type_;
    tt::tt_metal::CoreCoord my_eth_core_logical;
    chan_id_t my_eth_channel;

    FabricEriscDatamoverConfig config;

    FabricNodeId local_fabric_node_id = FabricNodeId(MeshId{0}, 0);
    FabricNodeId peer_fabric_node_id = FabricNodeId(MeshId{0}, 0);
    bool is_inter_mesh = false;  // True if this data mover connects to a different mesh (inter-mesh router)
    size_t handshake_address = 0;
    size_t channel_buffer_size = 0;

    std::shared_ptr<tt::tt_fabric::ChannelConnectionWriterAdapter> receiver_channel_to_downstream_adapter;
    std::array<std::shared_ptr<tt::tt_fabric::FabricChannelAllocator>, builder_config::max_downstream_edms>
        downstream_allocators = {};

    std::array<size_t, builder_config::num_max_receiver_channels> receiver_channels_num_buffers = {};
    std::array<size_t, builder_config::num_max_receiver_channels> local_receiver_channels_buffer_address = {};

    std::array<size_t, builder_config::num_max_sender_channels> local_sender_channels_connection_info_addr = {};

    size_t termination_signal_ptr = 0;
    size_t edm_local_sync_ptr = 0;
    size_t edm_local_tensix_sync_ptr = 0;
    size_t edm_status_ptr = 0;
    size_t downstream_edms_connected = 0;

    // Semaphore IDs
    // this is the receiver channel's local sem for flow controlling with downstream fabric sender
    std::array<std::optional<size_t>, builder_config::max_downstream_edms>
        receiver_channels_downstream_flow_control_semaphore_id = {};
    std::array<std::optional<size_t>, builder_config::max_downstream_edms>
        receiver_channels_downstream_teardown_semaphore_id = {};
    std::array<size_t, builder_config::num_max_sender_channels> sender_channels_flow_control_semaphore_id = {};
    std::array<size_t, builder_config::num_max_sender_channels> sender_channels_connection_semaphore_id = {};
    std::array<size_t, builder_config::num_max_sender_channels> sender_channels_buffer_index_semaphore_id = {};

    mutable std::array<bool, builder_config::num_max_sender_channels>
        sender_channel_connection_liveness_check_disable_array = {};

    mutable std::vector<bool> sender_channel_is_traffic_injection_channel_array;

    // Actual channel counts per VC for this specific router (may differ from config max)
    std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_sender_channels_per_vc_ = std::nullopt;
    std::optional<std::array<std::size_t, builder_config::MAX_NUM_VCS>> actual_receiver_channels_per_vc_ = std::nullopt;
    std::optional<Vc0TrimFastPathInfo> vc0_trim_fast_path_info_ = std::nullopt;
    // This router's host_rdma sender channel (its VC0 index), as its shape names it (RouterVcShape::host_rdma_channel)
    std::optional<uint32_t> host_rdma_channel_;
    // FabricContext::router_needs_deadlock_avoidance, as the caller asked it; trimming may still turn it off
    bool deadlock_avoidance_ = false;
    bool inter_domain_ = false;
    bool on_domain_edge_ = false;
    std::optional<Vc2DomainInputs> vc2_domain_;
    RouterChannelLayout layout_;  // as published
    std::array<std::optional<bool>, builder_config::MAX_NUM_VCS> graph_first_level_ack_{};
    std::array<uint32_t, builder_config::MAX_NUM_VCS> trimmed_downstreams_{};

    bool build_in_worker_connection_mode = false;
    size_t firmware_context_switch_interval = default_firmware_context_switch_interval;
    FabricEriscDatamoverContextSwitchType firmware_context_switch_type = default_firmware_context_switch_type;
    uint32_t eth_txq_seq_update_timeout = 0;
    bool eth_fec_decoder_bypass = false;
    uint32_t eth_txq_resend_timeout = 0;
    bool fuse_receiver_flush_and_completion_ptr = true;
    bool wait_for_host_signal = false;
    bool has_tensix_extension = false;
    uint32_t num_downstream_tensix_connections = 0;
    bool udm_mode = false;                        // UDM mode: router connects to local tensix relay
    uint32_t local_tensix_relay_num_buffers = 0;  // Number of buffers in the local relay channel

private:
    // Helper for get_compile_time_args: the stream registers of this router's channels, from its layout, and those it
    // writes on other routers, from theirs.
    void emit_stream_registers(
        std::unordered_map<std::string, uint32_t>& named_args,
        const std::array<size_t, builder_config::MAX_NUM_VCS>& sender_channels_per_vc,
        const std::array<std::optional<uint32_t>, builder_config::MAX_NUM_VCS>& receiver_channel_of_vc,
        const PeerReceiversBySenderVc& far_receivers) const;

    // The number of sender channels this router has on a VC (its actual counts, else the config's).
    [[nodiscard]] size_t get_actual_sender_channel_count(uint32_t vc) const;

    // Per-RISC channel servicing flags [risc_id][channel_id]
    std::array<std::array<bool, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS> is_sender_channel_serviced_{};
    std::array<std::array<bool, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS> is_receiver_channel_serviced_{};

    // Whether the router runs in Tensix mux mode: the fabric's mux feeds its worker channel and takes its forwards.
    bool is_mux_mode() const;

    // Apply channel trimming overrides: disables unused sender/receiver channels
    // and stores overrides for compile-time arg generation (RX forwarding disable flags).
    void apply_channel_trimming_overrides(const ChannelTrimmingOverrides& overrides);

    // Channel trimming overrides (from imported profile)
    std::optional<ChannelTrimmingOverrides> channel_trimming_overrides_;

    // first level acks are acknowledgement credits sent from receiver to sender channels on receipt of packets
    // and can be used to know when the sender is able to recover a buffer slot in the channel, for new data from
    // its producer(s).
    // First level acks are required for any topologies that are using bubble flow control (e.g. ring/torus topologies)
    // it is optional for other topologies and usually hurts performance in those other cases due to added CPU overheads
    bool enable_first_level_ack = false;

    // An inter-domain router whose link is down relays everything it would send over the NoC into the relay sender
    // (VC0) of a same-side router on another plane. Where that sender is, as the kernel's relay loop takes it.
    struct InterDomainRelay {
        uint32_t noc_x = 0;
        uint32_t noc_y = 0;
        uint32_t first_slot_addr = 0;
        uint32_t num_slots = 0;
        uint32_t registration_addr = 0;
        uint32_t location_info_addr = 0;
        uint32_t free_slots_register = 0;
        // a live router owning a plane that splits some of what it sends to the target (an aux router), not a down one
        bool split = false;
    };
    std::optional<InterDomainRelay> inter_domain_relay_;
    // A live inter-domain router that also lands traffic on its scatter partner's plane (its scatter bank is listed as
    // VC0's downstream connections).
    bool inter_domain_scatter_ = false;

    // This router relays into `target`'s VC0 sender channel (absolute and VC-relative index).
    void setup_inter_domain_relay(
        FabricEriscDatamoverBuilder& target, uint32_t absolute_channel_id, uint32_t vc_relative_channel_id);

    // Scenario 4: an aux router (a live link on a plane its chip has no domain router on) hands everything its VC2
    // receiver takes to the receive relay of a same-side router owning a plane: that router's VC0 receiver channel,
    // idle on an inter-domain router (its peer sends only into VC2). Where that channel is, as the aux's receive
    // relay loop takes it.
    struct InterDomainReceiveRelay {
        uint32_t noc_x = 0;
        uint32_t noc_y = 0;
        uint32_t first_slot_addr = 0;
        uint32_t num_slots = 0;
        uint32_t packets_received_register = 0;
    };
    std::optional<InterDomainReceiveRelay> inter_domain_receive_relay_;
    // The owner's side: the aux router feeding its receive relay, which it credits.
    struct InterDomainReceiveRelayed {
        uint32_t aux_noc_x = 0;
        uint32_t aux_noc_y = 0;
    };
    std::optional<InterDomainReceiveRelayed> inter_domain_receive_relayed_;

    // This (aux) router's VC2 receiver relays into `owner`'s receive relay.
    void setup_inter_domain_receive_relay(FabricEriscDatamoverBuilder& owner);

    // Shared helper for setting up VC connections
    // upstream_vc_idx: VC of this router's receiver channel
    // downstream_vc_idx: VC of downstream router's sender channel
    // absolute_channel_id: flattened channel index across all VCs (for flat arrays)
    // vc_relative_channel_id: 0-based index within the VC (for allocator calls)
    // For normal connections: upstream_vc_idx == downstream_vc_idx
    // For crossover (inter-mesh to intra-mesh): upstream_vc_idx=0, downstream_vc_idx=1
    void setup_downstream_vc_connection(
        FabricDatamoverBuilderBase* downstream_builder,
        uint32_t upstream_vc_idx,
        uint32_t downstream_vc_idx,
        uint32_t absolute_channel_id,
        uint32_t vc_relative_channel_id);

    // Internal implementation for connect_to_downstream_edm
    void connect_to_downstream_edm_impl(FabricDatamoverBuilderBase* downstream_builder);

    // Configure telemetry settings for all RISC cores
    void configure_telemetry_settings();
};

}  // namespace tt::tt_fabric
