// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
// UMD: re-exports CoreType (used in append_fabric_connection/FabricHandle default params).
#include <tt-umd/types/core_coordinates.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <optional>
#include <hostdevcommon/fabric_common.h>

namespace tt::tt_metal {
class Program;
struct ProgramDescriptor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshDevice;
class MeshShape;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_fabric {
class ControlPlane;
class FabricNodeId;
enum class RoutingDirection;
struct FabricEriscDatamoverConfig;
namespace detail {
class Metal2FabricMuxConfigAccess;
}  // namespace detail
// Maximum buffer size of one full-size fabric channel in `mesh_device`'s context.
size_t get_tt_fabric_channel_buffer_size_bytes(const tt::tt_metal::distributed::MeshDevice& mesh_device);
size_t get_tt_fabric_packet_header_size_bytes();
size_t get_tt_fabric_max_payload_size_bytes();

// Used to get the run-time args for establishing connection with the fabric router.
// The API appends the connection specific run-time args to the set of existing
// run-time args for the worker programs, which allows the workers to conveniently
// build connection management object(s) using the run-time args.
// It is advised to call the API once all the other run-time args for the program are
// determined/pushed to keep things clean and avoid any extra arg management.
//
// Template parameter ProgramOrDescriptor defaults to Program. When ProgramDescriptor is passed,
// it adds SemaphoreDescriptors instead of creating semaphores.
//
// Inputs:
// mesh_device: the mesh device whose fabric (context) the connection is resolved in
// src_chip_id: physical chip id/device id of the sender chip
// dst_chip_id: physical chip id/device id of the receiver chip
// link_idx: the link (0..n) to use b/w the src_chip_id and dst_chip_id. On WH for
//                instance we can have upto 4 active links b/w two chips
// worker_program_or_desc: program handle or program descriptor
// worker_core: worker core logical coordinates
// worker_args: list of existing run-time args to which the connection args will be appended
// core_type: core type which the worker will be running on (defaults to WORKER)
//
// Constraints:
// 1. Currently the sender and receiver chip should be physically adjacent (for 1D)
// 2. Currently the sender and receiver chip should be on the same mesh (for 1D)
// 3. When connecting with 1D fabric routers, users are responsible for setting up the
// connection appropriately. The API will not perform any checks to ensure that the
// connection is indeed a 1D connection b/w all the workers.
template <typename ProgramOrDescriptor = tt::tt_metal::Program>
void append_fabric_connection_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    uint32_t link_idx,
    ProgramOrDescriptor& worker_program_or_desc,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    CoreType core_type = CoreType::WORKER);

enum class FabricApiType : uint8_t {
    Linear = 0,
    Mesh = 1,
};

// Checks intra-mesh adjacency in the originating mesh's context without allocating Ethernet directions.
bool are_intra_mesh_neighbors(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, const FabricNodeId& node_a, const FabricNodeId& node_b);

// Returns the eth directions in which src and dst are directly connected, resolved in the mesh device's context.
std::vector<eth_chan_directions> get_neighbor_eth_directions(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id);

// Appends connection manager RT args for one or more routes.
// next_hop_nodes: vector of next-hop nodes, one per route.
// connection_link_indices: optional per-route link indices; if empty, a valid link is auto-selected.
// api_type: set envvar for the kernel to indicate which fabric API type being used. Linear or Mesh.
template <typename ProgramOrDescriptor>
void append_routing_plane_connection_manager_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    FabricApiType api_type = FabricApiType::Linear,
    CoreType core_type = CoreType::WORKER);

// append runtime parameter for RoutingPlaneConnectionManager
// convenience function using RoutingDirection's
template <typename ProgramOrDescriptor>
uint32_t append_routing_plane_connection_manager_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const std::vector<eth_chan_directions>& attempted_directions,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    FabricApiType api_type = FabricApiType::Linear,
    CoreType core_type = CoreType::WORKER);

// returns which links on a given src chip are available for forwarding the data to a dst chip
// these link indices can then be used to establish connection with the fabric routers
// `mesh_device` selects the context the fabric is resolved in; src and dst need not belong to it.
std::vector<uint32_t> get_forwarding_link_indices(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id);

// returns the logical ethernet core on src that link_idx forwards through toward dst, for a link index
// from get_forwarding_link_indices. Resolved in the mesh device's context.
tt::tt_metal::CoreCoord get_forwarding_eth_core(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    uint32_t link_idx);

std::unordered_map<MeshId, tt::tt_metal::distributed::MeshShape> get_physical_mesh_shapes();

std::vector<FabricType> get_all_mgd_fabric_types();

// The fabric topology of `mesh_device`'s context.
tt::tt_fabric::Topology get_fabric_topology(const tt::tt_metal::distributed::MeshDevice& mesh_device);

// True when the fabric built for `mesh_device`'s context carries inter-mesh traffic on VC0, with no VC1.
// TT_METAL_FABRIC_DISABLE_INTERMESH_VC=1 asks for it; the builder keeps VC1 when meshes need pass-through.
bool is_intermesh_vc_disabled(const tt::tt_metal::distributed::MeshDevice& mesh_device);

struct FabricEriscDatamoverKernelConfig {
    tt::tt_metal::Program& program;
    const std::string& kernel_path;
    const tt::tt_metal::CoreCoord& eth_core;
    tt::tt_metal::DataMovementProcessor risc_id;
    tt::tt_metal::NOC noc_id;
    const std::vector<uint32_t>& compile_time_args;
    const std::unordered_map<std::string, uint32_t>& named_compile_time_args;
    const std::vector<uint32_t>& runtime_args;
    std::optional<tt::tt_metal::KernelBuildOptLevel> opt_level;
};

tt::tt_metal::KernelHandle generate_erisc_datamover_kernel(const FabricEriscDatamoverKernelConfig& edm_kernel_config);

/**
 * Call before creating unit meshes to enable fabric with the specified number of routing planes.
 * Currently, setting num_routing_planes dictates how many routing planes the fabric should be active on
 * for that init sequence. The number of routing planes fabric will be initialized on will be the max
 * of all the values specified by different clients. If a client wants to initialize fabric on all the
 * available routing planes, num_routing_planes can be left unspecified.
 * With STRICT_SYSTEM_HEALTH_SETUP_MODE, fabric init fails if two neighbouring chips of a mesh have fewer links than the
 * requested number of planes. With RELAXED_SYSTEM_HEALTH_SETUP_MODE, fabric runs on the planes that are available.
 * NOTE: This does not 'reserve' routing planes for any clients, but is rather a global setting.
 * NOTE: num_routing_planes includes the plane that dispatch uses to reach remote (non-MMIO) chips. On a system with
 * remote chips, request at least 2 to leave one for the workload.
 *
 * Return value: void
 *
 * | Argument             | Description                      | Data type              | Required |
 * |---------------------|----------------------------------|------------------------|----------|
 * | fabric_config       | Fabric config to set             | FabricConfig           | Yes      |
 * | reliability_mode    | Reliability mode for fabric      | FabricReliabilityMode  | No       |
 * | num_routing_planes  | Number of routing planes         | optional<uint8_t>      | No       |
 * | fabric_tensix_config| Tensix fabric configuration      | FabricTensixConfig     | No       |
 * | fabric_udm_mode     | Unified DataMovement mode        | FabricUDMMode          | No       |
 * | fabric_manager      | Fabric manager mode              | FabricManagerMode      | No       |
 * | router_config       | Router-level configuration       | FabricRouterConfig     | No       |
 */
void SetFabricConfig(
    FabricConfig fabric_config,
    FabricReliabilityMode reliability_mode = FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
    std::optional<uint8_t> num_routing_planes = std::nullopt,
    FabricTensixConfig fabric_tensix_config = FabricTensixConfig::DISABLED,
    FabricUDMMode fabric_udm_mode = FabricUDMMode::DISABLED,
    FabricManagerMode fabric_manager = FabricManagerMode::DEFAULT,
    FabricRouterConfig router_config = FabricRouterConfig{});

// Returns the fabric configuration in effect in `mesh_device`'s context.
FabricConfig GetFabricConfig(const tt::tt_metal::distributed::MeshDevice& mesh_device);

// Same, in the default context.
[[deprecated("Use the overload that takes a MeshDevice instead. This API will be removed after 2026-12-31.")]]
FabricConfig GetFabricConfig();

namespace experimental {

// How many ethernet links the weakest hop along one row or column can open. Planes held back for
// dispatch do not count. `cluster_axis` picks the direction: 0 runs down a column, 1 runs along a
// row. `row_or_col` picks which one of them. Returns 0 if no hop could be measured.
size_t get_number_of_available_routing_planes(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, size_t cluster_axis, size_t row_or_col);
}  // namespace experimental

/******************** Fabric Mux **********************/

/*
    Full size channel supports transfers of packet header + payload.
    This should be used for cases when a payload needs to be sent to a remote end point.

    Header only channel only supports transfer of packet headers.
    This channel is for flow control and useful for sending credits back to the sender.
*/
enum class FabricMuxChannelType : uint8_t { FULL_SIZE_CHANNEL = 0, HEADER_ONLY_CHANNEL = 1 };

class FabricMuxConfig {
    static constexpr uint8_t default_num_buffers = 8;
    static constexpr size_t default_num_full_size_channel_iters = 1;
    static constexpr size_t default_num_iters_between_teardown_checks = 32;

public:
    // Builds the config in `mesh_device`'s context. The config keeps no handle to the device, so the fabric must be
    // set up (the device open) by the time it is built.
    FabricMuxConfig(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        uint8_t num_full_size_channels,
        uint8_t num_header_only_channels,
        uint8_t num_buffers_full_size_channel,
        uint8_t num_buffers_header_only_channel,
        size_t buffer_size_bytes_full_size_channel,
        size_t base_l1_address,
        CoreType core_type = CoreType::WORKER,
        // usable_l1_end_address is highest L1 address the memory map may reach, exclusive.  A caller that wants the
        // mux kept clear of L1_SMALL, to avoid clobbering persistent semaphores, passes
        // the L1_SMALL floor here. 0 means "use the physical end of L1".
        size_t usable_l1_end_address = 0);

    // Builds the config in `control_plane`'s context. For metal code that has a context but no MeshDevice, such as
    // the dispatch relay mux, which is configured before any MeshDevice exists.
    FabricMuxConfig(
        const ControlPlane& control_plane,
        uint8_t num_full_size_channels,
        uint8_t num_header_only_channels,
        uint8_t num_buffers_full_size_channel,
        uint8_t num_buffers_header_only_channel,
        size_t buffer_size_bytes_full_size_channel,
        size_t base_l1_address,
        CoreType core_type = CoreType::WORKER,
        size_t usable_l1_end_address = 0);

    // Returns the compile time args to be passed for the mux kernel. The mux connects to the fabric tensix extension
    // when the context's fabric has it enabled, and to the fabric router otherwise.
    std::vector<uint32_t> get_fabric_mux_compile_time_args() const;

    // Returns the compile time args for relay mux. The relay mux always connects to the fabric router (never a
    // tensix extension) and waits for the router to be ready.
    std::vector<uint32_t> get_fabric_mux_compile_time_args_for_relay_mux() const;

    // Returns the run-time arguments for the mux kernel depending on the connection setup with fabric router.
    // Resolves the fabric connection in `mesh_device`'s context. src and dst do not have to belong to the device.
    template <typename ProgramOrDescriptor = tt::tt_metal::Program>
    std::vector<uint32_t> get_fabric_mux_run_time_args(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        const FabricNodeId& src_fabric_node_id,
        const FabricNodeId& dst_fabric_node_id,
        uint32_t link_idx,
        ProgramOrDescriptor& mux_program_or_desc,
        const tt::tt_metal::CoreCoord& mux_logical_core) const;

    // Same as above, but resolves the fabric connection in `control_plane`'s context. Pass the control plane this
    // config was built against.
    template <typename ProgramOrDescriptor = tt::tt_metal::Program>
    std::vector<uint32_t> get_fabric_mux_run_time_args(
        const ControlPlane& control_plane,
        const FabricNodeId& src_fabric_node_id,
        const FabricNodeId& dst_fabric_node_id,
        uint32_t link_idx,
        ProgramOrDescriptor& mux_program_or_desc,
        const tt::tt_metal::CoreCoord& mux_logical_core) const;

    uint8_t get_num_channels(FabricMuxChannelType channel_type) const;
    uint8_t get_num_buffers(FabricMuxChannelType channel_type) const;
    size_t get_buffer_size_bytes(FabricMuxChannelType channel_type) const;
    size_t get_status_address() const;
    size_t get_termination_signal_address() const;
    size_t get_channel_credits_stream_id(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    size_t get_channel_base_address(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    size_t get_connection_info_address(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    size_t get_connection_handshake_address(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    size_t get_flow_control_address(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    size_t get_buffer_index_address(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    void set_num_full_size_channel_iters(size_t new_val);

    size_t get_memory_map_end_address() const;

    // The get_memory_map_end_address() a config built with these arguments against `mesh_device` would have, without
    // building one.
    static size_t compute_memory_map_end_address(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        uint8_t num_full_size_channels,
        uint8_t num_header_only_channels,
        uint8_t num_buffers_full_size_channel,
        uint8_t num_buffers_header_only_channel,
        size_t buffer_size_bytes_full_size_channel,
        size_t base_l1_address);

    // The address a mux's memory map must end by on a `core_type` core of `mesh_device`: the physical end of L1, or
    // usable_l1_end_address when that is lower (0 means no lower bound). The constructor fails when the map ends past
    // it, so compare compute_memory_map_end_address() against it to size a mux that will build.
    static size_t compute_l1_end_address(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        CoreType core_type = CoreType::WORKER,
        size_t usable_l1_end_address = 0);

    // Returns vector of pairs of base addresses and size to clear
    std::vector<std::pair<size_t, size_t>> get_memory_regions_to_clear() const;

    // Places the mux's L1 map in program-local L1, where the program's circular buffers go, instead of at the fixed
    // base_l1_address: adds a circular buffer on `mux_cores`, at the lowest index free on all of them, to hold the
    // map, and a semaphore on `mux_cores` in which the mux publishes the map's address once it is ready for traffic.
    // A circular buffer added later on a mux core must use another index. Persistent L1 on those
    // cores, such as a PrefetcherPipe ring, then stays below the map instead of under it.
    //
    // The config must be built with base_l1_address = 0, so every address getter returns an offset into the map.
    // A client passes those offsets and get_l1_base_semaphore_id(), in place of get_status_address(), to
    // build_connection_to_program_local_fabric_mux() (tt_fabric_mux_interface.hpp), which waits for the map's address
    // and adds it to them.
    // Worker muxes only. Call before get_fabric_mux_compile_time_args().
    void place_in_program_local_l1(tt::tt_metal::ProgramDescriptor& desc, const tt::tt_metal::CoreRangeSet& mux_cores);
    void place_in_program_local_l1(tt::tt_metal::Program& program, const tt::tt_metal::CoreRangeSet& mux_cores);

    bool is_in_program_local_l1() const;

    // Semaphore, the same id on every mux core, in which a mux placed in program-local L1 publishes the L1 address of
    // its map. Requires is_in_program_local_l1().
    uint32_t get_l1_base_semaphore_id() const;

private:
    friend class detail::Metal2FabricMuxConfigAccess;

    // Places the mux's L1 map in program-local L1 that the caller reserves on the mux core, instead of at the fixed
    // base_l1_address: the mux reads the map's address from its first common runtime arg, and publishes it in
    // semaphore `l1_base_semaphore_id` of the mux core once it is ready for traffic. Returns the number of bytes that
    // the caller reserves. Clients connect as they do to a mux placed with place_in_program_local_l1.
    // The config must be built with base_l1_address = 0. Worker muxes only. Call before
    // get_fabric_mux_compile_time_args().
    uint32_t place_in_caller_reserved_l1(uint32_t l1_base_semaphore_id);

    // Checks that this config can move to program-local L1 and returns the size of the circular buffer that holds it.
    uint32_t validate_program_local_l1_placement() const;

    // Returns the base compile time args without stream IDs
    std::vector<uint32_t> get_fabric_mux_compile_time_main_args(
        size_t fabric_endpoint_channel_num_buffers, bool wait_for_fabric_endpoint_ready) const;

    void validate_channel_id(FabricMuxChannelType channel_type, uint8_t channel_id) const;
    uint8_t get_channel_global_offset(FabricMuxChannelType channel_type, uint8_t channel_id) const;

    // Helper function to add stream IDs and flags to compile time args
    void append_default_stream_ids_to_ct_args(std::vector<uint32_t>& ct_args) const;
    void append_default_persistent_channel_flags_to_ct_args(std::vector<uint32_t>& ct_args) const;

    // Private struct for memory management
    struct MemoryRegion {
        size_t base_address;
        size_t unit_size;
        size_t num_units;

        MemoryRegion() = default;
        MemoryRegion(size_t base, size_t unit_sz, size_t count);

        size_t get_address(size_t offset = 0) const;
        size_t get_end_address() const;
        size_t get_total_size() const;
    };

    // The mux's L1 regions, in address order from the base address.
    struct MemoryMap {
        MemoryRegion status;
        MemoryRegion local_fabric_router_status;
        MemoryRegion termination_signal;
        MemoryRegion connection_info;
        MemoryRegion connection_handshake;
        MemoryRegion flow_control;
        MemoryRegion buffer_index;
        MemoryRegion full_size_channels;
        MemoryRegion header_only_channels;

        // The end of the last region (header-only channels)
        size_t get_end_address() const;
    };

    // Lays out the mux's L1 regions from `base_l1_address`. The constructor and compute_memory_map_end_address() both
    // use it, so the end address a caller budgets with is the one the mux gets.
    static MemoryMap lay_out_memory_map(
        size_t base_l1_address,
        size_t noc_aligned_address_size_bytes,
        uint8_t num_full_size_channels,
        uint8_t num_header_only_channels,
        uint8_t num_buffers_full_size_channel,
        uint8_t num_buffers_header_only_channel,
        size_t buffer_size_bytes_full_size_channel,
        size_t buffer_size_bytes_header_only_channel);

    // A channel built with 0 buffers gets default_num_buffers, so its kernel compiles; it carries no traffic.
    static uint8_t num_buffers_or_default(uint8_t num_buffers);

    CoreType core_type_ = CoreType::WORKER;
    uint8_t core_type_index_ = 0;

    uint8_t noc_aligned_address_size_bytes_ = 0;

    uint8_t num_full_size_channels_ = 0;
    uint8_t num_header_only_channels_ = 0;
    uint8_t num_buffers_full_size_channel_ = 0;
    uint8_t num_buffers_header_only_channel_ = 0;
    size_t buffer_size_bytes_full_size_channel_ = 0;
    size_t buffer_size_bytes_header_only_channel_ = 0;

    size_t num_full_size_channel_iters_ = default_num_full_size_channel_iters;
    size_t num_iters_between_teardown_checks_ = default_num_iters_between_teardown_checks;
    // The fabric endpoints the mux can connect to, read from the fabric context when the config is built. A channel
    // count of 0 means that endpoint is unavailable in the context.
    bool connect_via_tensix_ = false;
    size_t fabric_router_channel_num_buffers_ = 0;
    size_t fabric_tensix_channel_num_buffers_ = 0;
    size_t fabric_endpoint_status_address_ = 0;

    MemoryMap memory_map_{};

    // Set by place_in_program_local_l1 or place_in_caller_reserved_l1. Only place_in_program_local_l1 sets
    // program_local_l1_cb_index_.
    bool in_program_local_l1_ = false;
    uint8_t program_local_l1_cb_index_ = 0;
    uint32_t l1_base_semaphore_id_ = 0;
    // Set by place_in_caller_reserved_l1: the mux reads its map's address from its first common runtime arg.
    bool l1_base_in_common_runtime_arg_ = false;

    // The compile-time arg that tells the mux kernel where its map is.
    uint32_t l1_placement_compile_time_arg() const;
};

/*
 * Transient dual-RISC fabric mux (forwarder on RISCV_0, manager on RISCV_1).
 * Auto-terminates after all clients disconnect. Supports up to 64 logical
 * channels. Uses the full WH/BH NOC transaction-ID pool for the shared TRID
 * ring (kTridRingCapacity).
 *
 * Host surface is intentionally narrow so callers wire through
 * append_client_connection_rt_args + add_fabric_mux_v2_to_program and the
 * device-side FabricMuxV2Sender, rather than reconstructing V1-style per-field
 * address getters. get_memory_map_end_address() is for L1 budgeting only.
 */
class FabricMuxV2Config {
public:
    // Fixed to the full WH/BH NOC transaction ID pool (NOC_MAX_TRANSACTION_ID + 1).
    static constexpr uint32_t kTridRingCapacity = 16;

    struct ClientSemaphores {
        uint32_t flow_control_sem_id = 0;
        uint32_t teardown_sem_id = 0;
    };

    // mesh_device selects the context whose HAL and fabric config the mux L1 map is computed against.
    FabricMuxV2Config(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        uint8_t num_channels,
        uint8_t num_buffers_per_channel,
        size_t channel_buffer_size_bytes,
        size_t base_l1_address,
        // Highest L1 address the memory map may reach, exclusive. 0 means "use the physical end of L1".
        // Unlike V1 there is no shrink loop here, so a ceiling that binds is a hard error rather than a
        // smaller mux.
        size_t usable_l1_end_address = 0);

    void append_client_connection_rt_args(
        const tt::tt_metal::CoreCoord& mux_virtual_core,
        uint8_t logical_channel_id,
        const ClientSemaphores& client_semaphores,
        std::vector<uint32_t>& worker_args) const;

    // Exclusive end of the mux L1 map (for host-side L1 budgeting / placement).
    size_t get_memory_map_end_address() const;

    // Places the mux's L1 map in program-local L1, where the program's circular buffers go, instead of at the fixed
    // base_l1_address: adds a circular buffer on `mux_cores`, at the lowest index free on all of them, to hold the
    // map, and a semaphore on `mux_cores` in which the mux publishes the map's address when it starts. A circular
    // buffer added later on a mux core must use another index. Persistent L1 on those cores, such as
    // a PrefetcherPipe ring, then stays below the map instead of under it. The config must be built with
    // base_l1_address = 0. Clients need no change: append_client_connection_rt_args passes the semaphore, and
    // FabricMuxV2Sender adds the published address before it opens. Call before add_fabric_mux_v2_to_program for
    // any of `mux_cores`.
    void place_in_program_local_l1(tt::tt_metal::ProgramDescriptor& desc, const tt::tt_metal::CoreRangeSet& mux_cores);
    void place_in_program_local_l1(tt::tt_metal::Program& program, const tt::tt_metal::CoreRangeSet& mux_cores);

private:
    friend class detail::Metal2FabricMuxConfigAccess;
    friend void add_fabric_mux_v2_to_program(
        tt::tt_metal::Program& program,
        const FabricMuxV2Config& config,
        const tt::tt_metal::CoreCoord& mux_logical_core,
        const std::vector<uint32_t>& downstream_sender_rt_args,
        tt::tt_metal::NOC forwarder_noc);
    friend void add_fabric_mux_v2_to_program(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        tt::tt_metal::Program& program,
        const FabricMuxV2Config& config,
        const tt::tt_metal::CoreCoord& mux_logical_core,
        const FabricNodeId& src_fabric_node_id,
        const FabricNodeId& dst_fabric_node_id,
        uint32_t link_idx,
        tt::tt_metal::NOC forwarder_noc);
    friend void add_fabric_mux_v2_to_program(
        tt::tt_metal::ProgramDescriptor& desc,
        const FabricMuxV2Config& config,
        const tt::tt_metal::CoreCoord& mux_logical_core,
        const std::vector<uint32_t>& downstream_sender_rt_args,
        tt::tt_metal::NOC forwarder_noc);
    friend void add_fabric_mux_v2_to_program(
        const tt::tt_metal::distributed::MeshDevice& mesh_device,
        tt::tt_metal::ProgramDescriptor& desc,
        const FabricMuxV2Config& config,
        const tt::tt_metal::CoreCoord& mux_logical_core,
        const FabricNodeId& src_fabric_node_id,
        const FabricNodeId& dst_fabric_node_id,
        uint32_t link_idx,
        tt::tt_metal::NOC forwarder_noc);

    // Places the mux's L1 map in program-local L1 that the caller reserves on the mux core, instead of at the fixed
    // base_l1_address: the forwarder and the manager read the map's address from their first common runtime arg, and
    // the mux publishes it in semaphore `l1_base_semaphore_id` of the mux core when it starts. Returns the number of
    // bytes that the caller reserves. Clients connect as they do to a mux placed with place_in_program_local_l1.
    // The config must be built with base_l1_address = 0. Call before get_fabric_mux_v2_named_compile_time_args() and
    // append_client_connection_rt_args().
    uint32_t place_in_caller_reserved_l1(uint32_t l1_base_semaphore_id);

    // The named compile-time args of the mux's forwarder and manager kernels, without the ids of the two mux-core
    // semaphores that add_fabric_mux_v2_to_program adds.
    std::unordered_map<std::string, uint32_t> get_fabric_mux_v2_named_compile_time_args() const;
    void validate_logical_channel_id(uint8_t logical_channel_id) const;
    // Checks that this config can move to program-local L1 and returns the size of the circular buffer that holds it.
    uint32_t validate_program_local_l1_placement() const;

    struct MemoryRegion {
        size_t base_address = 0;
        size_t unit_size = 0;
        size_t num_units = 0;

        MemoryRegion() = default;
        MemoryRegion(size_t base, size_t unit_sz, size_t count);

        size_t get_address(size_t offset = 0) const;
        size_t get_end_address() const;
    };

    size_t noc_aligned_address_size_bytes_ = 0;
    uint8_t num_channels_ = 0;
    uint8_t num_buffers_per_channel_ = 0;
    size_t channel_buffer_size_bytes_ = 0;
    size_t per_channel_scalar_region_stride_bytes_ = 0;
    uint32_t forwarder_service_burst_size_ = 0;
    uint32_t trid_ring_capacity_ = 0;

    MemoryRegion status_region_;
    MemoryRegion connection_info_region_;
    MemoryRegion connection_handshake_region_;
    MemoryRegion shared_ring_region_;
    MemoryRegion channel_region_;
    MemoryRegion shared_control_region_;
    MemoryRegion credit_notify_scratch_region_;

    size_t memory_map_end_address_ = 0;

    // Set by place_in_program_local_l1 or place_in_caller_reserved_l1. Only place_in_program_local_l1 sets
    // program_local_l1_cb_index_.
    bool in_program_local_l1_ = false;
    uint8_t program_local_l1_cb_index_ = 0;
    uint32_t l1_base_semaphore_id_ = 0;
    // Set by place_in_caller_reserved_l1: the mux reads its map's address from its first common runtime arg.
    bool l1_base_in_common_runtime_arg_ = false;

    // The compile-time arg that tells the mux kernels where their map is.
    uint32_t l1_placement_compile_time_arg() const;
};

void add_fabric_mux_v2_to_program(
    tt::tt_metal::Program& program,
    const FabricMuxV2Config& config,
    const tt::tt_metal::CoreCoord& mux_logical_core,
    const std::vector<uint32_t>& downstream_sender_rt_args,
    tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::RISCV_0_default);

void add_fabric_mux_v2_to_program(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_metal::Program& program,
    const FabricMuxV2Config& config,
    const tt::tt_metal::CoreCoord& mux_logical_core,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    uint32_t link_idx,
    tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::RISCV_0_default);

// Experimental and subject to change: these overloads carry no API-stability guarantee.
// ProgramDescriptor variants of the two functions above, for ops built with ProgramDescriptor /
// WorkloadDescriptor.
void add_fabric_mux_v2_to_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const FabricMuxV2Config& config,
    const tt::tt_metal::CoreCoord& mux_logical_core,
    const std::vector<uint32_t>& downstream_sender_rt_args,
    tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::RISCV_0_default);

void add_fabric_mux_v2_to_program(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_metal::ProgramDescriptor& desc,
    const FabricMuxV2Config& config,
    const tt::tt_metal::CoreCoord& mux_logical_core,
    const FabricNodeId& src_fabric_node_id,
    const FabricNodeId& dst_fabric_node_id,
    uint32_t link_idx,
    tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::RISCV_0_default);

// Returns the eth direction in which the data should be forwarded from the src to reach the dest, in
// `mesh_device`'s context. The device only selects the context: src and dst don't have to belong to it.
std::optional<eth_chan_directions> get_eth_forwarding_direction(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    FabricNodeId src_fabric_node_id,
    FabricNodeId dst_fabric_node_id);

// Same, in the default context.
[[deprecated("Use the overload that takes a MeshDevice instead. This API will be removed after 2026-12-31.")]]
std::optional<eth_chan_directions> get_eth_forwarding_direction(
    FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id);

bool is_1d_fabric_config(tt::tt_fabric::FabricConfig fabric_config);

bool is_2d_fabric_config(tt::tt_fabric::FabricConfig fabric_config);

bool is_all_to_all_fabric_config(tt::tt_fabric::FabricConfig fabric_config);

}  // namespace tt::tt_fabric
