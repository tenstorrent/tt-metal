// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe_router.hpp"

#include <fmt/format.h>
#include <enchantum/enchantum.hpp>
#include <reflect>
#include <hostdevcommon/fabric_common.h>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/overloaded.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <llrt/tt_cluster.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/protected_domain_effect.hpp"
#include "tt_metal/fabric/builder/router_wiring_rules.hpp"
#include "tt_metal/fabric/compute_mesh_router_builder.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_router_builder.hpp"
#include "tt_metal/fabric/packet_header_types.hpp"
#include "tt_metal/fabric/physical_system_descriptor.hpp"
#include "tt_metal/fabric/topology_mapper.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_padding.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_runtime_args.hpp"
#include "tt_metal/llrt/hal.hpp"

namespace tt::tt_fabric {

namespace {

using manifest::RouterArgs;

// Information sources for describe_router.
struct RouterDescribeContext {
    const ComputeMeshRouterBuilder& router;
    // The edge capability of each direction out of the router's chip.
    const ChipRoutingFacts& chip_facts;
    // Fabric-wide objects that help describe the fabric (HAL, etc).
    const manifest::FabricManifestContext& manifest_context;
    // What create_kernel built each RISC's kernel with, read by name.
    RouterArgs& args;
    // Each ERISC's roles (read_erisc_router_roles), which decide which runtime args it receives.
    const std::vector<RouterRoles>& roles_by_erisc;
};

// Whether the cable on `chan` of `node` leaves this host, judged by the physical system descriptor.
bool describe_cross_host(const ControlPlane& control_plane, FabricNodeId node, chan_id_t chan) {
    const auto& physical_system_descriptor = control_plane.get_physical_system_descriptor();
    const auto address = control_plane.get_topology_mapper().get_physical_node_id_from_fabric_node_id(node);
    return physical_system_descriptor.is_cross_host_eth_link(physical_system_descriptor.get_asic_id(address), chan);
}

// The router on `peer_chan`, or nullopt when the peer's builder built none there.
std::optional<manifest::RouterRef> find_peer_router(
    const ControlPlane& control_plane, FabricNodeId peer_node, chan_id_t peer_chan) {
    for (const auto& [chan, direction] : control_plane.get_active_fabric_eth_channels(peer_node)) {
        // Find the peer ethernet channel in the active channels list
        if (chan != peer_chan) {
            continue;
        }

        // Find the peer channel in the list of ethernet channels with a router. If not found,
        // no router was built on the peer channel.
        const auto eth_channels_with_router = control_plane.get_active_fabric_eth_routing_planes_in_direction(
            peer_node, control_plane.eth_direction_to_routing_direction(direction));
        if (std::ranges::find(eth_channels_with_router, chan) == eth_channels_with_router.end()) {
            return std::nullopt;
        }

        return manifest::RouterRef{
            .node = peer_node,
            .key = {.direction = direction, .routing_plane = control_plane.get_routing_plane_id(peer_node, chan)},
        };
    }
    return std::nullopt;
}

// Determine whether `node`'s link to `peer` is a wrap link.
bool is_wrap_link(
    const manifest::MeshTorus& torus,
    const MeshGraph& mesh_graph,
    FabricNodeId node,
    eth_chan_directions direction,
    const std::optional<std::pair<FabricNodeId, chan_id_t>>& peer) {
    const bool is_east_west = direction == eth_chan_directions::EAST || direction == eth_chan_directions::WEST;
    const bool is_north_south = direction == eth_chan_directions::NORTH || direction == eth_chan_directions::SOUTH;

    // Wrap links require a peer in the same mesh, and an east-west or north-south direction
    if (!(peer.has_value() && peer->first.mesh_id == node.mesh_id && (is_east_west || is_north_south))) {
        return false;
    }

    // The axis the wrap link runs along is the axis the torus wraps around
    const bool wraps_x = is_east_west ? torus.x : false;
    const bool wraps_y = is_north_south ? torus.y : false;
    if (!wraps_x && !wraps_y) {
        return false;
    }

    const MeshShape mesh_shape = mesh_graph.get_mesh_shape(node.mesh_id);
    const uint32_t axis = is_east_west ? 1 : 0;

    // Coordinates of this router and the peer router along the wrap axis
    const uint32_t here = mesh_graph.chip_to_coordinate(node.mesh_id, node.chip_id)[axis];
    const uint32_t there = mesh_graph.chip_to_coordinate(node.mesh_id, peer->first.chip_id)[axis];

    // Get the difference between the coordinates of the two routers along the wrap axis.
    // Wrap links are always between the two edges of an axis, so the difference is the axis length minus one.
    //
    // Example: an east-west axis of length 4 (coordinates 0..3).
    //
    //   coordinate:   0     1     2     3
    //               [ A ]-[ B ]-[ C ]-[ D ]
    //                 |                 |
    //                 +-----------------+   wrap link A-D
    //
    //   link   here  there  delta       wraps?
    //   A-B      0     1      1         no, 1 != 4 - 1
    //   B-C      1     2      1         no
    //   C-D      2     3      1         no
    //   D-A      3     0      3         yes, 3 == 4 - 1
    const uint32_t delta = here > there ? here - there : there - here;
    return delta == mesh_shape[axis] - 1;
}

tt::tt_metal::CoreCoord get_router_logical_core(const tt::Cluster& cluster, ChipId physical_chip_id, chan_id_t chan) {
    const auto core = cluster.get_soc_desc(physical_chip_id).get_eth_core_for_channel(chan, CoordSystem::LOGICAL);
    return tt::tt_metal::CoreCoord(core.x, core.y);
}

tt::tt_metal::CoreCoord get_router_virtual_core(const tt::Cluster& cluster, ChipId physical_chip_id, chan_id_t chan) {
    return cluster.get_virtual_coordinate_from_logical_coordinates(
        physical_chip_id, get_router_logical_core(cluster, physical_chip_id, chan), CoreType::ETH);
}

// The router's key. Its builder knows the channel it runs on and the direction it faces; ControlPlane gives its
// routing plane, its place among the direction's channels.
//
// Example: a chip with two E links, one N link and one W link.
//
//   from the builders, in Ethernet channel order:
//
//       ch 0          ch 1          ch 4          ch 9
//       dir   E       dir   E       dir   N       dir   W
//       plane ?       plane ?       plane ?       plane ?
//
//   described, with ControlPlane::get_routing_plane_id per channel:
//
//       E0            E1            N0            W0         <-- router_key(router.key)
manifest::RouterKey describe_router_key(const RouterDescribeContext& router_ctx) {
    const RouterLocation& location = router_ctx.router.get_location();
    return {
        .direction = builder::routing_direction_to_eth_direction(location.direction),
        .routing_plane = router_ctx.manifest_context.control_plane.get_routing_plane_id(
            router_ctx.router.get_local_fabric_node_id(), location.eth_chan),
    };
}

manifest::CoreCoordinates to_core_coordinates(const tt::tt_metal::CoreCoord& core) {
    return {.x = static_cast<uint32_t>(core.x), .y = static_cast<uint32_t>(core.y)};
}

// Where the router runs: its channel, from its builder, and that channel's cores, from the cluster's soc descriptor.
manifest::RouterPlacement describe_router_placement(const RouterDescribeContext& router_ctx) {
    const tt::Cluster& cluster = router_ctx.manifest_context.cluster;
    const chan_id_t chan = router_ctx.router.get_location().eth_chan;
    const ChipId physical_chip_id = router_ctx.manifest_context.control_plane.get_physical_chip_id_from_fabric_node_id(
        router_ctx.router.get_local_fabric_node_id());
    return {
        .eth_chan = chan,
        .logical_core = to_core_coordinates(get_router_logical_core(cluster, physical_chip_id, chan)),
        .virtual_core = to_core_coordinates(get_router_virtual_core(cluster, physical_chip_id, chan)),
    };
}

// The router's link: its edge capability, the peer router on its other end, and whether it reaches another MPI rank or
// wraps.
//
// Unlike sibling routers, that are on the same chip, the peer is on a different chip. ControlPlane reports that far end
// as a (chip, channel), and this turns it into the router living there.
//
// Example: a 1x4 ring of chips (a torus along the east-west axis), describing the router on chip 0, ch 9 (W0).
//
//   Each router sits on the chip edge it faces, so W0 is on the west edge and E0 on the east edge.
//
//         +---------------------------------------------------------------------+
//         |                                                                     |
//         v                                                                     v
//    +----------------+   +----------------+   +----------------+   +----------------+
//    | +----+  +----+ |   | +----+  +----+ |   | +----+  +----+ |   | +----+  +----+ |
//    | | W0 |  | E0 | |   | | W0 |  | E0 | |   | | W0 |  | E0 | |   | | W0 |  | E0 | |
//    | |ch 9|  |ch 0|-------|ch 9|  |ch 0|-------|ch 9|  |ch 0|-------|ch 9|  |ch 0| |
//    | +----+  +----+ |   | +----+  +----+ |   | +----+  +----+ |   | +----+  +----+ |
//    |     chip 0     |   |     chip 1     |   |     chip 2     |   |     chip 3     |
//    +----------------+   +----------------+   +----------------+   +----------------+
//
//   W0 on chip 0 is the router being described. Its cable runs around the ring to E0 on chip 3. The other cables
//   are ordinary links between neighbours, for comparison.
//
//   1. peer:        ControlPlane says chip 0 ch 9 is cabled to (chip 3, ch 0). That channel is an active router
//                   facing E on plane 0, so link.peer = chip 3 E0. If the channel was trimmed from chip 3's
//                   routing planes there is no router there, and link.peer stays empty.
//   2. cross_host:  true when the peer chip belongs to another MPI rank (which may run on the same host).
//   3. wrap:        true when the link closes the ring. Chip 0 and chip 3 sit at coordinates 0 and 3 along the
//                   east-west axis, and their delta (3) is the mesh length (4) minus one, so the link is a wrap.
//                   The chip 0 to chip 1 link has delta 1, so it is not.
//
//   result:  link = { peer = chip 3 E0, cross_host = false, wrap = true }
manifest::EthLink describe_link(const RouterDescribeContext& router_ctx) {
    const ControlPlane& control_plane = router_ctx.manifest_context.control_plane;
    const auto& location = router_ctx.router.get_location();
    const FabricNodeId node = router_ctx.router.get_local_fabric_node_id();
    const chan_id_t chan = location.eth_chan;
    const auto& capability = router_ctx.chip_facts.per_direction_capabilities.at(location.direction);
    TT_FATAL(
        capability.has_value(),
        "Fabric manifest: router on channel {} has no classified edge in the direction it faces",
        chan);
    const auto peer = control_plane.try_get_connected_mesh_chip_chan_ids(node, chan);
    const MeshGraph& mesh_graph = control_plane.get_mesh_graph();
    return {
        .edge_capability = *capability,
        .peer = peer.has_value() ? find_peer_router(control_plane, peer->first, peer->second) : std::nullopt,
        .cross_host = describe_cross_host(control_plane, node, chan),
        .wrap = is_wrap_link(
            manifest::describe_mesh_torus(mesh_graph, node.mesh_id),
            mesh_graph,
            node,
            builder::routing_direction_to_eth_direction(location.direction),
            peer),
        .dispatch_link = location.is_dispatch_link,
    };
}

// Checks that the kernel's sender channels on each VC (ACTUAL_VC<v>_SENDER_CHANNELS) are the builder's VC shape's. The
// channels are listed from the VC shape, so a kernel told otherwise would run channels the manifest doesn't describe.
void check_kernel_sender_counts(RouterArgs& args, const RouterVcShape& vc_shape) {
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        const uint32_t kernel_senders = args.read_router_arg(fmt::format("ACTUAL_VC{}_SENDER_CHANNELS", vc));
        TT_FATAL(
            kernel_senders == vc_shape.sender_counts[vc],
            "Fabric manifest: the kernel is given {} sender channels on VC{}, but the builder's VC shape has {}",
            kernel_senders,
            vc,
            vc_shape.sender_counts[vc]);
    }
}

// Cross-checks the kernel's active ERISC and per-VC sender counts against the builder's state.
void check_router_kernel_counts(const RouterDescribeContext& router_ctx) {
    RouterArgs& args = router_ctx.args;
    check_kernel_sender_counts(args, router_ctx.router.get_vc_shape());
    const uint32_t num_active_eriscs = args.read_router_arg("NUM_ACTIVE_ERISCS");
    TT_FATAL(
        num_active_eriscs == args.num_eriscs(),
        "Fabric manifest: the kernel is given NUM_ACTIVE_ERISCS={}, but {} ERISC kernels were created",
        num_active_eriscs,
        args.num_eriscs());
}

// An array of T filling `size` bytes at `address`.
template <typename T>
manifest::L1At<T> describe_l1_array(size_t address, size_t size) {
    TT_FATAL(
        size % sizeof(T) == 0,
        "Fabric manifest: array at {:#x} is {} bytes, not a whole number of {}-byte elements",
        address,
        size,
        sizeof(T));
    return manifest::register_l1_region<T>(static_cast<uint32_t>(address), static_cast<uint32_t>(size / sizeof(T)));
}

// Whether the router's kernel takes any VC's credits through its L1 credit counters: whether any of its ERISCs is fed
// VC<n>_USES_COUNTER_CREDITS, the arguments the kernel's any_vc_uses_counter_credits reads.
bool uses_credit_counters(RouterArgs& args) {
    bool uses = false;
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            uses |= args.read_erisc_arg(erisc, fmt::format("VC{}_USES_COUNTER_CREDITS", vc)) != 0;
        }
    }
    return uses;
}

// Return the router's L1 credit counter arrays, from the bases the kernel is given. They're active when the kernel
// takes some VC's credits through them.
manifest::L1CreditCounters describe_credit_counters(const RouterDescribeContext& router_ctx) {
    const auto read_base = [&](const char* name) -> size_t { return router_ctx.args.read_router_arg(name); };
    const size_t to_sender_ack = read_base("TO_SENDER_REMOTE_ACK_COUNTERS_BASE_ADDR");
    const size_t to_sender_completion = read_base("TO_SENDER_REMOTE_COMPLETION_COUNTERS_BASE_ADDR");
    const size_t receiver_ack = read_base("LOCAL_RECEIVER_ACK_COUNTERS_BASE_ADDR");
    const size_t receiver_completion = read_base("LOCAL_RECEIVER_COMPLETION_COUNTERS_BASE_ADDR");
    const size_t size = to_sender_completion - to_sender_ack;
    const bool active = uses_credit_counters(router_ctx.args);
    manifest::L1CreditCounters counters;
    const auto set_array = [&](manifest::CreditCounterArray array, size_t base) {
        manifest::L1At<uint32_t>& region = counters.get(array);
        region = describe_l1_array<uint32_t>(base, size);
        region.active = active;
    };
    set_array(manifest::CreditCounterArray::TO_SENDER_ACK, to_sender_ack);
    set_array(manifest::CreditCounterArray::TO_SENDER_COMPLETION, to_sender_completion);
    set_array(manifest::CreditCounterArray::RECEIVER_ACK, receiver_ack);
    set_array(manifest::CreditCounterArray::RECEIVER_COMPLETION, receiver_completion);
    return counters;
}

// A channel's packet slots, each `slot_size` bytes, or none when it has no slots. Each slot starts with the run's
// packet header, and the payload after it is left as raw bytes.
std::optional<manifest::RingBuffer> describe_ring_buffer(
    const PacketHeaderConfig& packet_header_config, size_t address, size_t num_slots, size_t slot_size) {
    if (num_slots == 0) {
        return std::nullopt;
    }
    // The header type is the run's, known only at run time, so the model holds it as a RingBuffer.
    return visit_packet_header_type<tt_fabric::detail::ROUTER_RING_BUFFER_PACKET_HEADER_TYPES>(
        packet_header_config, [&]<typename Header>(std::type_identity<Header>) -> manifest::RingBuffer {
            return manifest::register_ring_buffer<Header>(
                static_cast<uint32_t>(address), static_cast<uint32_t>(num_slots), static_cast<uint32_t>(slot_size));
        });
}

// The unused L1 between the router's channel buffers and max_l1_loading_size.
std::optional<manifest::L1At<std::byte>> describe_leftover_l1(const RouterDescribeContext& router_ctx) {
    const MemoryRegion unused = router_ctx.router.get_erisc_builder().get_unallocated_l1_region();
    if (unused.get_size() == 0) {
        return std::nullopt;
    }
    // Nothing is placed there, so it's never active. Its bytes are still captured, so a write there shows.
    auto leftover = manifest::register_l1_region<std::byte>(
        static_cast<uint32_t>(unused.get_start_address()), static_cast<uint32_t>(unused.get_size()), 1);
    leftover.active = false;
    return leftover;
}

using manifest::FieldIndex;

// The role a stream field's register, `stream_id`, has for the channel or edge at `index`: the field's own, `role`,
// except a VC2 worker channel's free slots, which ride VC2's pinned register.
manifest::StreamRegisterRole resolve_stream_register_role(
    const manifest::StreamRegisterRole& role, const FieldIndex& index, uint32_t stream_id) {
    if (role == manifest::StreamRegisterRole(StreamRole::SENDER_FREE_SLOTS) && index.vc == 2 &&
        stream_id == StreamRegAssignments::IncrementOnWrite::vc2_sender_free_slots_stream_id) {
        return StreamRole::VC2_SENDER_FREE_SLOTS;
    }
    return role;
}

// The stream id `role` has for the channel or edge at `index`, or k_unused_stream_id when it has none: a channel's from
// the router's published layout, a downstream edge's credits from the stream assignment.
uint32_t get_assigned_stream_id(
    const RouterChannelLayout& layout,
    const StreamAssignment& assignment,
    const manifest::StreamRegisterRole& role,
    const FieldIndex& index) {
    const auto get_channel_register = [&](const std::vector<RouterChannelLayout::Channel>& channels) {
        return index.channel < channels.size() ? channels[index.channel].credit_register : k_unused_stream_id;
    };
    return std::visit(
        ttsl::overloaded{
            [&](StreamRole stream_role) -> uint32_t {
                switch (stream_role) {
                    case StreamRole::SENDER_FREE_SLOTS:
                    case StreamRole::VC2_SENDER_FREE_SLOTS: return get_channel_register(layout.senders[index.vc]);
                    case StreamRole::RECEIVER_PKTS_SENT: return get_channel_register(layout.receivers[index.vc]);
                    case StreamRole::DOWNSTREAM_FREE_SLOTS:
                        return assignment.has(stream_role, index.vc, index.edge - 1)
                                   ? assignment.id(stream_role, index.vc, index.edge - 1)
                                   : k_unused_stream_id;
                    case StreamRole::SENDER_PKTS_ACKED:
                    case StreamRole::SENDER_PKTS_COMPLETED:
                    case StreamRole::VC2_RECEIVER_FREE_SLOTS:
                    case StreamRole::TENSIX_RELAY_FREE_SLOTS: break;
                }
                TT_THROW(
                    "Fabric manifest: no source table describes a {} stream register",
                    visualizer::lower_enum_name(stream_role));
            },
            [](manifest::ScratchRole scratch_role) { return manifest::get_scratch_stream_id(scratch_role); },
        },
        role);
}

// Whether the router writes a stream register with `role` in this run. Every count it places is written. The ERISC
// sync is written only between two ERISCs, and the context switch only where an ERISC context switches: the master
// sets it, and the other ERISC acks it.
bool is_stream_register_written(const RouterDescribeContext& router_ctx, const manifest::StreamRegisterRole& role) {
    if (std::holds_alternative<StreamRole>(role)) {
        return true;
    }
    RouterArgs& args = router_ctx.args;
    switch (std::get<manifest::ScratchRole>(role)) {
        case manifest::ScratchRole::MULTI_RISC_TEARDOWN_SYNC: return args.read_router_arg("NUM_ACTIVE_ERISCS") > 1;
        case manifest::ScratchRole::ETH_RETRAIN_LINK_SYNC:
            for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
                if (args.read_erisc_arg(erisc, "ENABLE_CONTEXT_SWITCH") != 0) {
                    return true;
                }
            }
            return false;
    }
    TT_THROW("Fabric manifest: unknown scratch role {}", static_cast<int>(std::get<manifest::ScratchRole>(role)));
}

// The described stream register with `role` on stream `stream_id`: where it is, from the HAL, and the bits of it the
// router reads.
manifest::content::StreamReg describe_stream_register(
    const RouterDescribeContext& router_ctx,
    uint32_t stream_id,
    const manifest::StreamRegisterRole& role,
    std::string_view type) {
    const tt::tt_metal::Hal& hal = router_ctx.manifest_context.fabric_context.get_hal();
    TT_FATAL(
        hal.has_stream_registers(),
        "Fabric manifest: the HAL gives no stream register addresses on {}",
        visualizer::lower_enum_name(hal.get_arch()));
    TT_FATAL(
        stream_id < num_eth_stream_registers,
        "Fabric manifest: stream id {} is not one of the {} stream registers",
        stream_id,
        num_eth_stream_registers);
    // A count is the stream's increment-on-write space-available register; a scratch register is its remote-source
    // register, which the router reads and writes as plain storage.
    const uint32_t reg_index = std::holds_alternative<StreamRole>(role)
                                   ? hal.get_noc_stream_remote_dest_buf_space_available_reg_index()
                                   : hal.get_noc_stream_remote_src_reg_index();
    return {
        .stream_id = stream_id,
        .address = hal.get_noc_overlay_start_addr() + (stream_id * hal.get_noc_stream_reg_space_size()) +
                   static_cast<uint32_t>(reg_index * sizeof(uint32_t)),
        .role = role,
        .read_mask = manifest::get_stream_register_read_mask(role),
        .type = std::string(type),
        .active = is_stream_register_written(router_ctx, role),
    };
}

// Checks `stream_id`, which `name` is fed, against the stream id `role` has for the channel or edge at `index`.
void check_assigned_stream_id(
    const RouterDescribeContext& router_ctx,
    std::string_view name,
    uint32_t stream_id,
    const manifest::StreamRegisterRole& role,
    const FieldIndex& index) {
    const MeshId mesh_id = router_ctx.router.get_local_fabric_node_id().mesh_id;
    const uint32_t assigned = get_assigned_stream_id(
        router_ctx.router.get_channel_layout().value(),
        router_ctx.manifest_context.builder_context.get_stream_assignment(mesh_id),
        role,
        index);
    TT_FATAL(
        stream_id == assigned,
        "Fabric manifest: field {} is fed stream id {}, but its role {} has stream id {}",
        name,
        stream_id,
        std::visit([](auto value) { return visualizer::lower_enum_name(value); }, role),
        assigned);
}

// The value ERISC `erisc` is fed for `source`. nullopt where the builder doesn't feed it in this config or for this
// ERISC's role.
std::optional<uint32_t> read_source(
    const RouterDescribeContext& router_ctx, const manifest::Source& source, const FieldIndex& index, uint32_t erisc) {
    RouterArgs& args = router_ctx.args;
    return std::visit(
        ttsl::overloaded{
            [&](const manifest::CompileTimeArg& arg) -> std::optional<uint32_t> {
                if (arg.index == manifest::ArgIndex::VC && index.vc >= arg.fed_vcs) {
                    return std::nullopt;
                }
                const std::string name = manifest::format_arg_name(arg, index);
                return std::visit(
                    ttsl::overloaded{
                        [&](manifest::AlwaysEmitted) -> std::optional<uint32_t> {
                            return args.read_erisc_arg(erisc, name);
                        },
                        [&](manifest::EmittedWhen gated) -> std::optional<uint32_t> {
                            const manifest::ArgGate gate{
                                .name = gated.gate, .on = args.read_erisc_arg(erisc, gated.gate) != 0};
                            return args.read_gated_erisc_arg(erisc, name, gate);
                        },
                        [&](manifest::OptionalArg) -> std::optional<uint32_t> {
                            return args.read_optional_erisc_arg(erisc, name);
                        },
                    },
                    arg.emission);
            },
            [&](const manifest::RuntimeArg& arg) -> std::optional<uint32_t> {
                const RouterRoles roles = router_ctx.roles_by_erisc.at(erisc);
                const bool has_role = arg.role == manifest::RuntimeArgRole::SENDER ? roles.sender : roles.receiver;
                if (!has_role) {
                    return std::nullopt;
                }
                return args.read_runtime_arg(erisc, manifest::format_arg_name(arg, index));
            },
        },
        source);
}

// Converts `value`, the raw number the router kernel is fed for one input, into a typed member of type `Member`.
// `source` says which input it is, and `index` which channel or edge it was read for. What the member becomes depends
// on its type:
//   - L1 region: null if `value` is 0 (the builder did not allocate the buffer). Otherwise the region at address
//   `value`,
//     marked active if `active` is true (the kernel writes it, see is_member_written).
//   - Stream register: null if `value` is k_unused_stream_id (the builder did not allocate the register). Otherwise the
//     register for `value`. TT_FATAL if `value` is not the stream id the stream assignment gives the register's role.
//   - Flag: `value` as a bool. TT_FATAL if it is not 0 or 1.
//   - Number: `value` as is.
//   - Enum: the enumerator whose value is `value`. TT_FATAL if there is none.
// An optional member (an input fed only in some configs) is filled the same way as its inner type. The caller leaves it
// null when the config doesn't feed the input.
template <typename Member>
Member make_member(
    const RouterDescribeContext& router_ctx,
    const manifest::MemberSource& source,
    const FieldIndex& index,
    uint32_t value,
    bool active) {
    constexpr manifest::MemberKind kind = manifest::member_kind<Member>();
    const std::string_view name = source.member.value;
    if constexpr (kind == manifest::MemberKind::L1) {
        using T = typename Member::value_type::value_type;
        // L1 regions are not allocated if their value is 0.
        if (value == 0) {
            return std::nullopt;
        }
        // Register the L1 region.
        manifest::L1At<T> region{manifest::register_l1_region<T>(value, source.num_elements)};
        region.active = active;
        return region;
    } else if constexpr (kind == manifest::MemberKind::STREAM_REG) {
        using T = typename Member::value_type::value_type;
        if (value == k_unused_stream_id) {
            return std::nullopt;
        }
        const manifest::StreamRegisterRole role = resolve_stream_register_role(*source.role, index, value);
        check_assigned_stream_id(router_ctx, name, value, role, index);
        return manifest::StreamReg<T>{
            describe_stream_register(router_ctx, value, role, manifest::get_manifest_type_name<T>())};
    } else if constexpr (ttsl::is_specialization_v<Member, std::optional>) {
        // A gated input this config feeds.
        return make_member<typename Member::value_type>(router_ctx, source, index, value, active);
    } else if constexpr (kind == manifest::MemberKind::FLAG) {
        TT_FATAL(value <= 1, "Fabric manifest: field {} is a flag, but is {}", name, value);
        return value != 0;
    } else if constexpr (kind == manifest::MemberKind::NUMBER) {
        return value;
    } else {
        static_assert(kind == manifest::MemberKind::ENUM, "sources_match_members admits no other member type");
        using Underlying = std::underlying_type_t<Member>;
        const std::optional<Member> enumerator =
            std::in_range<Underlying>(value) ? enchantum::cast<Member>(static_cast<Underlying>(value)) : std::nullopt;
        TT_FATAL(
            enumerator.has_value(),
            "Fabric manifest: field {} is {}, which is none of {}'s enumerators",
            name,
            value,
            ttsl::short_type_name<Member>);
        return *enumerator;
    }
}

// Whether the kernel writes `source`'s region.
bool is_member_written(
    manifest::SourceTableRows source_table,
    std::span<const std::optional<uint32_t>> values,
    const manifest::MemberSource& source) {
    // If there is no active_when gate, the kernel writes the region whenever it's allocated.
    if (!source.active_when.has_value()) {
        return true;
    }

    // Find the gate in the source table. sources_match_members checks the gate is in the table.
    const auto gate = std::ranges::find(
        source_table, *source.active_when, [](const manifest::MemberSource& other) { return other.member.value; });
    const std::optional<uint32_t>& gate_value = values[std::distance(source_table.begin(), gate)];
    TT_FATAL(
        gate_value.has_value(),
        "Fabric manifest: field {} is written when {} is nonzero, but the builder doesn't feed {}",
        source.member.value,
        *source.active_when,
        *source.active_when);
    return *gate_value != 0;
}

// Each ERISC's typed fields of type Fields, filled from its source table (SourceTable<Fields>), for the channel or
// edge at `index`. Every member is read through the ledger; a gated input this config doesn't feed stays null.
template <typename Fields>
std::vector<Fields> describe_sourced_fields(const RouterDescribeContext& router_ctx, const FieldIndex& index) {
    RouterArgs& args = router_ctx.args;
    constexpr std::size_t num_sources = manifest::SourceTable<Fields>::sources.size();
    const manifest::SourceTableRows source_table = manifest::SourceTable<Fields>::sources;
    std::vector<Fields> fields_by_erisc;
    fields_by_erisc.reserve(args.num_eriscs());
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        // Read the values for each source in the source table for this ERISC.
        std::array<std::optional<uint32_t>, num_sources> values;
        for (std::size_t position = 0; position < num_sources; ++position) {
            values[position] = read_source(router_ctx, source_table[position].source, index, erisc);
        }

        // Create a new `Fields` struct for this ERISC. This is the conversion from raw arguments -> typed fields.
        Fields fields{};
        reflect::for_each(
            [&](auto member_index) {
                const std::optional<uint32_t>& value = values[member_index];
                if (!value.has_value()) {
                    return;
                }
                auto& member = reflect::get<member_index>(fields);
                using Member = std::remove_cvref_t<decltype(member)>;
                const manifest::MemberSource& source = source_table[member_index];
                member = make_member<Member>(
                    router_ctx, source, index, *value, is_member_written(source_table, values, source));
            },
            fields);
        fields_by_erisc.push_back(std::move(fields));
    }
    return fields_by_erisc;
}

// What collecting a router's channels reads.
struct ChannelContext {
    const RouterDescribeContext& router_ctx;
    const bool has_tensix_extension;
    // The builder's VCs and the channels on each, which the router's channels are listed from.
    const RouterVcShape& vc_shape;
    const bool is_2d_fabric;
    // The channel trimming profile the builder applied to this router, if any.
    const std::optional<ChannelTrimmingOverrides>& trimming;
    const uint32_t channel_buffer_size;
    // Per ERISC, per VC of the router: whether its receivers' forwarding is off (DISABLE_RX_CH<v>_FORWARDING).
    const std::vector<std::vector<bool>> forwarding_disabled_by_erisc;
    // Per VC of the router, whether the kernel runs its channel steps (is_vc_run_by_kernel).
    const std::vector<bool> vc_run_by_kernel;
    // Whether VC0's receivers cross over to VC1 (FABRIC_2D_VC0_CROSSOVER_TO_VC1), and per ERISC whether VC2's do
    // (VC2_CROSSOVER_TO_VC1).
    const bool vc0_crosses_over_to_vc1;
    const std::vector<bool> vc2_crosses_over_to_vc1_by_erisc;
};

// The slots of the channel whose allocation entry `entry_arg` names (SENDER_CH_<c>_ALLOC_ENTRY or
// RECEIVER_CH_<c>_ALLOC_ENTRY), read as the kernel's ChannelAllocations reads them
// (fabric_static_channels_ct_args.hpp): the channel's entry, then that entry's LOCAL_ALLOC_ENTRY_<i>_BASE and _SLOTS.
RouterChannelLayout::Channel read_channel_slots(RouterArgs& args, const std::string& entry_arg) {
    const uint32_t entry = args.read_router_arg(entry_arg);
    return {
        .base_address = args.read_router_arg(fmt::format("LOCAL_ALLOC_ENTRY_{}_BASE", entry)),
        .num_slots = args.read_router_arg(fmt::format("LOCAL_ALLOC_ENTRY_{}_SLOTS", entry)),
    };
}

// Per ERISC, the slots of the peer's receiver channel that this router's senders on `vc` write into, read as the
// kernel's RemoteReceiverChannel reads them (router_sender.hpp): REMOTE_RECEIVER_VC_<v>_ALLOC_ENTRY, then that entry's
// REMOTE_ALLOC_ENTRY_<i>_BASE and _SLOTS. Null when the router has no senders on the VC.
std::vector<std::optional<RouterChannelLayout::Channel>> describe_peer_receiver_slots(RouterArgs& args, uint32_t vc) {
    std::vector<std::optional<RouterChannelLayout::Channel>> slots_by_erisc;
    slots_by_erisc.reserve(args.num_eriscs());
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        const uint32_t entry = args.read_erisc_arg(erisc, fmt::format("REMOTE_RECEIVER_VC_{}_ALLOC_ENTRY", vc));
        if (entry == no_remote_receiver) {
            slots_by_erisc.emplace_back(std::nullopt);
            continue;
        }
        slots_by_erisc.push_back(RouterChannelLayout::Channel{
            .base_address = args.read_erisc_arg(erisc, fmt::format("REMOTE_ALLOC_ENTRY_{}_BASE", entry)),
            .num_slots = args.read_erisc_arg(erisc, fmt::format("REMOTE_ALLOC_ENTRY_{}_SLOTS", entry)),
        });
    }
    return slots_by_erisc;
}

// Claims, as padding, the allocation entries of the kernel's sender positions that aren't one of the router's channels.
// The router is fed more sender positions (NUM_SENDER_CHANNELS) than channels it actually has, and the builder points
// each spare position at one empty entry, so that entry is fed to the kernel but never used by a channel.
void claim_unused_sender_allocations(RouterArgs& args, const std::vector<FieldIndex>& own_senders) {
    const uint32_t num_sender_positions = args.read_router_arg("NUM_SENDER_CHANNELS");
    for (uint32_t position = 0; position < num_sender_positions; ++position) {
        if (std::ranges::find(own_senders, position, &FieldIndex::compact) != own_senders.end()) {
            continue;
        }
        const uint32_t entry = args.read_router_arg(fmt::format("SENDER_CH_{}_ALLOC_ENTRY", position));
        args.claim_padding(fmt::format("LOCAL_ALLOC_ENTRY_{}_BASE", entry));
        args.claim_padding(fmt::format("LOCAL_ALLOC_ENTRY_{}_SLOTS", entry));
    }
}

// The kernel runs VC1's channel steps only under FABRIC_2D_VC1_SERVICED, and VC2's only under FABRIC_2D_VC2_SERVICED.
bool is_vc_run_by_kernel(const RouterDescribeContext& router_ctx, uint32_t vc) {
    switch (vc) {
        case 1: return router_ctx.args.has_define("FABRIC_2D_VC1_SERVICED");
        case 2: return router_ctx.args.has_define("FABRIC_2D_VC2_SERVICED");
        default: return true;
    }
}

// The ERISCs that run a channel: those it was assigned to, or none when the kernel does not run the VC's steps.
std::vector<uint32_t> describe_serviced_by_eriscs(
    const ChannelContext& ctx, uint32_t vc, const std::vector<uint32_t>& assigned_to) {
    return ctx.vc_run_by_kernel[vc] ? assigned_to : std::vector<uint32_t>{};
}

// Why the channel's step runs or not. An unserviced channel must be off for a reason the manifest knows, which it
// checks in the order the builder applies them: the kernel's VC gate, then mux mode, then the trimming profile.
manifest::ChannelStatus describe_status(
    const ChannelContext& ctx,
    const char* kind,
    uint32_t vc,
    uint32_t channel,
    const std::vector<uint32_t>& serviced_by_eriscs,
    bool carried_by_mux,
    bool trimmed) {
    if (!serviced_by_eriscs.empty()) {
        return manifest::ChannelStatus::ACTIVE;
    }
    if (!ctx.vc_run_by_kernel[vc]) {
        return manifest::ChannelStatus::VC_NOT_SERVICED;
    }
    if (carried_by_mux) {
        return manifest::ChannelStatus::MUX;
    }
    if (trimmed) {
        return manifest::ChannelStatus::TRIMMED;
    }
    TT_THROW(
        "Fabric manifest: VC{} {} channel {} is serviced by no ERISC, for a reason the manifest does not know",
        vc,
        kind,
        channel);
}

// A worker channel (SENDER_CH_<c>_IS_WORKER_CHANNEL) is fed by the local worker, or in mux mode by the tensix mux. A
// sibling producer comes from the edge that lands on the channel, which describe_local_chip sets
// (describe_sibling_producers).
std::optional<manifest::SenderChannelProducer> describe_local_producer(
    const ChannelContext& ctx, const FieldIndex& index) {
    const bool is_worker_channel =
        ctx.router_ctx.args.read_router_arg(fmt::format("SENDER_CH_{}_IS_WORKER_CHANNEL", index.compact)) != 0;
    if (!is_worker_channel) {
        return std::nullopt;
    }
    if (ctx.has_tensix_extension && index.vc == 0) {
        return manifest::TensixMux{};
    }
    return manifest::Worker{};
}

manifest::SenderChannel describe_sender_channel(const ChannelContext& ctx, const FieldIndex& index) {
    const auto& router_ctx = ctx.router_ctx;
    const uint32_t c = index.compact;

    manifest::SenderChannel sender;
    sender.serviced_by_eriscs =
        describe_serviced_by_eriscs(ctx, index.vc, router_ctx.args.find_eriscs_servicing_sender(c));
    sender.status = describe_status(
        ctx,
        "sender",
        index.vc,
        index.channel,
        sender.serviced_by_eriscs,
        router_ctx.router.get_erisc_builder().is_sender_channel_carried_by_mux(c),
        ctx.trimming.has_value() && !ctx.trimming->is_sender_channel_used(c));
    sender.producer = describe_local_producer(ctx, index);
    const RouterChannelLayout::Channel slots =
        read_channel_slots(router_ctx.args, fmt::format("SENDER_CH_{}_ALLOC_ENTRY", c));
    sender.ring_buffer = describe_ring_buffer(
        router_ctx.manifest_context.fabric_context.get_packet_header_config(),
        slots.base_address,
        slots.num_slots,
        ctx.channel_buffer_size);
    sender.fields = describe_sourced_fields<manifest::SenderChannelFields>(router_ctx, index);
    return sender;
}

// The VC whose downstream edges each ERISC gives the receiver's step.
std::vector<std::optional<uint32_t>> describe_forwards_on_vc(
    const ChannelContext& ctx, uint32_t vc, const std::vector<uint32_t>& serviced_by_eriscs) {
    RouterArgs& args = ctx.router_ctx.args;
    std::vector<std::optional<uint32_t>> forwards_on_by_erisc;
    forwards_on_by_erisc.reserve(args.num_eriscs());
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        const bool runs_step = std::ranges::find(serviced_by_eriscs, erisc) != serviced_by_eriscs.end();
        if (!runs_step || ctx.forwarding_disabled_by_erisc[erisc][vc]) {
            forwards_on_by_erisc.emplace_back(std::nullopt);
            continue;
        }
        bool crosses_over_to_vc1 = false;
        if (vc == 0) {
            crosses_over_to_vc1 = ctx.vc0_crosses_over_to_vc1;
        } else if (vc == 2) {
            crosses_over_to_vc1 = ctx.vc2_crosses_over_to_vc1_by_erisc[erisc];
        }
        forwards_on_by_erisc.emplace_back(
            static_cast<uint32_t>(receiver_channel_forwards_on_vc(vc, crosses_over_to_vc1)));
    }
    return forwards_on_by_erisc;
}

manifest::ReceiverChannel describe_receiver_channel(const ChannelContext& ctx, const FieldIndex& index) {
    const auto& router_ctx = ctx.router_ctx;
    const uint32_t c = index.compact;

    manifest::ReceiverChannel receiver;
    receiver.serviced_by_eriscs =
        describe_serviced_by_eriscs(ctx, index.vc, router_ctx.args.find_eriscs_servicing_receiver(c));
    receiver.status = describe_status(
        ctx,
        "receiver",
        index.vc,
        index.channel,
        receiver.serviced_by_eriscs,
        /*carried_by_mux=*/false,
        ctx.trimming.has_value() && !ctx.trimming->is_receiver_channel_data_forwarded(c));
    receiver.forwards_on_vc = describe_forwards_on_vc(ctx, index.vc, receiver.serviced_by_eriscs);
    const RouterChannelLayout::Channel slots =
        read_channel_slots(router_ctx.args, fmt::format("RECEIVER_CH_{}_ALLOC_ENTRY", c));
    receiver.ring_buffer = describe_ring_buffer(
        router_ctx.manifest_context.fabric_context.get_packet_header_config(),
        slots.base_address,
        slots.num_slots,
        ctx.channel_buffer_size);
    receiver.peer_receiver_slots = describe_peer_receiver_slots(router_ctx.args, index.vc);
    receiver.fields = describe_sourced_fields<manifest::ReceiverChannelFields>(router_ctx, index);
    return receiver;
}

// Each ERISC's value of the flag `name_pattern` names for each of the router's VCs.
std::vector<std::vector<bool>> read_vc_flags_by_erisc(
    RouterArgs& args, const RouterVcShape& vc_shape, std::string_view name_pattern) {
    std::vector<std::vector<bool>> flags_by_erisc(args.num_eriscs(), std::vector<bool>(vc_shape.num_vcs));
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        for (uint32_t vc = 0; vc < vc_shape.num_vcs; ++vc) {
            flags_by_erisc[erisc][vc] = args.read_erisc_arg(erisc, fmt::format(fmt::runtime(name_pattern), vc)) != 0;
        }
    }
    return flags_by_erisc;
}

ChannelContext make_channel_context(const RouterDescribeContext& router_ctx) {
    RouterArgs& args = router_ctx.args;
    std::vector<bool> vc2_crosses_over_to_vc1_by_erisc(args.num_eriscs());
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        vc2_crosses_over_to_vc1_by_erisc[erisc] = args.read_erisc_arg(erisc, "VC2_CROSSOVER_TO_VC1") != 0;
    }
    const RouterVcShape& vc_shape = router_ctx.router.get_vc_shape();
    std::vector<bool> vc_run_by_kernel(vc_shape.num_vcs);
    for (uint32_t vc = 0; vc < vc_shape.num_vcs; ++vc) {
        vc_run_by_kernel[vc] = is_vc_run_by_kernel(router_ctx, vc);
    }
    const auto& builder = router_ctx.router.get_erisc_builder();
    return {
        .router_ctx = router_ctx,
        .has_tensix_extension = args.read_router_arg("FABRIC_TENSIX_EXTENSION_MUX_MODE") != 0,
        .vc_shape = vc_shape,
        .is_2d_fabric = router_ctx.args.read_router_arg("IS_2D_FABRIC") != 0,
        .trimming = builder.get_channel_trimming_overrides(),
        .channel_buffer_size = router_ctx.args.read_router_arg("CHANNEL_BUFFER_SIZE"),
        .forwarding_disabled_by_erisc = read_vc_flags_by_erisc(args, vc_shape, "DISABLE_RX_CH{}_FORWARDING"),
        .vc_run_by_kernel = std::move(vc_run_by_kernel),
        .vc0_crosses_over_to_vc1 = args.has_define("FABRIC_2D_VC0_CROSSOVER_TO_VC1"),
        .vc2_crosses_over_to_vc1_by_erisc = std::move(vc2_crosses_over_to_vc1_by_erisc),
    };
}

// The FieldIndex of each of the router's VCs and channels, in VC then channel order. A channel's compact index is the
// flat id the builder numbers it by (RouterVcShape::flat_sender_id, flat_receiver_id). The edges' come with the edges
// (describe_router_edges).
manifest::RouterFieldIndices list_vc_and_channel_indices(const ChannelContext& ctx) {
    const RouterVcShape& vc_shape = ctx.vc_shape;
    for (uint32_t vc = vc_shape.num_vcs; vc < builder_config::MAX_NUM_VCS; ++vc) {
        TT_FATAL(
            vc_shape.sender_counts[vc] == 0 && vc_shape.receiver_counts[vc] == 0,
            "Fabric manifest: the router has {} VCs, but channels on VC{}",
            vc_shape.num_vcs,
            vc);
    }
    manifest::RouterFieldIndices indices;
    for (uint32_t vc = 0; vc < vc_shape.num_vcs; ++vc) {
        indices.vcs.push_back({.vc = vc});
        for (uint32_t channel = 0; channel < vc_shape.sender_counts[vc]; ++channel) {
            indices.senders.push_back({
                .compact = vc_shape.flat_sender_id(vc, channel),
                .vc = vc,
                .channel = channel,
            });
        }
        for (uint32_t channel = 0; channel < vc_shape.receiver_counts[vc]; ++channel) {
            indices.receivers.push_back(
                {.compact = vc_shape.flat_receiver_id(vc, channel), .vc = vc, .channel = channel});
        }
    }
    return indices;
}

// The slots of the sender channel that downstream entry `entry` of `vc` forwards into, as the kernel reads them: the
// entry's field of DOWNSTREAM_VC<v>_SENDER_NUM_BUFFERS (DownstreamRingSizes::packed).
uint32_t read_landing_num_slots(RouterArgs& args, uint32_t vc, uint32_t entry) {
    const uint32_t packed = args.read_router_arg(fmt::format("DOWNSTREAM_VC{}_SENDER_NUM_BUFFERS", vc));
    return (packed >> (entry * downstream_sender_num_buffers_bits)) & ((1u << downstream_sender_num_buffers_bits) - 1);
}

// Claims, as padding, the ring sizes of VCs the router has no downstream edge on, and the peer receiver of VCs it has
// no receiver on: each is fed for every VC.
void claim_unused_vc_args(RouterArgs& args) {
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        args.claim_padding(fmt::format("DOWNSTREAM_VC{}_SENDER_NUM_BUFFERS", vc));
        describe_peer_receiver_slots(args, vc);  // claims what it reads
    }
}

// The router's edges on `vc`, ordered by edge. Adds each edge's FieldIndex to `edge_indices`.
std::vector<manifest::DownstreamEdge> describe_downstream_edges(
    const ChannelContext& ctx, uint32_t vc, std::vector<FieldIndex>& edge_indices) {
    const auto& router_ctx = ctx.router_ctx;
    const ControlPlane& control_plane = router_ctx.manifest_context.control_plane;
    const auto my_direction = builder::routing_direction_to_eth_direction(router_ctx.router.get_location().direction);
    std::vector<manifest::DownstreamEdge> edges;
    uint32_t taken_slots = 0;
    // The registry holds every connection on the chip; this router's are the ones it is the source of.
    for (const auto& connection : router_ctx.router.get_connection_registry()->get_all_connections()) {
        if (connection.source_eth_chan != router_ctx.router.get_eth_channel() || connection.source_vc != vc) {
            continue;
        }
        const auto direction = builder::routing_direction_to_eth_direction(connection.dest_direction);
        // The adapter numbers the edge by the same rule (add_downstream_connection).
        const uint32_t slot = ctx.is_2d_fabric ? get_receiver_channel_compact_index(my_direction, direction) : 0;
        TT_FATAL(
            (taken_slots & (1u << slot)) == 0, "Fabric manifest: VC{} has two downstream edges in slot {}", vc, slot);
        taken_slots |= 1u << slot;
        const manifest::RouterRef landing_router{
            .node = connection.dest_node,
            .key =
                {
                    .direction = direction,
                    .routing_plane = control_plane.get_routing_plane_id(connection.dest_node, connection.dest_eth_chan),
                },
        };
        edges.push_back({
            .number = slot + 1,
            .downstream_channel =
                {
                    .router = landing_router,
                    .vc = connection.dest_vc,
                    .channel = connection.dest_vc_sender_channel,
                },
            .through_tensix_mux = connection.dest_is_tensix,
            .landing_num_slots = read_landing_num_slots(router_ctx.args, vc, slot),
        });
    }
    std::ranges::sort(edges, {}, [](const manifest::DownstreamEdge& edge) { return edge.number; });

    // Each edge reads its runtime values by its VC and number (parse_runtime_args), so an edge the VC's downstream mask
    // doesn't set fails to read them, and a set bit with no edge leaves its values unread (fail_on_unclaimed).
    for (auto& edge : edges) {
        const FieldIndex index{.vc = vc, .edge = edge.number};
        edge.fields = describe_sourced_fields<manifest::DownstreamEdgeFields>(router_ctx, index);
        edge_indices.push_back(index);
    }
    return edges;
}

// The router's live downstreams on `vc`, as the kernel's live_downstreams<VC>() computes them:
// Routing2DCodec::live_downstreams, from the same args, as the directions whose action bit it sets. Null in 1D or on a
// VC without a downstream array (non-forwarding VC2).
std::optional<std::vector<eth_chan_directions>> describe_vc_live_downstreams(
    const ChannelContext& ctx, uint32_t vc, const std::vector<manifest::RouterVcFields>& vc_fields) {
    const bool any_has_downstream_size = std::ranges::any_of(
        vc_fields, [](const manifest::RouterVcFields& fields) { return fields.downstream_edm_size.has_value(); });
    if (!ctx.is_2d_fabric || !any_has_downstream_size) {
        return std::nullopt;
    }
    RouterArgs& args = ctx.router_ctx.args;
    const auto facing = static_cast<eth_chan_directions>(args.read_router_arg("MY_DIRECTION"));
    const uint32_t mask = Routing2DCodec::live_downstreams(
        facing,
        args.read_router_arg(fmt::format("VC{}_DOWNSTREAM_EDM_SIZE", vc)),
        args.read_router_arg("IS_INTERMESH_ROUTER") != 0,
        args.read_router_arg("IS_INTRAMESH_ROUTER_ON_EDGE") != 0);
    std::vector<eth_chan_directions> directions;
    for (uint32_t index = 0; index < static_cast<uint32_t>(eth_chan_directions::COUNT); ++index) {
        const auto direction = static_cast<eth_chan_directions>(index);
        if ((mask & Routing2DCodec::action_bit(direction)) != 0) {
            directions.push_back(direction);
        }
    }
    return directions;
}

// Each of the router's VCs: its sender and receiver channels, its downstream edges (adding each edge's FieldIndex to
// `indices.edges`), its per-ERISC VC fields, and its 2D live downstreams. A VC past the router's has no edges.
std::vector<manifest::RouterVc> describe_vcs(const ChannelContext& ctx, manifest::RouterFieldIndices& indices) {
    const uint32_t num_vcs = ctx.vc_shape.num_vcs;
    std::vector<manifest::RouterVc> vcs(num_vcs);
    for (const FieldIndex& index : indices.senders) {
        vcs[index.vc].senders.push_back(describe_sender_channel(ctx, index));
    }
    for (const FieldIndex& index : indices.receivers) {
        vcs[index.vc].receivers.push_back(describe_receiver_channel(ctx, index));
    }
    for (uint32_t vc = 0; vc < num_vcs; ++vc) {
        vcs[vc].intra_chip_downstream_edges = describe_downstream_edges(ctx, vc, indices.edges);
        vcs[vc].fields = describe_sourced_fields<manifest::RouterVcFields>(ctx.router_ctx, indices.vcs[vc]);
        vcs[vc].live_downstreams = describe_vc_live_downstreams(ctx, vc, vcs[vc].fields);
    }
    for (uint32_t vc = num_vcs; vc < builder_config::MAX_NUM_VCS; ++vc) {
        TT_FATAL(
            describe_downstream_edges(ctx, vc, indices.edges).empty(),
            "Fabric manifest: the router has {} VCs, but downstream edges on VC{}",
            num_vcs,
            vc);
    }
    return vcs;
}

}  // namespace

manifest::Router describe_router(
    const ComputeMeshRouterBuilder& router,
    const ChipRoutingFacts& chip_facts,
    const manifest::FabricManifestContext& manifest_context) {
    TT_FATAL(
        router.get_connection_registry() != nullptr,
        "Fabric manifest: router on channel {} recorded no connections; FabricBuilder records them when the manifest "
        "is on",
        router.get_eth_channel());
    RouterArgs args(router.get_kernel_inputs_by_erisc());
    std::vector<RouterRoles> roles_by_erisc;
    roles_by_erisc.reserve(args.num_eriscs());
    for (uint32_t erisc = 0; erisc < args.num_eriscs(); ++erisc) {
        manifest::LabelledRuntimeArgs labelled = manifest::parse_runtime_args(args, erisc);
        roles_by_erisc.push_back(labelled.roles);
        args.label_runtime_args(erisc, std::move(labelled.words), labelled.padding);
    }
    const RouterDescribeContext router_ctx{
        .router = router,
        .chip_facts = chip_facts,
        .manifest_context = manifest_context,
        .args = args,
        .roles_by_erisc = roles_by_erisc,
    };
    check_router_kernel_counts(router_ctx);
    const auto ctx = make_channel_context(router_ctx);
    // Each part's FieldIndex is made once: its arguments are read at it, and the padding is the builder's feeds at any
    // other.
    manifest::RouterFieldIndices indices = list_vc_and_channel_indices(ctx);
    auto vcs = describe_vcs(ctx, indices);
    claim_unused_sender_allocations(args, indices.senders);
    claim_unused_vc_args(args);
    manifest::claim_router_padding(args, indices);

    auto fields_by_erisc = describe_sourced_fields<manifest::RouterFields>(router_ctx, {});
    std::vector<manifest::Erisc> eriscs;
    eriscs.reserve(args.num_eriscs());
    for (const KernelInputs& erisc_inputs : args.get_kernel_inputs_by_erisc()) {
        const auto processor = erisc_inputs.processor;
        eriscs.push_back({
            .processor = processor,
            .physical_erisc = router_ctx.manifest_context.fabric_context.get_hal().get_active_eth_physical_erisc(
                static_cast<uint32_t>(processor)),
            .opt_level = erisc_inputs.opt_level,
        });
    }
    manifest::Router described{
        .key = describe_router_key(router_ctx),
        .placement = describe_router_placement(router_ctx),
        .link = describe_link(router_ctx),
        .channel_trimming_overrides_applied = router.get_erisc_builder().get_channel_trimming_overrides().has_value(),
        .credit_counters = describe_credit_counters(router_ctx),
        .vcs = std::move(vcs),
        .fields = std::move(fields_by_erisc),
        .eriscs = std::move(eriscs),
        .leftover_l1 = describe_leftover_l1(router_ctx),
    };
    args.fail_on_unclaimed();
    return described;
}

}  // namespace tt::tt_fabric
