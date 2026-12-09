// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "pull_all_gather_factory.hpp"
#include "pull_all_gather_program.hpp"

#include <bit>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/program.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"

namespace ttnn::operations::ccl {

namespace {

// The TT-sim Saturn mock places one module per tensix column.
constexpr auto kSaturnMockAxis = tt::tt_fabric::saturn::MockModuleAxis::Column;

// Forwarding topologies: num_routes, then max_routes route blocks of h[0..3] + port + dst_dev_id + dst_mesh_id, the
// blocks past num_routes zero so the vararg count is fixed.
std::vector<uint32_t> forwarding_route_args(
    const PullAllGatherParams& args,
    const ttnn::MeshCoordinate& sender_device_coord,
    const Tensor& input_tensor,
    tt::tt_fabric::Topology topology) {
    auto* mesh_device = input_tensor.device();
    const uint32_t max_routes = (pull_all_gather::route_arg_words(topology) - 1) / 7;
    std::vector<uint32_t> route_args;
    uint32_t num_routes = 0;

    // Hop counts per direction, plus the physical E/W/N/S slot each forwards
    // through.
    uint32_t e_hops = 0, w_hops = 0, n_hops = 0, s_hops = 0;
    std::optional<MeshCoordinate> e_coord, w_coord, n_coord, s_coord;

    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (args.axis_num_devices[axis] <= 1) {
            continue;  // inactive axis
        }
        const auto axis_topology = args.axis_topology[axis];

        auto [fwd_hops, bwd_hops] = ::ttnn::ccl::get_forward_backward_line_mcast_distance(
            args.axis_num_devices[axis], sender_device_coord[axis], axis_topology, /*static_alternate=*/false);
        auto fwd_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, sender_device_coord, 1, axis_topology, axis);
        auto bwd_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, sender_device_coord, -1, axis_topology, axis);

        // axis 1 -> (E = fwd, W = bwd); axis 0 -> (S = fwd, N = bwd)
        if (axis == 1) {
            e_hops = fwd_hops;
            w_hops = bwd_hops;
            e_coord = fwd_coord;
            w_coord = bwd_coord;
        } else {
            s_hops = fwd_hops;
            n_hops = bwd_hops;
            s_coord = fwd_coord;
            n_coord = bwd_coord;
        }
    }
    // The two lines cover this device's own row; each rect covers `spine` rows
    // beyond it, every one of them (e + w + 1) wide. On 1D both spines are zero
    // and this reduces to e + w.
    TT_FATAL(
        (e_hops + w_hops) + (n_hops + s_hops) * (e_hops + w_hops + 1) == args.peer_count(),
        "Routes must cover every peer exactly once");

    // Physical direction each neighbour sits in; depends on mesh position.
    const auto sender_node = mesh_device->get_fabric_node_id(sender_device_coord);
    auto physical_slot = [&](const std::optional<MeshCoordinate>& neighbor) -> uint32_t {
        if (!neighbor.has_value()) {
            return 0;
        }
        const auto dir =
            tt::tt_fabric::get_eth_forwarding_direction(sender_node, mesh_device->get_fabric_node_id(*neighbor));
        TT_FATAL(
            dir.has_value() && static_cast<uint32_t>(*dir) < tt::tt_fabric::eth_chan_directions::Z,
            "Expected a cardinal E/W/N/S forwarding direction");
        return static_cast<uint32_t>(*dir);
    };
    // Not the route's final destination -- there is none for a multicast.
    // dst_dev_id / dst_mesh_id become packet_header->dst_start_node_id, the
    // anchor the E/W/N/S hop counts extend from, so it is the chip the packet
    // enters on: this route's first hop.
    auto dst_ids = [&](const std::optional<MeshCoordinate>& neighbor) -> std::pair<uint32_t, uint32_t> {
        if (!neighbor.has_value()) {
            return {0, 0};
        }
        const auto node = mesh_device->get_fabric_node_id(*neighbor);
        return {static_cast<uint32_t>(node.chip_id), static_cast<uint32_t>(*node.mesh_id)};
    };

    const uint32_t e_dir = physical_slot(e_coord), w_dir = physical_slot(w_coord);
    const uint32_t n_dir = physical_slot(n_coord), s_dir = physical_slot(s_coord);

    // Up to four routes: the E and W lines along this row, and the N and S
    // rects, each fanning E/W within its own spine. A zero hop count
    // contributes no route, so 1D fills two and a line endpoint fills one.
    auto add_route =
        [&](uint32_t spine_hops, uint32_t spine_dir, bool fan_out, const std::optional<MeshCoordinate>& first_hop) {
            if (spine_hops == 0) {
                return;
            }
            uint32_t h[4] = {};
            h[spine_dir] = spine_hops;
            if (fan_out) {
                if (e_hops > 0) {
                    h[e_dir] = e_hops;
                }
                if (w_hops > 0) {
                    h[w_dir] = w_hops;
                }
            }
            const auto [dst_dev, dst_mesh] = dst_ids(first_hop);
            route_args.insert(route_args.end(), {h[0], h[1], h[2], h[3], spine_dir, dst_dev, dst_mesh});
            ++num_routes;
        };
    add_route(e_hops, e_dir, /*fan_out=*/false, e_coord);
    add_route(w_hops, w_dir, /*fan_out=*/false, w_coord);
    add_route(s_hops, s_dir, /*fan_out=*/true, s_coord);
    add_route(n_hops, n_dir, /*fan_out=*/true, n_coord);

    TT_FATAL(num_routes > 0 && num_routes <= max_routes, "Need 1..{} routes, derived {}", max_routes, num_routes);
    route_args.insert(route_args.begin(), num_routes);
    route_args.resize(pull_all_gather::route_arg_words(topology), 0);  // fixed vararg count
    return route_args;
}

// ==== UNREACHABLE TODAY: ttnn-mesh AllToAll (Saturn) node setup ====
// create_at() refuses Topology::AllToAll with a TT_FATAL before calling this: the only Saturn DE router builder is the
// single-chip TT-sim mock (see the TT_FATAL there). Kept compiled so the mesh path is ready for a per-device DE
// builder; the mocked-module gather that does run is pull_all_gather::make_saturn_mock_gather_program.
// Router teardown is host-issued only (workers never raise it): such a builder must also give each sender a done word
// (GatherNode::done_addr, which add_gather_node requires for AllToAll) and the op a host step that polls the done words
// and calls raise_saturn_router_teardown(); this op path has neither yet, which is another reason it is unreachable.
// Builds this device's router into the program, fills `node`'s Saturn fields and returns the module count.
uint32_t configure_saturn_mesh_node(
    const PullAllGatherParams& args,
    const ttnn::MeshCoordinate& sender_device_coord,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    uint32_t device_idx,
    tt::tt_metal::ProgramSpec& program_spec,
    tt::tt_metal::ProgramRunArgs& run_args,
    pull_all_gather::GatherNode& node) {
    // Nothing forwards: the DE's Saturn router expands one peer-mask header into one DMA per peer. The router is
    // part of this program: build it (writes the DEs' L1 state) and run it beside the worker. The only Saturn DE
    // today is the TT-sim mock, where each module is one tensix column of a chip; this device's participant is
    // module device_idx, and its worker the module's first worker core (the DE takes the module's first core).
    // The mask names peers by fabric node id, which the router's node-route table maps to DMA queues.
    const uint32_t saturn_modules = args.num_devices;
    const auto router = pull_all_gather::build_gather_router(
        mesh_device->get_view().get_device(sender_device_coord), kSaturnMockAxis, saturn_modules);
    pull_all_gather::add_gather_router(program_spec, run_args, router);
    const auto& module = router.modules.at(device_idx);
    node.worker = module.workers.at(0).logical;

    // Every peer, named by fabric node id -- the mask means the same set of devices whichever device sends it,
    // which is why it names nodes rather than the DE's queue indices. Our own bit stays clear: our replica is
    // include_self.
    const auto my_node = mesh_device->get_fabric_node_id(sender_device_coord);
    uint32_t peer_mask = 0;
    for (const auto& coord : ttnn::MeshCoordinateRange(mesh_device->shape())) {
        const auto peer = mesh_device->get_fabric_node_id(coord);
        if (peer == my_node) {
            continue;
        }
        TT_FATAL(
            static_cast<uint32_t>(peer.chip_id) < 32, "Peer mask holds 32 nodes; node {} does not fit", peer.chip_id);
        peer_mask |= (1u << static_cast<uint32_t>(peer.chip_id));
    }
    TT_FATAL(
        static_cast<uint32_t>(std::popcount(peer_mask)) == args.peer_count(), "Mask must name every peer exactly once");
    node.route_args = pull_all_gather::peer_route_args(peer_mask, static_cast<uint32_t>(my_node.chip_id));
    return saturn_modules;
}
// ==== end UNREACHABLE TODAY ====

}  // namespace

PullAllGatherFactory::cached_mesh_workload_t PullAllGatherFactory::create_mesh_workload(
    const PullAllGatherParams& operation_attributes,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const PullAllGatherInputs& tensor_args,
    Tensor& output_tensor) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice_id);
    if (operation_attributes.sub_core_grid.has_value()) {
        available_cores = available_cores.intersection(*operation_attributes.sub_core_grid);
    }
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // Peers must not multicast into an output buffer this device has not
    // allocated yet, so all devices reach the kernel before any data moves.
    const bool l1_small = mesh_device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1_SMALL) > 0;
    auto barrier_sem = ttnn::global_semaphore::create_global_semaphore(
        mesh_device, available_cores, 0, l1_small ? tt::tt_metal::BufferType::L1_SMALL : tt::tt_metal::BufferType::L1);
    tt::tt_metal::distributed::Synchronize(mesh_device, std::nullopt, subdevices);

    for (const auto& coord : tensor_coords.coords()) {
        auto cached_program = create_at(operation_attributes, coord, tensor_args, output_tensor, barrier_sem);
        workload.add_program(ttnn::MeshCoordinateRange(coord), std::move(cached_program.program));
        shared_variables.emplace(ttnn::MeshCoordinateRange(coord), std::move(cached_program.shared_variables));
    }

    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

PullAllGatherFactory::cached_program_t PullAllGatherFactory::create_at(
    const PullAllGatherParams& args,
    const ttnn::MeshCoordinate& sender_device_coord,
    const PullAllGatherInputs& tensor_args,
    const Tensor& output_tensor,
    const tt::tt_metal::GlobalSemaphore& barrier_sem) {
    namespace m2 = tt::tt_metal;
    namespace pag = pull_all_gather;
    using tt::tt_fabric::Topology;

    const auto& input_tensor = tensor_args.input_tensor;
    auto* mesh_device = input_tensor.device();

    // ---- Sizes, all derived from the tensors and the fabric ----
    const pag::GatherConfig config{
        .topology = args.topology,
        .geometry =
            pag::make_chunk_geometry(input_tensor.tensor_spec(), output_tensor.tensor_spec(), args.max_payload_bytes),
        .num_producers = args.num_producers,
        .dfb_depth = args.dfb_depth,
    };

    m2::ProgramSpec program_spec{.name = "pull_all_gather"};
    m2::ProgramRunArgs run_args;

    const uint32_t device_idx =
        ::ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, sender_device_coord, args.cluster_axis);

    pag::GatherNode node{
        .worker = tt::tt_metal::CoreCoord{0, 0},
        .input = &input_tensor.mesh_tensor(),
        .output = &output_tensor.mesh_tensor(),
        .device_idx = device_idx,
        .num_peers = args.peer_count(),
        .barrier_sem_addr = static_cast<uint32_t>(barrier_sem.address()),
    };
    uint32_t saturn_modules = 0;

    if (config.topology == Topology::AllToAll) {
        // The only Saturn DE router builder today is the TT-sim mock, which places every module on one chip. Built
        // per mesh device, it would start N router/mock-DMA pairs on this chip that only a host teardown ends (the
        // op has no host step to issue it, so the program would never complete), and its "peers" would be
        // same-chip modules, not other devices.
        // Refuse until a real per-device DE builder exists; the mocked-module gather is
        // pull_all_gather::make_saturn_mock_gather_program. configure_saturn_mesh_node() stays compiled for that
        // builder.
        TT_FATAL(
            false,
            "pull_all_gather over a ttnn mesh with Topology::AllToAll needs a per-device Saturn DE router builder, "
            "which does not exist yet (only the single-chip TT-sim mock; use make_saturn_mock_gather_program)");
        // Not reached until then; kept compiled for that builder.
        saturn_modules = configure_saturn_mesh_node(
            args, sender_device_coord, mesh_device, device_idx, program_spec, run_args, node);
    } else {
        node.route_args = forwarding_route_args(args, sender_device_coord, input_tensor, config.topology);
    }
    node.barrier_noc = mesh_device->worker_core_from_logical_core(node.worker);

    pag::add_gather_node(program_spec, run_args, config, node);
    tt::tt_metal::Program program(*mesh_device, program_spec);
    program.set_program_run_args(run_args);

    return {
        std::move(program),
        shared_variables_t{
            .barrier_sem = barrier_sem,
            .worker = node.worker,
            .sender_args = pag::sender_runtime_args(config, node),
            .saturn_modules = saturn_modules,
        }};
}

// On a cache hit the tensors may have moved. Production patches addresses into
// cached arg vectors by index; Metal 2.0 has no index to patch, since
// set_program_run_args is what binds them -- so the override re-runs it.
void PullAllGatherFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const PullAllGatherParams& args,
    const PullAllGatherInputs& tensor_args,
    Tensor& output_tensor) {
    namespace m2 = tt::tt_metal;
    namespace pag = pull_all_gather;

    auto* mesh_device = tensor_args.input_tensor.device();

    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        const auto& shared_vars = cached_workload.shared_variables.at(coordinate_range);

        if (shared_vars.saturn_modules != 0) {
            // The last run's host-issued teardown left the router's teardown flag set and its counters advanced:
            // re-arm its L1 state. Its layout is a pure function of the device and module count, so the cached
            // kernels and args still match.
            pag::build_gather_router(
                mesh_device->get_view().get_device(coordinate_range.start_coord()),
                kSaturnMockAxis,
                shared_vars.saturn_modules);
        }

        // Single-participant program: the names carry no tag.
        const pag::GatherNode names{};
        m2::ProgramRunArgs run_args;
        m2::KernelRunArgs sender_run{.kernel = pag::sender_kernel_name(names)};
        sender_run.advanced_options.runtime_varargs[shared_vars.worker] = shared_vars.sender_args;
        run_args.kernel_run_args.push_back(std::move(sender_run));
        run_args.tensor_args.insert({pag::input_param_name(names), std::cref(tensor_args.input_tensor.mesh_tensor())});
        run_args.tensor_args.insert({pag::output_param_name(names), std::cref(output_tensor.mesh_tensor())});
        program.set_program_run_args(run_args);
    }
    (void)args;
}

}  // namespace ttnn::operations::ccl
