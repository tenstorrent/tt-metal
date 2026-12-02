// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_unicast_factory.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>

#include <fmt/format.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::operations::ccl {

using namespace ::ttnn::ccl;

////////////////////////////////////////////////////////////////
// Store-and-forward AllGather (line/ring over a single mesh axis; for Fabric 1D and 2D)
//
// Every device relays stripes to its neighbor one hop at a time; a shard reaches far devices by being
// re-forwarded at each hop. Forward and backward directions run on separate cores. Per direction: the reader
// (DFB producer, no fabric) reads iteration 0 from local input and later iterations from what upstream relayed
// into our output; the writer (DFB consumer) unicasts each stripe one hop to the neighbor's output (same
// address on every device). Direction/topology are runtime args, so both kernels compile once and run on all
// cores. Two semaphores: barrier_sem (init handshake) and data_valid_sem (relay gate + completion).
////////////////////////////////////////////////////////////////

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;
using ttnn::device_operation::MeshWorkloadArtifacts;

const KernelSpecName READER{"reader"};
const DFBSpecName RELAY{"relay"};
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const GlobalSemaphoreParamName BARRIER_SEM{"barrier_sem"};
const GlobalSemaphoreParamName DATA_VALID_SEM{"data_valid_sem"};

// The fabric target of `peer`, resolved the way legacy append_fabric_connection_rt_args resolves it: the peer itself
// on a 2D fabric, else the first direction (N, S, E, W, Z) in which the peer is an immediate neighbour.
FabricTarget fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return peer;
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return direction;
        }
    }
    TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
}

// The targets of a fabric connections spec with the single target `target`.
FabricTargets single_target(const FabricTarget& target) {
    if (const auto* direction = std::get_if<tt::tt_fabric::RoutingDirection>(&target)) {
        return Fabric1DTargets{*direction};
    }
    return Fabric2DTargets{std::get<tt::tt_fabric::FabricNodeId>(target)};
}

// One writer KernelSpec: the worker nodes it runs on, and the fabric mux or fabric connections it binds (none for the
// workers of a direction with no neighbor).
struct WriterSplit {
    std::set<CoreRange> nodes;
    std::optional<FabricMuxBinding> fabric_mux_binding;
    std::optional<FabricConnectionBinding> fabric_connection_binding;
};

MeshWorkloadArtifacts::PerCoordProgram build_unicast_program_at(
    const AllGatherParams& operation_attributes,
    const ttnn::MeshCoordinate& sender_device_coord,
    const AllGatherInputs& tensor_args,
    const Tensor& output_tensor,
    const GlobalSemaphore& barrier_sem,
    const GlobalSemaphore& data_valid_sem,
    uint32_t num_available_cores) {
    const auto& input_tensor = tensor_args.input_tensor;
    TT_FATAL(input_tensor.is_allocated(), "all_gather unicast requires an allocated input buffer");
    TT_FATAL(output_tensor.is_allocated(), "all_gather unicast requires an allocated output buffer");
    const MeshTensor& input_mesh_tensor = input_tensor.mesh_tensor();
    const MeshTensor& output_mesh_tensor = output_tensor.mesh_tensor();
    auto* mesh_device = input_tensor.device();

    ////////////////////////////////////////////////////////////////
    // Fabric setup
    //
    // Glossary:
    //   relay          -- re-forward a received stripe from upstream one hop to downstream.
    //   slice          -- portion of tensor stripes allocated to this (link, worker)
    //   sink direction -- a direction that forwards nothing (num_iters == 0), e.g. a line endpoint's dead side.
    //   sink stripe    -- a stripe consumed here, not relayed onward (a line endpoint's incoming, or a ring
    //                     antipode).
    //   antipode       -- on a ring, the device N/2 hops away.
    ////////////////////////////////////////////////////////////////

    TT_FATAL(!operation_attributes.is_true_2d(), "all_gather unicast algorithm does not support true 2D topologies");

    const uint32_t axis = operation_attributes.get_1d_axis();
    const auto topology = operation_attributes.axis_topology[axis];
    const bool is_ring = tt::tt_fabric::is_ring_or_torus(topology);

    const uint32_t num_devices = operation_attributes.num_devices;
    const uint32_t device_idx = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, sender_device_coord, operation_attributes.cluster_axis);

    auto fwd_coord =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, sender_device_coord, 1, topology, axis);
    auto bwd_coord =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, sender_device_coord, -1, topology, axis);

    // Stripes a direction sends from a device: ring -> N/2; line fwd -> d+1, bwd -> N-d; 0 at a dead endpoint.
    // Also queried for the downstream device to choose granular vs single data_valid signalling.
    auto relay_iters = [&](uint32_t idx, bool is_forward) -> uint32_t {
        if (is_ring) {
            return num_devices / 2;
        }
        return is_forward ? (idx + 1 < num_devices ? idx + 1 : 0) : (idx > 0 ? num_devices - idx : 0);
    };
    const uint32_t fwd_iters = relay_iters(device_idx, true);
    const uint32_t bwd_iters = relay_iters(device_idx, false);
    TT_FATAL(fwd_iters > 0 || bwd_iters > 0, "device participates in neither direction");

    // Even-sized ring: for load balancing, the antipode device receives the antipode stripe as halves from both
    // forward and backward directions.
    const bool ring_even_split = is_ring && (num_devices % 2 == 0);
    const bool do_init_barrier = !tensor_args.persistent_output_tensor.has_value();

    const uint32_t packet_size = operation_attributes.packet_size;

    ////////////////////////////////////////////////////////////////
    // Core selection
    //
    // Each link runs two directions: forward (dir 0) and backward (dir 1). With NUM_WORKERS_PER_LINK == 1 each
    // direction is a single core connected directly to its neighbor's ERISC. With > 1 the workers of a direction
    // can't each open a direct connection (an ERISC exposes one worker sender channel per direction), so they
    // share a fabric mux: one mux core per direction per link owns the connection and multiplexes their traffic.
    //
    // Flat layout from choose_worker_cores(num_links, num_cores_per_link), per link:
    //   [dir 0: (mux?) worker 0 .. worker W-1][dir 1: (mux?) worker 0 .. worker W-1]
    ////////////////////////////////////////////////////////////////

    // Num worker cores per direction per link. >1 requires an additional fabric mux core to own the fabric
    // connection and multiplex traffic.
    // This is a major perf knob, below heuristic was determined from extensive test sweeps.
    uint32_t num_links = operation_attributes.axis_num_links[axis];
    const uint32_t input_page_size = input_tensor.mesh_buffer().aligned_page_size();
    const uint32_t output_page_size = output_tensor.mesh_buffer().aligned_page_size();
    uint32_t workers_per_dir = 1;
    if (input_tensor.device()->arch() == tt::ARCH::WORMHOLE_B0) {
        workers_per_dir = 2;
    } else if (input_tensor.device()->arch() == tt::ARCH::BLACKHOLE) {
        // workers_per_dir (dominant knob): the optimum tracks fabric-link demand (per_link_bytes)
        // gated by NOC txn size. Big page + enough bytes/link -> more workers raise aggregate NOC
        // bandwidth (saturates ~8-12); a small page is per-transaction-bound and a tiny tensor is
        // op-overhead-bound, so both want few workers.
        // workers_per_dir in {3,4,5} is a reproducible NOC/core-placement pessimum -- worse than
        // 2 and than >=6 -- so the ramp jumps 2->8->12 and must never emit them.
        const uint32_t txn_bytes = std::min(input_page_size, output_page_size);  // NOC transaction size
        const uint64_t total_output_bytes =
            static_cast<uint64_t>(output_tensor.mesh_buffer().num_pages()) * output_page_size;
        const uint64_t per_link_bytes = total_output_bytes / std::max(1u, num_links);
        constexpr uint32_t bw_bound_txn_bytes = 1536;              // NOC txn size needed to benefit from >2 workers
        constexpr uint64_t bw_bound_link_bytes = 4000000ULL;       // bytes/link where fabric link starts saturating
        constexpr uint64_t link_saturated_bytes = 20000000ULL;     // bytes/link where 12 workers beat 8
        constexpr uint64_t overhead_bound_link_bytes = 750000ULL;  // below this the op is fixed-overhead-bound
        if (txn_bytes >= bw_bound_txn_bytes && per_link_bytes >= bw_bound_link_bytes) {
            workers_per_dir = (per_link_bytes >= link_saturated_bytes) ? 12 : 8;
        } else if (per_link_bytes < overhead_bound_link_bytes) {
            workers_per_dir = 1;
        } else {
            workers_per_dir = 2;
        }
    }

    // Shrink core usage to fit available core grid. Shrink workers_per_link first, and then shrink num_links.
    auto cores_per_link = [](uint32_t workers) { return 2u * (workers + (workers > 1u ? 1u : 0u)); };
    const uint32_t wanted_workers = workers_per_dir;
    const uint32_t wanted_links = num_links;
    while (workers_per_dir > 1 && num_links * cores_per_link(workers_per_dir) > num_available_cores) {
        --workers_per_dir;
    }
    if (num_links * cores_per_link(workers_per_dir) > num_available_cores) {
        // Even one worker per direction per link does not fit; drop links (workers_per_dir is 1 by now).
        num_links = num_available_cores / cores_per_link(workers_per_dir);
        TT_FATAL(
            num_links > 0,
            "all_gather needs at least {} worker cores but only {} are available; provide a larger sub_core_grid.",
            cores_per_link(workers_per_dir),
            num_available_cores);
    }
    if (workers_per_dir != wanted_workers || num_links != wanted_links) {
        log_warning(
            tt::LogOp,
            "all_gather scaled down from {} links x {} workers/direction to {} links x {} workers/direction to fit "
            "the {} available worker cores. This may lead to performance loss.",
            wanted_links,
            wanted_workers,
            num_links,
            workers_per_dir,
            num_available_cores);
    }

    constexpr uint32_t num_directions = 2;  // 0 = forward, 1 = backward
    const bool use_mux = workers_per_dir > 1;
    const uint32_t mux_per_dir = use_mux ? 1u : 0u;
    const uint32_t cores_per_dir = workers_per_dir + mux_per_dir;
    const uint32_t num_cores_per_link = num_directions * cores_per_dir;

    // all_cores contains workers + mux
    [[maybe_unused]] auto [all_core_range, all_cores] = ttnn::ccl::choose_worker_cores(
        num_links,
        num_cores_per_link,
        mesh_device,
        operation_attributes.subdevice_id,
        /*core_grid_offset=*/CoreCoord{0, 0},
        operation_attributes.sub_core_grid);
    TT_FATAL(
        all_cores.size() == static_cast<size_t>(num_links) * num_cores_per_link,
        "all_gather needs {} worker cores ({} links x {} cores/link) but only {} are available; provide a larger "
        "sub_core_grid.",
        static_cast<size_t>(num_links) * num_cores_per_link,
        num_links,
        num_cores_per_link,
        all_cores.size());

    // Helpers to index into the flat core vector (dir: 0 = forward, 1 = backward).
    auto core_at = [&](uint32_t link, uint32_t dir, uint32_t idx_in_dir) -> const CoreCoord& {
        return all_cores[(link * num_cores_per_link) + (dir * cores_per_dir) + idx_in_dir];
    };
    auto mux_core = [&](uint32_t link, uint32_t dir) -> const CoreCoord& { return core_at(link, dir, 0); };
    auto worker_core = [&](uint32_t link, uint32_t dir, uint32_t w) -> const CoreCoord& {
        return core_at(link, dir, mux_per_dir + w);
    };
    auto dir_neighbor = [&](uint32_t dir) { return dir == 0 ? fwd_coord : bwd_coord; };
    auto dir_active = [&](uint32_t dir) { return dir_neighbor(dir).has_value(); };

    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
    auto dir_target = [&](uint32_t dir) {
        return fabric_target(*mesh_device, sender_fabric_node_id, mesh_device->get_fabric_node_id(*dir_neighbor(dir)));
    };

    // The writer KernelSpec of the workers of direction `dir` on link `link`.
    auto writer_name = [&](uint32_t link, uint32_t dir) -> std::string {
        if (!dir_active(dir)) {
            return "writer_idle";
        }
        if (use_mux) {
            return fmt::format("writer_l{}_d{}", link, dir);
        }
        return dir == 0 ? "writer_fwd" : "writer_bwd";
    };

    // Fabric mux: one per active direction per link, on the direction's mux core, owning the connection to that
    // direction's neighbor. The direction's workers are its clients.
    constexpr uint8_t num_buffers_per_channel = 2;  // hardcoded since no observable impact on performance
    auto mux_name = [](uint32_t link, uint32_t dir) {
        return FabricMuxSpecName{fmt::format("mux_l{}_d{}", link, dir)};
    };
    Group<FabricMuxSpec> fabric_muxes;
    if (use_mux) {
        for (uint32_t link = 0; link < num_links; ++link) {
            for (uint32_t dir = 0; dir < num_directions; ++dir) {
                if (!dir_active(dir)) {
                    continue;
                }
                fabric_muxes.push_back(FabricMuxSpec{
                    .unique_id = mux_name(link, dir),
                    .node = mux_core(link, dir),
                    .target = dir_target(dir),
                    .link = link,
                    .num_buffers_per_channel = num_buffers_per_channel,
                    .version_specific_config =
                        FabricMuxSpecV1Config{
                            .termination_master =
                                {
                                    .kernel = KernelSpecName{writer_name(link, dir)},
                                    .node = worker_core(link, dir, 0),
                                },
                        },
                });
            }
        }
    }

    // Direct fabric connections (one worker per direction): one spec per active direction, each worker on its link.
    const std::array<FabricConnectionsSpecName, num_directions> fabric_connections_names = {
        FabricConnectionsSpecName{"forward"}, FabricConnectionsSpecName{"backward"}};
    Group<FabricConnectionsSpec> fabric_connections;
    if (!use_mux) {
        for (uint32_t dir = 0; dir < num_directions; ++dir) {
            if (!dir_active(dir)) {
                continue;
            }
            Table<NodeCoord, uint32_t> links;
            for (uint32_t link = 0; link < num_links; ++link) {
                links.emplace(worker_core(link, dir, 0), link);
            }
            fabric_connections.push_back(FabricConnectionsSpec{
                .unique_id = fabric_connections_names[dir],
                .targets = single_target(dir_target(dir)),
                .links = std::move(links),
            });
        }
    }

    // Writer split: one writer KernelSpec per fabric mux (mux path) or per fabric connections spec (direct path),
    // plus one that binds neither, on the workers of a direction with no neighbor.
    std::map<std::string, WriterSplit> writer_splits;
    std::set<CoreRange> worker_core_set;
    for (uint32_t link = 0; link < num_links; ++link) {
        for (uint32_t dir = 0; dir < num_directions; ++dir) {
            WriterSplit& split = writer_splits[writer_name(link, dir)];
            if (dir_active(dir) && use_mux) {
                split.fabric_mux_binding = FabricMuxBinding{
                    .fabric_mux_spec_name = mux_name(link, dir),
                    .accessor_name = "fabric_mux",
                };
            } else if (dir_active(dir)) {
                split.fabric_connection_binding = FabricConnectionBinding{
                    .fabric_connections_spec_name = fabric_connections_names[dir],
                    .accessor_name = "fabric",
                };
            }
            for (uint32_t w = 0; w < workers_per_dir; ++w) {
                split.nodes.emplace(worker_core(link, dir, w));
                worker_core_set.emplace(worker_core(link, dir, w));
            }
        }
    }

    ////////////////////////////////////////////////////////////////
    // Page indexing
    //
    // Glossary:
    //   input page     -- one page of the input tensor.
    //   output page    -- one page of the output tensor (the real buffer page).
    //   chunk          -- one NOC write = min(input_page, output_page) bytes. An input
    //                     page = split_factor chunks; an output page = output_chunks_per_page
    //                     chunks. The kernel iterator walks chunks.
    //   stripe         -- a run of consecutive chunks this device writes before
    //                     jumping past other devices' contributions.
    //   stripe jump    -- value the kernel adds to output_page_id at the stripe
    //                     boundary.
    //
    // Three copy modes, picked by input vs output page sizes:
    //   matched (in == out): 1 chunk per input page, output_chunks_per_page = 1.
    //   concat  (out > in) : 1 chunk per input page, output_chunks_per_page > 1; each
    //                        chunk lands at a byte offset within a shared output page.
    //   split   (in > out) : split_factor chunks per input page, output_chunks_per_page = 1.
    //
    // Kernel is a dumb chunk iterator. Iteration pattern is:
    //   byte_offset++ within an output page -> chunk++ -> stripe+=jump
    //
    // Host supplies the requisite geometry constants + each worker's slice; the kernel's
    // OutputStripeIterator derives the remaining iterator parameters at compile-time.
    ////////////////////////////////////////////////////////////////

    const auto& input_shape = input_tensor.padded_shape();

    // --- Copy mode ---
    // The kernel always reads whole *aligned* input pages into L1 (required by the input's NoC
    // read alignment, DRAM or L1) but writes at output *content* (unaligned) granularity, so
    // chunk sizing differs by mode:
    //   matched (in == out): 1 chunk per input page, output_chunks_per_page = 1.
    //   concat  (out > in) : 1 chunk per input page, output_chunks_per_page > 1; each chunk
    //                        lands at a byte offset within a shared output page.
    //   split   (in > out) : split_factor chunks per input page, output_chunks_per_page = 1.
    const uint32_t input_unaligned_page_size = input_tensor.mesh_buffer().page_size();
    const uint32_t output_unaligned_page_size = output_tensor.mesh_buffer().page_size();
    // matched/concat write a whole aligned input page (== L1 read stride) into an output slot;
    // split writes output-content-sized pieces to separate output page bases.
    const bool is_split = input_unaligned_page_size > output_unaligned_page_size;
    const uint32_t output_chunk_size = is_split ? output_unaligned_page_size : input_page_size;
    const uint32_t output_chunks_per_page = is_split ? 1u : output_unaligned_page_size / input_unaligned_page_size;
    const uint32_t split_factor = is_split ? input_unaligned_page_size / output_unaligned_page_size : 1u;
    TT_FATAL(
        output_chunks_per_page == 1 || input_page_size == input_unaligned_page_size,
        "concat requires an unpadded input page");  // so slots align to content

    const uint32_t num_input_pages = input_tensor.mesh_buffer().num_pages();
    const uint32_t num_output_chunks = num_input_pages * split_factor;
    TT_FATAL(
        num_output_chunks / split_factor == num_input_pages,
        "all_gather output chunk count overflowed uint32: {} input pages x split factor {}",
        num_input_pages,
        split_factor);

    ::ttnn::ccl::validate_packet_size(input_tensor.device()->arch(), packet_size, output_chunk_size);

    // --- DFB sizing ---
    // cb_page_size (the DFB entry size) is a multiple of input_page_size, which is itself a multiple of
    // output_chunk_size = min(input, output), so the kernel increments both
    // the DFB read and write pointers cleanly.
    const uint32_t pages_per_packet = std::max(1u, packet_size / input_page_size);
    uint32_t cb_page_size = input_page_size * pages_per_packet;
    uint32_t cb_depth = 3;
    // Perf hack: for tile layout, pack multiple pages into a single DFB entry to reduce DFB sync
    // frequency between reader and writer. Note this increases effective DFB depth.
    // Don't do this for row-major layout because of all the careful handling of page sizes.
    if (input_tensor.layout() == ttnn::TILE_LAYOUT) {
        // Empirically determined heuristic, works well for all tensor sizes
        const uint32_t ideal_multiplier = (input_tensor.device()->arch() == tt::ARCH::BLACKHOLE) ? 4 : 3;
        // Find the largest multiplier in [1, ideal] that fits in available L1
        const uint32_t max_l1_space = ttnn::operations::data_movement::get_max_l1_space(input_tensor);
        const uint32_t multiplier = std::clamp(max_l1_space / (cb_depth * cb_page_size), 1u, ideal_multiplier);
        if (multiplier < ideal_multiplier) {
            log_warning(
                tt::LogOp,
                "DataflowBuffer depth reduced due to L1 pressure (only {} B available), performance may regress.",
                max_l1_space);
        }
        cb_page_size *= multiplier;
    }

    // --- Stripe geometry ---
    // input_pages_per_stripe = num input pages along [gather dim .. last dim] this
    // device contributes per stripe. For a last-dim RM gather this is the *page* count,
    // which handles sharded RM input (> 1 input page per row).
    auto tile_spec = input_tensor.layout() == Layout::TILE ? input_tensor.tensor_spec().tile() : tt::tt_metal::Tile();
    uint32_t input_pages_per_stripe = 1;
    for (int32_t i = operation_attributes.dim_from_end; i < 0; i++) {
        uint32_t extent;
        if (i == -1) {
            if (input_tensor.layout() == ttnn::TILE_LAYOUT) {
                extent = input_shape[i] / tile_spec.get_width();
            } else {
                // This is a page count, so divide by the unaligned page size, not aligned
                extent = (input_shape[i] * input_tensor.element_size()) / input_unaligned_page_size;
            }
        } else if (input_tensor.layout() == ttnn::TILE_LAYOUT && i == -2) {
            extent = input_shape[i] / tile_spec.get_height();
        } else {
            extent = input_shape[i];
        }
        input_pages_per_stripe *= extent;
    }

    // Stripe = this device's contiguous run of chunks per row = input_pages_per_stripe
    // * split_factor. Measured in chunks (not output pages) so multi-shard concat works:
    // a stripe's chunks are laid across output pages via the inner byte-offset counter
    // and may straddle pages.
    const uint32_t output_chunks_per_stripe = input_pages_per_stripe * split_factor;
    TT_FATAL(output_chunks_per_stripe > 0, "output_chunks_per_stripe must be > 0");

    ////////////////////////////////////////////////////////////////
    // DataflowBuffer and Kernel creation
    ////////////////////////////////////////////////////////////////

    // Input and relay DFB
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    Group<DataflowBufferSpec> dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = RELAY,
            .entry_size = cb_page_size,
            .num_entries = cb_depth,
            .data_format_metadata = df,
        },
    };

    // data_valid_granularity:
    // data_valid is signalled once per this many DFB entries so a downstream can start relaying before the whole
    // stripe arrives. Larger = fewer syncs, smaller = finer pipelining.
    // This is a minor perf knob, below heuristic was determined from extensive test sweeps.
    // Auto-selected to half the per-worker stripe: enough pipelining without the over-signalling that hurts
    // small-page tensors at scale. Kept as a fraction of the stripe so it self-scales with tensor size, links,
    // and workers.
    const uint32_t total_slices = num_links * workers_per_dir;
    const uint32_t outputs_per_cb_page = std::max(1u, cb_page_size / output_chunk_size);
    const uint32_t cb_pages_per_stripe = std::max(1u, (num_output_chunks / total_slices) / outputs_per_cb_page);
    const uint32_t data_valid_granularity = std::max(1u, cb_pages_per_stripe / 2u);

    const Group<GlobalSemaphoreBinding> global_semaphore_bindings = {
        GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = BARRIER_SEM,
            .accessor_name = "barrier_sem",
        },
        GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = DATA_VALID_SEM,
            .accessor_name = "data_valid_sem",
        },
    };

    // KERNEL CREATION
    // Reader
    Group<KernelSpec> kernels;
    kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/unicast_reader.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = RELAY,
                    .accessor_name = "relay",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT,
                    .accessor_name = "input",
                },
                TensorBinding{
                    .tensor_parameter_name = OUTPUT,
                    .accessor_name = "output",
                },
            },
        .global_semaphore_bindings = global_semaphore_bindings,
        .compile_time_args =
            {
                {"input_page_size", input_page_size},                    // input tensor page size
                {"output_chunk_size", output_chunk_size},                // NOC write size = min(input, output)
                {"output_chunks_per_page", output_chunks_per_page},      // chunks per output page (1 unless concat)
                {"output_chunks_per_stripe", output_chunks_per_stripe},  // stripe length in chunks
                {"num_devices", num_devices},                            // device count (stripe indexing)
                {"cb_page_size", cb_page_size},                          // dfb entry size
                {"do_init_barrier", do_init_barrier},  // wait for remote output allocation before relaying
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "initial_stripe",
                        "stripe_step",
                        "num_iters",
                        "total_chunks",
                        "slice_start",
                        "slice_count",
                        "final_start",
                        "final_count",
                        "input_page_id_start",
                        "input_page_id_end",
                    },
            },
        .hw_config = create_reader_datamovement_config(),
    });

    // Writer
    // When multiple workers share a fabric mux, the writer connects through it: the kernel switches onto its
    // USE_WORKER_MUX path.
    KernelSpec::CompileTimeArgs writer_compile_args = {
        {"output_chunk_size", output_chunk_size},                // NOC write size = min(input, output)
        {"output_chunks_per_page", output_chunks_per_page},      // chunks per output page (1 unless concat)
        {"output_chunks_per_stripe", output_chunks_per_stripe},  // stripe length in chunks
        {"num_devices", num_devices},                            // device count (stripe indexing)
        {"cb_page_size", cb_page_size},                          // dfb entry size
        {"packet_size", packet_size},                            // packet_size
        {"do_init_barrier", do_init_barrier},                    // send init handshake before relaying
        {"data_valid_granularity", data_valid_granularity},      // signal data_valid once per this many DFB entries
    };
    KernelSpec::CompilerOptions::Defines writer_defines;
    if (use_mux) {
        writer_defines.emplace("USE_WORKER_MUX", "1");
    }

    Group<WorkUnitSpec> work_units;
    for (const auto& [name, split] : writer_splits) {
        KernelSpec writer{
            .unique_id = KernelSpecName{name},
            .source = "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/unicast_writer.cpp",
            .compiler_options = {.defines = writer_defines},
            .dfb_bindings =
                {
                    DFBBinding{
                        .dfb_spec_name = RELAY,
                        .accessor_name = "relay",
                        .endpoint_type = DFBEndpointType::CONSUMER,
                    },
                },
            .tensor_bindings =
                {
                    TensorBinding{
                        .tensor_parameter_name = OUTPUT,
                        .accessor_name = "output",
                    },
                },
            .global_semaphore_bindings = global_semaphore_bindings,
            .compile_time_args = writer_compile_args,
            .runtime_arg_schema =
                {
                    .runtime_arg_names =
                        {
                            "initial_stripe",
                            "stripe_step",
                            "num_iters",
                            "slice_start",
                            "slice_count",
                            "final_start",
                            "final_count",
                            "do_local_write",
                            "barrier_sem_noc_x",
                            "barrier_sem_noc_y",
                            "data_valid_sem_noc_x",
                            "data_valid_sem_noc_y",
                            "num_granular_sends",
                            "neighbor_chip_id",
                            "neighbor_mesh_id",
                        },
                },
            .hw_config = create_writer_datamovement_config(),
        };
        if (split.fabric_mux_binding.has_value()) {
            writer.advanced_options.fabric_mux_bindings.push_back(*split.fabric_mux_binding);
        }
        if (split.fabric_connection_binding.has_value()) {
            writer.advanced_options.fabric_connection_bindings.push_back(*split.fabric_connection_binding);
        }
        kernels.push_back(std::move(writer));
        work_units.push_back(WorkUnitSpec{
            .name = name,
            .kernels = {READER, KernelSpecName{name}},
            .target_nodes = CoreRangeSet(split.nodes),
        });
    }

    ProgramSpec spec{
        .name = "all_gather_unicast",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = BARRIER_SEM},
                GlobalSemaphoreParameter{.unique_id = DATA_VALID_SEM},
            },
        .work_units = std::move(work_units),
    };
    spec.advanced_options.fabric_muxes = std::move(fabric_muxes);
    spec.advanced_options.fabric_connections = std::move(fabric_connections);

    ////////////////////////////////////////////////////////////////
    // Runtime args
    //
    // The page split is per (link, worker) -- num_links * workers_per_dir slices -- and direction-independent,
    // so a (link, worker)'s forward and backward directions relay the same slice. Core assignment is
    // deterministic, so worker w has the same coords on every device: data_valid signals target the mirror
    // worker w on the neighbor.
    ////////////////////////////////////////////////////////////////

    KernelRunArgs reader_run_args{.kernel = READER};
    std::map<std::string, KernelRunArgs> writer_run_args;
    for (const auto& [name, split] : writer_splits) {
        writer_run_args.emplace(name, KernelRunArgs{.kernel = KernelSpecName{name}});
    }

    for (uint32_t link = 0; link < num_links; ++link) {
        for (uint32_t w = 0; w < workers_per_dir; ++w) {
            const uint32_t slice_idx = (link * workers_per_dir) + w;
            const uint32_t input_pages_per_slice = num_input_pages / total_slices;
            const uint32_t remainder = num_input_pages % total_slices;
            const uint32_t input_tile_id_start = (slice_idx * input_pages_per_slice) + std::min(slice_idx, remainder);
            const uint32_t input_tile_id_end =
                ((slice_idx + 1) * input_pages_per_slice) + std::min(slice_idx + 1, remainder);
            // Map this slice of input pages to its slice of output chunks. num_output_chunks is
            // num_input_pages * split_factor, so the map is just a scale by split_factor (1 in
            // matched/concat).
            const uint32_t local_output_start = input_tile_id_start * split_factor;
            const uint32_t local_output_end = input_tile_id_end * split_factor;
            const uint32_t num_worker_output_chunks = local_output_end - local_output_start;
            const uint32_t half = num_worker_output_chunks / 2;

            // Both directions (dir: 0 = forward, 1 = backward). mirror_core is this core's coords, reused as the
            // data_valid_sem target on the neighbor's mirror core; partner_core is the opposite-direction worker
            // (same index w), the barrier_sem target.
            for (uint32_t dir = 0; dir < num_directions; ++dir) {
                const bool is_forward = (dir == 0);
                const CoreCoord core = worker_core(link, dir, w);
                const CoreCoord partner = worker_core(link, 1 - dir, w);
                const CoreCoord mirror_core = mesh_device->worker_core_from_logical_core(core);
                const CoreCoord partner_core = mesh_device->worker_core_from_logical_core(partner);
                const auto neighbor = dir_neighbor(dir);

                const uint32_t stripe_step = is_forward ? num_devices - 1 : 1;
                const uint32_t num_iters = is_forward ? fwd_iters : bwd_iters;
                const uint32_t num_recv =
                    is_ring ? num_devices / 2 : (is_forward ? device_idx : num_devices - 1 - device_idx);
                const bool do_local_write = is_forward ? (fwd_iters > 0) : (fwd_iters == 0);

                // data_valid sem is granularly incremented when downstream needs to relay the stripe.
                // data_valid sem is incremented just once when downstream is a sink (doesn't need to relay).
                uint32_t num_granular = 0;
                if (num_iters > 0) {
                    const uint32_t downstream_iters =
                        is_ring ? num_devices / 2
                                : relay_iters(is_forward ? device_idx + 1 : device_idx - 1, is_forward);
                    num_granular = downstream_iters > 0 ? downstream_iters - 1 : 0;
                }

                uint32_t final_start = local_output_start;
                uint32_t final_count = num_worker_output_chunks;
                if (ring_even_split) {
                    final_start = is_forward ? local_output_start : (local_output_start + half);
                    final_count = is_forward ? half : (num_worker_output_chunks - half);
                }

                // Chunks the upstream delivers into our output (relayed full stripes + sink). The even-ring
                // antipode arrives as a half, so it contributes final_count instead of a full stripe.
                const uint32_t total_chunks = num_recv * num_worker_output_chunks -
                                              (ring_even_split ? (num_worker_output_chunks - final_count) : 0);

                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {
                        {"initial_stripe", device_idx},                // this device's index (initial stripe)
                        {"stripe_step", stripe_step},                  // stripe index step per iteration
                        {"num_iters", num_iters},                      // iterations this direction runs
                        {"total_chunks", total_chunks},                // chunks upstream delivers (completion wait)
                        {"slice_start", local_output_start},           // this worker's slice start (chunks)
                        {"slice_count", num_worker_output_chunks},     // this worker's slice length (chunks)
                        {"final_start", final_start},                  // last-iteration slice start (even-ring split)
                        {"final_count", final_count},                  // last-iteration slice length (even-ring split)
                        {"input_page_id_start", input_tile_id_start},  // local data: input page start
                        {"input_page_id_end", input_tile_id_end},      // local data: input page end
                    });

                // route for Fabric_2D
                const auto route_node =
                    neighbor.has_value() ? mesh_device->get_fabric_node_id(*neighbor) : sender_fabric_node_id;
                TT_FATAL(num_iters == 0 || neighbor.has_value(), "an active direction must have a neighbor");
                AddRuntimeArgsForNode(
                    writer_run_args.at(writer_name(link, dir)).runtime_arg_values,
                    core,
                    {
                        {"initial_stripe", device_idx},             // this device's index (initial stripe)
                        {"stripe_step", stripe_step},               // stripe index step per iteration
                        {"num_iters", num_iters},                   // iterations this direction runs
                        {"slice_start", local_output_start},        // this worker's slice start (chunks)
                        {"slice_count", num_worker_output_chunks},  // this worker's slice length (chunks)
                        {"final_start", final_start},               // last-iteration slice start (even-ring split)
                        {"final_count", final_count},               // last-iteration slice length (even-ring split)
                        {"do_local_write", do_local_write},         // write local data into local output on iter 0
                        {"barrier_sem_noc_x", partner_core.x},      // barrier_sem target (neighbor partner core x)
                        {"barrier_sem_noc_y", partner_core.y},      // barrier_sem target (neighbor partner core y)
                        {"data_valid_sem_noc_x", mirror_core.x},    // data_valid_sem target (neighbor mirror core x)
                        {"data_valid_sem_noc_y", mirror_core.y},    // data_valid_sem target (neighbor mirror core y)
                        {"num_granular_sends", num_granular},       // leading sends the downstream relays
                        {"neighbor_chip_id", route_node.chip_id},   // neighbor chip id (packet header 2D route)
                        {"neighbor_mesh_id", *route_node.mesh_id},  // neighbor mesh id (packet header 2D route)
                    });
            }
        }
    }

    ProgramRunArgs run_params;
    run_params.kernel_run_args.push_back(std::move(reader_run_args));
    for (auto& [name, run_args] : writer_run_args) {
        run_params.kernel_run_args.push_back(std::move(run_args));
    }
    run_params.tensor_args.emplace(INPUT, input_mesh_tensor);
    run_params.tensor_args.emplace(OUTPUT, output_mesh_tensor);
    run_params.global_semaphore_args.emplace(BARRIER_SEM, std::cref(barrier_sem));
    run_params.global_semaphore_args.emplace(DATA_VALID_SEM, std::cref(data_valid_sem));

    return MeshWorkloadArtifacts::PerCoordProgram{
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_params),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts AllGatherUnicastFactory::create_mesh_workload_artifacts(
    const AllGatherParams& operation_attributes,
    const AllGatherInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice_id);
    if (operation_attributes.sub_core_grid.has_value()) {
        available_cores = available_cores.intersection(operation_attributes.sub_core_grid.value());
    }
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // Kernel needs to wait to receive all remote data before exiting, and in some cases needs to wait
    // for all remote devices to be ready before beginning operation.
    // Since Fabric doesn't provide such capability within kernels, we need to manually sync using global semaphores.
    // Allocate the semaphore in L1_SMALL to avoid fragmenting the larger L1 memory pool.
    // Two semaphores:
    // - barrier_sem: one-shot init handshake ("I'm alive") to the neighbor.
    // - data_valid_sem: chunks upstream has relayed into our output (relay gate + completion).
    const auto sem_buffer_type = ttnn::ccl::prefer_l1_small_buffer_type(*mesh_device);
    ttnn::ccl::warn_if_semaphores_fall_back_to_l1(sem_buffer_type);
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    const auto& barrier_sem = artifacts.global_semaphores[0];
    const auto& data_valid_sem = artifacts.global_semaphores[1];
    log_debug(tt::LogOp, "Semaphores allocated and waiting for all devices to be ready");
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);
    log_debug(tt::LogOp, "All devices are ready, starting program execution");

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_unicast_program_at(
            operation_attributes,
            coord,
            tensor_args,
            output_tensor,
            barrier_sem,
            data_valid_sem,
            available_cores.num_cores()));
    }

    return artifacts;
}

}  // namespace ttnn::operations::ccl
