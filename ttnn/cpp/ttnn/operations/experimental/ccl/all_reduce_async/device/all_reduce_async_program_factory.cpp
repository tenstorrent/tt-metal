// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_reduce_async_program_factory.hpp"
#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"

#include <algorithm>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/operations/experimental/ccl/llama_common.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/math.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "ttnn/operations/ccl/common/host/ccl_command_stream_builders.hpp"

#include "ttnn/operations/ccl/common/uops/command_lowering.hpp"

#include "ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "ttnn/operations/ccl/common/host/command_backend_runtime_args_overrider.hpp"
#include <sstream>
#include <type_traits>
#include <ranges>
#include <optional>

using namespace tt::constants;

namespace ttnn {

CoreRangeSet cores_to_corerangeset(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> core_ranges;
    core_ranges.reserve(cores.size());
    for (const auto& core : cores) {
        core_ranges.push_back(CoreRange(core));
    }
    return CoreRangeSet(core_ranges);
}

std::tuple<CoreRangeSet, std::vector<CoreCoord>> ar_choose_worker_cores(
    size_t num_links, size_t num_workers_per_link, const CoreRangeSet& available_cores) {
    std::tuple<CoreRangeSet, std::vector<CoreCoord>> result;
    CoreRangeSet sender_worker_core_range;
    const size_t num_workers_preferred = num_workers_per_link * num_links;
    if (available_cores.num_cores() < num_workers_preferred) {
        log_warning(
            tt::LogOp,
            "AllGather is being launched on a subdevice with fewer worker cores available than ideal. Ideally {} "
            "cores ({} per link and {} links) are made available but only {} are available. This may lead to "
            "performance loss.",
            num_workers_preferred,
            num_workers_per_link,
            num_links,
            available_cores.num_cores());
    }
    for (const auto& cr : available_cores.ranges()) {
        auto start = cr.start_coord;
        auto end = cr.end_coord;
        for (size_t y = start.y; y <= end.y; y++) {
            for (size_t x = start.x; x <= end.x; x++) {
                sender_worker_core_range =
                    sender_worker_core_range.merge(CoreRangeSet(CoreRange(CoreCoord(x, y), CoreCoord(x, y))));
                if (sender_worker_core_range.num_cores() == num_workers_preferred) {
                    break;
                }
            }
            if (sender_worker_core_range.num_cores() == num_workers_preferred) {
                break;
            }
        }
        if (sender_worker_core_range.num_cores() == num_workers_preferred) {
            break;
        }
    }
    return {sender_worker_core_range, corerange_to_cores(sender_worker_core_range, std::nullopt, true)};
}

}  // namespace ttnn

namespace ttnn::experimental::prim {

namespace {
// The experimental ccl library may be a unity build, so this file's names live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::ComputeHardwareConfig;
using tt::tt_metal::ConsumerOf;
using tt::tt_metal::DataflowBufferSpec;
using tt::tt_metal::DataMovementHardwareConfig;
using tt::tt_metal::DFBSpecName;
using tt::tt_metal::GlobalSemaphoreBinding;
using tt::tt_metal::GlobalSemaphoreParameter;
using tt::tt_metal::GlobalSemaphoreParamName;
using tt::tt_metal::KernelRunArgs;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProducerOf;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::TensorBinding;
using tt::tt_metal::TensorParameter;
using tt::tt_metal::TensorParamName;
using tt::tt_metal::WorkUnitSpec;
using FabricConnectionsSpecName = tt::tt_metal::experimental::FabricConnectionsSpecName;

const KernelSpecName RECEIVER{"receiver"};
const KernelSpecName REDUCTION{"reduction"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
// One-shot senders hold one direction each: one writer per direction.
const KernelSpecName WRITER_FORWARD{"writer_forward"};
const KernelSpecName WRITER_BACKWARD{"writer_backward"};
const DFBSpecName REDUCTION_DFB{"reduction"};  // the persistent buffer's slots, the reduction's operands
const DFBSpecName OUT_DFB{"out"};              // the output shard
const DFBSpecName RESIDUAL_DFB{"residual"};    // the residual shard (fused residual)
const DFBSpecName SRC0_DFB{"src0"};            // default path: input tiles staged for the fabric
const DFBSpecName RS_DFB{"rs"};                // one-shot: reduce-scatter chunks staged for the fabric
const DFBSpecName AG_DFB{"ag"};                // one-shot: reduced chunks staged for the fabric
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const TensorParamName BUFFER{"buffer"};
const TensorParamName RESIDUAL{"residual"};
const GlobalSemaphoreParamName SEMAPHORE{"semaphore"};
const FabricConnectionsSpecName FORWARD{"forward"};
const FabricConnectionsSpecName BACKWARD{"backward"};

constexpr uint32_t kOneShotRsBatchChunks = 4;  // sender reader: chunks per read barrier
constexpr uint32_t kOneShotRoleNone = 0;       // receiver roles
constexpr uint32_t kOneShotRoleGather = 1;
constexpr uint32_t kOneShotRoleOwner = 2;

uint32_t pack_noc_xy(const CoreCoord& virtual_core) {
    return (static_cast<uint32_t>(virtual_core.x) << 16) | static_cast<uint32_t>(virtual_core.y);
}

// The shard id of each core in the order the tensor's accessor numbers its shards. The accessor follows
// BufferDistributionSpec::cores(), which depends on the shard orientation and not core coordinates. The id of a
// core is its index in that list.
std::vector<uint32_t> shard_ids_of_cores(const Tensor& tensor, const std::vector<CoreCoord>& cores) {
    const auto& distribution_spec = tensor.buffer()->buffer_distribution_spec();
    TT_FATAL(distribution_spec.has_value(), "The tensor must have a buffer distribution spec");
    const auto& shard_cores = distribution_spec->cores();
    std::vector<uint32_t> shard_ids;
    shard_ids.reserve(cores.size());
    for (const auto& core : cores) {
        const auto shard_core_it = std::find(shard_cores.begin(), shard_cores.end(), core);
        const auto shard_id = static_cast<size_t>(std::distance(shard_cores.begin(), shard_core_it));
        TT_FATAL(
            shard_core_it != shard_cores.end() && shard_id < distribution_spec->num_shards(),
            "Core {} holds no shard of the tensor",
            core);
        shard_ids.push_back(static_cast<uint32_t>(shard_id));
    }
    return shard_ids;
}

// The fabric target of the route to `peer`, resolved as legacy append_fabric_connection_rt_args did: on a 2D fabric
// the peer itself, on a 1D fabric the direction of the immediate neighbour.
tt::tt_metal::experimental::FabricTargets fabric_target(
    const ttnn::MeshDevice& mesh_device, tt::tt_fabric::FabricNodeId self, tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets{peer};
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return tt::tt_metal::experimental::Fabric1DTargets{direction};
        }
    }
    TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
}

// Positional per-core runtime args (varargs) of a kernel: every core gets the longest list, shorter ones padded.
void set_runtime_varargs(
    KernelSpec& kernel,
    KernelRunArgs& run_args,
    const std::vector<std::pair<CoreCoord, std::vector<uint32_t>>>& lists) {
    size_t num_varargs = 1;
    for (const auto& [core, list] : lists) {
        num_varargs = std::max(num_varargs, list.size());
    }
    kernel.advanced_options.num_runtime_varargs = static_cast<uint32_t>(num_varargs);
    for (auto [core, list] : lists) {
        list.resize(num_varargs, 0u);
        run_args.advanced_options.runtime_varargs.emplace(core, std::move(list));
    }
}

DataMovementHardwareConfig dm_config(
    tt::tt_metal::DataMovementProcessor processor, tt::tt_metal::NOC noc, tt::tt_metal::NOC_MODE noc_mode) {
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc, .noc_mode = noc_mode},
    };
}

GlobalSemaphoreBinding semaphore_binding() {
    return GlobalSemaphoreBinding{.global_semaphore_parameter_name = SEMAPHORE, .accessor_name = "semaphore"};
}

// The reduction kernel's hardware config, as the legacy ComputeConfigDescriptor set it; its FP32 operands keep the
// legacy default unpack mode.
ComputeHardwareConfig reduction_hw_config(
    bool fp32_dest_acc, tt::DataFormat operand_df, bool fuse_residual, tt::DataFormat res_df) {
    // fp32 dest accumulation -> ring sum independent of ETH arrival order.
    ComputeHardwareConfig hw{
        .fpu_math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .sfpu_precision_mode = tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc,
        .double_buffer_dest = !fp32_dest_acc};
    if (fp32_dest_acc) {
        if (operand_df == tt::DataFormat::Float32) {
            hw.unpack_modes[REDUCTION_DFB] = tt::tt_metal::UnpackMode::UnpackToSrc;
        }
        if (fuse_residual && res_df == tt::DataFormat::Float32) {
            hw.unpack_modes[RESIDUAL_DFB] = tt::tt_metal::UnpackMode::UnpackToSrc;
        }
    }
    return hw;
}

// One-shot all-reduce: reduce-scatter by direct unicast into the slice owners' reduction buffers, owner-only
// reduction with the default kernel, then a line-multicast all-gather of the reduced slices into every peer's
// output shards. Output core c belongs to slice c / (cores / ring_size); device d owns slice d. Each output core's
// shard (one 32-row tile row of chunk_tiles tiles) is one "chunk" and travels on link (rank in slice + owner) %
// num_links, so a slice's chunks alternate links and every directed link carries about the same packet count.
//
// Per sender (one per link and direction): the reader stages the input tiles of every remote-owned chunk of its link
// and direction (farthest destination first) in the RS DFB; the writer unicasts each chunk to its owner's buffer slot
// my_chip with one fused write + semaphore increment (the default path's slot layout, so the owner's reduction sees
// exactly the default path's operands in the same order). Owner cores copy their own chunk into slot my_chip, wait for
// ring_size - 1 increments, reduce (same compute kernel and slot order as the default: bit-identical), then increment
// the ag_ready semaphore of each of their link's senders. Each sender's reader then copies the link's reduced chunks
// into the AG DFB and its writer multicasts each one in its direction (the default path's static-alternate
// line-multicast ranges) into the same core's output shard on every peer with a fused semaphore increment. Non-owner
// output cores wait for that one increment. RS increments land only on owner cores and AG increments only on
// non-owner cores, so the caller's single global semaphore serves both; every receiving core resets it to 0 as in the
// default path.
//
// The persistent buffer cannot be overwritten early: a peer's next all-reduce starts only after it received every
// owner's reduced slice of this one, i.e. after every owner finished reading its buffer slots.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_one_shot_program_at(
    const AllReduceAsyncParams& operation_attributes,
    const AllReduceAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinate& coord) {
    using tt::tt_metal::corerange_to_cores;
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& buffer_tensor = tensor_args.buffer_tensor;
    auto* mesh_device = input_tensor.device();
    const uint32_t ring_size = operation_attributes.ring_size;
    const uint32_t num_links = operation_attributes.num_links;
    const auto topology = operation_attributes.topology;
    const auto& sub_device_id = operation_attributes.sub_device_id;

    const uint32_t device_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, coord, operation_attributes.cluster_axis);
    const std::optional<MeshCoordinate> forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, 1, topology, operation_attributes.cluster_axis);
    const std::optional<MeshCoordinate> backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, -1, topology, operation_attributes.cluster_axis);
    auto [num_targets_forward, num_targets_backward] =
        ttnn::ccl::get_forward_backward_line_mcast_distance(ring_size, device_index, topology, true);
    if (!forward_coord.has_value()) {
        num_targets_forward = 0;
    }
    if (!backward_coord.has_value()) {
        num_targets_backward = 0;
    }
    TT_FATAL(
        num_targets_forward + num_targets_backward == ring_size - 1,
        "all_reduce_async one_shot: device {} reaches {} + {} peers, expected {}",
        device_index,
        num_targets_forward,
        num_targets_backward,
        ring_size - 1);

    // Pages, chunks, slices.
    const tt::DataFormat in_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(operation_attributes.dtype);
    const uint32_t in_page_size = input_tensor.tensor_spec().tile().get_tile_size(in_df);
    const uint32_t out_page_size = output_tensor.tensor_spec().tile().get_tile_size(out_df);
    const auto& in_shard_spec = input_tensor.memory_config().shard_spec().value();
    const auto& out_shard_spec = output_tensor.memory_config().shard_spec().value();
    const uint32_t in_shard_tiles = in_shard_spec.shape[1] / TILE_WIDTH;
    const uint32_t chunk_tiles = out_shard_spec.shape[1] / TILE_WIDTH;
    const auto in_cores = corerange_to_cores(in_shard_spec.grid, std::nullopt, true);
    const auto out_cores = corerange_to_cores(out_shard_spec.grid, std::nullopt, true);
    const uint32_t num_out_cores = out_cores.size();
    TT_FATAL(
        num_out_cores % ring_size == 0 && in_shard_tiles > 0 && chunk_tiles > 0 &&
            in_cores.size() * in_shard_tiles >= num_out_cores * chunk_tiles,
        "all_reduce_async one_shot: {} output cores x {} tiles cannot be split into {} slices / read from {} input "
        "cores x {} tiles",
        num_out_cores,
        chunk_tiles,
        ring_size,
        in_cores.size(),
        in_shard_tiles);
    const auto buffer_shard_id_of_out_core = shard_ids_of_cores(buffer_tensor, out_cores);
    const uint32_t cores_per_slice = num_out_cores / ring_size;
    auto owner_of = [&](uint32_t c) { return c / cores_per_slice; };
    auto link_of = [&](uint32_t c) { return ((c % cores_per_slice) + owner_of(c)) % num_links; };

    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    const uint32_t in_pages_per_packet = packet_size_bytes / in_page_size;
    const uint32_t out_pages_per_packet = packet_size_bytes / out_page_size;
    TT_FATAL(
        in_pages_per_packet > 0 && out_pages_per_packet > 0,
        "all_reduce_async one_shot: fabric packet of {} B is smaller than a tile ({} / {} B)",
        packet_size_bytes,
        in_page_size,
        out_page_size);

    // Sender workers: the default path's placement (one per link, outside the output cores' bounding boxes).
    auto sub_device_cores = mesh_device->worker_cores(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id.value_or(mesh_device->get_sub_device_ids().at(0)));
    const CoreRangeSet output_tensor_cores = out_shard_spec.grid;
    std::vector<CoreRange> output_bboxes;
    for (const auto& cr : sub_device_cores.ranges()) {
        const auto intersection = output_tensor_cores.intersection(cr);
        if (!intersection.empty()) {
            output_bboxes.push_back(intersection.bounding_box());
        }
    }
    const CoreRangeSet output_cores_all(output_bboxes);
    const auto available_cores = sub_device_cores.subtract(output_cores_all);
    // One sender per (link, direction): each sender serializes only its own direction's packets and holds only that
    // direction's fabric connection (one worker connection per router, as on the default path). Sender of (link, d) is
    // sender_worker_cores[link * num_dirs + d] over the directions this device reaches (both on a ring).
    std::vector<uint32_t> dirs;  // 0 = forward, 1 = backward
    if (num_targets_forward > 0) {
        dirs.push_back(0);
    }
    if (num_targets_backward > 0) {
        dirs.push_back(1);
    }
    const uint32_t num_dirs = dirs.size();
    auto [sender_worker_core_range, sender_worker_cores] =
        operation_attributes.use_optimal_ccl_for_llama
            ? llama_specific::get_custom_worker_core_placement(num_links * num_dirs)
            : ar_choose_worker_cores(num_links, /*num_workers_per_link=*/num_dirs, available_cores);
    TT_FATAL(
        sender_worker_cores.size() >= num_links * num_dirs,
        "all_reduce_async one_shot: found {} sender cores for {} links x {} directions",
        sender_worker_cores.size(),
        num_links,
        num_dirs);
    const auto output_cores_unused = output_cores_all.subtract(output_tensor_cores);
    const auto all_cores = output_cores_all.merge(sender_worker_core_range);

    // Input tiles of output core c as (input shard, first tile in that shard, tile count) runs. The input shard ic
    // sits on the ic-th core of the input grid (the shard specs are ROW_MAJOR) and the kernel reads it by shard id.
    auto input_segments = [&](uint32_t c) {
        std::vector<uint32_t> segs;  // num_segs, then (shard id, offset, count) per run
        segs.push_back(0);
        uint32_t t = c * chunk_tiles;
        const uint32_t end = t + chunk_tiles;
        while (t < end) {
            const uint32_t ic = t / in_shard_tiles;
            const uint32_t off = t % in_shard_tiles;
            const uint32_t n = std::min(in_shard_tiles - off, end - t);
            segs.push_back(ic);
            segs.push_back(off);
            segs.push_back(n);
            segs[0]++;
            t += n;
        }
        return segs;
    };
    // Route from this device to slice owner s: (0 = forward / 1 = backward, hops). The static-alternate ranges are
    // the default path's multicast ranges, so a ring's opposite device is reached the same way both phases.
    auto route_to = [&](uint32_t s) -> std::pair<uint32_t, uint32_t> {
        const uint32_t fwd_hops = (s + ring_size - device_index) % ring_size;
        if (fwd_hops <= num_targets_forward) {
            return {0u, fwd_hops};
        }
        const uint32_t bwd_hops = ring_size - fwd_hops;
        TT_FATAL(
            bwd_hops <= num_targets_backward, "all_reduce_async one_shot: device {} cannot reach {}", device_index, s);
        return {1u, bwd_hops};
    };

    // Per-link chunk lists.
    std::vector<std::vector<uint32_t>> rs_chunks(num_links);  // remote-owned output cores, in send order
    std::vector<std::vector<uint32_t>> ag_chunks(num_links);  // this device's owned output cores
    for (uint32_t link = 0; link < num_links; link++) {
        std::vector<uint32_t> per_dir[2];
        for (uint32_t c = 0; c < num_out_cores; c++) {
            if (link_of(c) != link) {
                continue;
            }
            if (owner_of(c) == device_index) {
                ag_chunks[link].push_back(c);
            } else {
                per_dir[route_to(owner_of(c)).first].push_back(c);
            }
        }
        // Farthest owner first in each direction, then alternate directions chunk by chunk.
        for (auto& v : per_dir) {
            std::stable_sort(v.begin(), v.end(), [&](uint32_t a, uint32_t b) {
                return route_to(owner_of(a)).second > route_to(owner_of(b)).second;
            });
        }
        for (size_t i = 0; i < std::max(per_dir[0].size(), per_dir[1].size()); i++) {
            for (const auto& v : per_dir) {
                if (i < v.size()) {
                    rs_chunks[link].push_back(v[i]);
                }
            }
        }
    }
    size_t max_ag_chunks = 1;
    for (uint32_t link = 0; link < num_links; link++) {
        max_ag_chunks = std::max(max_ag_chunks, ag_chunks[link].size());
    }

    ProgramSpec spec{.name = "all_reduce_async_one_shot"};
    ProgramRunArgs run_args;
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
        TensorParameter{.unique_id = BUFFER, .spec = buffer_tensor.tensor_spec()},
    };
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
        {BUFFER, buffer_tensor.mesh_tensor()},
    };
    spec.global_semaphore_parameters = {GlobalSemaphoreParameter{.unique_id = SEMAPHORE}};
    run_args.global_semaphore_args = {{SEMAPHORE, std::cref(operation_attributes.semaphore)}};

    // DFBs. RS staging: double-buffered batches of chunks (a batch never straddles the ring's end; only the last batch
    // can be partial). AG staging: every reduced chunk of a link at once.
    const uint32_t rs_dfb_entries = 2 * kOneShotRsBatchChunks * chunk_tiles;
    // Reduction DFB over the persistent buffer: the owners' operands. It exists on the output cores and their bounding
    // boxes, not senders. The senders write into the owners' slots through an accessor on the buffer tensor.
    const uint32_t reduction_page_size = output_tensor.tensor_spec().tile().get_tile_size(in_df);
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = RS_DFB,
            .entry_size = in_page_size,
            .num_entries = rs_dfb_entries,
            .data_format_metadata = in_df},
        DataflowBufferSpec{
            .unique_id = AG_DFB,
            .entry_size = out_page_size,
            .num_entries = static_cast<uint32_t>(max_ag_chunks) * chunk_tiles,
            .data_format_metadata = out_df},
        DataflowBufferSpec{
            .unique_id = REDUCTION_DFB,
            .entry_size = reduction_page_size,
            .num_entries = chunk_tiles * ring_size,
            .data_format_metadata = in_df,
            .borrowed_from = BUFFER},
        DataflowBufferSpec{
            .unique_id = OUT_DFB,
            .entry_size = out_page_size,
            .num_entries = chunk_tiles,
            .data_format_metadata = out_df,
            .borrowed_from = OUTPUT},
    };
    const bool fuse_residual = tensor_args.residual_tensor.has_value();
    tt::DataFormat res_df = in_df;
    if (fuse_residual) {
        const auto& residual_tensor = tensor_args.residual_tensor.value();
        res_df = tt::tt_metal::datatype_to_dataformat_converter(residual_tensor.dtype());
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = RESIDUAL, .spec = residual_tensor.tensor_spec()});
        run_args.tensor_args.emplace(RESIDUAL, residual_tensor.mesh_tensor());
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RESIDUAL_DFB,
            .entry_size = residual_tensor.tensor_spec().tile().get_tile_size(res_df),
            .num_entries = chunk_tiles,
            .data_format_metadata = res_df,
            .borrowed_from = RESIDUAL});
    }

    // Owners -> their link sender: "my reduced chunk is in my output shard".
    spec.semaphores = {tt::tt_metal::SemaphoreSpec{
        .unique_id = tt::tt_metal::SemaphoreSpecName{"ag_ready"}, .target_nodes = all_cores}};

    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/ccl/all_reduce_async/device/kernels/";
    std::vector<KernelSpec::DFBBinding> receiver_dfbs = {
        ProducerOf(REDUCTION_DFB, "reduction"), ConsumerOf(OUT_DFB, "out")};
    std::vector<KernelSpec::DFBBinding> reduction_dfbs = {
        ConsumerOf(REDUCTION_DFB, "reduction"), ProducerOf(OUT_DFB, "out")};
    if (fuse_residual) {
        receiver_dfbs.push_back(ProducerOf(RESIDUAL_DFB, "residual"));
        reduction_dfbs.push_back(ConsumerOf(RESIDUAL_DFB, "residual"));
    }
    KernelSpec receiver{
        .unique_id = RECEIVER,
        .source = kernel_dir + "dataflow/one_shot_receiver.cpp",
        .dfb_bindings = std::move(receiver_dfbs),
        .semaphore_bindings = {tt::tt_metal::SemaphoreBinding{
            .semaphore_spec_name = tt::tt_metal::SemaphoreSpecName{"ag_ready"}, .accessor_name = "ag_ready"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .global_semaphore_bindings = {semaphore_binding()},
        .compile_time_args =
            {{"fuse_residual", static_cast<uint32_t>(fuse_residual)},
             {"num_residual_tiles", fuse_residual ? chunk_tiles : 0u},
             {"chunk_tiles", chunk_tiles},
             {"in_page_size", in_page_size},
             {"ring_size", ring_size},
             {"num_senders", num_dirs}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"role", "wait_value"},
             .common_runtime_arg_names = {"my_chip"},
             .runtime_array_args = {{.name = "sender_xy", .size = num_dirs}}},
        .hw_config = dm_config(
            tt::tt_metal::DataMovementProcessor::RISCV_1,
            tt::tt_metal::NOC::NOC_1,
            tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC),
    };
    KernelSpec reduction{
        .unique_id = REDUCTION,
        .source = kernel_dir + "compute/reduction.cpp",
        .dfb_bindings = std::move(reduction_dfbs),
        .compile_time_args =
            {{"fuse_residual", static_cast<uint32_t>(fuse_residual)},
             {"mixed_res_df", static_cast<uint32_t>(fuse_residual && res_df != in_df)}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"has_work"}, .common_runtime_arg_names = {"num_blocks", "block_num_tiles"}},
        .hw_config = reduction_hw_config(operation_attributes.fp32_dest_acc, in_df, fuse_residual, res_df),
    };
    KernelSpec reader{
        .unique_id = READER,
        .source = kernel_dir + "dataflow/one_shot_reader.cpp",
        .dfb_bindings = {ProducerOf(RS_DFB, "rs"), ProducerOf(AG_DFB, "ag")},
        .semaphore_bindings = {tt::tt_metal::SemaphoreBinding{
            .semaphore_spec_name = tt::tt_metal::SemaphoreSpecName{"ag_ready"}, .accessor_name = "ag_ready"}},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
             TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {{"in_page_size", in_page_size},
             {"out_page_size", out_page_size},
             {"chunk_tiles", chunk_tiles},
             {"batch_chunks", kOneShotRsBatchChunks}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_rs_chunks", "num_ag_chunks"}},
        .hw_config = dm_config(
            tt::tt_metal::DataMovementProcessor::RISCV_1,
            tt::tt_metal::NOC::NOC_1,
            tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC),
    };
    const auto make_writer = [&](const KernelSpecName& name, const FabricConnectionsSpecName& route) {
        KernelSpec writer{
            .unique_id = name,
            .source = kernel_dir + "dataflow/one_shot_writer.cpp",
            .dfb_bindings = {ConsumerOf(RS_DFB, "rs"), ConsumerOf(AG_DFB, "ag")},
            .tensor_bindings =
                {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
                 TensorBinding{.tensor_parameter_name = BUFFER, .accessor_name = "buffer"}},
            .global_semaphore_bindings = {semaphore_binding()},
            .compile_time_args =
                {{"my_chip_id", device_index},
                 {"in_page_size", in_page_size},
                 {"out_page_size", out_page_size},
                 {"chunk_tiles", chunk_tiles},
                 {"in_pages_per_packet", in_pages_per_packet},
                 {"out_pages_per_packet", out_pages_per_packet}},
            .runtime_arg_schema = {.runtime_arg_names = {"num_rs_chunks", "num_ag_chunks", "fwd_range", "bwd_range"}},
            .hw_config = dm_config(
                tt::tt_metal::DataMovementProcessor::RISCV_0,
                tt::tt_metal::NOC::NOC_0,
                tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC),
        };
        writer.advanced_options.fabric_connection_bindings.push_back(
            tt::tt_metal::experimental::FabricConnectionBinding{
                .fabric_connections_spec_name = route, .accessor_name = route.get()});
        return writer;
    };

    // Receiver / compute runtime args per output core.
    KernelRunArgs receiver_run_args{.kernel = RECEIVER};
    KernelRunArgs reduction_run_args{.kernel = REDUCTION};
    receiver_run_args.common_runtime_arg_values = {{"my_chip", device_index}};
    reduction_run_args.common_runtime_arg_values = {{"num_blocks", ring_size}, {"block_num_tiles", chunk_tiles}};
    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> receiver_segments;
    const std::vector<uint32_t> no_senders(num_dirs, 0u);
    for (uint32_t c = 0; c < num_out_cores; c++) {
        const CoreCoord& core = out_cores[c];
        if (owner_of(c) == device_index) {
            std::vector<uint32_t> sender_xy;
            sender_xy.reserve(num_dirs);
            for (uint32_t d = 0; d < num_dirs; d++) {
                sender_xy.push_back(pack_noc_xy(
                    mesh_device->worker_core_from_logical_core(sender_worker_cores.at(link_of(c) * num_dirs + d))));
            }
            // Remote reduce-scatter increments.
            tt::tt_metal::AddRuntimeArgsForNode(
                receiver_run_args.runtime_arg_values,
                core,
                {{"role", kOneShotRoleOwner}, {"wait_value", ring_size - 1}});
            receiver_run_args.runtime_array_arg_values["sender_xy"].emplace(core, sender_xy);
            receiver_segments.emplace_back(core, input_segments(c));
            tt::tt_metal::AddRuntimeArgsForNode(reduction_run_args.runtime_arg_values, core, {{"has_work", 1u}});
        } else {
            tt::tt_metal::AddRuntimeArgsForNode(
                receiver_run_args.runtime_arg_values, core, {{"role", kOneShotRoleGather}, {"wait_value", 1u}});
            receiver_run_args.runtime_array_arg_values["sender_xy"].emplace(core, no_senders);
            receiver_segments.emplace_back(core, std::vector<uint32_t>{});
            tt::tt_metal::AddRuntimeArgsForNode(reduction_run_args.runtime_arg_values, core, {{"has_work", 0u}});
        }
    }
    for (const auto& core : corerange_to_cores(output_cores_unused, std::nullopt, true)) {
        tt::tt_metal::AddRuntimeArgsForNode(
            receiver_run_args.runtime_arg_values, core, {{"role", kOneShotRoleNone}, {"wait_value", 0u}});
        receiver_run_args.runtime_array_arg_values["sender_xy"].emplace(core, no_senders);
        receiver_segments.emplace_back(core, std::vector<uint32_t>{});
        tt::tt_metal::AddRuntimeArgsForNode(reduction_run_args.runtime_arg_values, core, {{"has_work", 0u}});
    }
    set_runtime_varargs(receiver, receiver_run_args, receiver_segments);

    // Sender runtime args per (link, direction): that direction's reduce-scatter chunks (in the link's send order) and
    // every reduced chunk of the link, multicast in that direction only.
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args[2] = {
        KernelRunArgs{.kernel = WRITER_FORWARD}, KernelRunArgs{.kernel = WRITER_BACKWARD}};
    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> reader_lists;
    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> writer_lists[2];
    tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> writer_links[2];
    CoreRangeSet writer_cores[2];
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t d = 0; d < num_dirs; d++) {
            const uint32_t dir = dirs[d];
            const CoreCoord& core = sender_worker_cores[link * num_dirs + d];
            std::vector<uint32_t> my_rs;
            for (const uint32_t c : rs_chunks[link]) {
                if (route_to(owner_of(c)).first == dir) {
                    my_rs.push_back(c);
                }
            }
            std::vector<uint32_t> reader_args;
            std::vector<uint32_t> writer_args;
            for (const uint32_t c : my_rs) {
                const auto segs = input_segments(c);
                reader_args.insert(reader_args.end(), segs.begin(), segs.end());
                writer_args.push_back(pack_noc_xy(mesh_device->worker_core_from_logical_core(out_cores[c])));
                writer_args.push_back((dir << 8) | route_to(owner_of(c)).second);
                writer_args.push_back(buffer_shard_id_of_out_core[c]);
            }
            // Output core c holds output shard c. The reader needs only the shard id. The writer also needs the
            // core's coordinates for the semaphore address.
            for (const uint32_t c : ag_chunks[link]) {
                reader_args.push_back(c);
                writer_args.push_back(pack_noc_xy(mesh_device->worker_core_from_logical_core(out_cores[c])));
                writer_args.push_back(c);
            }
            const auto num_rs = static_cast<uint32_t>(my_rs.size());
            const auto num_ag = static_cast<uint32_t>(ag_chunks[link].size());
            tt::tt_metal::AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values, core, {{"num_rs_chunks", num_rs}, {"num_ag_chunks", num_ag}});
            reader_lists.emplace_back(core, std::move(reader_args));
            tt::tt_metal::AddRuntimeArgsForNode(
                writer_run_args[dir].runtime_arg_values,
                core,
                {{"num_rs_chunks", num_rs},
                 {"num_ag_chunks", num_ag},
                 {"fwd_range", dir == 0 ? num_targets_forward : 0u},
                 {"bwd_range", dir == 1 ? num_targets_backward : 0u}});
            writer_lists[dir].emplace_back(core, std::move(writer_args));
            writer_links[dir].emplace(core, link);
            writer_cores[dir] = writer_cores[dir].merge(CoreRangeSet(CoreRange(core)));
        }
    }
    set_runtime_varargs(reader, reader_run_args, reader_lists);

    spec.kernels = {std::move(receiver), std::move(reduction), std::move(reader)};
    spec.work_units = {
        WorkUnitSpec{.name = "output_cores", .kernels = {RECEIVER, REDUCTION}, .target_nodes = output_cores_all}};
    run_args.kernel_run_args = {
        std::move(receiver_run_args), std::move(reduction_run_args), std::move(reader_run_args)};
    const auto self_node = mesh_device->get_fabric_node_id(coord);
    const std::optional<MeshCoordinate> neighbour_coords[2] = {forward_coord, backward_coord};
    const KernelSpecName writer_names[2] = {WRITER_FORWARD, WRITER_BACKWARD};
    const FabricConnectionsSpecName routes[2] = {FORWARD, BACKWARD};
    for (const uint32_t dir : dirs) {
        KernelSpec writer = make_writer(writer_names[dir], routes[dir]);
        set_runtime_varargs(writer, writer_run_args[dir], writer_lists[dir]);
        spec.kernels.push_back(std::move(writer));
        run_args.kernel_run_args.push_back(std::move(writer_run_args[dir]));
        spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
            .unique_id = routes[dir],
            .targets = fabric_target(*mesh_device, self_node, mesh_device->get_fabric_node_id(*neighbour_coords[dir])),
            .links = std::move(writer_links[dir])});
        spec.work_units.push_back(WorkUnitSpec{
            .name = writer_names[dir].get(),
            .kernels = {READER, writer_names[dir]},
            .target_nodes = writer_cores[dir]});
    }

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const AllReduceAsyncParams& operation_attributes,
    const AllReduceAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinate& coord) {
    if (operation_attributes.one_shot) {
        return build_one_shot_program_at(operation_attributes, tensor_args, output_tensor, coord);
    }

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& buffer_tensor = tensor_args.buffer_tensor;

    log_debug(tt::LogOp, "all_reduce_async create_program at physical coordinate {} is called", coord);

    uint32_t device_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, coord, operation_attributes.cluster_axis);

    std::optional<MeshCoordinate> forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);

    std::optional<MeshCoordinate> backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);
    auto input_tensor_shape = input_tensor.padded_shape();

    auto input_tensor_memory_config = input_tensor.memory_config();
    auto output_tensor_memory_config = output_tensor.memory_config();
    [[maybe_unused]] uint32_t input_shard_num_cores = input_tensor_memory_config.shard_spec()->grid.num_cores();
    [[maybe_unused]] uint32_t output_shard_num_cores = output_tensor_memory_config.shard_spec()->grid.num_cores();

    log_debug(tt::LogOp, "input_tensor_shape: {}", input_tensor_shape);
    log_debug(tt::LogOp, "input_tensor_memory_config: {}", input_tensor_memory_config);
    log_debug(tt::LogOp, "output_tensor_memory_config: {}", output_tensor_memory_config);
    log_debug(tt::LogOp, "input_shard_num_cores: {}", input_shard_num_cores);
    log_debug(tt::LogOp, "output_shard_num_cores: {}", output_shard_num_cores);
    log_debug(
        tt::LogOp,
        "input_tensor_memory_config.shard_spec()->shape: {}",
        input_tensor_memory_config.shard_spec()->shape);
    log_debug(
        tt::LogOp,
        "output_tensor_memory_config.shard_spec()->shape: {}",
        output_tensor_memory_config.shard_spec()->shape);

    log_debug(tt::LogOp, "Running the all_reduce_async default path");
    // Short names for the op attributes used below
    const auto& output_dtype = operation_attributes.dtype;
    const auto& num_links = operation_attributes.num_links;
    const auto& ring_size = operation_attributes.ring_size;
    const auto& topology = operation_attributes.topology;
    const auto& semaphore = operation_attributes.semaphore;
    const auto& sub_device_id = operation_attributes.sub_device_id;
    const auto& use_noc1_only = operation_attributes.use_noc1_only;
    const auto& use_optimal_ccl_for_llama = operation_attributes.use_optimal_ccl_for_llama;

    // KERNEL CREATION
    tt::tt_metal::NOC reader_noc = tt::tt_metal::NOC::NOC_1;
    tt::tt_metal::NOC writer_noc = use_noc1_only ? tt::tt_metal::NOC::NOC_1 : tt::tt_metal::NOC::NOC_0;

    auto* mesh_device = input_tensor.device();
    [[maybe_unused]] bool is_first_chip = device_index == 0;
    [[maybe_unused]] bool is_last_chip = device_index == ring_size - 1;
    log_trace(
        tt::LogOp, "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}", coord, is_first_chip, is_last_chip);

    // Get OP Config, topology config
    std::vector<Tensor> input_tensors = {input_tensor};
    std::vector<Tensor> output_tensors = {output_tensor};
    const auto& op_config = ttnn::ccl::CCLOpConfig(input_tensors, output_tensors, topology);
    auto [num_targets_forward, num_targets_backward] =
        ttnn::ccl::get_forward_backward_line_mcast_distance(ring_size, device_index, topology, true);
    auto [forward_args, backward_args] = ttnn::ccl::get_forward_backward_line_mcast_configuration(
        coord, forward_coord, backward_coord, num_targets_forward, num_targets_backward, mesh_device);

    // Tensor Info
    [[maybe_unused]] const auto input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    const auto input_tensor_cores = input_tensor.memory_config().shard_spec()->grid;
    const auto input_tensor_shard_shape = input_tensor.memory_config().shard_spec()->shape;
    const auto input_tensor_shard_num_pages = input_tensor_shard_shape[0] * input_tensor_shard_shape[1] / TILE_HW;
    const auto num_input_cores = input_tensor_cores.num_cores();
    const auto output_tensor_num_pages = output_tensor.mesh_buffer().num_pages();
    // Get only cores that have actual data
    const auto& output_tensor_original_corerangeset = output_tensor.memory_config().shard_spec()->grid;
    const auto& cores_with_data =
        output_tensor.mesh_buffer().device_local_config().sharding_args.buffer_distribution_spec()->cores_with_data();

    // filter output_tensor_cores to only include cores that have data and preserve original order
    CoreRangeSet output_tensor_cores;
    if (cores_with_data.size() == output_tensor_original_corerangeset.num_cores()) {
        output_tensor_cores = output_tensor_original_corerangeset;
    } else {
        std::vector<CoreRange> output_core_ranges;
        output_core_ranges.reserve(cores_with_data.size());
        for (const auto& coord : cores_with_data) {
            output_core_ranges.emplace_back(coord, coord);
        }
        output_tensor_cores = CoreRangeSet(output_core_ranges);
    }
    const auto output_tensor_shard_shape = output_tensor.memory_config().shard_spec()->shape;
    const auto output_tensor_shard_num_pages = output_tensor_shard_shape[0] * output_tensor_shard_shape[1] / TILE_HW;
    const auto num_output_cores = output_tensor_cores.num_cores();

    auto sub_device_cores = mesh_device->worker_cores(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id.value_or(mesh_device->get_sub_device_ids().at(0)));

    std::vector<CoreRange> output_cores;
    output_cores.reserve(sub_device_cores.ranges().size());
    for (const auto& cr : sub_device_cores.ranges()) {
        const auto intersection = output_tensor_cores.intersection(cr);
        if (!intersection.empty()) {
            output_cores.push_back(intersection.bounding_box());
        }
    }
    // output_cores_all is the bounding box of the output_tensor_cores but respecting boundaries of subdevice grids
    CoreRangeSet output_cores_all(output_cores);

    const auto& reserved_cores = output_cores_all;
    auto available_cores = sub_device_cores.subtract(reserved_cores);
    // Get worker cores, assuming 1 worker per link
    uint32_t num_workers_per_link = 1;
    CoreRangeSet sender_worker_core_range;
    std::vector<CoreCoord> sender_worker_cores;
    std::tie(sender_worker_core_range, sender_worker_cores) =
        use_optimal_ccl_for_llama ? llama_specific::get_custom_worker_core_placement(num_links)
                                  : ar_choose_worker_cores(num_links, num_workers_per_link, available_cores);

    // output_cores_unused is the cores that should do no work
    auto output_cores_unused = output_cores_all.subtract(output_tensor_cores);

    log_debug(tt::LogOp, "input_tensor_num_pages: {}", input_tensor_num_pages);
    log_debug(tt::LogOp, "input_tensor_cores: {}", input_tensor_cores);
    log_debug(tt::LogOp, "input_tensor_shard_shape: {}", input_tensor_shard_shape);
    log_debug(tt::LogOp, "input_tensor_shard_num_pages: {}", input_tensor_shard_num_pages);
    log_debug(tt::LogOp, "output_tensor_cores: {}", output_tensor_cores);
    log_debug(tt::LogOp, "output_tensor_shard_shape: {}", output_tensor_shard_shape);
    log_debug(tt::LogOp, "output_tensor_shard_num_pages: {}", output_tensor_shard_num_pages);

    // L1 Scratch DFB Creation
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    uint32_t l1_scratch_cb_page_size_bytes = op_config.get_page_size();
    uint32_t num_pages_per_packet = packet_size_bytes / l1_scratch_cb_page_size_bytes;
    uint32_t cb_num_pages = tt::div_up(output_tensor_cores.num_cores(), num_links) * output_tensor_shard_num_pages;
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    tt::DataFormat output_df = tt::tt_metal::datatype_to_dataformat_converter(output_dtype);
    ProgramSpec spec{.name = "all_reduce_async"};
    ProgramRunArgs run_args;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SRC0_DFB,
        .entry_size = l1_scratch_cb_page_size_bytes,
        .num_entries = cb_num_pages,
        .data_format_metadata = df,
    });

    // Reduction kernel setup
    auto output_cores_vec = corerange_to_cores(output_tensor_cores, std::nullopt, true);

    const auto buffer_shard_id_of_core = shard_ids_of_cores(buffer_tensor, output_cores_vec);

    // Input core i feeds output core i. Both core lists are row-major. The input accessor numbers its shards in
    // its own core order and that order follows the shard orientation. For COL_MAJOR, we look up the shard id
    // of each input core in the accessor's order.
    const auto input_cores_vec = corerange_to_cores(input_tensor_cores, std::nullopt, true);
    const auto& input_distribution_spec = input_tensor.buffer()->buffer_distribution_spec();
    TT_FATAL(input_distribution_spec.has_value(), "The input tensor must have a buffer distribution spec");
    const auto& input_shard_cores = input_distribution_spec->cores();
    std::vector<uint32_t> input_shard_id_of_core;
    input_shard_id_of_core.reserve(input_cores_vec.size());
    for (const auto& input_core : input_cores_vec) {
        const auto shard_core_it = std::find(input_shard_cores.begin(), input_shard_cores.end(), input_core);
        TT_FATAL(
            shard_core_it != input_shard_cores.end(), "Input core {} holds no shard of the input tensor", input_core);
        input_shard_id_of_core.push_back(
            static_cast<uint32_t>(std::distance(input_shard_cores.begin(), shard_core_it)));
    }

    // Create output tensor splits
    // TODO: Currently does not support output shards being split across multiple links
    std::vector<CoreRangeSet> output_corerangeset_per_link;
    output_corerangeset_per_link.reserve(num_links);
    std::vector<uint32_t> num_output_cores_in_link(num_links, 0);
    uint32_t output_cores_per_link = tt::div_up(output_tensor_cores.num_cores(), num_links);
    uint32_t num_assigned_cores = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        uint32_t num_cores_this_link = std::min(output_cores_per_link, num_output_cores - num_assigned_cores);
        output_corerangeset_per_link.emplace_back(
            cores_to_corerangeset(std::vector<CoreCoord>(
                                      output_cores_vec.begin() + num_assigned_cores,
                                      output_cores_vec.begin() + num_assigned_cores + num_cores_this_link))
                .merge_ranges());
        num_output_cores_in_link[link] = num_cores_this_link;
        num_assigned_cores += num_cores_this_link;
    }

    // Create output tensor page splits
    std::vector<uint32_t> output_tensor_pages_in_link;
    output_tensor_pages_in_link.reserve(num_links);
    uint32_t num_assigned_pages = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        uint32_t num_output_pages_per_link = output_tensor_shard_num_pages * num_output_cores_in_link[link];
        uint32_t num_pages_this_link =
            std::min(num_output_pages_per_link, output_tensor_num_pages - num_assigned_pages);
        output_tensor_pages_in_link.push_back(num_pages_this_link);
        num_assigned_pages += num_pages_this_link;
    }

    // Create input tensor splits
    /*
        Overview of algorithm:

        - Output: each link gets assigned a start and end core index, since multiple links
            may have to read different offesets within a shard on the same core
        - First, assign all the necessary cores needed for a link. This may result in the link
            containing extra pages. This will result in an overflow, which is used to detect
            the tile offset (within a shard) for the next link
        - Once you have the start_core_idx, the end_core_idx is calculated by
            getting the upper bound on the number of cores needed to read the pages assigned
            to the link, accounting for the tile offset. This calculation is done by dividing
            the upper bound on the number of pages assigned to this link
            (num_pages_this_link + input_tensor_tile_offset) by the number of pages in a shard.
            This gives the number of cores needed to read the pages assigned to this link.
        - If an overflow is detected, then the start_core_idx for the next link is set
            to the end_core_idx of the current link. Ie, 2 links read from the same core
    */
    std::vector<std::pair<uint32_t, uint32_t>> input_cores_idx_per_link(num_links, {0, 0});
    std::vector<uint32_t> input_tensor_tile_offset_per_link;
    input_tensor_tile_offset_per_link.reserve(num_links);
    uint32_t start_core_idx = 0;
    uint32_t num_pages_overflow = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        uint32_t num_pages_this_link = output_tensor_pages_in_link[link];

        // Get offset based on previous overflow
        uint32_t input_tensor_tile_offset =
            (input_tensor_shard_num_pages - num_pages_overflow) % input_tensor_shard_num_pages;
        input_tensor_tile_offset_per_link.push_back(input_tensor_tile_offset);

        uint32_t end_core_idx = std::min(
            start_core_idx + tt::div_up(num_pages_this_link + input_tensor_tile_offset, input_tensor_shard_num_pages),
            num_input_cores);

        // Num pages allocated based on number of input cores selected for this link
        uint32_t num_pages_allocated =
            ((end_core_idx - start_core_idx) * input_tensor_shard_num_pages) - input_tensor_tile_offset;

        // Update overflow
        num_pages_overflow = num_pages_allocated - num_pages_this_link;

        // Store core indices
        input_cores_idx_per_link[link] = {start_core_idx, end_core_idx};

        // Set start index based on overflow
        if (num_pages_overflow > 0) {
            start_core_idx = end_core_idx - 1;
        } else {
            start_core_idx = end_core_idx;
        }
    }

    /* reduction DFB over the persistent buffer */
    uint32_t reduction_CB_single_tile_size = output_tensor.tensor_spec().tile().get_tile_size(df);
    uint32_t reduction_CB_tiles = output_tensor_shard_num_pages * ring_size;

    /* out DFB over the output shard */
    uint32_t out_CB_single_tile_size = output_tensor.tensor_spec().tile().get_tile_size(output_df);
    uint32_t out_CB_tiles = output_tensor_shard_num_pages;

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = REDUCTION_DFB,
        .entry_size = reduction_CB_single_tile_size,
        .num_entries = reduction_CB_tiles,
        .data_format_metadata = df,
        .borrowed_from = BUFFER,
    });
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = out_CB_single_tile_size,
        .num_entries = out_CB_tiles,
        .data_format_metadata = output_df,
        .borrowed_from = OUTPUT,
    });
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
        TensorParameter{.unique_id = BUFFER, .spec = buffer_tensor.tensor_spec()},
    };
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
        {BUFFER, buffer_tensor.mesh_tensor()},
    };
    spec.global_semaphore_parameters = {GlobalSemaphoreParameter{.unique_id = SEMAPHORE}};
    run_args.global_semaphore_args = {{SEMAPHORE, std::cref(semaphore)}};

    /* fused residual DFB: the residual tensor's own L1 shards (same shard spec as the output), read in place */
    const bool fuse_residual = tensor_args.residual_tensor.has_value();
    tt::DataFormat res_df = df;
    if (fuse_residual) {
        const auto& residual_tensor = tensor_args.residual_tensor.value();
        res_df = tt::tt_metal::datatype_to_dataformat_converter(residual_tensor.dtype());
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = RESIDUAL, .spec = residual_tensor.tensor_spec()});
        run_args.tensor_args.emplace(RESIDUAL, residual_tensor.mesh_tensor());
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RESIDUAL_DFB,
            .entry_size = residual_tensor.tensor_spec().tile().get_tile_size(res_df),
            .num_entries = output_tensor_shard_num_pages,
            .data_format_metadata = res_df,
            .borrowed_from = RESIDUAL,
        });
    }

    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/ccl/all_reduce_async/device/kernels/";
    const auto dm_noc_mode =
        use_noc1_only ? tt::tt_metal::NOC_MODE::DM_DYNAMIC_NOC : tt::tt_metal::NOC_MODE::DM_DEDICATED_NOC;

    // Create reduction dataflow kernel
    std::vector<KernelSpec::DFBBinding> receiver_dfbs = {
        ProducerOf(REDUCTION_DFB, "reduction"), ConsumerOf(OUT_DFB, "out")};
    std::vector<KernelSpec::DFBBinding> reduction_dfbs = {
        ConsumerOf(REDUCTION_DFB, "reduction"), ProducerOf(OUT_DFB, "out")};
    if (fuse_residual) {
        receiver_dfbs.push_back(ProducerOf(RESIDUAL_DFB, "residual"));
        reduction_dfbs.push_back(ConsumerOf(RESIDUAL_DFB, "residual"));
    }
    spec.kernels.push_back(KernelSpec{
        .unique_id = RECEIVER,
        .source = kernel_dir + "dataflow/reduction_receiver.cpp",
        .dfb_bindings = std::move(receiver_dfbs),
        .global_semaphore_bindings = {semaphore_binding()},
        .compile_time_args =
            {{"total_num_reduction_tiles", reduction_CB_tiles},
             {"fuse_residual", static_cast<uint32_t>(fuse_residual)},
             {"num_residual_tiles", fuse_residual ? output_tensor_shard_num_pages : 0u},
             {"num_out_tiles", out_CB_tiles}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"has_work"}, .common_runtime_arg_names = {"out_ready_sem_wait_value"}},
        .hw_config = dm_config(
            tt::tt_metal::DataMovementProcessor::RISCV_1,
            use_noc1_only ? tt::tt_metal::NOC::NOC_1 : reader_noc,
            dm_noc_mode),
    });

    // Create reduction compute kernel
    spec.kernels.push_back(KernelSpec{
        .unique_id = REDUCTION,
        .source = kernel_dir + "compute/reduction.cpp",
        .dfb_bindings = std::move(reduction_dfbs),
        .compile_time_args =
            {{"fuse_residual", static_cast<uint32_t>(fuse_residual)},
             {"mixed_res_df", static_cast<uint32_t>(fuse_residual && res_df != df)}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"has_work"}, .common_runtime_arg_names = {"num_blocks", "block_num_tiles"}},
        .hw_config = reduction_hw_config(operation_attributes.fp32_dest_acc, df, fuse_residual, res_df),
    });

    // Reader
    KernelSpec reader{
        .unique_id = READER,
        .source = kernel_dir + "dataflow/worker_reader.cpp",
        .dfb_bindings = {ProducerOf(SRC0_DFB, "src0")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args = {{"tensor0_page_size", op_config.get_page_size()}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_tiles_to_read", "first_core_tile_start_offset"},
             .common_runtime_arg_names = {"num_tiles_per_core"}},
        .hw_config = dm_config(tt::tt_metal::DataMovementProcessor::RISCV_1, reader_noc, dm_noc_mode),
    };

    // Writer
    KernelSpec writer{
        .unique_id = WRITER,
        .source = kernel_dir + "dataflow/worker_writer.cpp",
        .dfb_bindings = {ConsumerOf(SRC0_DFB, "src0")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = BUFFER, .accessor_name = "buffer"}},
        .global_semaphore_bindings = {semaphore_binding()},
        .compile_time_args =
            {{"my_chip_id", device_index},
             {"packet_size_in_pages", num_pages_per_packet},
             {"tensor0_page_size", op_config.get_page_size()}},
        .compile_time_array_args =
            {{"forward_route", std::vector<uint32_t>(forward_args.begin(), forward_args.end())},
             {"backward_route", std::vector<uint32_t>(backward_args.begin(), backward_args.end())}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_tiles_to_read", "num_cores"},
             .common_runtime_arg_names = {"num_tiles_per_core"}},
        .hw_config = dm_config(tt::tt_metal::DataMovementProcessor::RISCV_0, writer_noc, dm_noc_mode),
    };

    // Kernel Runtime Args
    KernelRunArgs receiver_run_args{.kernel = RECEIVER};
    KernelRunArgs reduction_run_args{.kernel = REDUCTION};
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    const uint32_t out_ready_sem_wait_value = ring_size;
    receiver_run_args.common_runtime_arg_values = {{"out_ready_sem_wait_value", out_ready_sem_wait_value}};
    reduction_run_args.common_runtime_arg_values = {
        {"num_blocks", ring_size}, {"block_num_tiles", output_tensor_shard_num_pages}};
    reader_run_args.common_runtime_arg_values = {{"num_tiles_per_core", input_tensor_shard_num_pages}};
    writer_run_args.common_runtime_arg_values = {{"num_tiles_per_core", output_tensor_shard_num_pages}};
    for (const auto& core : corerange_to_cores(output_tensor_cores, std::nullopt, true)) {
        tt::tt_metal::AddRuntimeArgsForNode(receiver_run_args.runtime_arg_values, core, {{"has_work", 1u}});
        tt::tt_metal::AddRuntimeArgsForNode(reduction_run_args.runtime_arg_values, core, {{"has_work", 1u}});
    }
    // output_cores_unused do no work
    for (const auto& core : corerange_to_cores(output_cores_unused, std::nullopt, true)) {
        tt::tt_metal::AddRuntimeArgsForNode(receiver_run_args.runtime_arg_values, core, {{"has_work", 0u}});
        tt::tt_metal::AddRuntimeArgsForNode(reduction_run_args.runtime_arg_values, core, {{"has_work", 0u}});
    }

    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> reader_lists;
    std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> writer_lists;
    tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> fabric_links;
    for (uint32_t link = 0; link < num_links; link++) {
        CoreCoord core = sender_worker_cores[link];
        uint32_t worker_num_tiles_to_read = output_tensor_pages_in_link[link];
        uint32_t input_first_core_tile_start_offset = input_tensor_tile_offset_per_link[link];

        // Then one shard id per input core of this link, in the order the reader visits the cores
        std::vector<uint32_t> input_shard_ids;
        for (uint32_t i = input_cores_idx_per_link[link].first; i < input_cores_idx_per_link[link].second; i++) {
            input_shard_ids.push_back(input_shard_id_of_core[i]);
        }
        tt::tt_metal::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_tiles_to_read", worker_num_tiles_to_read},
             {"first_core_tile_start_offset", input_first_core_tile_start_offset}});
        reader_lists.emplace_back(core, std::move(input_shard_ids));

        // Per output core of this link: its NoC x, then its NoC y, then its persistent buffer shard id.
        std::vector<uint32_t> output_tensor_cores_x;
        std::vector<uint32_t> output_tensor_cores_y;
        std::vector<uint32_t> output_buffer_shard_ids;
        for (uint32_t i = output_cores_per_link * link;
             i < output_cores_per_link * link + num_output_cores_in_link[link];
             i++) {
            auto this_core = mesh_device->worker_core_from_logical_core(output_cores_vec[i]);
            output_tensor_cores_x.push_back(this_core.x);
            output_tensor_cores_y.push_back(this_core.y);
            output_buffer_shard_ids.push_back(buffer_shard_id_of_core[i]);
        }
        tt::tt_metal::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_tiles_to_read", worker_num_tiles_to_read},
             {"num_cores", static_cast<uint32_t>(output_tensor_cores_x.size())}});
        std::vector<uint32_t> writer_list = std::move(output_tensor_cores_x);
        writer_list.insert(writer_list.end(), output_tensor_cores_y.begin(), output_tensor_cores_y.end());
        writer_list.insert(writer_list.end(), output_buffer_shard_ids.begin(), output_buffer_shard_ids.end());
        writer_lists.emplace_back(core, std::move(writer_list));
        fabric_links.emplace(core, link);
    }
    set_runtime_varargs(reader, reader_run_args, reader_lists);
    set_runtime_varargs(writer, writer_run_args, writer_lists);

    // The writer connects to each neighbour that exists.
    const auto self_node = mesh_device->get_fabric_node_id(coord);
    const std::optional<MeshCoordinate> neighbour_coords[2] = {forward_coord, backward_coord};
    const FabricConnectionsSpecName routes[2] = {FORWARD, BACKWARD};
    for (uint32_t dir = 0; dir < 2; dir++) {
        if (!neighbour_coords[dir].has_value()) {
            continue;
        }
        writer.advanced_options.fabric_connection_bindings.push_back(
            tt::tt_metal::experimental::FabricConnectionBinding{
                .fabric_connections_spec_name = routes[dir], .accessor_name = routes[dir].get()});
        spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
            .unique_id = routes[dir],
            .targets = fabric_target(*mesh_device, self_node, mesh_device->get_fabric_node_id(*neighbour_coords[dir])),
            .links = fabric_links});
    }

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.work_units = {
        WorkUnitSpec{.name = "output_cores", .kernels = {RECEIVER, REDUCTION}, .target_nodes = output_cores_all},
        WorkUnitSpec{.name = "senders", .kernels = {READER, WRITER}, .target_nodes = sender_worker_core_range},
    };
    run_args.kernel_run_args = {
        std::move(receiver_run_args),
        std::move(reduction_run_args),
        std::move(reader_run_args),
        std::move(writer_run_args)};

    return {
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts AllReduceAsyncMeshWorkloadFactory::create_mesh_workload_artifacts(
    const AllReduceAsyncParams& operation_attributes,
    const AllReduceAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(
            CMAKE_UNIQUE_NAMESPACE::build_program_at(operation_attributes, tensor_args, output_tensor, coord));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs AllReduceAsyncMeshWorkloadFactory::override_runtime_arguments(
    const AllReduceAsyncParams& operation_attributes,
    const AllReduceAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    // The caller's GlobalSemaphore is not in the program-cache key, so every hit rebinds it with the tensors. Tensor
    // args also move the DFBs borrowed from the buffer, output and residual tensors.
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT, tensor_args.input_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
        {BUFFER, tensor_args.buffer_tensor.mesh_tensor()},
    };
    if (tensor_args.residual_tensor.has_value()) {
        run_args.tensor_args.emplace(RESIDUAL, tensor_args.residual_tensor->mesh_tensor());
    }
    run_args.global_semaphore_args = {{SEMAPHORE, std::cref(operation_attributes.semaphore)}};
    return run_args;
}

}  // namespace ttnn::experimental::prim
